// Copyright 2020-2026 Consensys Software Inc.
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0. See the LICENSE file for details.

package whir

import (
	"math/big"
	"sync"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/fft"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/polynomial"
	"github.com/consensys/gnark-crypto/utils"

	"github.com/LFDT-Panurus/panurus-labs/x/token/core/zkatsnark/nogh/v1/crypto/internal/hyperplonk/internal/par"
)

// Smooth Reed–Solomon codes (ePrint 2024/1586, Def. 4.2).
//
// A multilinear polynomial f̂ in m variables is encoded as the function
//
//	f : L → F,  f(x) = f̂(x, x², x⁴, …, x^(2^(m−1)))
//
// on L = ⟨ω⟩, the subgroup of order 2^logDomain. Equivalently f is the
// evaluation on L of the univariate polynomial whose coefficient of x^e is
// the coefficient of the monomial Π_{i : bit i−1 of e is set} X_i of f̂.
//
// f̂ is given by its table on the hypercube in gnark-crypto's layout (X₁ is the
// top bit of the index). Encoding therefore is: hypercube values → monomial
// coefficients (one subtraction pass per variable), reorder so that X₁ becomes
// the lowest bit (bit reversal), FFT.

// Pow returns (z, z², z⁴, …, z^(2^(m−1))): the point at which the multilinear
// polynomial of a codeword takes the value of its univariate form at z.
func Pow(z fr.Element, m int) []fr.Element { return pow(z, m) }

// pow returns (z, z², z⁴, …, z^(2^(m−1))).
func pow(z fr.Element, m int) []fr.Element {
	p := make([]fr.Element, m)
	for i := range p {
		p[i] = z
		z.Square(&z)
	}

	return p
}

// LeafPoints returns the 2^k points of the domain of a first-iteration
// oracle whose values form leaf i.
func LeafPoints(p Params, i int) []fr.Element {
	r := p.Rounds[0]
	out := make([]fr.Element, 1<<r.Fold)
	for j := range out {
		out[j] = domainElement(r.LogDomain, i+j*r.Leaves())
	}

	return out
}

// maxLogDomain is the 2-adicity of the bn254 scalar field: the largest
// logDomain with a subgroup of order 2^logDomain.
const maxLogDomain = 28

// generators[l] is the generator ω_l that fft.Generator picks for the
// subgroup of order 2^l, and invGenerators[l] its inverse. fft.Generator
// returns a consistent chain (ω_l² = ω_{l−1}), so ω_L^(2^(L−k)) = ω_k.
// Computing them once replaces an exponentiation per call.
var generators, invGenerators = func() (g, inv [maxLogDomain + 1]fr.Element) {
	for l := range g {
		var err error
		if g[l], err = fft.Generator(1 << l); err != nil {
			panic(err)
		}
		inv[l].Inverse(&g[l])
	}

	return
}()

// twoInv is 1/2.
var twoInv = func() (x fr.Element) {
	x.SetUint64(2)
	x.Inverse(&x)

	return
}()

// domainElement returns ω^i for the generator ω of the subgroup of order
// 2^logDomain.
func domainElement(logDomain int, i int) fr.Element {
	return powUint(generator(logDomain), i)
}

// powUint returns g^e for e ≥ 0.
func powUint(g fr.Element, e int) fr.Element {
	var x fr.Element
	x.Exp(g, new(big.Int).SetUint64(uint64(e))) //nolint:gosec // e ≥ 0

	return x
}

// generator returns ω_logDomain; logDomain is bounded by NewParams, far
// below the 2-adicity.
func generator(logDomain int) fr.Element { return generators[logDomain] }

// domains caches the FFT domains by size: building one precomputes its
// twiddle factors, which costs about as much as a transform.
var domains sync.Map

func domain(size int) *fft.Domain {
	if d, ok := domains.Load(size); ok {
		return d.(*fft.Domain)
	}
	d, _ := domains.LoadOrStore(size, fft.NewDomain(uint64(size))) //nolint:gosec // size is a positive power of two

	return d.(*fft.Domain)
}

// encode returns the codeword of the table in natural order: out[i] = f(ω^i).
func encode(table polynomial.MultiLin, logDomain int) []fr.Element {
	n := len(table)
	coeffs := make([]fr.Element, 1<<logDomain)
	copy(coeffs, table)
	c := coeffs[:n]
	// hypercube values → monomial coefficients: for each variable,
	// (value at 0, value at 1) → (constant term, slope)
	for half := n / 2; half >= 1; half /= 2 {
		h := half
		par.Range(n/(2*h), max(1, 4096/h), func(first, last int) {
			for blk := first; blk < last; blk++ {
				start := blk * 2 * h
				for i := start; i < start+h; i++ {
					c[i+h].Sub(&c[i+h], &c[i])
				}
			}
		})
	}
	if n > 1 {
		utils.BitReverse(c) // X₁ from top bit to bit 0: index = exponent of x
	}
	domain(len(coeffs)).FFT(coeffs, fft.DIF)
	utils.BitReverse(coeffs)

	return coeffs
}

// foldLeaf computes Fold(f, α)(y) from leaf i (ePrint 2024/1586, Def. 4.14):
//
//	Fold(f, α)(x²) = (f(x) + f(−x))/2 + α·(f(x) − f(−x))/(2x),
//
// applied once per element of α. After one step the leaf is a leaf of the
// folded function on the squared domain, with half the size.
func foldLeaf(leaf []fr.Element, alphas []fr.Element, logDomain, idx int) fr.Element {
	k := len(alphas)
	cur := append([]fr.Element(nil), leaf...)
	// 1/x = ω^(−idx), and ζ = ω^(2^(logDomain−k)) = ω_k has order 2^k: both
	// inverses come from the cached inverse generators, no field inversion.
	xInv := powUint(invGenerators[logDomain], idx)
	zetaInv := invGenerators[k]

	for s := range k {
		half := len(cur) / 2
		pInv := xInv // inverse of the point x·ζ^j
		for j := range half {
			var sum, diff fr.Element
			sum.Add(&cur[j], &cur[j+half]) // f(p) + f(−p): −p = p·ζ^half
			diff.Sub(&cur[j], &cur[j+half])
			diff.Mul(&diff, &pInv).Mul(&diff, &alphas[s])
			sum.Add(&sum, &diff).Mul(&sum, &twoInv)
			cur[j] = sum
			pInv.Mul(&pInv, &zetaInv)
		}
		cur = cur[:half]
		xInv.Square(&xInv)
		zetaInv.Square(&zetaInv)
	}

	return cur[0]
}

// eqTable returns the table b ↦ coef·eq(point, b).
func eqTable(point []fr.Element, coef fr.Element) polynomial.MultiLin {
	eq := make(polynomial.MultiLin, 1<<len(point))
	eq[0] = coef
	eq.Eq(point)

	return eq
}

// addEqs adds Σ_i coefs[i]·eq(points[i], ·) to the table w. The eq tables
// are built in parallel, each worker summing its share into a table of its
// own; the partial sums are then added to w.
func addEqs(w polynomial.MultiLin, points [][]fr.Element, coefs []fr.Element) {
	workers := min(par.Workers(), len(points))
	if len(w) < 1<<10 || workers <= 1 {
		for i, pt := range points {
			eq := eqTable(pt, coefs[i])
			for j := range w {
				w[j].Add(&w[j], &eq[j])
			}
		}

		return
	}
	partial := make([]polynomial.MultiLin, workers)
	par.Range(workers, 1, func(start, end int) {
		for k := start; k < end; k++ {
			acc := make(polynomial.MultiLin, len(w))
			for i := k; i < len(points); i += workers {
				eq := eqTable(points[i], coefs[i])
				for j := range acc {
					acc[j].Add(&acc[j], &eq[j])
				}
			}
			partial[k] = acc
		}
	})
	par.Range(len(w), 4096, func(start, end int) {
		for _, acc := range partial {
			for j := start; j < end; j++ {
				w[j].Add(&w[j], &acc[j])
			}
		}
	})
}

// addPowEqs adds Σ_j coefs[j]·eq(pow(y_j), ·) to the table w (2^m entries)
// for the domain points y_j = ω^idx[j], ω the generator of order 2^logL,
// logL > m. These are the query constraints of a WHIR round.
//
// One eq table per point costs about t·2^m multiplications for t points.
// Instead, for any table g with monomial coefficients c = M(g) (the map of
// encode: hypercube values → coefficients, index = exponent of x),
//
//	⟨g, eq(pow(y), ·)⟩ = ĝ(pow(y)) = Σ_e c[e]·y^e = ⟨M(g), [1, y, …, y^(2^m−1)]⟩,
//
// so Σ_j coefs[j]·eq(pow(y_j), ·) = Mᵀ(V) with V[e] = Σ_j coefs[j]·y_j^e.
// Writing idx = R·q + r with R = 2^(logL−m) and ω_N = ω^R:
//
//	V[e] = Σ_r (ω^e)^r · U_r[e],   U_r[e] = Σ_{j: r_j = r} coefs[j]·ω_N^(q_j·e),
//
// where each U_r is one FFT of size 2^m. Mᵀ is a bit reversal followed by
// the transposed Möbius steps. The result is the same table as with addEqs;
// when the FFTs would cost more (few points, many residues), addEqs is used.
func addPowEqs(w polynomial.MultiLin, logL int, idx []int, coefs []fr.Element) {
	n := len(w)
	m := 0
	for 1<<m < n {
		m++
	}
	R := 1 << (logL - m)
	byResidue := make(map[int][]int)
	for j, ix := range idx {
		byResidue[ix%R] = append(byResidue[ix%R], j)
	}
	// rough multiplication counts: one eq table per point, against one FFT
	// per residue class plus Horner's rule over all R classes
	if naive, viaFFT := 2*len(idx)*n, len(byResidue)*(n/2*m)+R*n; m == 0 || viaFFT >= naive {
		pts := make([][]fr.Element, len(idx))
		for j, ix := range idx {
			pts[j] = pow(domainElement(logL, ix), m)
		}
		addEqs(w, pts, coefs)

		return
	}
	residues := make([]int, 0, len(byResidue))
	for r := range byResidue {
		residues = append(residues, r)
	}
	u := make([][]fr.Element, R) // u[r] = U_r in natural order, nil if empty
	d := domain(n)
	par.Range(len(residues), 1, func(start, end int) {
		for k := start; k < end; k++ {
			r := residues[k]
			a := make([]fr.Element, n)
			for _, j := range byResidue[r] {
				q := idx[j] / R
				a[q].Add(&a[q], &coefs[j])
			}
			d.FFT(a, fft.DIF, fft.WithNbTasks(1))
			utils.BitReverse(a)
			u[r] = a
		}
	})
	v := make([]fr.Element, n)
	omega := generator(logL)
	par.Range(n, 256, func(start, end int) {
		x := powUint(omega, start) // ω^e
		for e := start; e < end; e++ {
			var acc fr.Element
			for r := R - 1; r >= 0; r-- {
				acc.Mul(&acc, &x)
				if u[r] != nil {
					acc.Add(&acc, &u[r][e])
				}
			}
			v[e] = acc
			x.Mul(&x, &omega)
		}
	})
	// Mᵀ: bit reversal, then each Möbius step (c[i+h] −= c[i]) transposed
	utils.BitReverse(v)
	for half := n / 2; half >= 1; half /= 2 {
		h := half
		par.Range(n/(2*h), max(1, 4096/h), func(first, last int) {
			for blk := first; blk < last; blk++ {
				start := blk * 2 * h
				for i := start; i < start+h; i++ {
					v[i].Sub(&v[i], &v[i+h])
				}
			}
		})
	}
	par.Range(n, 4096, func(start, end int) {
		for i := start; i < end; i++ {
			w[i].Add(&w[i], &v[i])
		}
	})
}

// evalEq is eq(a, b) for vectors of equal length; 1 for empty vectors.
func evalEq(a, b []fr.Element) fr.Element {
	if len(a) == 0 {
		var one fr.Element
		one.SetOne()

		return one
	}

	return polynomial.EvalEq(a, b)
}
