// Copyright 2020-2026 Consensys Software Inc.
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0. See the LICENSE file for details.

// Package cbip implements the "commit, blindly interact, prove" way of
// running a sumcheck-based protocol (Feneuil, Provin, Rivain, ePrint
// 2026/2880, §3; docs/hyperplonk/ZK-SECURITY.md, step 2).
//
// The prover has committed to a random pad t ∈ F^τ. Every field element m it
// would send, it sends as m + t_i for a fresh index i. The messages are then
// uniform whatever the witness is (one-time pad). The verifier can no longer
// compute with the messages; instead it computes, for every quantity v it
// would have had, the affine map v̂ : F^τ → F with v̂(t) = v — the masked
// message minus the pad coordinate, and linear operations on such maps. Its
// checks become constraints on t:
//
//   - a check that is affine in the messages becomes a linear constraint
//     v̂(t) = 0;
//   - a product of two message-dependent values becomes a multiplication
//     constraint ψ₁(t)·ψ₂(t) = ψ₃(t), which Linearize (linearize.go) reduces
//     to linear constraints.
//
// The commitment scheme then proves the linear constraints about the
// committed pad. Masking is a bijection on the messages for a fixed t, so
// round-by-round soundness is that of the unmasked protocol (their Lemma 3).
package cbip

import (
	"github.com/hyperledger-labs/fabric-smart-client/pkg/utils/errors"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/polynomial"

	"github.com/LFDT-Panurus/panurus-labs/x/token/core/zkatsnark/nogh/v1/crypto/internal/hyperplonk/internal/sumcheck"
)

// Affine is the map t ↦ C + Σ_k Coef[k]·t[Idx[k]] on F^N.
//
// It is stored sparsely: a map built by the verifier depends on few pad
// coordinates (one per masked message it combines), while N = τ is several
// hundred. Idx is strictly increasing; a coefficient may be zero after a
// cancellation. Operations never modify their operands, so maps may share
// their slices.
type Affine struct {
	C    fr.Element
	N    int
	Idx  []int
	Coef []fr.Element
}

// Size is the dimension N of the pad the map is defined on.
func (a Affine) Size() int { return a.N }

// linear2 returns x·a + y·b, merging the two sorted index lists.
func linear2(x fr.Element, a Affine, y fr.Element, b Affine) Affine {
	r := Affine{N: a.N, Idx: make([]int, 0, len(a.Idx)+len(b.Idx)), Coef: make([]fr.Element, 0, len(a.Idx)+len(b.Idx))}
	var u, v fr.Element
	u.Mul(&a.C, &x)
	v.Mul(&b.C, &y)
	r.C.Add(&u, &v)
	i, j := 0, 0
	for i < len(a.Idx) || j < len(b.Idx) {
		switch {
		case j == len(b.Idx) || (i < len(a.Idx) && a.Idx[i] < b.Idx[j]):
			u.Mul(&a.Coef[i], &x)
			r.Idx, r.Coef = append(r.Idx, a.Idx[i]), append(r.Coef, u)
			i++
		case i == len(a.Idx) || b.Idx[j] < a.Idx[i]:
			v.Mul(&b.Coef[j], &y)
			r.Idx, r.Coef = append(r.Idx, b.Idx[j]), append(r.Coef, v)
			j++
		default:
			u.Mul(&a.Coef[i], &x)
			v.Mul(&b.Coef[j], &y)
			u.Add(&u, &v)
			r.Idx, r.Coef = append(r.Idx, a.Idx[i]), append(r.Coef, u)
			i++
			j++
		}
	}

	return r
}

var one, minusOne = func() (o, m fr.Element) {
	o.SetOne()
	m.Neg(&o)

	return
}()

// ForEach calls f for every pad coordinate i with a non-zero coefficient c,
// in increasing order of i.
func (a Affine) ForEach(f func(i int, c fr.Element)) {
	for k, i := range a.Idx {
		if !a.Coef[k].IsZero() {
			f(i, a.Coef[k])
		}
	}
}

// Constant returns the constant map c on F^size.
func Constant(c fr.Element, size int) Affine {
	return Affine{C: c, N: size}
}

func (a Affine) clone() Affine {
	return Affine{C: a.C, N: a.N, Idx: append([]int(nil), a.Idx...), Coef: append([]fr.Element(nil), a.Coef...)}
}

// Add returns a + b.
func (a Affine) Add(b Affine) Affine { return linear2(one, a, one, b) }

// Sub returns a − b.
func (a Affine) Sub(b Affine) Affine { return linear2(one, a, minusOne, b) }

// Scale returns s·a.
func (a Affine) Scale(s fr.Element) Affine {
	r := Affine{N: a.N, Idx: a.Idx, Coef: make([]fr.Element, len(a.Coef))}
	r.C.Mul(&a.C, &s)
	for k := range a.Coef {
		r.Coef[k].Mul(&a.Coef[k], &s)
	}

	return r
}

// AddConst returns a + c.
func (a Affine) AddConst(c fr.Element) Affine {
	r := a
	r.C.Add(&a.C, &c)

	return r
}

// Combination returns Σ_j l[j]·maps[j] on F^size.
func Combination(size int, l []fr.Element, maps []Affine) Affine {
	r := Constant(fr.Element{}, size)
	for j := range maps {
		r = linear2(one, r, l[j], maps[j])
	}

	return r
}

// Eval returns a(t).
func (a Affine) Eval(t []fr.Element) fr.Element {
	res := a.C
	var x fr.Element
	for k, i := range a.Idx {
		x.Mul(&a.Coef[k], &t[i])
		res.Add(&res, &x)
	}

	return res
}

// ErrTape is returned when a protocol uses more pad coordinates than exist.
var ErrTape = errors.New("cbip: pad exhausted")

// Tape hands out pad coordinates in order. Prover and verifier run the same
// protocol code path, so they consume the same indices.
type Tape struct {
	pad   []fr.Element // prover only
	size  int
	next  int
	err   error
	plain bool
}

// NewProverTape returns a tape over the pad t.
func NewProverTape(pad []fr.Element) *Tape { return &Tape{pad: pad, size: len(pad)} }

// NewVerifierTape returns a tape for a pad of the given length.
func NewVerifierTape(size int) *Tape { return &Tape{size: size} }

// NewPlainTape returns a tape without a pad, for running the protocol
// without zero knowledge: messages are sent in clear (Mask is the identity)
// and the verifier's maps are constants (Unmask has no pad term). Prover and
// verifier both use it. It is for measurement and is NOT zero-knowledge.
func NewPlainTape() *Tape { return &Tape{plain: true} }

// Plain reports whether the tape has no pad (see NewPlainTape).
func (tp *Tape) Plain() bool { return tp.plain }

// Size is the pad length τ.
func (tp *Tape) Size() int { return tp.size }

// Used is the number of coordinates consumed so far.
func (tp *Tape) Used() int { return tp.next }

// Err reports whether the pad was exhausted.
func (tp *Tape) Err() error { return tp.err }

// index returns the next pad coordinate, or −1 for a plain tape.
func (tp *Tape) index() int {
	if tp.plain {
		return -1
	}
	if tp.next >= tp.size {
		tp.err = ErrTape

		return 0
	}
	tp.next++

	return tp.next - 1
}

// Mask is used by the prover: it returns m + t_i for the next index i.
func (tp *Tape) Mask(m fr.Element) fr.Element {
	i := tp.index()
	if tp.err != nil {
		return fr.Element{}
	}
	if i < 0 {
		return m
	}
	m.Add(&m, &tp.pad[i])

	return m
}

// Unmask is used by the verifier: for a received masked message m̄ it returns
// the map t ↦ m̄ − t_i for the next index i.
func (tp *Tape) Unmask(masked fr.Element) Affine {
	a := Constant(masked, tp.size)
	i := tp.index()
	if tp.err == nil && i >= 0 {
		a.Idx, a.Coef = []int{i}, []fr.Element{minusOne}
	}

	return a
}

// Fresh is used by the verifier for a pad coordinate that masks nothing sent:
// it returns the map t ↦ t_i for the next index i. The prover calls Take.
func (tp *Tape) Fresh() Affine {
	a := Constant(fr.Element{}, tp.size)
	i := tp.index()
	if tp.err == nil && i >= 0 {
		a.Idx, a.Coef = []int{i}, []fr.Element{one}
	}

	return a
}

// Take is the prover's counterpart of Fresh: it returns t_i.
func (tp *Tape) Take() fr.Element {
	i := tp.index()
	if tp.err != nil || i < 0 {
		return fr.Element{}
	}

	return tp.pad[i]
}

// ErrPlainCheck is returned when a check of a run without pad fails.
var ErrPlainCheck = errors.New("cbip: a check of the protocol failed")

// CheckPlain checks the constraints of a run with a plain tape, where every
// map is a constant: each linear constraint must be 0 and each product must
// hold. On success the constraints are cleared.
func (cs *Constraints) CheckPlain() error {
	for _, l := range cs.Linear {
		if len(l.Idx) != 0 || !l.C.IsZero() {
			return ErrPlainCheck
		}
	}
	var p fr.Element
	for _, m := range cs.Mult {
		if len(m[0].Idx)+len(m[1].Idx)+len(m[2].Idx) != 0 {
			return ErrPlainCheck
		}
		p.Mul(&m[0].C, &m[1].C)
		if !p.Equal(&m[2].C) {
			return ErrPlainCheck
		}
	}
	cs.Linear, cs.Mult = nil, nil

	return nil
}

// Constraints collects what the verifier's checks have become.
type Constraints struct {
	Linear []Affine    // each must vanish at t
	Mult   [][3]Affine // ψ₁(t)·ψ₂(t) = ψ₃(t)
}

// lagrange returns the coefficients L_j(x) of the interpolation through the
// nodes first, first+1, …, first+count−1: s(x) = Σ_j L_j(x)·s(first+j) for
// every polynomial s of degree < count.
func lagrange(first, count int, x fr.Element) []fr.Element {
	return sumcheck.Lagrange(first, count, x)
}

// ProveRoundsEq is ProveRounds for the summand eq(tau, x)·g(T(x)), with the
// eq factor kept out of the tables (sumcheck/gruen.go): tables hold T only,
// g has degree d, and claim is the true value of the sum. The masked
// messages are those ProveRounds sends for the same summand with an eq table,
// so the verifier is unchanged. len(tau) = k and the tables have 2^k entries.
func ProveRoundsEq(tr sumcheck.Challenger, tape *Tape, tables []polynomial.MultiLin, g sumcheck.Gate, tau []fr.Element, claim fr.Element, k int) ([][]fr.Element, []fr.Element) {
	d := g.Degree
	rounds := make([][]fr.Element, k)
	point := make([]fr.Element, k)
	// 1 − τ_i, inverted together; a zero inverse means τ_i = 1 and t_i(0)
	// is then computed directly
	oneMinus := make([]fr.Element, k)
	var one fr.Element
	one.SetOne()
	for i := range k {
		oneMinus[i].Sub(&one, &tau[i])
	}
	inv := fr.BatchInvert(oneMinus)
	var dPlusOne fr.Element
	dPlusOne.SetUint64(uint64(d + 1))    //nolint:gosec // d ≥ 0 is a gate degree
	lAtTop := lagrange(0, d+1, dPlusOne) // t(d+1) from t(0), …, t(d)
	scale := one                         // E_i
	u := claim                           // t_{i−1}(r_{i−1}) = claim_i / E_i
	var l, tmp fr.Element
	for i := range k {
		eqRem := sumcheck.EqTable(tau[i+1:])
		t := make([]fr.Element, d+2)
		if inv[i].IsZero() {
			copy(t, sumcheck.FactoredEvals(tables, g, eqRem, 0))
		} else {
			copy(t[1:], sumcheck.FactoredEvals(tables, g, eqRem, 1))
			// u = (1 − τ_i)·t(0) + τ_i·t(1)
			tmp.Mul(&tau[i], &t[1])
			t[0].Sub(&u, &tmp).Mul(&t[0], &inv[i])
		}
		for j := range d + 1 {
			tmp.Mul(&lAtTop[j], &t[j])
			t[d+1].Add(&t[d+1], &tmp)
		}
		masked := make([]fr.Element, d+1)
		for j := 1; j <= d+1; j++ {
			// s(j) = E_i · l_i(j) · t(j), l_i(j) = (1 − τ_i) + j·(2τ_i − 1)
			tmp.SetUint64(uint64(j))
			l.Double(&tau[i]).Sub(&l, &one).Mul(&l, &tmp).Add(&l, &oneMinus[i])
			l.Mul(&l, &scale).Mul(&l, &t[j])
			masked[j-1] = tape.Mask(l)
		}
		rounds[i] = masked
		tr.AppendElements("cbip/round", masked...)
		point[i] = tr.Challenge("cbip/r")
		// u ← t(r_i); E ← E·eq(τ_i, r_i)
		lr := lagrange(0, d+1, point[i])
		u.SetZero()
		for j := range d + 1 {
			tmp.Mul(&lr[j], &t[j])
			u.Add(&u, &tmp)
		}
		l.Mul(&tau[i], &point[i]).Double(&l).Sub(&l, &tau[i]).Sub(&l, &point[i]).Add(&l, &one)
		scale.Mul(&scale, &l)
		for j := range tables {
			tables[j].Fold(point[i])
		}
	}

	return rounds, point
}

// VerifyRounds is the verifier's side: from the map of the running claim and
// the masked round messages it returns the challenges and the map of the new
// claim. Nothing is checked here; the check of the final claim is the
// caller's and becomes a constraint.
//
// With ĝ(j) = m̄_j − t_{i_j} for j ≥ 1 and ĝ(0) = claim − ĝ(1), the new claim
// Σ_j L_j(r)·ĝ(j) is
//
//	L₀·claim + (L₁ − L₀)·ĝ(1) + Σ_{j≥2} L_j·ĝ(j).
//
// Each ĝ(j) has one non-zero coefficient, on a coordinate not used before, so
// the claim is updated in place: one scaling of its coefficients and degree
// appended terms per round. The claim passed in is not modified.
func VerifyRounds(tr sumcheck.Challenger, tape *Tape, claim Affine, degree int, rounds [][]fr.Element) ([]fr.Element, Affine, error) {
	point := make([]fr.Element, len(rounds))
	claim = claim.clone()
	idx := make([]int, degree+1)
	var coef, x fr.Element
	for i, masked := range rounds {
		if len(masked) != degree {
			return nil, Affine{}, sumcheck.ErrRoundLength
		}
		for j := 1; j <= degree; j++ {
			idx[j] = tape.index()
		}
		tr.AppendElements("cbip/round", masked...)
		point[i] = tr.Challenge("cbip/r")
		l := lagrange(0, degree+1, point[i])
		if tape.Err() != nil {
			continue
		}
		claim.C.Mul(&claim.C, &l[0])
		for k := range claim.Coef {
			claim.Coef[k].Mul(&claim.Coef[k], &l[0])
		}
		for j := 1; j <= degree; j++ {
			coef = l[j]
			if j == 1 {
				coef.Sub(&coef, &l[0])
			}
			// coef·ĝ(j) = coef·m̄_j − coef·t_{i_j}; the tape hands out
			// increasing indices, so i_j is new and larger than every
			// index of the claim, and appending keeps Idx sorted
			x.Mul(&coef, &masked[j-1])
			claim.C.Add(&claim.C, &x)
			if idx[j] < 0 { // plain tape: the message is in clear
				continue
			}
			coef.Neg(&coef)
			claim.Idx = append(claim.Idx, idx[j])
			claim.Coef = append(claim.Coef, coef)
		}
	}
	if tape.Err() != nil {
		return nil, Affine{}, tape.Err()
	}

	return point, claim, nil
}
