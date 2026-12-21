// Copyright 2020-2026 Consensys Software Inc.
// Licensed under the Apache License, Version 2.0. See the LICENSE file for details.

package sumcheck

import (
	"sync"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/polynomial"

	"github.com/LFDT-Panurus/panurus-labs/x/token/core/zkatsnark/nogh/v1/crypto/internal/hyperplonk/internal/par"
)

// Sumchecks with an eq factor (Gruen, ePrint 2024/108, §3).
//
// The summand is eq(τ, x)·g(T(x)) with g of degree d. In round i, after
// r₁, …, r_{i−1} have been fixed,
//
//	eq(τ, (r_{<i}, X, b)) = E_i · eq(τ_i, X) · eq(τ_{>i}, b),  E_i = Π_{j<i} eq(τ_j, r_j),
//
// so the round polynomial factors as s_i(X) = E_i · l_i(X) · t_i(X) with
// l_i(X) = eq(τ_i, X) and
//
//	t_i(X) = Σ_b eq(τ_{>i}, b) · g(T(r_{<i}, X, b)),
//
// of degree d instead of d+1. The prover evaluates t_i at d points instead of
// s_i at d+2 and keeps no eq table among the tables it folds; the messages
// s_i(1), …, s_i(d+1) are the same as without the factoring.

// FactoredEvals returns t(from), …, t(d) for t(X) = Σ_b eqRem[b]·g(T(X, b)),
// the tables in their current state and eqRem of half their size. The tables
// are not modified.
func FactoredEvals(tables []polynomial.MultiLin, g Gate, eqRem []fr.Element, from int) []fr.Element {
	d := g.Degree
	half := len(tables[0]) / 2
	var mu sync.Mutex
	evals := make([]fr.Element, d+1-from)
	par.Range(half, parallelThreshold, func(start, end int) {
		vals := make([]fr.Element, len(tables))
		diff := make([]fr.Element, len(tables))
		local := make([]fr.Element, len(evals))
		var v fr.Element
		for b := start; b < end; b++ {
			for j := range tables {
				diff[j].Sub(&tables[j][b+half], &tables[j][b])
				vals[j] = tables[j][b]
				if from == 1 {
					vals[j] = tables[j][b+half]
				}
			}
			for t := from; t <= d; t++ {
				if t > from {
					for j := range vals {
						vals[j].Add(&vals[j], &diff[j])
					}
				}
				v = g.Eval(vals)
				v.Mul(&v, &eqRem[b])
				local[t-from].Add(&local[t-from], &v)
			}
		}
		mu.Lock()
		for t := range evals {
			evals[t].Add(&evals[t], &local[t])
		}
		mu.Unlock()
	})

	return evals
}

// EqTable returns the table b ↦ eq(point, b), with 2^len(point) entries.
func EqTable(point []fr.Element) polynomial.MultiLin {
	eq := make(polynomial.MultiLin, 1<<len(point))
	eq[0].SetOne()
	if len(point) > 0 {
		eq.Eq(point)
	}

	return eq
}
