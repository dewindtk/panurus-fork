// Copyright 2020-2026 Consensys Software Inc.
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0. See the LICENSE file for details.

package whir

import (
	"math"
	"math/big"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

func TestLogField(t *testing.T) {
	f, _ := new(big.Float).SetInt(fr.Modulus()).Float64()
	if math.Abs(math.Log2(f)-logField) > 1e-9 {
		t.Fatalf("logField = %v, want %v", logField, math.Log2(f))
	}
}

// The round-0 query counts of docs/hyperplonk/THEORY.md §6, which were
// computed by hand from (1 − δ)^t ≤ 2^−128.
func TestRoundZeroQueries(t *testing.T) {
	for _, tc := range []struct {
		logInvRate int
		ud, jb     int
	}{{1, 309, 298}, {2, 189, 138}, {3, 155, 90}, {4, 141, 67}} {
		for regime, want := range map[Regime]int{UniqueDecoding: tc.ud, Johnson: tc.jb} {
			p, err := NewParams(16, tc.logInvRate, 4, 0, 128, regime)
			if err != nil {
				t.Fatal(err)
			}
			if got := p.Rounds[0].Queries; got != want {
				t.Errorf("ρ=2^-%d %v: %d queries, want %d", tc.logInvRate, regime, got, want)
			}
		}
	}
}

// Every error term of Thm 5.2 / 5.6 is at most 2^−128 for all sizes we use,
// and the schedule accounts for every variable.
func TestAllErrorTermsBelowTarget(t *testing.T) {
	for _, regime := range []Regime{UniqueDecoding, Johnson} {
		for m := range 25 {
			p, err := NewParams(m, 3, 4, 0, 128, regime)
			if err != nil {
				t.Fatalf("m=%d %v: %v", m, regime, err)
			}
			sum := p.FinalVars
			for _, r := range p.Rounds {
				sum += r.Fold
			}
			if sum != m || p.FinalVars >= 4 && m >= 4 {
				t.Fatalf("m=%d: schedule %+v", m, p)
			}
			worst := ErrorTerm{Log2: math.Inf(-1)}
			for _, e := range p.Errors(64, 16) {
				if e.Log2 > worst.Log2 {
					worst = e
				}
			}
			if worst.Log2 > -128 {
				t.Fatalf("m=%d %v: %s = 2^%.3f", m, regime, worst.Name, worst.Log2)
			}
			if m == 20 {
				q := make([]int, len(p.Rounds))
				for i, r := range p.Rounds {
					q[i] = r.Queries
				}
				t.Logf("m=20 %v: queries per round %v, worst term %s = 2^%.2f", regime, q, worst.Name, worst.Log2)
			}
		}
	}
}

// One query fewer must break the target: the counts are minimal, and the
// check is not vacuous.
func TestQueryCountsAreMinimal(t *testing.T) {
	p, err := NewParams(16, 3, 4, 0, 128, UniqueDecoding)
	if err != nil {
		t.Fatal(err)
	}
	for i := range p.Rounds {
		q := p
		q.Rounds = append([]Round(nil), p.Rounds...)
		q.Rounds[i].Queries--
		if q.Check() == nil {
			t.Fatalf("round %d: one query fewer still passes the check", i)
		}
	}
}

// Early stopping: for every size, regime and threshold, Check passes; the
// schedule is the full schedule cut after the first iteration that leaves at
// most maxFinalVars variables, so every error term is one of the full
// schedule's, with the same query counts; and the final polynomial has at
// most max(maxFinalVars, k − 1) variables.
func TestEarlyStoppingSchedule(t *testing.T) {
	for _, regime := range []Regime{UniqueDecoding, Johnson} {
		for _, rk := range [][2]int{{2, 3}, {3, 4}} {
			for maxFinal := range 13 {
				for m := range 25 {
					full, err := NewParams(m, rk[0], rk[1], 0, 128, regime)
					if err != nil {
						t.Fatal(err)
					}
					p, err := NewParams(m, rk[0], rk[1], maxFinal, 128, regime)
					if err != nil {
						t.Fatalf("m=%d ρ=2^-%d k=%d maxFinal=%d %v: %v", m, rk[0], rk[1], maxFinal, regime, err)
					}
					if len(p.Rounds) == 0 || len(p.Rounds) > len(full.Rounds) {
						t.Fatalf("m=%d maxFinal=%d: %d rounds", m, maxFinal, len(p.Rounds))
					}
					for i, r := range p.Rounds {
						if r != full.Rounds[i] {
							t.Fatalf("m=%d maxFinal=%d: round %d is %+v, full schedule has %+v", m, maxFinal, i, r, full.Rounds[i])
						}
						if i > 0 && r.NumVars <= maxFinal {
							t.Fatalf("m=%d maxFinal=%d: round %d folds %d ≤ maxFinal variables", m, maxFinal, i, r.NumVars)
						}
					}
					if p.FinalVars > max(maxFinal, rk[1]-1) {
						t.Fatalf("m=%d maxFinal=%d: final polynomial in %d variables", m, maxFinal, p.FinalVars)
					}
					// a cut schedule stops as soon as the threshold is reached
					if len(p.Rounds) < len(full.Rounds) && p.FinalVars > maxFinal {
						t.Fatalf("m=%d maxFinal=%d: stopped with %d variables left", m, maxFinal, p.FinalVars)
					}
				}
			}
		}
	}
}

// Check rejects schedules that do not follow the early-stopping rule.
func TestEarlyStoppingCheck(t *testing.T) {
	full, err := NewParams(16, 2, 3, 0, 128, UniqueDecoding)
	if err != nil {
		t.Fatal(err)
	}
	early, err := NewParams(16, 2, 3, 7, 128, UniqueDecoding)
	if err != nil {
		t.Fatal(err)
	}
	if len(early.Rounds) != 3 || early.FinalVars != 7 {
		t.Fatalf("schedule %+v", early)
	}
	// rounds after the threshold
	bad := full
	bad.MaxFinalVars = 7
	if bad.Check() == nil {
		t.Fatal("rounds after the threshold accepted")
	}
	// a stop above the threshold: final polynomial too large
	bad = early
	bad.Rounds = bad.Rounds[:2]
	bad.FinalVars = 10
	if bad.Check() == nil {
		t.Fatal("final polynomial above the threshold accepted")
	}
	bad = early
	bad.Rounds = nil
	if bad.Check() == nil {
		t.Fatal("empty schedule accepted")
	}
	if _, err := NewParams(16, 2, 3, -1, 128, UniqueDecoding); err == nil {
		t.Fatal("negative threshold accepted")
	}
}
