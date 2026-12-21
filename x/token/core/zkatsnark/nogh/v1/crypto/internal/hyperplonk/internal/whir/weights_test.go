// Copyright 2020-2026 Consensys Software Inc.
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0. See the LICENSE file for details.

package whir

import (
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/polynomial"
)

// The factored weights must give exactly the field elements of the direct
// computation: one dense table Σ Coef·eq(Point, ·) per form, one inner
// product per table and form, and the combination of the dense tables.

// refWeight is the dense weight table of a form (nil if it only reads table
// entries).
func refWeight(f Form, size int) polynomial.MultiLin {
	onlyIndex := true
	for _, tm := range f {
		onlyIndex = onlyIndex && tm.AtIndex
	}
	if onlyIndex {
		return nil
	}
	w := make(polynomial.MultiLin, size)
	one := make([]fr.Element, 1)
	one[0].SetOne()
	addForms(w, []Form{f}, one)

	return w
}

func refValues(tables []polynomial.MultiLin, forms []Form, size int) [][]fr.Element {
	out := make([][]fr.Element, len(tables))
	for j, t := range tables {
		out[j] = make([]fr.Element, len(forms))
		for k, f := range forms {
			w := refWeight(f, size)
			if w == nil {
				out[j][k] = f.value(t)

				continue
			}
			var x fr.Element
			for i := range t {
				x.Mul(&t[i], &w[i])
				out[j][k].Add(&out[j][k], &x)
			}
		}
	}

	return out
}

func refCombine(forms []Form, scale []fr.Element, size int) polynomial.MultiLin {
	w := make(polynomial.MultiLin, size)
	addForms(w, forms, scale)

	return w
}

// dense rebuilds the full weight table of form k from ws.
func (ws *FormWeights) dense(k int) polynomial.MultiLin {
	var out polynomial.MultiLin
	for _, gr := range ws.groups {
		for _, m := range gr.members {
			if m.form != k {
				continue
			}
			if out == nil {
				out = make(polynomial.MultiLin, ws.size)
			}
			for i := range gr.eq {
				var x fr.Element
				x.Mul(&gr.eq[i], &m.coef)
				out[i<<gr.s+m.low].Add(&out[i<<gr.s+m.low], &x)
			}
		}
	}

	return out
}

// weightTestForms has every kind of form: generic points, points ending in
// 1, 2 and all Boolean coordinates (several sharing a head, one of them
// twice with another coefficient), a point with a Boolean coordinate that is
// not at the end, several terms, and table entries only.
func weightTestForms(n int) []Form {
	var zero, one, two fr.Element
	one.SetOne()
	two.SetUint64(2)
	r := randomPoint(n - 2)
	withTail := func(head []fr.Element, tail ...fr.Element) []fr.Element {
		return append(append([]fr.Element(nil), head...), tail...)
	}
	forms := []Form{At(randomPoint(n)), At(randomPoint(n))}
	for j := range 4 {
		forms = append(forms, At(withTail(r, []fr.Element{zero, one}[j>>1], []fr.Element{zero, one}[j&1])))
	}
	forms = append(forms,
		Form{{Coef: two, Point: withTail(r, one, zero)}}, // same table entries as form 4, other coefficient
		At(withTail(randomPoint(n-1), one)),
		At(withTail(nil, append([]fr.Element{one, zero, zero}, make([]fr.Element, n-3)...)...)), // all Boolean
		At(withTail(withTail(randomPoint(n-3), zero), randomPoint(2)...)),                       // Boolean in the middle
		Form{{Coef: two, Point: randomPoint(n)}, {Coef: one, Index: 5, AtIndex: true}, {Coef: two, Point: withTail(r, one, one)}},
		Form{{Coef: two, Index: 3, AtIndex: true}, {Coef: one, Index: 1<<n - 1, AtIndex: true}},
	)

	return forms
}

func TestFormWeightsMatchDirectComputation(t *testing.T) {
	for _, n := range []int{3, 14} {
		size := 1 << n
		forms := weightTestForms(n)
		tables := []polynomial.MultiLin{randomTable(n), randomTable(n), randomTable(n)}
		ws := Weights(forms, size)
		// forms 2–6 share one table of 2^(n−2) entries; every other form
		// but the last has its own; the last has none
		if len(ws.groups) != 7 || len(ws.index) != 1 || len(ws.groups[2].members) != 5 || len(ws.groups[2].eq) != size/4 {
			t.Fatalf("n=%d: forms not grouped as expected", n)
		}

		for k, f := range forms {
			if got, want := ws.dense(k), refWeight(f, size); !tablesEqual(got, want) {
				t.Fatalf("n=%d: weight table of form %d differs", n, k)
			}
		}
		want := refValues(tables, forms, size)
		got := ws.values(tables, forms, 0, len(forms))
		for j := range want {
			for k := range want[j] {
				if !got[j][k].Equal(&want[j][k]) {
					t.Fatalf("n=%d: value of form %d on table %d differs", n, k, j)
				}
			}
		}
		// a sub-range of the forms
		part := ws.values(tables, forms, 4, 9)
		for j := range part {
			for k := range part[j] {
				if !part[j][k].Equal(&want[j][4+k]) {
					t.Fatalf("n=%d: value of form %d on table %d differs (sub-range)", n, 4+k, j)
				}
			}
		}
		scale := make([]fr.Element, len(forms))
		for k := range scale {
			scale[k].MustSetRandom()
		}
		if !tablesEqual(ws.combine(forms, scale, nil), refCombine(forms, scale, size)) {
			t.Fatalf("n=%d: combined weight differs", n)
		}

		// adding a form (the mask's point), new or with a table already
		// there, leaves ws as it was
		for _, extra := range []Form{At(randomPoint(n)), At(forms[2][0].Point)} {
			more := append(append([]Form(nil), forms...), extra)
			ws2 := ws.with(len(forms), extra)
			moreScale := append(append([]fr.Element(nil), scale...), fr.Element{})
			moreScale[len(forms)].MustSetRandom()
			if !tablesEqual(ws2.combine(more, moreScale, nil), refCombine(more, moreScale, size)) {
				t.Fatalf("n=%d: combined weight differs after adding a form", n)
			}
			wantMore := refValues(tables, more, size)
			gotMore := ws2.values(tables, more, len(forms), len(more))
			for j := range tables {
				if !gotMore[j][0].Equal(&wantMore[j][len(forms)]) {
					t.Fatalf("n=%d: value of the added form differs", n)
				}
			}
		}
		if !tablesEqual(ws.combine(forms, scale, nil), refCombine(forms, scale, size)) {
			t.Fatalf("n=%d: adding a form changed the weights it was added to", n)
		}
	}
}

func TestFillEq(t *testing.T) {
	for _, n := range []int{0, 1, 11, 15} {
		pt := randomPoint(n)
		got := make(polynomial.MultiLin, 1<<n)
		fillEq(got, pt)
		var one fr.Element
		one.SetOne()
		if !tablesEqual(got, eqTable(pt, one)) {
			t.Fatalf("n=%d: fillEq differs from eqTable", n)
		}
	}
}

// With no variables, the point of a form is empty and its weight is 1.
func TestFormWeightsNoVariables(t *testing.T) {
	tab := randomTable(0)
	forms := []Form{At(nil), At([]fr.Element{})}
	ws := Weights(forms, 1)
	for k, v := range ws.values([]polynomial.MultiLin{tab}, forms, 0, len(forms))[0] {
		if !v.Equal(&tab[0]) {
			t.Fatalf("form %d: wrong value", k)
		}
	}
}

func tablesEqual(a, b polynomial.MultiLin) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if !a[i].Equal(&b[i]) {
			return false
		}
	}

	return true
}
