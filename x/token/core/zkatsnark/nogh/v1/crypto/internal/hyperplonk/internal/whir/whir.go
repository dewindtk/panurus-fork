// Copyright 2020-2026 Consensys Software Inc.
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0. See the LICENSE file for details.

// Package whir implements WHIR (ePrint 2024/1586, Construction 5.1) as a
// commitment scheme for multilinear polynomials over the bn254 scalar field:
// commit to a polynomial, then prove evaluation claims about it.
//
// A commitment is the Merkle root of the Reed–Solomon encoding of the
// polynomial. An opening proves that the committed word is δ-close to a
// codeword whose polynomial f̂ satisfies every claim f̂(z_c) = v_c. Each claim
// is the constraint Σ_b f̂(b)·eq(z_c, b) = v_c; several claims are combined
// with powers of a challenge (Construction 5.5, Thm 5.6).
//
// One iteration: k sumcheck rounds on Σ_b f̂(b)·W(b) = σ fix the first k
// variables to α; the prover commits to the encoding of f̂(α, ·) on a domain
// of half the size; the verifier asks for its value at one point outside the
// domain and checks, at t random points, that it agrees with the folding of
// the previous word (computed from 2^k values each). Those t+1 values become
// new constraints, added to W with powers of a challenge γ. After the last
// iteration the remaining polynomial is sent in clear.
//
// Soundness: round-by-round, Thm 5.2; parameters and every error term in
// params.go. What is implemented is the non-interactive version obtained by
// Merkle commitments and Fiat–Shamir; its security argument (BCS) is not
// yet written down for our transcript (docs/hyperplonk/THEORY.md §8).
//
// Batching (Construction 7.4, Thm 7.5). Several polynomials with the same
// number of variables are opened by one proof: the verifier draws γ and the
// protocol runs on the virtual word g = Σ_j γ^j·f_j. Every polynomial must be
// given a value at every point; the constraint for point z is
// ĝ(z) = Σ_j γ^j·f̂_j(z). A query to g at a position is answered by opening
// every f_j there. Polynomials committed together share one Merkle tree whose
// leaf holds the values of all of them.
//
// Zero knowledge (docs/hyperplonk/ZK-SECURITY.md, step 3b). The opening
// follows the masking protocol of Chiesa, Fenzi, Weissenberg (ePrint
// 2026/391, Construction 7.2, Thm 7.1): the prover commits to a uniformly
// random polynomial M of the same size and states its values on all forms;
// the verifier's batching challenge then makes the combination
// h = Σ γ^j·f_j + γ^s·M uniform. In that paper h is sent in clear and
// spot-checked against the committed words. Here h is not sent: the WHIR
// protocol runs on it. Every message of that protocol is a function of h and
// of the verifier's coins, so the verifier's view is a function of the view
// in Construction 7.2, and its simulator (Lemma 7.3) simulates this protocol
// too. What the first-iteration queries reveal of each committed word is
// t₀·2^k positions; a caller that needs secrecy must commit to words that
// are uniform on that many positions (zero-knowledge encoding, Prop. 3.19 of
// the same paper) and use salted leaves. The positions are opened with Merkle
// multi-proofs (merkle.go): the inner nodes sent are a subset of the
// positions' authentication paths and depend on the set of positions only,
// so they reveal nothing beyond what individual paths would.
package whir

import (
	"slices"

	"github.com/hyperledger-labs/fabric-smart-client/pkg/utils/errors"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/polynomial"

	"github.com/LFDT-Panurus/panurus-labs/x/token/core/zkatsnark/nogh/v1/crypto/internal/hyperplonk/internal/par"
	"github.com/LFDT-Panurus/panurus-labs/x/token/core/zkatsnark/nogh/v1/crypto/internal/hyperplonk/internal/rnd"
	"github.com/LFDT-Panurus/panurus-labs/x/token/core/zkatsnark/nogh/v1/crypto/internal/hyperplonk/internal/sumcheck"
)

// Transcript is the Fiat–Shamir transcript as WHIR uses it.
type Transcript interface {
	sumcheck.Challenger
	Append(label string, data []byte)
}

// Term is one summand of a linear form: Coef·f̂(Point), or Coef·(table entry
// Index) when AtIndex is set, which is the same as a hypercube point but
// costs nothing to evaluate.
type Term struct {
	Coef    fr.Element
	Point   []fr.Element
	Index   int
	AtIndex bool
}

// Form is a linear form on the table of a polynomial: Σ over its terms. An
// evaluation at a point is the form with one term of coefficient 1. WHIR
// proves constraints Σ_b f̂(b)·W(b) = σ for any weight W (ePrint 2024/1586,
// Def. 4.5); a form is the weight Σ Coef·eq(Point, ·).
type Form []Term

// At returns the form "evaluation at point".
func At(point []fr.Element) Form {
	var one fr.Element
	one.SetOne()

	return Form{{Coef: one, Point: point}}
}

// Points turns evaluation points into forms.
func Points(points [][]fr.Element) []Form {
	out := make([]Form, len(points))
	for i, p := range points {
		out[i] = At(p)
	}

	return out
}

// value returns the form applied to a table.
func (f Form) value(t polynomial.MultiLin) fr.Element {
	var res, x fr.Element
	for _, tm := range f {
		if tm.AtIndex {
			x = t[tm.Index]
		} else {
			x = t.Evaluate(tm.Point, nil)
		}
		x.Mul(&x, &tm.Coef)
		res.Add(&res, &x)
	}

	return res
}

// addForms adds Σ_k scale[k]·(weight of forms[k]) to w.
func addForms(w polynomial.MultiLin, forms []Form, scale []fr.Element) {
	var pts [][]fr.Element
	var coefs []fr.Element
	var t fr.Element
	for k, form := range forms {
		for _, tm := range form {
			t.Mul(&scale[k], &tm.Coef) //nolint:gosec // len(scale) == len(forms), by every caller
			if tm.AtIndex {
				w[tm.Index].Add(&w[tm.Index], &t)
			} else {
				pts, coefs = append(pts, tm.Point), append(coefs, t)
			}
		}
	}
	if len(pts) > 0 {
		addEqs(w, pts, coefs)
	}
}

// point returns the evaluation point of a term as field elements.
func (tm Term) point(numVars int) []fr.Element {
	if !tm.AtIndex {
		return tm.Point
	}
	p := make([]fr.Element, numVars)
	for k := range p {
		p[k].SetUint64(uint64(tm.Index>>(numVars-1-k)) & 1) //nolint:gosec // non-negative and bounded by the circuit size
	}

	return p
}

// Claim states f̂(Point) = Value for the committed polynomial f̂.
type Claim struct {
	Point []fr.Element
	Value fr.Element
}

// Committed is the prover's side of a commitment to one or more polynomials
// with the same number of variables, in one Merkle tree.
type Committed struct {
	Root      Digest
	tables    []polynomial.MultiLin
	codewords [][]fr.Element
	tree      *merkleTree
	salts     [][]byte // one per leaf, or nil
}

// NbPolys is the number of polynomials in the commitment.
func (c *Committed) NbPolys() int { return len(c.tables) }

// Query is the opening of one position of an oracle. The oracle of the first
// iteration is the virtual combination of all committed polynomials, so its
// opening has one leaf per commitment; later oracles have one.
type Query struct {
	Leaves [][]fr.Element
	Salts  [][]byte // per commitment: the leaf's salt, or empty
}

// Opening opens an oracle at the positions the verifier drew from the
// transcript. Positions are drawn with replacement; each distinct position is
// opened once: Queries holds one entry per distinct position, in increasing
// order of position. Nodes[t] is the Merkle multi-proof of tree t for these
// positions (see multiPath), in place of one authentication path per query.
type Opening struct {
	Queries []Query
	Nodes   [][]Digest // per commitment
}

// RoundProof holds the messages of iteration i ≥ 1.
type RoundProof struct {
	Root     Digest         // commitment to f_i
	OOD      fr.Element     // f̂_i at the out-of-domain point
	Opening  Opening        // openings of f_{i−1}
	Sumcheck [][]fr.Element // k_i sumcheck rounds
}

// Proof is an opening proof.
type Proof struct {
	MaskRoot     Digest              // commitment to the mask polynomial M
	MaskValues   []fr.Element        // M on every form, then M at its own out-of-domain point
	MaskOOD      []fr.Element        // every committed polynomial at M's out-of-domain point
	Initial      [][]fr.Element      // k₀ sumcheck rounds
	Rounds       []RoundProof        // iterations 1..M−1
	Final        polynomial.MultiLin // f̂_M on the hypercube
	FinalOpening Opening             // openings of f_{M−1}
}

var (
	ErrProofShape = errors.New("whir: proof has the wrong shape")
	ErrMerkle     = errors.New("whir: Merkle multi-proof does not match the commitment")
	ErrFold       = errors.New("whir: final polynomial disagrees with the folded oracle")
	ErrConstraint = errors.New("whir: final polynomial does not satisfy the constraints")
)

// product is the sumcheck summand f̂(b)·W(b).
var product = sumcheck.Gate{
	Degree: 2,
	Eval: func(v []fr.Element) fr.Element {
		var r fr.Element
		r.Mul(&v[0], &v[1])

		return r
	},
}

// Commit encodes the polynomials given by their hypercube tables and commits
// to all of them in one tree. Each table must have 2^p.NumVars entries.
//
// Leaf i holds, for each polynomial in turn, its 2^k values on the points of
// L whose 2^k-th power is ω^(i·2^k) (see leaves).
func Commit(p Params, tables ...polynomial.MultiLin) (*Committed, error) {
	return commit(p, false, nil, tables)
}

// CommitSalted is Commit with a random salt in every leaf: the commitment
// and the paths of opened leaves then reveal nothing about unopened leaves.
func CommitSalted(p Params, tables ...polynomial.MultiLin) (*Committed, error) {
	return commit(p, true, nil, tables)
}

// commit builds the commitment. saltBytes, if not nil, are the salts to use
// (SaltSize bytes per leaf); otherwise salts are drawn when salted is set.
func commit(p Params, salted bool, saltBytes []byte, tables []polynomial.MultiLin) (*Committed, error) {
	if len(tables) == 0 {
		return nil, errors.New("whir: nothing to commit")
	}
	r0 := p.Rounds[0]
	c := &Committed{tables: tables}
	for _, t := range tables {
		if len(t) != 1<<p.NumVars {
			return nil, errors.Errorf("whir: table must have 2^%d entries", p.NumVars)
		}
		c.codewords = append(c.codewords, encode(t, r0.LogDomain))
	}
	nbLeaves := r0.Leaves()
	if salted {
		c.salts = make([][]byte, nbLeaves)
		buf := saltBytes
		if buf == nil {
			buf = make([]byte, SaltSize*nbLeaves)
			if err := rnd.Bytes(buf); err != nil {
				return nil, err
			}
		}
		if len(buf) != SaltSize*nbLeaves {
			return nil, errors.New("whir: wrong number of salt bytes")
		}
		for i := range c.salts {
			c.salts[i] = buf[i*SaltSize : (i+1)*SaltSize]
		}
	}
	c.tree = c.newTree(r0.Fold)
	c.Root = c.tree.root()

	return c, nil
}

// commitOne commits to a single table in a tree with leaves for folding k.
func commitOne(table polynomial.MultiLin, r Round) *Committed {
	c := &Committed{tables: []polynomial.MultiLin{table}, codewords: [][]fr.Element{encode(table, r.LogDomain)}}
	c.tree = c.newTree(r.Fold)
	c.Root = c.tree.root()

	return c
}

// leaf returns leaf i of the commitment's tree.
func (c *Committed) leaf(k, i int) []fr.Element {
	nb := len(c.codewords[0]) >> k
	out := make([]fr.Element, 0, len(c.codewords)<<k)
	for _, cw := range c.codewords {
		for j := range 1 << k {
			out = append(out, cw[i+j*nb])
		}
	}

	return out
}

// newTree builds the Merkle tree of the commitment, folding k, hashing every
// leaf straight from the codewords (no leaf-ordered copy of them is made).
func (c *Committed) newTree(k int) *merkleTree {
	return newMerkleTreeFrom(len(c.codewords[0])>>k, func(i int) Digest {
		var salt []byte
		if c.salts != nil {
			salt = c.salts[i]
		}

		return hashCodewordLeaf(c.codewords, k, i, salt)
	})
}

// FormWeights holds the weight tables of a list of forms on tables of 2^n
// entries. A prover builds them once (Weights) and uses them for the values
// of the forms, the mask's values and the combined constraint of the opening.
//
// They are kept factored. A form with one term at a point z = (h, b) whose
// last s coordinates b are 0 or 1 has the weight
//
//	coef·eq(z, i) = coef·eq(h, ⌊i/2^s⌋)·[i mod 2^s = b],
//
// nonzero on one entry in 2^s, where it reads the table eq(h, ·) of 2^(n−s)
// entries; forms with the same head h share that table. The HyperPlonk claims
// on the four columns j of Q are such points, (r, ⟨j⟩) for one r: one table
// of 2^(n−2) entries serves all four, and applying them to a table costs 2^n
// multiplications instead of 4·2^n. A form with several terms
// keeps its full weight table (s = 0); a form that only reads table entries
// has none.
type FormWeights struct {
	size   int
	groups []weightGroup
	index  []int // the forms that only read table entries
}

// weightGroup is a table eq(h, ·), or the full weight of one form with
// several terms, and the forms that read it.
type weightGroup struct {
	head    []fr.Element // h, unless form is set
	form    Form         // the form with several terms whose weight eq is
	s       int          // number of Boolean coordinates after h
	eq      polynomial.MultiLin
	members []weightMember
}

// weightMember is one form of a group: its weight has entry coef·eq[i] at
// position i·2^s + low and is zero elsewhere.
type weightMember struct {
	form int
	low  int
	coef fr.Element
}

// Weights returns the weight tables of the forms on tables of the given size,
// built in parallel. A prover that needs the forms several times (values,
// mask values, the combined constraint of the opening) builds them once and
// passes them to EvaluationsWeighted and OpenBatchWithMaskWeighted.
func Weights(forms []Form, size int) *FormWeights {
	ws := &FormWeights{size: size}
	for k, f := range forms {
		ws.add(k, f)
	}
	ws.build()

	return ws
}

// with returns the weights with form k added; ws is not changed, its tables
// are shared.
func (ws *FormWeights) with(k int, f Form) *FormWeights {
	out := &FormWeights{size: ws.size, groups: append([]weightGroup(nil), ws.groups...), index: append([]int(nil), ws.index...)}
	for g := range out.groups {
		out.groups[g].members = append([]weightMember(nil), out.groups[g].members...)
	}
	out.add(k, f)
	out.build()

	return out
}

// add puts form k in a group (build then makes the tables of new groups).
func (ws *FormWeights) add(k int, f Form) {
	onlyIndex := true
	for _, tm := range f {
		onlyIndex = onlyIndex && tm.AtIndex
	}
	switch {
	case onlyIndex:
		ws.index = append(ws.index, k)
	case len(f) == 1:
		// split the point into head and Boolean tail; coordinate c is bit
		// len(pt)−1−c of the index
		pt := f[0].Point
		split, low := len(pt), 0
		for split > 0 && (pt[split-1].IsZero() || pt[split-1].IsOne()) {
			split--
			if pt[split].IsOne() {
				low |= 1 << (len(pt) - 1 - split)
			}
		}
		m := weightMember{k, low, f[0].Coef}
		for g := range ws.groups {
			if gr := &ws.groups[g]; gr.form == nil && gr.s == len(pt)-split && equalPoints(gr.head, pt[:split]) {
				gr.members = append(gr.members, m)

				return
			}
		}
		ws.groups = append(ws.groups, weightGroup{head: pt[:split:split], s: len(pt) - split, members: []weightMember{m}})
	default:
		var one fr.Element
		one.SetOne()
		ws.groups = append(ws.groups, weightGroup{form: f, members: []weightMember{{k, 0, one}}})
	}
}

func equalPoints(a, b []fr.Element) bool {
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

// build makes the tables of the groups that have none yet.
func (ws *FormWeights) build() {
	var todo []int
	for g := range ws.groups {
		if ws.groups[g].eq == nil {
			todo = append(todo, g)
		}
	}
	par.Range(len(todo), 1, func(start, end int) {
		for _, g := range todo[start:end] {
			gr := &ws.groups[g]
			if gr.form != nil {
				gr.eq = make(polynomial.MultiLin, ws.size)
				one := make([]fr.Element, 1)
				one[0].SetOne()
				addForms(gr.eq, []Form{gr.form}, one)

				continue
			}
			gr.eq = make(polynomial.MultiLin, 1<<len(gr.head))
			fillEq(gr.eq, gr.head)
		}
	})
}

// fillEq sets t = eq(point, ·), 2^len(point) entries. Since
// eq((x, y), (b, c)) = eq(x, b)·eq(y, c), the block of entries with leading
// bits b is eq(y, ·) scaled by eq(x, b): the blocks are filled in parallel.
func fillEq(t polynomial.MultiLin, point []fr.Element) {
	n := len(point)
	p := 0
	for 1<<p < 2*par.Workers() && n-p > 10 {
		p++
	}
	head := make(polynomial.MultiLin, 1<<p)
	head[0].SetOne()
	head.Eq(point[:p])
	block := 1 << (n - p)
	par.Range(len(head), 1, func(start, end int) {
		for b := start; b < end; b++ {
			blk := t[b*block : (b+1)*block]
			blk[0] = head[b] // Eq reads only entries it has written
			blk.Eq(point[p:])
		}
	})
}

// EvaluationsWeighted is Evaluations with the weight tables ws = Weights(forms, ·).
func EvaluationsWeighted(cs []*Committed, forms []Form, ws *FormWeights) [][]fr.Element {
	var tables []polynomial.MultiLin
	for _, c := range cs {
		tables = append(tables, c.tables...)
	}

	return ws.values(tables, forms, 0, len(forms))
}

// values returns out[j][k−lo] = forms[k] applied to tables[j] for the forms
// lo ≤ k < hi. The table of a group is read once for all its forms and all
// the tables, in parallel over its entries, each worker summing on its own.
func (ws *FormWeights) values(tables []polynomial.MultiLin, forms []Form, lo, hi int) [][]fr.Element {
	out := make([][]fr.Element, len(tables))
	for j := range out {
		out[j] = make([]fr.Element, hi-lo)
	}
	for _, k := range ws.index {
		if lo <= k && k < hi {
			for j, t := range tables {
				out[j][k-lo] = forms[k].value(t)
			}
		}
	}
	// one job per slice of a group's table, of about the same work; all jobs
	// run in one parallel loop, each with sums of its own
	type job struct {
		g, start, end int
		ms            []weightMember
		sums          []fr.Element // sums[c·len(tables) + j]: member c, table j
	}
	var jobs []job
	for g := range ws.groups {
		var ms []weightMember
		for _, m := range ws.groups[g].members {
			if lo <= m.form && m.form < hi {
				ms = append(ms, m)
			}
		}
		if len(ms) == 0 {
			continue
		}
		n := len(ws.groups[g].eq)
		step := max(1<<12/len(ms), 1)
		for start := 0; start < n; start += step {
			jobs = append(jobs, job{g: g, start: start, end: min(start+step, n), ms: ms})
		}
	}
	nt := len(tables)
	par.Range(len(jobs), 1, func(first, last int) {
		for b := first; b < last; b++ {
			jb := &jobs[b]
			s := ws.groups[jb.g].s
			eq := ws.groups[jb.g].eq[jb.start:jb.end]
			jb.sums = make([]fr.Element, len(jb.ms)*nt)
			for c := range jb.ms {
				low := jb.ms[c].low
				for j, t := range tables {
					// the entries this slice of eq reads lie in this slice of t
					t = t[jb.start<<s : jb.end<<s]
					var acc, x fr.Element
					for i := range eq {
						x.Mul(&t[i<<s+low], &eq[i])
						acc.Add(&acc, &x)
					}
					jb.sums[c*nt+j] = acc
				}
			}
		}
	})
	for b, jb := range jobs {
		for c, m := range jb.ms {
			for j := range tables {
				out[j][m.form-lo].Add(&out[j][m.form-lo], &jb.sums[c*nt+j])
			}
		}
		if b+1 == len(jobs) || jobs[b+1].g != jb.g { // last job of the group
			for _, m := range jb.ms {
				for j := range tables {
					out[j][m.form-lo].Mul(&out[j][m.form-lo], &m.coef)
				}
			}
		}
	}

	return out
}

// combine returns W = Σ_k scale[k]·(weight of forms[k]) in one pass over W,
// in parallel over disjoint ranges of its entries. A group adds c_b·eq[i] at
// the entries i·2^s + b, where c_b sums scale·coef over its forms with tail b.
// alongside, if not nil, is called on each range in the same parallel loop.
func (ws *FormWeights) combine(forms []Form, scale []fr.Element, alongside func(start, end int)) polynomial.MultiLin {
	type part struct {
		eq   polynomial.MultiLin
		s    int
		lows []int
		cs   []fr.Element
	}
	parts := make([]part, len(ws.groups))
	var t fr.Element
	for g, gr := range ws.groups {
		p := part{eq: gr.eq, s: gr.s}
	members:
		for _, m := range gr.members {
			t.Mul(&scale[m.form], &m.coef)
			for c, low := range p.lows {
				if low == m.low {
					p.cs[c].Add(&p.cs[c], &t)

					continue members
				}
			}
			p.lows, p.cs = append(p.lows, m.low), append(p.cs, t)
		}
		parts[g] = p
	}
	w := make(polynomial.MultiLin, ws.size)
	par.Range(len(w), 4096, func(start, end int) {
		if alongside != nil {
			alongside(start, end)
		}
		var x fr.Element
		for _, p := range parts {
			for c, low := range p.lows {
				// the entries i·2^s + low in [start, end)
				for i := (start - low + 1<<p.s - 1) >> p.s; i<<p.s+low < end; i++ {
					x.Mul(&p.cs[c], &p.eq[i])
					w[i<<p.s+low].Add(&w[i<<p.s+low], &x)
				}
			}
		}
	})
	for _, k := range ws.index {
		for _, tm := range forms[k] {
			t.Mul(&scale[k], &tm.Coef)
			w[tm.Index].Add(&w[tm.Index], &t)
		}
	}

	return w
}

// OpenBatchWithMaskWeighted is OpenBatchWithMask with the weight tables
// ws = Weights(forms, 2^p.NumVars) already built; ws may be nil.
func OpenBatchWithMaskWeighted(tr Transcript, p Params, cs []*Committed, forms []Form, ws *FormWeights, values [][]fr.Element, cm *Committed) (*Proof, error) {
	if cm == nil || len(cm.tables) != 1 || cm.salts == nil || len(cm.tables[0]) != 1<<p.NumVars {
		return nil, errors.New("whir: the mask must be one salted polynomial of full size")
	}

	return openBatch(tr, p, cs, forms, ws, values, cm)
}

// OpenBatchPlain is OpenBatchWithMaskWeighted without a mask polynomial: the
// opening is not zero-knowledge (it reveals combinations of the committed
// polynomials). The proof has no mask root, values or out-of-domain values;
// check it with VerifyBatchPlain. For measurement only.
func OpenBatchPlain(tr Transcript, p Params, cs []*Committed, forms []Form, ws *FormWeights, values [][]fr.Element) (*Proof, error) {
	return openBatch(tr, p, cs, forms, ws, values, nil)
}

// addMask adds the mask polynomial to a batch being opened: uniform,
// committed with salted leaves, with an out-of-domain sample of its own; it
// joins the batch as last polynomial.
func addMask(
	tr Transcript, p Params, proof *Proof, cm *Committed,
	tablesIn []polynomial.MultiLin, cs []*Committed, forms []Form, ws *FormWeights, values [][]fr.Element,
) ([]polynomial.MultiLin, []*Committed, []Form, *FormWeights, [][]fr.Element) {
	mask := cm.tables[0]
	proof.MaskRoot = cm.Root
	tr.Append("whir/mask", cm.Root[:])
	forms = append(append([]Form(nil), forms...), At(pow(tr.Challenge("whir/mask/ood"), p.NumVars)))
	last := len(forms) - 1
	ws = ws.with(last, forms[last])
	// the mask on the caller's forms, then every polynomial and the mask on
	// the new form, in one pass over its table
	proof.MaskValues = append(ws.values([]polynomial.MultiLin{mask}, forms, 0, last)[0], fr.Element{})
	onNew := ws.values(append(tablesIn[:len(tablesIn):len(tablesIn)], mask), forms, last, last+1)
	proof.MaskValues[last] = onNew[len(tablesIn)][0]
	proof.MaskOOD = make([]fr.Element, len(tablesIn))
	for j := range tablesIn {
		proof.MaskOOD[j] = onNew[j][0]
	}
	tr.AppendElements("whir/mask/values", proof.MaskValues...)
	tr.AppendElements("whir/mask/ood/values", proof.MaskOOD...)
	tablesIn = append(tablesIn, mask)
	cs = append(append([]*Committed(nil), cs...), cm)

	return tablesIn, cs, forms, ws, values
}

// openBatch opens the batch, with the mask cm unless it is nil.
func openBatch(tr Transcript, p Params, cs []*Committed, forms []Form, ws *FormWeights, values [][]fr.Element, cm *Committed) (*Proof, error) {
	var tablesIn []polynomial.MultiLin
	roots := make([]Digest, len(cs))
	for i, c := range cs {
		tablesIn = append(tablesIn, c.tables...)
		roots[i] = c.Root
	}
	if err := checkShape(p, len(tablesIn), forms, values); err != nil {
		return nil, err
	}
	bindStatement(tr, roots, forms, values)

	proof := &Proof{}
	if ws == nil {
		ws = Weights(forms, 1<<p.NumVars)
	}
	if cm != nil {
		tablesIn, cs, forms, ws, _ = addMask(tr, p, proof, cm, tablesIn, cs, forms, ws, values)
	}

	// virtual polynomial ĝ = Σ_j γ^j·f̂_j (Construction 7.4) and combined
	// constraint W = Σ_k γ₀^k · (weight of form k) (Construction 5.5). The
	// two challenges follow each other in the transcript, so both tables are
	// built in one parallel pass.
	batch := powers(tr.Challenge("whir/batch"), len(tablesIn))
	combine := powers(tr.Challenge("whir/combine"), len(forms))
	f := make(polynomial.MultiLin, 1<<p.NumVars)
	w := ws.combine(forms, combine, func(start, end int) {
		var t fr.Element
		for j, tab := range tablesIn {
			for i := start; i < end; i++ {
				t.Mul(&batch[j], &tab[i])
				f[i].Add(&f[i], &t)
			}
		}
	})
	tables := []polynomial.MultiLin{f, w}

	proof.Initial, _ = sumcheck.ProveRounds(tr, tables, product, p.Rounds[0].Fold)

	prev := cs
	var coef fr.Element
	for i := 1; i < len(p.Rounds); i++ {
		r, rPrev := p.Rounds[i], p.Rounds[i-1]
		// commit to f_i, the encoding of f̂_i = f̂_{i−1}(α_{i−1}, ·) on L_i
		cur := commitOne(tables[0].Clone(), r)
		rp := RoundProof{Root: cur.Root}
		tr.Append("whir/root", cur.Root[:])

		// out-of-domain point and answer
		z0 := tr.Challenge("whir/ood")
		z0pow := pow(z0, r.NumVars)
		rp.OOD = tables[0].Evaluate(z0pow, nil)
		tr.AppendElements("whir/ood/answer", rp.OOD)

		// shift queries on f_{i−1} and combination challenge
		idx := queryIndices(tr, rPrev.Queries, rPrev.Leaves())
		gamma := tr.Challenge("whir/gamma")
		rp.Opening = openQueries(prev, rPrev.Fold, idx)

		// W_i = W_{i−1}(α_{i−1}, ·) + Σ_j γ^(j+1)·eq(pow(z_j), ·): z_0 is the
		// out-of-domain point, z_j = y = (ω^ix)^(2^k) ∈ L_{i−1}^(2^k) for j ≥ 1
		coef = gamma
		addEqs(tables[1], [][]fr.Element{z0pow}, []fr.Element{coef})
		coefs := make([]fr.Element, len(idx))
		for j := range idx {
			coef.Mul(&coef, &gamma)
			coefs[j] = coef
		}
		addPowEqs(tables[1], rPrev.LogDomain-rPrev.Fold, idx, coefs)

		rp.Sumcheck, _ = sumcheck.ProveRounds(tr, tables, product, r.Fold)
		proof.Rounds = append(proof.Rounds, rp)
		prev = []*Committed{cur}
	}

	// final polynomial in clear, then queries on f_{M−1}
	lastRound := p.Rounds[len(p.Rounds)-1]
	proof.Final = tables[0].Clone()
	tr.AppendElements("whir/final", proof.Final...)
	proof.FinalOpening = openQueries(prev, lastRound.Fold, queryIndices(tr, lastRound.Queries, lastRound.Leaves()))

	return proof, nil
}

// Evaluations returns values[j][k] = forms[k] applied to polynomial j, for
// all committed polynomials j, in commitment order.
func Evaluations(cs []*Committed, forms []Form) [][]fr.Element {
	if len(cs) == 0 {
		return nil
	}

	return EvaluationsWeighted(cs, forms, Weights(forms, len(cs[0].tables[0])))
}

func bindStatement(tr Transcript, roots []Digest, forms []Form, values [][]fr.Element) {
	for i := range roots {
		tr.Append("whir/root", roots[i][:])
	}
	for _, f := range forms {
		var n fr.Element
		n.SetUint64(uint64(len(f)))
		tr.AppendElements("whir/form", n)
		for _, tm := range f {
			var idx fr.Element
			if tm.AtIndex {
				idx.SetUint64(uint64(tm.Index) + 1) //nolint:gosec // 0 means "not an index"; tm.Index is non-negative
			}
			tr.AppendElements("whir/term", tm.Coef, idx)
			tr.AppendElements("whir/point", tm.Point...)
		}
	}
	for _, row := range values {
		tr.AppendElements("whir/values", row...)
	}
}

// queryIndices draws t positions among nbLeaves (a power of two), each from
// the low bits of a challenge; the positions are independent and uniform up
// to nbLeaves/|F|. Sampling is with replacement, as in the analysis of
// ε_shift: (1 − δ)^t is the probability that t independent positions all miss.
func queryIndices(tr Transcript, t, nbLeaves int) []int {
	idx := make([]int, t)
	for j := range idx {
		c := tr.Challenge("whir/query")
		bits := c.Bits()
		idx[j] = int(bits[0] & uint64(nbLeaves-1)) //nolint:gosec // non-negative and bounded by the circuit size
	}

	return idx
}

// distinct returns the distinct positions of idx in increasing order.
func distinct(idx []int) []int {
	s := slices.Clone(idx)
	slices.Sort(s)

	return slices.Compact(s)
}

// openQueries opens the commitments cs, folding k, at the positions idx: one
// Query per distinct position and one multi-proof per tree.
func openQueries(cs []*Committed, k int, idx []int) Opening {
	pos := distinct(idx)
	o := Opening{Queries: make([]Query, len(pos)), Nodes: make([][]Digest, len(cs))}
	for j, i := range pos {
		for _, c := range cs {
			o.Queries[j].Leaves = append(o.Queries[j].Leaves, c.leaf(k, i))
			var salt []byte
			if c.salts != nil {
				salt = c.salts[i]
			}
			o.Queries[j].Salts = append(o.Queries[j].Salts, salt)
		}
	}
	for t, c := range cs {
		o.Nodes[t] = c.tree.multiPath(pos)
	}

	return o
}

func checkShape(p Params, nbPolys int, forms []Form, values [][]fr.Element) error {
	if len(forms) == 0 || nbPolys == 0 || len(values) != nbPolys {
		return errors.New("whir: need at least one polynomial and one form, and one row of values per polynomial")
	}
	for _, f := range forms {
		if len(f) == 0 {
			return errors.New("whir: empty form")
		}
		for _, tm := range f {
			if tm.AtIndex && (tm.Index < 0 || tm.Index >= 1<<p.NumVars || tm.Point != nil) {
				return errors.New("whir: term index out of range")
			}
			if !tm.AtIndex && len(tm.Point) != p.NumVars {
				return errors.New("whir: point has the wrong length")
			}
		}
	}
	for _, row := range values {
		if len(row) != len(forms) {
			return errors.New("whir: every polynomial needs a value for every form")
		}
	}

	return nil
}

// powers returns 1, γ, γ², …, γ^(n−1).
func powers(gamma fr.Element, n int) []fr.Element {
	out := make([]fr.Element, n)
	if n > 0 {
		out[0].SetOne()
	}
	for i := 1; i < n; i++ {
		out[i].Mul(&out[i-1], &gamma)
	}

	return out
}

// Open proves the claims about a commitment to a single polynomial.
func Open(tr Transcript, p Params, c *Committed, claims []Claim) (*Proof, error) {
	points, values := splitClaims(claims)

	return OpenBatch(tr, p, []*Committed{c}, Points(points), [][]fr.Element{values})
}

func splitClaims(claims []Claim) ([][]fr.Element, []fr.Element) {
	points := make([][]fr.Element, len(claims))
	values := make([]fr.Element, len(claims))
	for i, c := range claims {
		points[i], values[i] = c.Point, c.Value
	}

	return points, values
}

// MaskSeed is the randomness of the mask polynomial of one opening: its
// table and the salts of its tree.
type MaskSeed struct {
	table polynomial.MultiLin
	salts []byte
}

// SampleMask draws the randomness of a mask polynomial: a uniform table with
// 2^p.NumVars entries and its salts.
func SampleMask(p Params) (*MaskSeed, error) {
	s := &MaskSeed{
		table: make(polynomial.MultiLin, 1<<p.NumVars),
		salts: make([]byte, SaltSize*p.Rounds[0].Leaves()),
	}
	if err := rnd.Fill(s.table); err != nil {
		return nil, err
	}
	if err := rnd.Bytes(s.salts); err != nil {
		return nil, err
	}

	return s, nil
}

// Commit commits to the mask. It draws no randomness. The mask does not
// depend on anything else, so a prover may run this while it does other work
// and pass the result to OpenBatchWithMask.
func (s *MaskSeed) Commit(p Params) (*Committed, error) {
	return commit(p, true, s.salts, []polynomial.MultiLin{s.table})
}

// CommitMask samples a mask polynomial and commits to it.
func CommitMask(p Params) (*Committed, error) {
	s, err := SampleMask(p)
	if err != nil {
		return nil, err
	}

	return s.Commit(p)
}

// OpenBatch proves, for all polynomials j of the commitments (in order) and
// all forms k, that forms[k] applied to polynomial j is values[j][k]. The
// transcript must already bind everything the caller's protocol did before.
func OpenBatch(tr Transcript, p Params, cs []*Committed, forms []Form, values [][]fr.Element) (*Proof, error) {
	cm, err := CommitMask(p)
	if err != nil {
		return nil, err
	}

	return OpenBatchWithMask(tr, p, cs, forms, values, cm)
}

// OpenBatchWithMask is OpenBatch with a mask prepared by CommitMask. A mask
// must be used for one opening only.
func OpenBatchWithMask(tr Transcript, p Params, cs []*Committed, forms []Form, values [][]fr.Element, cm *Committed) (*Proof, error) {
	return OpenBatchWithMaskWeighted(tr, p, cs, forms, nil, values, cm)
}

// term is one summand coef·eq(point, ·) of the weight, created when `offset`
// variables had already been fixed. For a shift query, logL > 0 and point is
// pow(ω_logL^idx, ·); for a table entry of a form, atIndex is set and point
// is the hypercube point with index idx.
type term struct {
	coef    fr.Element
	point   []fr.Element
	offset  int
	logL    int
	idx     int
	atIndex bool
}

// oracle describes what the verifier knows about an oracle: the roots of the
// trees it is spread over, how many polynomials each tree holds, and the
// coefficients that combine all those polynomials into the oracle.
type oracle struct {
	roots  []Digest
	widths []int
	coefs  []fr.Element
	salted []bool
}

func single(root Digest) oracle {
	var one fr.Element
	one.SetOne()

	return oracle{[]Digest{root}, []int{1}, []fr.Element{one}, []bool{false}}
}

// checkQueries verifies the openings of an oracle with parameters r at the
// drawn positions idx and returns, for each draw j, the folded value
// Fold(f, alphas)(y_j) and the point y_j. A position drawn twice is opened
// once and gives the same value to both draws.
func checkQueries(o oracle, r Round, idx []int, op Opening, alphas []fr.Element) ([]fr.Element, []fr.Element, error) {
	pos := distinct(idx)
	if len(op.Queries) != len(pos) || len(op.Nodes) != len(o.roots) {
		return nil, nil, ErrProofShape
	}
	size := 1 << r.Fold
	for _, q := range op.Queries {
		if len(q.Leaves) != len(o.roots) || len(q.Salts) != len(o.roots) {
			return nil, nil, ErrProofShape
		}
		for tree := range o.roots {
			if len(q.Leaves[tree]) != o.widths[tree]*size {
				return nil, nil, ErrProofShape
			}
			salt := q.Salts[tree]
			if o.salted[tree] != (len(salt) == SaltSize) || (!o.salted[tree] && len(salt) != 0) {
				return nil, nil, ErrProofShape
			}
		}
	}

	// every tree: the opened leaves and its multi-proof give its root
	hashes := make([]Digest, len(pos))
	for tree := range o.roots {
		for u, q := range op.Queries {
			var salt []byte
			if o.salted[tree] {
				salt = q.Salts[tree]
			}
			hashes[u] = hashLeaf(q.Leaves[tree], salt)
		}
		if !verifyMultiPath(o.roots[tree], r.Leaves(), pos, hashes, op.Nodes[tree]) {
			return nil, nil, ErrMerkle
		}
	}

	folded := make([]fr.Element, len(pos))
	combined := make([]fr.Element, size)
	var t fr.Element
	for u, q := range op.Queries {
		for i := range combined {
			combined[i].SetZero()
		}
		// the oracle's value is the combination of the polynomials' values
		poly := 0
		for tree := range o.roots {
			leaf := q.Leaves[tree]
			for w := range o.widths[tree] {
				for i := range size {
					t.Mul(&o.coefs[poly], &leaf[w*size+i])
					combined[i].Add(&combined[i], &t)
				}
				poly++
			}
		}
		folded[u] = foldLeaf(combined, alphas, r.LogDomain, pos[u])
	}
	vals := make([]fr.Element, len(idx))
	ys := make([]fr.Element, len(idx))
	for j, ix := range idx {
		u, _ := slices.BinarySearch(pos, ix)
		vals[j] = folded[u]
		ys[j] = domainElement(r.LogDomain-r.Fold, ix)
	}

	return vals, ys, nil
}

// newFinalEvaluator returns a function giving f̂_M(pow(ω_logH^i, m_M)) for the
// final queries (nbFinal points with logH = logFinal) and, through their
// last m_M coordinates, the shift-query terms (logH = logL − split, the
// subgroup that y^(2^split) lies in). Where a subgroup holds many of these
// points, the values are read off the encoding of f̂_M on it: one FFT of size
// 2^logH instead of 2^m_M multiplications per point. Early stopping makes
// m_M large enough for this to matter. For any table both ways give the same
// value (W1, whir.TestEncode), so the verifier's checks are unchanged.
func newFinalEvaluator(final polynomial.MultiLin, finalVars, logFinal, nbFinal int, terms []term) func(logH, i int, point []fr.Element) fr.Element {
	count := map[int]int{logFinal: nbFinal}
	for _, tm := range terms {
		if tm.logL > 0 {
			count[tm.logL-(len(tm.point)-finalVars)]++
		}
	}
	enc := make(map[int][]fr.Element)

	return func(logH, i int, point []fr.Element) fr.Element {
		// cost of the encoding: (2^logH/2)·logH multiplications, once; it
		// needs a domain at least as large as the table
		if logH < finalVars || count[logH]<<finalVars <= (logH<<logH)/2 {
			return final.Evaluate(point, nil)
		}
		e, ok := enc[logH]
		if !ok {
			e = encode(final, logH)
			enc[logH] = e
		}

		return e[i&(1<<logH-1)]
	}
}

// Verify checks an opening proof for a commitment to a single polynomial.
func Verify(tr Transcript, p Params, root Digest, claims []Claim, proof *Proof) error {
	points, values := splitClaims(claims)

	return VerifyBatch(tr, p, []Digest{root}, []int{1}, []bool{false}, Points(points), [][]fr.Element{values}, proof)
}

// VerifyBatch checks a batched opening proof: for the commitments roots[i],
// holding nbPolys[i] polynomials each, forms[k] applied to polynomial j is
// values[j][k]. salted[i] says whether commitment i was made with
// CommitSalted.
func VerifyBatch(tr Transcript, p Params, roots []Digest, nbPolys []int, salted []bool, forms []Form, values [][]fr.Element, proof *Proof) error {
	return verifyBatch(tr, p, roots, nbPolys, salted, forms, values, proof, nil, true)
}

// VerifyBatchPlain checks a proof made by OpenBatchPlain (no mask).
func VerifyBatchPlain(tr Transcript, p Params, roots []Digest, nbPolys []int, salted []bool, forms []Form, values [][]fr.Element, proof *Proof) error {
	return verifyBatch(tr, p, roots, nbPolys, salted, forms, values, proof, nil, false)
}

// Revealed describes what an accepted opening shows of the committed words
// beyond the values on the caller's forms: the leaves opened in the first
// iteration and the mask's out-of-domain point, at which every polynomial is
// evaluated. Tests use it to check that a blinded word stays hidden.
type Revealed struct {
	Leaves    []int        // leaf indices, with repetitions
	MaskPoint []fr.Element // pow(z) for the mask's out-of-domain sample z
}

// Reveal verifies the proof like VerifyBatch and reports what it revealed.
func Reveal(tr Transcript, p Params, roots []Digest, nbPolys []int, salted []bool, forms []Form, values [][]fr.Element, proof *Proof) (Revealed, error) {
	var r Revealed
	err := verifyBatch(tr, p, roots, nbPolys, salted, forms, values, proof, &r, true)

	return r, err
}

// verifyAddMask is the verifier's side of addMask.
func verifyAddMask(tr Transcript, p Params, proof *Proof, rec *Revealed, roots []Digest, nbPolys []int, salted []bool, forms []Form, values [][]fr.Element, total int) ([]Digest, []int, []bool, []Form, [][]fr.Element, int) {
	// the mask polynomial joins the batch: one more commitment, one more
	// form (its out-of-domain point), one more row and column of values
	tr.Append("whir/mask", proof.MaskRoot[:])
	forms = append(append([]Form(nil), forms...), At(pow(tr.Challenge("whir/mask/ood"), p.NumVars)))
	if rec != nil {
		rec.MaskPoint = forms[len(forms)-1][0].Point
	}
	values = append([][]fr.Element(nil), values...)
	for j := range values {
		values[j] = append(append([]fr.Element(nil), values[j]...), proof.MaskOOD[j])
	}
	values = append(values, proof.MaskValues)
	tr.AppendElements("whir/mask/values", proof.MaskValues...)
	tr.AppendElements("whir/mask/ood/values", proof.MaskOOD...)
	roots = append(append([]Digest(nil), roots...), proof.MaskRoot)
	nbPolys = append(append([]int(nil), nbPolys...), 1)
	salted = append(append([]bool(nil), salted...), true)
	total++

	return roots, nbPolys, salted, forms, values, total
}

func verifyBatch(tr Transcript, p Params, roots []Digest, nbPolys []int, salted []bool, forms []Form, values [][]fr.Element, proof *Proof, rec *Revealed, masked bool) error {
	total := 0
	for _, n := range nbPolys {
		if n < 1 {
			return errors.New("whir: a commitment holds at least one polynomial")
		}
		total += n
	}
	if len(roots) != len(nbPolys) || len(salted) != len(roots) {
		return errors.New("whir: one polynomial count and one salt flag per commitment")
	}
	if err := checkShape(p, total, forms, values); err != nil {
		return err
	}
	if proof == nil || len(proof.Rounds) != len(p.Rounds)-1 || len(proof.Final) != 1<<p.FinalVars || len(proof.Initial) != p.Rounds[0].Fold {
		return ErrProofShape
	}
	if masked && (len(proof.MaskValues) != len(forms)+1 || len(proof.MaskOOD) != total) {
		return ErrProofShape
	}
	if !masked && (len(proof.MaskValues) != 0 || len(proof.MaskOOD) != 0 || proof.MaskRoot != (Digest{})) {
		return ErrProofShape
	}
	bindStatement(tr, roots, forms, values)
	if masked {
		roots, nbPolys, salted, forms, values, total = verifyAddMask(tr, p, proof, rec, roots, nbPolys, salted, forms, values, total)
	}

	batch := powers(tr.Challenge("whir/batch"), total)
	combine := powers(tr.Challenge("whir/combine"), len(forms))
	var claim, coef, t fr.Element
	terms := make([]term, 0, len(forms))
	for k, form := range forms {
		// σ_k = Σ_j γ^j·values[j][k]
		var sigma fr.Element
		for j := range values {
			t.Mul(&batch[j], &values[j][k])
			sigma.Add(&sigma, &t)
		}
		for _, tm := range form {
			t.Mul(&combine[k], &tm.Coef)
			terms = append(terms, term{coef: t, point: tm.point(p.NumVars), idx: tm.Index, atIndex: tm.AtIndex})
		}
		t.Mul(&combine[k], &sigma)
		claim.Add(&claim, &t)
	}
	var allAlphas []fr.Element
	alphas, claim, err := sumcheck.VerifyRounds(tr, claim, product.Degree, proof.Initial)
	if err != nil {
		return errors.Errorf("whir: initial sumcheck: %w", err)
	}
	allAlphas = append(allAlphas, alphas...)

	prev := oracle{roots, nbPolys, batch, salted}
	for i := 1; i < len(p.Rounds); i++ {
		r, rPrev := p.Rounds[i], p.Rounds[i-1]
		rp := proof.Rounds[i-1]
		if len(rp.Sumcheck) != r.Fold {
			return ErrProofShape
		}
		tr.Append("whir/root", rp.Root[:])
		z0 := tr.Challenge("whir/ood")
		tr.AppendElements("whir/ood/answer", rp.OOD)
		idx := queryIndices(tr, rPrev.Queries, rPrev.Leaves())
		gamma := tr.Challenge("whir/gamma")
		if rec != nil && i == 1 {
			rec.Leaves = idx
		}

		folded, ys, err := checkQueries(prev, rPrev, idx, rp.Opening, alphas)
		if err != nil {
			return errors.Errorf("whir: iteration %d: %w", i, err)
		}

		// new claim and new weight terms:
		// σ_i = ĥ(α) + γ·y₀ + Σ_j γ^(j+1)·Fold(f_{i−1}, α)(z_j)
		offset := len(allAlphas)
		coef = gamma
		t.Mul(&coef, &rp.OOD)
		claim.Add(&claim, &t)
		terms = append(terms, term{coef: coef, point: pow(z0, r.NumVars), offset: offset})
		for j := range folded {
			coef.Mul(&coef, &gamma)
			t.Mul(&coef, &folded[j])
			claim.Add(&claim, &t)
			terms = append(terms, term{coef: coef, point: pow(ys[j], r.NumVars), offset: offset, logL: rPrev.LogDomain - rPrev.Fold, idx: idx[j]})
		}

		alphas, claim, err = sumcheck.VerifyRounds(tr, claim, product.Degree, rp.Sumcheck)
		if err != nil {
			return errors.Errorf("whir: iteration %d sumcheck: %w", i, err)
		}
		allAlphas = append(allAlphas, alphas...)
		prev = single(rp.Root)
	}

	// final polynomial against the last oracle
	last := p.Rounds[len(p.Rounds)-1]
	tr.AppendElements("whir/final", proof.Final...)
	idx := queryIndices(tr, last.Queries, last.Leaves())
	if rec != nil && len(p.Rounds) == 1 {
		rec.Leaves = idx
	}
	folded, ys, err := checkQueries(prev, last, idx, proof.FinalOpening, alphas)
	if err != nil {
		return errors.Errorf("whir: final queries: %w", err)
	}
	finalAt := newFinalEvaluator(proof.Final, p.FinalVars, last.LogDomain-last.Fold, len(idx), terms)
	for j := range folded {
		if got := finalAt(last.LogDomain-last.Fold, idx[j], pow(ys[j], p.FinalVars)); !got.Equal(&folded[j]) {
			return ErrFold
		}
	}

	// final constraint: Σ_b W(α, b)·f̂_M(b) = claim. Each term of W is
	// coef·eq(point, (α', b)) = coef·eq(head, α')·eq(tail, b), and
	// Σ_b eq(tail, b)·f̂_M(b) = f̂_M(tail).
	var sum fr.Element
	for _, tm := range terms {
		split := len(tm.point) - p.FinalVars
		e := evalEq(tm.point[:split], allAlphas[tm.offset:])
		var v fr.Element
		switch {
		case tm.logL > 0:
			// tail = pow(y^(2^split), m_M) and y^(2^split) = ω_(logL−split)^idx
			v = finalAt(tm.logL-split, tm.idx, tm.point[split:])
		case tm.atIndex:
			// the tail is the hypercube point of the low m_M bits of idx
			v = proof.Final[tm.idx&(len(proof.Final)-1)]
		default:
			v = proof.Final.Evaluate(tm.point[split:], nil)
		}
		e.Mul(&e, &v).Mul(&e, &tm.coef)
		sum.Add(&sum, &e)
	}
	if !sum.Equal(&claim) {
		return ErrConstraint
	}

	return nil
}
