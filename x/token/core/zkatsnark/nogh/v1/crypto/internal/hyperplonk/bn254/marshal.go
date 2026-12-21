// Copyright 2020-2026 Consensys Software Inc.
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0. See the LICENSE file for details.

package hyperplonk

import (
	"encoding/binary"
	"io"
	"math"

	"github.com/hyperledger-labs/fabric-smart-client/pkg/utils/errors"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr/polynomial"

	"github.com/LFDT-Panurus/panurus-labs/x/token/core/zkatsnark/nogh/v1/crypto/internal/hyperplonk/internal/piop"
	"github.com/LFDT-Panurus/panurus-labs/x/token/core/zkatsnark/nogh/v1/crypto/internal/hyperplonk/internal/whir"
)

// Binary encodings of keys and proofs.
//
// Rules of the format:
//
//   - Every object starts with a 4-byte magic and a version byte.
//   - Integers are 4-byte big-endian. Field elements are 32-byte big-endian
//     and must be canonical (below the modulus): each value has one encoding.
//   - Every variable-length part is preceded by its length, and every length
//     is checked against a fixed bound before anything is allocated, so a
//     short malicious input cannot make the decoder allocate much. Memory
//     use follows the amount of data actually present.
//   - Decoding checks the shape only. Whether a proof is valid is decided by
//     Verify, which checks every length again against the verifying key.

// MaxLogSize bounds log₂ of the number of rows accepted when decoding a key.
// Decoding a proving key recomputes the commitment, which encodes two
// polynomials of 2^(MaxLogSize+3) values at rate 1/8: about 1 GB at 17.
const MaxLogSize = 17

// Format versions. Proofs moved to 6 with Merkle multi-proofs (one list of
// nodes per tree and round instead of one path per query; each distinct
// position opened once); keys moved to 6 with the early-stopping threshold
// maxFinalVars in the verifying key.
const (
	versionKey   = 6
	versionProof = 6
)

var (
	magicVK    = [4]byte{'g', 'h', 'p', 'V'}
	magicPK    = [4]byte{'g', 'h', 'p', 'K'}
	magicProof = [4]byte{'g', 'h', 'p', 'P'}
)

// ErrInvalidKey is returned (wrapped) when a decoded key is inconsistent.
var ErrInvalidKey = errors.New("hyperplonk: invalid key encoding")

// Bounds on the variable-length parts of a proof. They exceed what any
// supported size produces (PLAN.md, D7: k = 4, at most 26 variables).
const (
	maxRounds  = 32                   // sumcheck rounds in one message group
	maxDegree  = 8                    // values per sumcheck round
	maxPolys   = 16                   // rows of the evaluation table
	maxPoints  = 64                   // columns of the evaluation table (forms)
	maxIter    = 32                   // WHIR iterations
	maxQueries = 1024                 // openings per oracle
	maxTrees   = 8                    // commitments opened per query
	maxLeaf    = 1024                 // field elements per leaf
	maxPath    = 64                   // depth of a Merkle tree
	maxNodes   = maxQueries * maxPath // multi-proof nodes per tree, at most one path per opening
	readChunk  = 1 << 12
)

// maxFinal bounds the values of the final polynomial: whir.Params.Check
// allows at most 2^max(maxFinalVars, k − 1) (early stopping, PLAN.md D10).
const maxFinal = 1 << max(maxFinalVars, folding)

type writer struct {
	w   io.Writer
	n   int64
	err error
}

func (w *writer) bytes(b []byte) {
	if w.err != nil {
		return
	}
	k, err := w.w.Write(b)
	w.n += int64(k)
	w.err = err
}

func (w *writer) u32(v int) {
	if v < 0 || v > math.MaxUint32 {
		if w.err == nil {
			w.err = errors.Errorf("hyperplonk: length %d does not fit in 32 bits", v)
		}

		return
	}
	var b [4]byte
	binary.BigEndian.PutUint32(b[:], uint32(v))
	w.bytes(b[:])
}

func (w *writer) elem(e *fr.Element) {
	b := e.Bytes()
	w.bytes(b[:])
}

func (w *writer) elems(es []fr.Element) {
	w.u32(len(es))
	for i := range es {
		w.elem(&es[i])
	}
}

func (w *writer) rounds(rs [][]fr.Element) {
	w.u32(len(rs))
	for _, r := range rs {
		w.elems(r)
	}
}

type reader struct {
	r   io.Reader
	n   int64
	err error
}

func (r *reader) fail(format string, args ...any) {
	if r.err == nil {
		r.err = errors.Errorf(format, args...)
	}
}

func (r *reader) bytes(b []byte) {
	if r.err != nil {
		return
	}
	k, err := io.ReadFull(r.r, b)
	r.n += int64(k)
	if err != nil {
		if err == io.EOF {
			err = io.ErrUnexpectedEOF
		}
		r.err = err
	}
}

// u32 reads an integer and fails if it exceeds max.
func (r *reader) u32(max int) int {
	var b [4]byte
	r.bytes(b[:])
	v := binary.BigEndian.Uint32(b[:])
	if r.err == nil && uint64(v) > uint64(max) { //nolint:gosec // non-negative and bounded by the circuit size
		r.fail("length %d exceeds the bound %d", v, max)
	}
	if r.err != nil {
		return 0
	}

	return int(v)
}

func (r *reader) elem(e *fr.Element) {
	var b [fr.Bytes]byte
	r.bytes(b[:])
	if r.err != nil {
		return
	}
	if err := e.SetBytesCanonical(b[:]); err != nil {
		r.fail("non-canonical field element")
	}
}

// elemsN reads n field elements, growing the slice in bounded steps.
func (r *reader) elemsN(n int) []fr.Element {
	out := make([]fr.Element, 0, min(n, readChunk))
	for len(out) < n && r.err == nil {
		var e fr.Element
		r.elem(&e)
		out = append(out, e)
	}
	if r.err != nil {
		return nil
	}

	return out
}

func (r *reader) elems(max int) []fr.Element { return r.elemsN(r.u32(max)) }

func (r *reader) rounds() [][]fr.Element {
	n := r.u32(maxRounds)
	out := make([][]fr.Element, 0, n)
	for i := 0; i < n && r.err == nil; i++ {
		out = append(out, r.elems(maxDegree))
	}

	return out
}

// digestsN reads n digests, growing the slice in bounded steps.
func (r *reader) digestsN(n int) []whir.Digest {
	out := make([]whir.Digest, 0, min(n, readChunk))
	for len(out) < n && r.err == nil {
		var d whir.Digest
		r.bytes(d[:])
		out = append(out, d)
	}
	if r.err != nil {
		return nil
	}

	return out
}

func (r *reader) header(magic [4]byte, version byte) {
	var b [5]byte
	r.bytes(b[:])
	if r.err == nil && ([4]byte(b[:4]) != magic || b[4] != version) {
		r.fail("wrong magic or version")
	}
}

// ---------------------------------------------------------------------------
// VerifyingKey

func (vk *VerifyingKey) write(w *writer) {
	w.u32(vk.NumVars)
	w.u32(vk.NbPublic)
	w.u32(vk.mode())
	w.u32(maxFinalVars)
	w.bytes(vk.Circuit[:])
	w.bytes(vk.Root[:])
}

func (vk *VerifyingKey) read(r *reader) {
	vk.NumVars = r.u32(MaxLogSize)
	vk.NbPublic = r.u32(1 << MaxLogSize)
	mode := r.u32(int(Johnson) | flagNoZK)
	vk.Regime, vk.NoZK = Regime(mode&^flagNoZK), mode&flagNoZK != 0
	if r.err == nil && vk.Regime > Johnson {
		r.fail("unknown regime")
	}
	// the early-stopping threshold of WHIR is fixed; a key made for another
	// one belongs to another proof format and is rejected
	if v := r.u32(1 << 8); r.err == nil && v != maxFinalVars {
		r.fail("unsupported WHIR final size")
	}
	r.bytes(vk.Circuit[:])
	r.bytes(vk.Root[:])
	if r.err == nil && vk.NbPublic > 1<<vk.NumVars {
		r.fail("more public inputs than rows")
	}
	vk.Digest = vk.digest() // derived, never read from the stream
}

// WriteTo writes the binary encoding of the verifying key.
func (vk *VerifyingKey) WriteTo(out io.Writer) (int64, error) {
	w := &writer{w: out}
	w.bytes(append(magicVK[:], versionKey))
	vk.write(w)

	return w.n, w.err
}

// ReadFrom decodes a verifying key, overwriting *vk on success.
func (vk *VerifyingKey) ReadFrom(in io.Reader) (int64, error) {
	r := &reader{r: in}
	var v VerifyingKey
	r.header(magicVK, versionKey)
	v.read(r)
	if r.err != nil {
		return r.n, errors.Errorf("%w: %v", ErrInvalidKey, r.err)
	}
	*vk = v

	return r.n, nil
}

// ---------------------------------------------------------------------------
// ProvingKey

// WriteTo writes the binary encoding of the proving key: the verifying key
// and the preprocessed tables. The commitment is not stored.
func (pk *ProvingKey) WriteTo(out io.Writer) (int64, error) {
	w := &writer{w: out}
	w.bytes(append(magicPK[:], versionKey))
	pk.Vk.write(w)
	idx := pk.index
	w.u32(idx.Used)
	for _, t := range []polynomial.MultiLin{idx.QL, idx.QR, idx.QM, idx.QO, idx.QC, idx.Sigma} {
		for i := range t {
			w.elem(&t[i])
		}
	}

	return w.n, w.err
}

// ReadFrom decodes a proving key, overwriting *pk on success. The tables are
// checked against the circuit hash of the embedded verifying key, and the
// commitment is recomputed and checked against its root.
func (pk *ProvingKey) ReadFrom(in io.Reader) (int64, error) {
	r := &reader{r: in}
	vk := &VerifyingKey{}
	r.header(magicPK, versionKey)
	vk.read(r)
	if r.err != nil {
		return r.n, errors.Errorf("%w: %v", ErrInvalidKey, r.err)
	}
	n := 1 << vk.NumVars
	idx := &piop.Index{NumVars: vk.NumVars, NbPublic: vk.NbPublic}
	idx.Used = r.u32(n)
	if r.err == nil && (idx.Used < vk.NbPublic || n-idx.Used < piop.MinRandomRows) {
		r.fail("row counts are inconsistent")
	}
	for _, t := range []*polynomial.MultiLin{&idx.QL, &idx.QR, &idx.QM, &idx.QO, &idx.QC} {
		*t = r.elemsN(n)
	}
	idx.Sigma = r.elemsN(4 * n)
	if r.err != nil {
		return r.n, errors.Errorf("%w: %v", ErrInvalidKey, r.err)
	}
	if idx.ComputeDigest() != vk.Circuit {
		return r.n, errors.Errorf("%w: tables do not match the circuit hash", ErrInvalidKey)
	}
	p := &ProvingKey{Vk: vk, index: idx, masks: newMaskPool()}
	if err := p.commit(); err != nil {
		return r.n, errors.Errorf("%w: %v", ErrInvalidKey, err)
	}
	if p.committed.Root != vk.Root {
		return r.n, errors.Errorf("%w: tables do not match the commitment", ErrInvalidKey)
	}
	idx.Digest = vk.Digest
	idx.Plain = vk.NoZK
	*pk = *p

	return r.n, nil
}

// ---------------------------------------------------------------------------
// Proof

// An opening is encoded as: the number of opened positions q and of trees
// t; for each tree its leaf length and salt length; the q·t leaves and
// salts, position by position (no length prefixes: within a tree all leaves
// and salts have the same length); then for each tree its number of
// multi-proof nodes and the nodes.

// openingShape returns the leaf and salt lengths of each tree, and false if
// the opening cannot be encoded: leaves or salts of one tree differ in
// length, or a query or the node lists disagree on the number of trees.
func openingShape(o *whir.Opening) (leafLen, saltLen []int, ok bool) {
	trees := len(o.Nodes)
	leafLen, saltLen = make([]int, trees), make([]int, trees)
	for i, q := range o.Queries {
		if len(q.Leaves) != trees || len(q.Salts) != trees {
			return nil, nil, false
		}
		for t := range trees {
			if i == 0 {
				leafLen[t], saltLen[t] = len(q.Leaves[t]), len(q.Salts[t])
			} else if len(q.Leaves[t]) != leafLen[t] || len(q.Salts[t]) != saltLen[t] {
				return nil, nil, false
			}
		}
	}

	return leafLen, saltLen, true
}

func writeOpening(w *writer, o *whir.Opening) {
	leafLen, saltLen, _ := openingShape(o) // checked by WriteTo
	w.u32(len(o.Queries))
	w.u32(len(o.Nodes))
	for t := range o.Nodes {
		w.u32(leafLen[t])
		w.u32(saltLen[t])
	}
	for _, q := range o.Queries {
		for t := range q.Leaves {
			for i := range q.Leaves[t] {
				w.elem(&q.Leaves[t][i])
			}
			w.bytes(q.Salts[t])
		}
	}
	for _, nodes := range o.Nodes {
		w.u32(len(nodes))
		for i := range nodes {
			w.bytes(nodes[i][:])
		}
	}
}

func readOpening(r *reader) whir.Opening {
	n := r.u32(maxQueries)
	trees := r.u32(maxTrees)
	leafLen, saltLen := make([]int, trees), make([]int, trees)
	for t := 0; t < trees && r.err == nil; t++ {
		leafLen[t] = r.u32(maxLeaf)
		saltLen[t] = r.u32(whir.SaltSize)
		if r.err == nil && saltLen[t] != 0 && saltLen[t] != whir.SaltSize {
			r.fail("salt of %d bytes", saltLen[t])
		}
	}
	var o whir.Opening
	o.Queries = make([]whir.Query, 0, min(n, 64))
	for i := 0; i < n && r.err == nil; i++ {
		q := whir.Query{Leaves: make([][]fr.Element, trees), Salts: make([][]byte, trees)}
		for t := 0; t < trees && r.err == nil; t++ {
			q.Leaves[t] = r.elemsN(leafLen[t])
			if saltLen[t] > 0 {
				q.Salts[t] = make([]byte, saltLen[t])
				r.bytes(q.Salts[t])
			}
		}
		o.Queries = append(o.Queries, q)
	}
	o.Nodes = make([][]whir.Digest, 0, trees)
	for t := 0; t < trees && r.err == nil; t++ {
		o.Nodes = append(o.Nodes, r.digestsN(r.u32(maxNodes)))
	}

	return o
}

// WriteTo writes the binary encoding of the proof.
func (proof *Proof) WriteTo(out io.Writer) (int64, error) {
	if proof.PIOP == nil || proof.Opening == nil || len(proof.PIOP.WCommit) != len(whir.Digest{}) {
		return 0, ErrInvalidProof
	}
	for _, rp := range proof.Opening.Rounds {
		if _, _, ok := openingShape(&rp.Opening); !ok {
			return 0, ErrInvalidProof
		}
	}
	if _, _, ok := openingShape(&proof.Opening.FinalOpening); !ok {
		return 0, ErrInvalidProof
	}
	w := &writer{w: out}
	w.bytes(append(magicProof[:], versionProof))

	p := proof.PIOP
	w.bytes(p.WCommit)
	w.elem(&p.WOOD)
	w.rounds(p.Gate)
	for i := range p.GateEvals {
		w.elem(&p.GateEvals[i])
	}
	w.elem(&p.Roots[0])
	w.elem(&p.Roots[1])
	w.u32(len(p.Layers))
	for _, l := range p.Layers {
		w.rounds(l.Rounds)
		for i := range l.Vals {
			w.elem(&l.Vals[i])
		}
	}
	w.elem(&p.WAt)
	w.elem(&p.SigmaAt)
	w.elems(p.Lin.Quotient)
	w.elem(&p.Lin.V)

	w.u32(len(proof.Values))
	for _, row := range proof.Values {
		w.elems(row)
	}

	o := proof.Opening
	w.bytes(o.MaskRoot[:])
	w.elems(o.MaskValues)
	w.elems(o.MaskOOD)
	w.rounds(o.Initial)
	w.u32(len(o.Rounds))
	for _, rp := range o.Rounds {
		w.bytes(rp.Root[:])
		w.elem(&rp.OOD)
		writeOpening(w, &rp.Opening)
		w.rounds(rp.Sumcheck)
	}
	w.elems(o.Final)
	writeOpening(w, &o.FinalOpening)

	return w.n, w.err
}

// ReadFrom decodes a proof, overwriting *proof on success.
func (proof *Proof) ReadFrom(in io.Reader) (int64, error) {
	r := &reader{r: in}
	r.header(magicProof, versionProof)

	p := &piop.Proof{WCommit: make([]byte, len(whir.Digest{}))}
	r.bytes(p.WCommit)
	r.elem(&p.WOOD)
	p.Gate = r.rounds()
	for i := range p.GateEvals {
		r.elem(&p.GateEvals[i])
	}
	r.elem(&p.Roots[0])
	r.elem(&p.Roots[1])
	layers := r.u32(maxRounds)
	for i := 0; i < layers && r.err == nil; i++ {
		var l piop.Layer
		l.Rounds = r.rounds()
		for j := range l.Vals {
			r.elem(&l.Vals[j])
		}
		p.Layers = append(p.Layers, l)
	}
	r.elem(&p.WAt)
	r.elem(&p.SigmaAt)
	p.Lin.Quotient = r.elems(2 * maxRounds)
	r.elem(&p.Lin.V)

	res := Proof{PIOP: p, Opening: &whir.Proof{}}
	rows := r.u32(maxPolys)
	for i := 0; i < rows && r.err == nil; i++ {
		res.Values = append(res.Values, r.elems(maxPoints))
	}

	o := res.Opening
	r.bytes(o.MaskRoot[:])
	o.MaskValues = r.elems(maxPoints + 1)
	o.MaskOOD = r.elems(maxPolys)
	o.Initial = r.rounds()
	iters := r.u32(maxIter)
	for i := 0; i < iters && r.err == nil; i++ {
		var rp whir.RoundProof
		r.bytes(rp.Root[:])
		r.elem(&rp.OOD)
		rp.Opening = readOpening(r)
		rp.Sumcheck = r.rounds()
		o.Rounds = append(o.Rounds, rp)
	}
	o.Final = r.elems(maxFinal)
	o.FinalOpening = readOpening(r)

	if r.err != nil {
		return r.n, errors.Errorf("%w: %v", ErrInvalidProof, r.err)
	}
	*proof = res

	return r.n, nil
}
