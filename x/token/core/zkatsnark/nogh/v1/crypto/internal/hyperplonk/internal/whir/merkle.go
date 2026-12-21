// Copyright 2020-2026 Consensys Software Inc.
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0. See the LICENSE file for details.

package whir

import (
	"crypto/sha256"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"

	"github.com/LFDT-Panurus/panurus-labs/x/token/core/zkatsnark/nogh/v1/crypto/internal/hyperplonk/internal/par"
)

// Digest is a sha256 output.
type Digest = [sha256.Size]byte

// A leaf and an inner node are hashed with different prefixes, so a leaf can
// never be presented as an inner node (second-preimage resistance of the
// tree for a fixed depth and leaf size, which the verifier enforces).
//
// The prefixes also differ from the three the transcript uses (0x00, 0x01,
// 0x02), so that tree hashing, transcript absorption and challenge derivation
// are evaluations of the hash function on disjoint sets of inputs. BCS
// (ePrint 2016/116, §6) separates only the challenge oracle from the rest;
// this is stricter.
//
// A salted leaf is hashed together with a random 32-byte salt, under its own
// prefix. The hash of an unopened leaf then reveals nothing about its
// content; this is how BCS makes the Merkle commitment hiding (ePrint
// 2016/116, §7.4).
const (
	prefixLeaf       = 0x10
	prefixNode       = 0x11
	prefixSaltedLeaf = 0x12
)

// SaltSize is the length of a leaf salt in bytes.
const SaltSize = 32

func hashLeaf(vals []fr.Element, salt []byte) Digest {
	h := sha256.New()
	if salt == nil {
		h.Write([]byte{prefixLeaf})
	} else {
		h.Write([]byte{prefixSaltedLeaf})
		h.Write(salt)
	}
	for i := range vals {
		b := vals[i].Bytes()
		h.Write(b[:])
	}
	var d Digest
	h.Sum(d[:0])

	return d
}

func hashNode(l, r Digest) Digest {
	h := sha256.New()
	h.Write([]byte{prefixNode})
	h.Write(l[:])
	h.Write(r[:])
	var d Digest
	h.Sum(d[:0])

	return d
}

// merkleTree stores all levels; levels[0] are the leaf hashes.
type merkleTree struct {
	levels [][]Digest
}

// newMerkleTreeFrom builds a tree over nbLeaves leaves (a power of two) whose
// leaf hashes leafHash(i) are computed in parallel.
func newMerkleTreeFrom(nbLeaves int, leafHash func(i int) Digest) *merkleTree {
	level := make([]Digest, nbLeaves)
	par.Range(nbLeaves, 256, func(start, end int) {
		for i := start; i < end; i++ {
			level[i] = leafHash(i)
		}
	})
	t := &merkleTree{levels: [][]Digest{level}}
	for len(level) > 1 {
		next := make([]Digest, len(level)/2)
		cur := level
		par.Range(len(next), 1024, func(start, end int) {
			for i := start; i < end; i++ {
				next[i] = hashNode(cur[2*i], cur[2*i+1])
			}
		})
		t.levels = append(t.levels, next)
		level = next
	}

	return t
}

// hashCodewordLeaf returns the hash of leaf i of the codewords, folding k:
// for each codeword cw in turn its 2^k values cw[i + j·nb], j < 2^k, with
// nb = len(cw)/2^k. It equals hashLeaf of the leaf as Committed.leaf builds
// it, without copying the values out of the codewords.
func hashCodewordLeaf(codewords [][]fr.Element, k, i int, salt []byte) Digest {
	h := sha256.New()
	if salt == nil {
		h.Write([]byte{prefixLeaf})
	} else {
		h.Write([]byte{prefixSaltedLeaf})
		h.Write(salt)
	}
	for _, cw := range codewords {
		nb := len(cw) >> k
		for j := range 1 << k {
			b := cw[i+j*nb].Bytes()
			h.Write(b[:])
		}
	}
	var d Digest
	h.Sum(d[:0])

	return d
}

func (t *merkleTree) root() Digest { return t.levels[len(t.levels)-1][0] }

// Merkle multi-proofs
//
// The verifier opens several leaves of one tree at once. Their authentication
// paths share nodes: two paths meet at their lowest common ancestor and are
// identical above it, and where both children of a node lie on paths, the
// node is computed from them and its sibling is not needed. A multi-proof
// sends each needed node once ("path pruning", which the WHIR reference
// implementation uses: ePrint 2024/1586, §6.1; also called an Octopus proof).
//
// Format. For the strictly increasing positions idx, the nodes are ordered by
// level, from the leaves up, and within a level by increasing position. At
// each level the nodes on a path from an opened leaf to the root are
// "active"; for every active node whose sibling is not active, the sibling
// is sent. The list is therefore a deterministic function of the set of
// positions, and each node in it is the sibling of a node on some path:
// it appears in the authentication path of that leaf. The multi-proof is a
// subset of the union of the individual paths, so it reveals nothing that
// the individual paths did not (with salted leaves, the hash of an unopened
// leaf still hides its content).
//
// Binding. The verifier recomputes every active node from the opened leaves
// and the supplied nodes, and compares the top one with the root. For each
// opened leaf, the siblings it used along the way (supplied or recomputed)
// form an authentication path that verifyPath would accept for that leaf. An
// accepting multi-proof for a wrong leaf thus gives an accepting single path
// for it, and from that, as for single paths, a collision of the hash
// (leaves and inner nodes are hashed with different prefixes). The binding
// is the same as with individual paths, for every leaf at once.

// multiPath returns the multi-proof of the leaves at the strictly increasing
// positions idx.
func (t *merkleTree) multiPath(idx []int) []Digest {
	var out []Digest
	pos := append([]int(nil), idx...)
	for _, level := range t.levels[:len(t.levels)-1] {
		next := pos[:0]
		for i := 0; i < len(pos); i++ {
			p := pos[i]
			if p&1 == 0 && i+1 < len(pos) && pos[i+1] == p+1 {
				i++ // both children are active: the parent is computed
			} else {
				out = append(out, level[p^1])
			}
			next = append(next, p>>1)
		}
		pos = next
	}

	return out
}

// verifyMultiPath checks that the leaves with hashes leafHashes sit at the
// positions idx of a tree with nbLeaves leaves (a power of two) and the given
// root, given their multi-proof nodes. The positions must be strictly
// increasing and in range, and nodes must be exactly the list multiPath
// returns: a missing or a surplus node rejects. No positions and no nodes
// prove nothing and are accepted.
func verifyMultiPath(root Digest, nbLeaves int, idx []int, leafHashes, nodes []Digest) bool {
	if nbLeaves < 1 || nbLeaves&(nbLeaves-1) != 0 || len(idx) != len(leafHashes) {
		return false
	}
	if len(idx) == 0 {
		return len(nodes) == 0
	}
	prev := -1
	for _, x := range idx {
		if x <= prev || x >= nbLeaves {
			return false
		}
		prev = x
	}
	pos := append([]int(nil), idx...)
	cur := append([]Digest(nil), leafHashes...)
	used := 0
	for n := nbLeaves; n > 1; n >>= 1 {
		k := 0 // active nodes of the next level; k ≤ i, so pos and cur are reused in place
		for i := 0; i < len(pos); i++ {
			p := pos[i]
			var h Digest
			switch {
			case p&1 == 0 && i+1 < len(pos) && pos[i+1] == p+1:
				h = hashNode(cur[i], cur[i+1])
				i++
			case used == len(nodes):
				return false
			case p&1 == 0:
				h = hashNode(cur[i], nodes[used])
				used++
			default:
				h = hashNode(nodes[used], cur[i])
				used++
			}
			cur[k], pos[k] = h, p>>1
			k++
		}
		pos, cur = pos[:k], cur[:k]
	}

	return used == len(nodes) && cur[0] == root
}
