// Copyright 2020-2026 Consensys Software Inc.
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0. See the LICENSE file for details.

package whir

import (
	"math/rand"
	"slices"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

// path returns the sibling hashes from leaf idx up to the root: the
// individual authentication path, the reference for multi-proofs.
func (t *merkleTree) path(idx int) []Digest {
	p := make([]Digest, 0, len(t.levels)-1)
	for _, level := range t.levels[:len(t.levels)-1] {
		p = append(p, level[idx^1])
		idx >>= 1
	}

	return p
}

// verifyPath checks that leaf sits at position idx of a tree with nbLeaves
// leaves and the given root.
func verifyPath(root Digest, nbLeaves, idx int, leaf []fr.Element, salt []byte, path []Digest) bool {
	depth := 0
	for 1<<depth < nbLeaves {
		depth++
	}
	if len(path) != depth || idx < 0 || idx >= nbLeaves {
		return false
	}
	cur := hashLeaf(leaf, salt)
	for _, sib := range path {
		if idx&1 == 0 {
			cur = hashNode(cur, sib)
		} else {
			cur = hashNode(sib, cur)
		}
		idx >>= 1
	}

	return cur == root
}

// node names a node of a tree: its level (0 = leaves) and position.
type node struct{ level, pos int }

// expectedMultiPath is a second, set-based derivation of the multi-proof:
// the nodes on the authentication paths of the positions, minus those that
// lie on one of the paths themselves, by level and then position.
func expectedMultiPath(depth int, positions []int) []node {
	var out []node
	active := map[int]bool{}
	for _, p := range positions {
		active[p] = true
	}
	for l := range depth {
		var ps []int
		for p := range active {
			ps = append(ps, p)
		}
		slices.Sort(ps)
		next := map[int]bool{}
		for _, p := range ps {
			if !active[p^1] {
				out = append(out, node{l, p ^ 1})
			}
			next[p>>1] = true
		}
		active = next
	}

	return out
}

func randomPositions(rng *rand.Rand, nbLeaves, draws int) []int {
	idx := make([]int, draws)
	for j := range idx {
		idx[j] = rng.Intn(nbLeaves)
		if j > 0 && nbLeaves > 1 && rng.Intn(4) == 0 {
			idx[j] = idx[j-1] ^ 1 // an adjacent leaf: the two share a parent
		}
		if j > 0 && rng.Intn(5) == 0 {
			idx[j] = idx[rng.Intn(j)] // a repeated position
		}
	}

	return idx
}

func randomTree(depth int) (*merkleTree, [][]fr.Element) {
	ls := make([][]fr.Element, 1<<depth)
	for i := range ls {
		ls[i] = randomPoint(2)
	}

	return newMerkleTree(ls, nil), ls
}

func leafHashes(ls [][]fr.Element, pos []int) []Digest {
	h := make([]Digest, len(pos))
	for u, p := range pos {
		h[u] = hashLeaf(ls[p], nil)
	}

	return h
}

// The multi-proof is the set-based derivation, a subset of the individual
// paths' nodes, never longer than them together, and it verifies.
func TestMultiPathMatchesPaths(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for depth := range 10 {
		tree, ls := randomTree(depth)
		root := tree.root()
		for trial := range 40 {
			draws := 1 + rng.Intn(3<<depth/2+1)
			if trial == 0 {
				draws = 1
			}
			idx := randomPositions(rng, len(ls), draws)
			pos := distinct(idx)
			got := tree.multiPath(pos)
			want := expectedMultiPath(depth, pos)
			if len(got) != len(want) {
				t.Fatalf("depth %d positions %v: %d nodes, expected %d", depth, pos, len(got), len(want))
			}
			onPaths := map[Digest]bool{}
			total := 0
			for _, p := range pos {
				for _, d := range tree.path(p) {
					onPaths[d] = true
					total++
				}
				if !verifyPath(root, len(ls), p, ls[p], nil, tree.path(p)) {
					t.Fatal("reference path rejected")
				}
			}
			for i, n := range want {
				if got[i] != tree.levels[n.level][n.pos] {
					t.Fatalf("depth %d positions %v: node %d is not the sibling at level %d position %d", depth, pos, i, n.level, n.pos)
				}
				if !onPaths[got[i]] {
					t.Fatal("a node outside the individual paths is revealed")
				}
			}
			if len(got) > total {
				t.Fatal("multi-proof longer than the individual paths")
			}
			if !verifyMultiPath(root, len(ls), pos, leafHashes(ls, pos), got) {
				t.Fatalf("depth %d positions %v: honest multi-proof rejected", depth, pos)
			}
			// all leaves opened: nothing to send
			if len(pos) == len(ls) && len(got) != 0 {
				t.Fatal("nodes sent although every leaf is opened")
			}
		}
	}
}

// Any change to the nodes, leaves, positions or root is rejected.
func TestMultiPathRejects(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	for depth := 1; depth <= 8; depth++ {
		tree, ls := randomTree(depth)
		root := tree.root()
		for range 10 {
			pos := distinct(randomPositions(rng, len(ls), 1+rng.Intn(1<<depth)))
			nodes := tree.multiPath(pos)
			hashes := leafHashes(ls, pos)
			reject := func(what string, root Digest, nb int, pos []int, hashes, nodes []Digest) {
				t.Helper()
				if verifyMultiPath(root, nb, pos, hashes, nodes) {
					t.Fatalf("depth %d positions %v: %s accepted", depth, pos, what)
				}
			}
			for i := range nodes {
				bad := slices.Clone(nodes)
				bad[i][rng.Intn(len(Digest{}))] ^= 1 << rng.Intn(8)
				reject("changed node", root, len(ls), pos, hashes, bad)
				reject("node removed", root, len(ls), pos, hashes, slices.Delete(slices.Clone(nodes), i, i+1))
				reject("node duplicated", root, len(ls), pos, hashes, slices.Insert(slices.Clone(nodes), i, nodes[i]))
				if j := rng.Intn(len(nodes)); nodes[j] != nodes[i] {
					bad := slices.Clone(nodes)
					bad[i], bad[j] = bad[j], bad[i]
					reject("nodes permuted", root, len(ls), pos, hashes, bad)
				}
			}
			reject("node appended", root, len(ls), pos, hashes, append(slices.Clone(nodes), Digest{}))
			reject("node prepended", root, len(ls), pos, hashes, append([]Digest{root}, nodes...))
			for u := range hashes {
				bad := slices.Clone(hashes)
				bad[u][0] ^= 1
				reject("changed leaf", root, len(ls), pos, bad, nodes)
			}
			if len(pos) >= 2 {
				bad := slices.Clone(hashes)
				bad[0], bad[1] = bad[1], bad[0]
				reject("leaves swapped", root, len(ls), pos, bad, nodes)
				rev := slices.Clone(pos)
				slices.Reverse(rev)
				reject("positions not increasing", root, len(ls), rev, hashes, nodes)
			}
			dup := append(slices.Clone(pos), pos[len(pos)-1])
			reject("repeated position", root, len(ls), dup, append(slices.Clone(hashes), hashes[len(hashes)-1]), nodes)
			if pos[0] > 0 {
				shifted := slices.Clone(pos)
				shifted[0]--
				reject("leaf at another position", root, len(ls), shifted, hashes, nodes)
			}
			oob := slices.Clone(pos)
			oob[len(oob)-1] += len(ls)
			reject("position out of range", root, len(ls), oob, hashes, nodes)
			neg := slices.Clone(pos)
			neg[0] = -1
			reject("negative position", root, len(ls), neg, hashes, nodes)
			reject("missing leaf hash", root, len(ls), pos, hashes[1:], nodes)
			reject("other root", Digest{1}, len(ls), pos, hashes, nodes)
			reject("larger tree", root, 2*len(ls), pos, hashes, nodes)
			reject("tree size not a power of two", root, len(ls)+1, pos, hashes, nodes)
			if len(nodes) > 0 {
				reject("no leaves, some nodes", root, len(ls), nil, nil, nodes)
			}
		}
	}
	// one leaf, nothing else: a tree of depth 0
	tree, ls := randomTree(0)
	if !verifyMultiPath(tree.root(), 1, []int{0}, leafHashes(ls, []int{0}), nil) {
		t.Fatal("one-leaf tree rejected")
	}
	if verifyMultiPath(tree.root(), 1, []int{0}, leafHashes(ls, []int{0}), []Digest{{}}) {
		t.Fatal("surplus node accepted for a one-leaf tree")
	}
}
