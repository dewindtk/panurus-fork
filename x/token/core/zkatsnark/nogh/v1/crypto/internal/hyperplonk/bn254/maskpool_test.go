// Copyright 2020-2026 Consensys Software Inc.
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0. See the LICENSE file for details.

package hyperplonk

import (
	"bytes"
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/LFDT-Panurus/panurus-labs/x/token/core/zkatsnark/nogh/v1/crypto/internal/hyperplonk/internal/whir"
)

// pooledRoots returns the roots of the masks in the pool of pk.
func pooledRoots(pk *ProvingKey) map[whir.Digest]bool {
	pk.masks.mu.Lock()
	defer pk.masks.mu.Unlock()
	roots := make(map[whir.Digest]bool)
	for _, m := range pk.masks.masks {
		roots[m.c.Root] = true
	}

	return roots
}

func proveAndVerify(tb testing.TB, f fixture) *Proof {
	tb.Helper()
	proof, err := proveWires(f.pk, f.public, f.w)
	if err != nil {
		tb.Fatal(err)
	}
	if err := Verify(proof, f.vk, f.public); err != nil {
		tb.Fatal(err)
	}

	return proof
}

// A pooled mask is used by exactly one proof; when the pool is empty the
// prover makes a fresh mask.
func TestMaskPoolSingleUse(t *testing.T) {
	f := newFixture(t, UniqueDecoding)
	if err := f.pk.PrecomputeMasks(1); err != nil {
		t.Fatal(err)
	}
	pooled := pooledRoots(f.pk)
	if f.pk.PooledMasks() != 1 || len(pooled) != 1 {
		t.Fatal("pool does not hold one mask")
	}
	first := proveAndVerify(t, f)
	if !pooled[first.Opening.MaskRoot] {
		t.Fatal("the first proof did not use the pooled mask")
	}
	if f.pk.PooledMasks() != 0 {
		t.Fatal("the mask was not removed from the pool")
	}
	second := proveAndVerify(t, f)
	if second.Opening.MaskRoot == first.Opening.MaskRoot {
		t.Fatal("two proofs share a mask")
	}
}

// Proofs made concurrently with one key and one pool verify, use every
// pooled mask once, and never share a mask.
func TestMaskPoolConcurrent(t *testing.T) {
	f := newFixture(t, UniqueDecoding)
	const pooled, proofs = 4, 8
	if err := f.pk.PrecomputeMasks(pooled); err != nil {
		t.Fatal(err)
	}
	inPool := pooledRoots(f.pk)
	ctx, cancel := context.WithCancel(context.Background())
	refill := make(chan error, 1)
	go func() { refill <- f.pk.RefillMasks(ctx, 2) }()

	roots := make([]whir.Digest, proofs)
	errs := make([]error, proofs)
	var wg sync.WaitGroup
	for i := range proofs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			proof, err := proveWires(f.pk, f.public, f.w)
			if err == nil {
				err = Verify(proof, f.vk, f.public)
			}
			if err == nil {
				roots[i] = proof.Opening.MaskRoot
			}
			errs[i] = err
		}()
	}
	wg.Wait()
	cancel()
	if err := <-refill; !errors.Is(err, context.Canceled) {
		t.Fatalf("RefillMasks returned %v", err)
	}
	seen := make(map[whir.Digest]bool)
	for i, err := range errs {
		if err != nil {
			t.Fatal(err)
		}
		if seen[roots[i]] {
			t.Fatal("two proofs share a mask")
		}
		seen[roots[i]] = true
	}
	for r := range inPool {
		if !seen[r] {
			t.Fatal("a precomputed mask was not used although proofs outnumber the pool")
		}
	}
}

// RefillMasks keeps the pool at its target.
func TestMaskPoolRefill(t *testing.T) {
	f := newFixture(t, UniqueDecoding)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	refill := make(chan error, 1)
	go func() { refill <- f.pk.RefillMasks(ctx, 2) }()
	waitFor := func(n int) {
		t.Helper()
		for deadline := time.Now().Add(30 * time.Second); f.pk.PooledMasks() != n; {
			if time.Now().After(deadline) {
				t.Fatalf("pool holds %d masks, want %d", f.pk.PooledMasks(), n)
			}
			time.Sleep(time.Millisecond)
		}
	}
	waitFor(2)
	pooled := pooledRoots(f.pk)
	if p := proveAndVerify(t, f); !pooled[p.Opening.MaskRoot] {
		t.Fatal("the proof did not use a pooled mask")
	}
	waitFor(2)
	cancel()
	if err := <-refill; !errors.Is(err, context.Canceled) {
		t.Fatalf("RefillMasks returned %v", err)
	}
	f.pk.DiscardMasks()
	if f.pk.PooledMasks() != 0 {
		t.Fatal("DiscardMasks left masks")
	}
}

// A mask made for another key is never used: it is dropped and the prover
// makes a fresh one.
func TestMaskPoolOtherKey(t *testing.T) {
	f := newFixture(t, UniqueDecoding)
	other := newFixture(t, Johnson) // other digest and other parameters
	same := newFixture(t, UniqueDecoding)
	if same.vk.Digest != f.vk.Digest {
		t.Fatal("setup is not deterministic")
	}
	same.vk.Digest[0] ^= 1 // a key with the same parameters and another digest
	for _, src := range []fixture{other, same} {
		if err := src.pk.PrecomputeMasks(1); err != nil {
			t.Fatal(err)
		}
		foreign := pooledRoots(src.pk)
		f.pk.masks.masks = append(f.pk.masks.masks, src.pk.masks.masks...)
		p := proveAndVerify(t, f)
		if foreign[p.Opening.MaskRoot] {
			t.Fatal("the proof used a mask made for another key")
		}
		if f.pk.PooledMasks() != 0 {
			t.Fatal("the foreign mask stayed in the pool")
		}
	}
}

// Keys without zero knowledge have no mask: the pool stays empty.
func TestMaskPoolNoZK(t *testing.T) {
	f := newNoZKFixture(t, UniqueDecoding)
	if err := f.pk.PrecomputeMasks(2); err != nil {
		t.Fatal(err)
	}
	if err := f.pk.RefillMasks(context.Background(), 2); err != nil {
		t.Fatal(err)
	}
	if f.pk.PooledMasks() != 0 {
		t.Fatal("a key without zero knowledge pooled masks")
	}
	proveAndVerify(t, f)
}

// A key read with ReadFrom has a pool; a key not made by Setup or ReadFrom
// reports that it has none.
func TestMaskPoolKeyFromReader(t *testing.T) {
	f := newFixture(t, UniqueDecoding)
	var buf bytes.Buffer
	if _, err := f.pk.WriteTo(&buf); err != nil {
		t.Fatal(err)
	}
	var pk ProvingKey
	if err := pk.PrecomputeMasks(1); !errors.Is(err, ErrNoMaskPool) {
		t.Fatalf("got %v, want ErrNoMaskPool", err)
	}
	if _, err := pk.ReadFrom(bytes.NewReader(buf.Bytes())); err != nil {
		t.Fatal(err)
	}
	if err := pk.PrecomputeMasks(1); err != nil {
		t.Fatal(err)
	}
	f.pk = &pk
	pooled := pooledRoots(f.pk)
	if p := proveAndVerify(t, f); !pooled[p.Opening.MaskRoot] {
		t.Fatal("the proof did not use the pooled mask")
	}
}
