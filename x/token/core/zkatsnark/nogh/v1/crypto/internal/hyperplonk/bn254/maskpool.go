// Copyright 2020-2026 Consensys Software Inc.
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0. See the LICENSE file for details.

package hyperplonk

import (
	"context"
	"crypto/sha256"
	"sync"

	"github.com/hyperledger-labs/fabric-smart-client/pkg/utils/errors"

	"github.com/LFDT-Panurus/panurus-labs/x/token/core/zkatsnark/nogh/v1/crypto/internal/hyperplonk/internal/whir"
)

// Mask pool (opt-in). The mask polynomial M of the opening (ZK-SECURITY.md,
// step 3b) is a uniform table committed with fresh salts; it depends on
// nothing else, so it can be sampled and committed before the proof it is
// used in. A proving key holds a pool of such committed masks. PrecomputeMasks
// and RefillMasks fill it, in idle time; proveWires takes one mask out of the
// pool and otherwise samples and commits one concurrently with the PIOP, as
// without a pool. The pool removes the commitment of M from the latency of a
// proof; it saves no work.
//
// Why zero knowledge is preserved. The argument of step 3b needs M and its
// salts to be uniform, independent of the witness, of the transcript and of
// every other mask, and used in one proof only. A pooled mask is drawn from
// the same source (internal/rnd) in the same way as a fresh one, before the
// witness and the transcript exist, so it is independent of both; the time
// at which it was drawn does not enter the argument. It is removed from the
// pool under a lock before it is used, so no two proofs, concurrent or not,
// receive the same mask, and it is never put back. A pooled mask is bound to
// the digest of the verifying key it was made for (which fixes the WHIR
// parameters); a mask whose digest differs from the key's at the time of use
// is discarded, never used. Proofs made with a pooled mask have the same
// format and distribution as proofs made without, and the verifier is
// unchanged.
//
// A mask in the pool is secret until it is used, like the witness: anyone
// who reads it from memory can remove the mask from the proof that uses it.
// Its memory is that of one salted commitment of μ+2 variables (table,
// codeword, salts and tree: about 13 MiB at 2^14 rows). The pool reads
// internal/rnd from the caller's goroutine, concurrently with proofs;
// crypto/rand allows that. Keys without zero knowledge have no mask and
// ignore the pool.

// ErrNoMaskPool is returned by the mask pool methods of a proving key that
// was not made by Setup or ReadFrom.
var ErrNoMaskPool = errors.New("hyperplonk: proving key has no mask pool (not made by Setup or ReadFrom)")

// maskPool is a set of committed masks, each for one proof.
type maskPool struct {
	mu    sync.Mutex
	masks []pooledMask
	taken chan struct{} // receives (without blocking) when a mask is taken
}

// pooledMask is a committed mask and the digest of the verifying key it was
// made for.
type pooledMask struct {
	digest [sha256.Size]byte
	c      *whir.Committed
}

func newMaskPool() *maskPool { return &maskPool{taken: make(chan struct{}, 1)} }

// PrecomputeMasks samples and commits n masks for the opening and adds them
// to the pool of pk; each is used by one proof made later with pk. It costs
// what the mask costs in n proofs and saves it from their latency. It does
// nothing for a key without zero knowledge. Safe to call concurrently with
// Prove and with the other mask pool methods.
func (pk *ProvingKey) PrecomputeMasks(n int) error {
	for range n {
		if err := pk.addMask(); err != nil {
			return err
		}
	}

	return nil
}

// RefillMasks keeps at least target masks in the pool of pk: it adds masks
// until there are target, waits until a proof takes one, and starts again.
// It returns ctx.Err() when ctx is done, or the first error in making a
// mask. Run it in its own goroutine during idle time; every mask it makes
// competes for the CPU with the proofs made meanwhile. It returns nil at
// once for a key without zero knowledge.
func (pk *ProvingKey) RefillMasks(ctx context.Context, target int) error {
	p := pk.masks
	if p == nil {
		return ErrNoMaskPool
	}
	if pk.Vk.NoZK {
		return nil
	}
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		if p.len() < target {
			if err := pk.addMask(); err != nil {
				return err
			}

			continue
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-p.taken:
		}
	}
}

// PooledMasks returns the number of masks in the pool of pk.
func (pk *ProvingKey) PooledMasks() int {
	if pk.masks == nil {
		return 0
	}

	return pk.masks.len()
}

// DiscardMasks empties the pool of pk.
func (pk *ProvingKey) DiscardMasks() {
	if p := pk.masks; p != nil {
		p.mu.Lock()
		clear(p.masks)
		p.masks = nil
		p.mu.Unlock()
	}
}

// addMask makes one mask for pk and adds it to the pool (nothing for a key
// without zero knowledge).
func (pk *ProvingKey) addMask() error {
	p := pk.masks
	if p == nil {
		return ErrNoMaskPool
	}
	vk := pk.Vk
	if vk.NoZK {
		return nil
	}
	digest := vk.Digest
	params, err := vk.params()
	if err != nil {
		return err
	}
	c, err := whir.CommitMask(params)
	if err != nil {
		return err
	}
	p.mu.Lock()
	p.masks = append(p.masks, pooledMask{digest, c})
	p.mu.Unlock()

	return nil
}

// takeMask removes a mask made for the current verifying key of pk from the
// pool and returns it, or nil if there is none. Masks made for another key
// are removed and dropped.
func (pk *ProvingKey) takeMask() *whir.Committed {
	p := pk.masks
	if p == nil {
		return nil
	}
	digest := pk.Vk.Digest
	var c *whir.Committed
	p.mu.Lock()
	removed := len(p.masks) > 0
	for c == nil && len(p.masks) > 0 {
		last := len(p.masks) - 1
		m := p.masks[last]
		p.masks[last] = pooledMask{}
		p.masks = p.masks[:last]
		if m.digest == digest {
			c = m.c
		}
	}
	p.mu.Unlock()
	if removed {
		select {
		case p.taken <- struct{}{}:
		default:
		}
	}

	return c
}

func (p *maskPool) len() int {
	p.mu.Lock()
	defer p.mu.Unlock()

	return len(p.masks)
}
