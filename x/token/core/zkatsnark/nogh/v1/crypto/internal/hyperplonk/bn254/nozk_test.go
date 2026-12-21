// Copyright 2020-2026 Consensys Software Inc.
// Licensed under the Apache License, Version 2.0. See the LICENSE file for details.

package hyperplonk

import (
	"bytes"
	"testing"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

// Tests of the mode without zero knowledge (WithoutZeroKnowledge). It must
// stay sound; it only gives up hiding.

func newNoZKFixture(tb testing.TB, regime Regime) fixture {
	tb.Helper()

	return newFixtureFor(tb, regime, &chain{N: 100}, &chain{N: 100, X: 3, Out: chainValue(3, 100)}, WithoutZeroKnowledge())
}

func TestNoZKProveVerify(t *testing.T) {
	for _, regime := range []Regime{UniqueDecoding, Johnson} {
		f := newNoZKFixture(t, regime)
		if !f.vk.NoZK {
			t.Fatal("key does not record the mode")
		}
		proof, err := proveWires(f.pk, f.public, f.w)
		if err != nil {
			t.Fatal(err)
		}
		if err := Verify(proof, f.vk, f.public); err != nil {
			t.Fatalf("%v: %v", regime, err)
		}
		if len(proof.PIOP.Lin.Quotient) != 0 || len(proof.Opening.MaskValues) != 0 || len(proof.Opening.MaskOOD) != 0 {
			t.Fatal("proof carries zero-knowledge parts")
		}
		// the random rows and the fourth column are not filled
		for _, v := range f.w[3] {
			if !v.IsZero() {
				t.Fatal("fourth column is blinded")
			}
		}
	}
}

func TestNoZKCheaters(t *testing.T) {
	var one fr.Element
	one.SetOne()
	rejected := func(t *testing.T, f fixture, public fr.Vector) {
		t.Helper()
		proof, err := proveWires(f.pk, f.public, f.w)
		if err != nil {
			return // the prover's own PIOP check already fails
		}
		if err := Verify(proof, f.vk, public); err == nil {
			t.Fatal("accepted")
		}
	}
	t.Run("gate violated", func(t *testing.T) {
		f := newNoZKFixture(t, UniqueDecoding)
		f.w[2][f.vk.NbPublic].Add(&f.w[2][f.vk.NbPublic], &one)
		rejected(t, f, f.public)
	})
	t.Run("copy constraint broken", func(t *testing.T) {
		f := newNoZKFixture(t, UniqueDecoding)
		f.w[1][0].Add(&f.w[1][0], &one)
		rejected(t, f, f.public)
	})
	t.Run("another public input", func(t *testing.T) {
		f := newNoZKFixture(t, UniqueDecoding)
		other := append(fr.Vector(nil), f.public...)
		other[0].Add(&other[0], &one)
		rejected(t, f, other)
	})
}

func TestNoZKTamperedProofs(t *testing.T) {
	f := newNoZKFixture(t, UniqueDecoding)
	var one fr.Element
	one.SetOne()
	fresh := func() *Proof {
		p, err := proveWires(f.pk, f.public, f.w)
		if err != nil {
			t.Fatal(err)
		}

		return p
	}
	cases := map[string]func(p *Proof){
		"w commitment":         func(p *Proof) { p.PIOP.WCommit[0] ^= 1 },
		"gate sumcheck":        func(p *Proof) { p.PIOP.Gate[0][2].Add(&p.PIOP.Gate[0][2], &one) },
		"wire evaluation":      func(p *Proof) { p.PIOP.GateEvals[6].Add(&p.PIOP.GateEvals[6], &one) },
		"wiring sumcheck":      func(p *Proof) { r := p.PIOP.Layers[3].Rounds[0]; r[2].Add(&r[2], &one) },
		"wiring layer value":   func(p *Proof) { e := &p.PIOP.Layers[2].Vals[1]; e.Add(e, &one) },
		"wiring layer product": func(p *Proof) { e := &p.PIOP.Layers[2].Vals[4]; e.Add(e, &one) },
		"one product":          func(p *Proof) { p.PIOP.Roots[0].Add(&p.PIOP.Roots[0], &one) },
		"w at the wiring point": func(p *Proof) {
			p.PIOP.WAt.Add(&p.PIOP.WAt, &one)
		},
		"linearization added":    func(p *Proof) { p.PIOP.Lin.V.SetOne() },
		"mask values added":      func(p *Proof) { p.Opening.MaskValues = []fr.Element{one} },
		"mask root added":        func(p *Proof) { p.Opening.MaskRoot[0] = 1 },
		"opening final":          func(p *Proof) { p.Opening.Final[0].Add(&p.Opening.Final[0], &one) },
		"opening sumcheck":       func(p *Proof) { p.Opening.Initial[0][2].Add(&p.Opening.Initial[0][2], &one) },
		"opening leaf of tree 1": func(p *Proof) { l := p.Opening.Rounds[0].Opening.Queries[0].Leaves[1]; l[0].Add(&l[0], &one) },
		"opening node of tree 1": func(p *Proof) { p.Opening.Rounds[0].Opening.Nodes[1][0][0] ^= 1 },
		"value":                  func(p *Proof) { p.Values[3][0].Add(&p.Values[3][0], &one) },
	}
	for name, tamper := range cases {
		p := fresh()
		tamper(p)
		if err := Verify(p, f.vk, f.public); err == nil {
			t.Errorf("%s changed: accepted", name)
		}
	}
}

// A proof of one mode is rejected under the key of the other mode.
func TestNoZKSeparateFromZK(t *testing.T) {
	plain := newNoZKFixture(t, UniqueDecoding)
	zk := newFixtureFor(t, UniqueDecoding, &chain{N: 100}, &chain{N: 100, X: 3, Out: chainValue(3, 100)})
	if plain.vk.Digest == zk.vk.Digest {
		t.Fatal("both modes have the same key digest")
	}
	pp, err := proveWires(plain.pk, plain.public, plain.w)
	if err != nil {
		t.Fatal(err)
	}
	zp, err := proveWires(zk.pk, zk.public, zk.w)
	if err != nil {
		t.Fatal(err)
	}
	if Verify(pp, zk.vk, zk.public) == nil {
		t.Fatal("proof without zero knowledge accepted under a zero-knowledge key")
	}
	if Verify(zp, plain.vk, plain.public) == nil {
		t.Fatal("zero-knowledge proof accepted under a key without zero knowledge")
	}
}

func TestNoZKRoundTrip(t *testing.T) {
	f := newNoZKFixture(t, Johnson)
	var vkb, pkb, pb bytes.Buffer
	if _, err := f.vk.WriteTo(&vkb); err != nil {
		t.Fatal(err)
	}
	if _, err := f.pk.WriteTo(&pkb); err != nil {
		t.Fatal(err)
	}
	var vk VerifyingKey
	if _, err := vk.ReadFrom(bytes.NewReader(vkb.Bytes())); err != nil {
		t.Fatal(err)
	}
	if !vk.NoZK || vk.Regime != Johnson || vk.Digest != f.vk.Digest {
		t.Fatal("verifying key changed in the round trip")
	}
	var pk ProvingKey
	if _, err := pk.ReadFrom(bytes.NewReader(pkb.Bytes())); err != nil {
		t.Fatal(err)
	}
	proof, err := proveWires(&pk, f.public, f.w)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := proof.WriteTo(&pb); err != nil {
		t.Fatal(err)
	}
	var back Proof
	if _, err := back.ReadFrom(bytes.NewReader(pb.Bytes())); err != nil {
		t.Fatal(err)
	}
	if err := Verify(&back, &vk, f.public); err != nil {
		t.Fatal(err)
	}
	// an unknown regime value with the flag set is rejected
	raw := vkb.Bytes()
	bad := append([]byte(nil), raw...)
	bad[5+8+3] = 7 // low byte of the mode field (after magic, version, two u32)
	if _, err := vk.ReadFrom(bytes.NewReader(bad)); err == nil {
		t.Fatal("unknown regime accepted")
	}
}
