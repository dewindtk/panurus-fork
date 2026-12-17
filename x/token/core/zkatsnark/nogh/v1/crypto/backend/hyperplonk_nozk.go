/*
Copyright IBM Corp. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
*/

package backend

import (
	"github.com/consensys/gnark-crypto/ecc"
	fr_bn254 "github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
	cs_bn254 "github.com/consensys/gnark/constraint/bn254"
	"github.com/hyperledger-labs/fabric-smart-client/pkg/utils/errors"

	hyperplonk "github.com/LFDT-Panurus/panurus-labs/x/token/core/zkatsnark/nogh/v1/crypto/internal/hyperplonk/bn254"
)

const systemHyperPlonkNoZK = "hyperplonk-nozk"

// hyperPlonkNoZKBackend implements ProofSystemBackend for HyperPlonk with WHIR
// with the zero-knowledge layer switched off: it is hyperPlonkBackend with
// keys made by hyperplonk.Setup(…, hyperplonk.WithoutZeroKnowledge()), that is
// without the pad and the masking of the PIOP messages, the linearization,
// the random rows, the salted commitment and the mask of the opening. The
// mode is part of the key and of its digest: each backend rejects the keys
// of the other.
//
// NOT zero-knowledge: a proof reveals information about the witness, that is
// about the amounts, owners and blinding factors of the tokens. It exists to
// measure what the zero-knowledge layer costs, and must not be used to protect
// real tokens. Otherwise it behaves like hyperPlonkBackend: transparent,
// deterministic setup, bn254 and SparseR1CS only, WHIR in the
// unique-decoding regime.
type hyperPlonkNoZKBackend struct {
	curve ecc.ID
}

func newHyperPlonkNoZKBackend(curve ecc.ID) (*hyperPlonkNoZKBackend, error) {
	if curve != ecc.BN254 {
		return nil, errors.Errorf("backend: proof system %q supports only curve %s, got %s", systemHyperPlonkNoZK, ecc.BN254, curve)
	}

	return &hyperPlonkNoZKBackend{curve: curve}, nil
}

// sparseR1CS returns cs as the bn254 SparseR1CS hyperplonk requires.
func (b *hyperPlonkNoZKBackend) sparseR1CS(cs constraint.ConstraintSystem) (*cs_bn254.SparseR1CS, error) {
	// In gnark, cs_bn254.R1CS and cs_bn254.SparseR1CS are aliases of the same
	// Go type, so the type assertion alone cannot tell them apart: the system
	// kind must be checked too, or an R1CS would be fed to hyperplonk.Setup.
	spr, ok := cs.(*cs_bn254.SparseR1CS)
	if !ok || spr.Type != constraint.SystemSparseR1CS {
		return nil, errors.Errorf("hyperplonk-nozk backend: constraint system must be a bn254 SparseR1CS (scs builder), got %T", cs)
	}

	return spr, nil
}

// Setup implements ProofSystemBackend.Setup for HyperPlonk. It is
// deterministic and needs no trusted setup material.
func (b *hyperPlonkNoZKBackend) Setup(cs constraint.ConstraintSystem) ([]byte, []byte, error) {
	spr, err := b.sparseR1CS(cs)
	if err != nil {
		return nil, nil, err
	}

	pk, vk, err := hyperplonk.Setup(spr, hyperplonk.UniqueDecoding, hyperplonk.WithoutZeroKnowledge())
	if err != nil {
		return nil, nil, errors.Wrapf(err, "hyperplonk-nozk backend: setup failed")
	}

	pkBytes, err := serializeWriterTo(pk)
	if err != nil {
		return nil, nil, errors.Wrapf(err, "hyperplonk-nozk backend: proving key serialization")
	}

	vkBytes, err := serializeWriterTo(vk)
	if err != nil {
		return nil, nil, errors.Wrapf(err, "hyperplonk-nozk backend: verifying key serialization")
	}

	return pkBytes, vkBytes, nil
}

// NewProvingKey implements ProofSystemBackend.NewProvingKey for HyperPlonk.
// Decoding recomputes the derived key material and checks it against the
// embedded verifying key, so it is considerably more expensive than for the
// other systems: call it once per key.
func (b *hyperPlonkNoZKBackend) NewProvingKey(raw []byte) (*ProvingKey, error) {
	pk := &hyperplonk.ProvingKey{}
	if err := readFromExact(pk, raw); err != nil {
		return nil, errors.Wrapf(err, "hyperplonk-nozk backend: proving key deserialization")
	}
	if !pk.Vk.NoZK {
		return nil, errors.New("hyperplonk-nozk backend: proving key is a zero-knowledge (hyperplonk) key")
	}

	return &ProvingKey{system: systemHyperPlonkNoZK, curve: b.curve, key: pk}, nil
}

// NewVerifyingKey implements ProofSystemBackend.NewVerifyingKey for HyperPlonk.
func (b *hyperPlonkNoZKBackend) NewVerifyingKey(raw []byte) (*VerifyingKey, error) {
	vk := &hyperplonk.VerifyingKey{}
	if err := readFromExact(vk, raw); err != nil {
		return nil, errors.Wrapf(err, "hyperplonk-nozk backend: verifying key deserialization")
	}
	if !vk.NoZK {
		return nil, errors.New("hyperplonk-nozk backend: verifying key is a zero-knowledge (hyperplonk) key")
	}

	return &VerifyingKey{system: systemHyperPlonkNoZK, curve: b.curve, key: vk}, nil
}

// Prove implements ProofSystemBackend.Prove for HyperPlonk.
func (b *hyperPlonkNoZKBackend) Prove(cs constraint.ConstraintSystem, pk *ProvingKey, w witness.Witness) ([]byte, error) {
	spr, err := b.sparseR1CS(cs)
	if err != nil {
		return nil, err
	}
	key, err := b.provingKey(pk)
	if err != nil {
		return nil, err
	}

	proof, err := hyperplonk.Prove(spr, key, w)
	if err != nil {
		return nil, errors.Wrapf(err, "hyperplonk-nozk backend: prove failed")
	}

	return serializeWriterTo(proof)
}

// Verify implements ProofSystemBackend.Verify for HyperPlonk.
func (b *hyperPlonkNoZKBackend) Verify(vk *VerifyingKey, proofBytes []byte, publicWitness witness.Witness) error {
	key, err := b.verifyingKey(vk)
	if err != nil {
		return err
	}

	if publicWitness == nil {
		return errors.New("hyperplonk-nozk backend: public witness is nil")
	}
	public, ok := publicWitness.Vector().(fr_bn254.Vector)
	if !ok {
		return errors.Wrapf(witness.ErrInvalidWitness, "hyperplonk-nozk backend: public witness is not a bn254 vector, got %T", publicWitness.Vector())
	}

	proof := &hyperplonk.Proof{}
	if err := readFromExact(proof, proofBytes); err != nil {
		return errors.Wrapf(err, "hyperplonk-nozk backend: proof deserialization")
	}

	return hyperplonk.Verify(proof, key, public)
}

// provingKey validates that pk was produced for HyperPlonk and this backend's
// curve, and returns the underlying key.
func (b *hyperPlonkNoZKBackend) provingKey(pk *ProvingKey) (*hyperplonk.ProvingKey, error) {
	if pk == nil {
		return nil, errors.New("hyperplonk-nozk backend: proving key is nil")
	}
	if pk.system != systemHyperPlonkNoZK {
		return nil, errors.Errorf("hyperplonk-nozk backend: proving key is for proof system %q, not %q", pk.system, systemHyperPlonkNoZK)
	}
	if pk.curve != b.curve {
		return nil, errors.Errorf("hyperplonk-nozk backend: proving key is for curve %s, backend is for curve %s", pk.curve, b.curve)
	}
	key, ok := pk.key.(*hyperplonk.ProvingKey)
	if !ok {
		return nil, errors.Errorf("hyperplonk-nozk backend: proving key holds unexpected type %T", pk.key)
	}

	return key, nil
}

// verifyingKey is the VerifyingKey counterpart of provingKey.
func (b *hyperPlonkNoZKBackend) verifyingKey(vk *VerifyingKey) (*hyperplonk.VerifyingKey, error) {
	if vk == nil {
		return nil, errors.New("hyperplonk-nozk backend: verifying key is nil")
	}
	if vk.system != systemHyperPlonkNoZK {
		return nil, errors.Errorf("hyperplonk-nozk backend: verifying key is for proof system %q, not %q", vk.system, systemHyperPlonkNoZK)
	}
	if vk.curve != b.curve {
		return nil, errors.Errorf("hyperplonk-nozk backend: verifying key is for curve %s, backend is for curve %s", vk.curve, b.curve)
	}
	key, ok := vk.key.(*hyperplonk.VerifyingKey)
	if !ok {
		return nil, errors.Errorf("hyperplonk-nozk backend: verifying key holds unexpected type %T", vk.key)
	}

	return key, nil
}
