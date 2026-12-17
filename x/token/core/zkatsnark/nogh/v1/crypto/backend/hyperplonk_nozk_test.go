/*
Copyright IBM Corp. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
*/

package backend_test

import (
	"testing"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"github.com/consensys/gnark/frontend/cs/scs"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/LFDT-Panurus/panurus-labs/x/token/core/zkatsnark/nogh/v1/crypto/backend"
)

// newHyperPlonkNoZKFixture is newHyperPlonkFixture for hyperplonk-nozk.
func newHyperPlonkNoZKFixture(tb testing.TB) *hyperPlonkFixture {
	tb.Helper()

	b, err := backend.NewProofSystemBackend("hyperplonk-nozk", ecc.BN254)
	require.NoError(tb, err)
	cs, err := frontend.Compile(ecc.BN254.ScalarField(), scs.NewBuilder, &trivialCircuit{})
	require.NoError(tb, err)
	pkBytes, vkBytes, err := b.Setup(cs)
	require.NoError(tb, err)
	pk, err := b.NewProvingKey(pkBytes)
	require.NoError(tb, err)
	vk, err := b.NewVerifyingKey(vkBytes)
	require.NoError(tb, err)

	return &hyperPlonkFixture{b: b, cs: cs, pkBytes: pkBytes, vkBytes: vkBytes, pk: pk, vk: vk}
}

func TestNewProofSystemBackend_HyperPlonkNoZK_RejectsOtherCurves(t *testing.T) {
	_, err := backend.NewProofSystemBackend("hyperplonk-nozk", ecc.BLS12_381)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "supports only curve")
}

func TestHyperPlonkNoZK_SetupProveVerify(t *testing.T) {
	f := newHyperPlonkNoZKFixture(t)

	w, err := frontend.NewWitness(&trivialCircuit{X: 42, Y: 42}, ecc.BN254.ScalarField())
	require.NoError(t, err)
	proof, err := f.b.Prove(f.cs, f.pk, w)
	require.NoError(t, err)
	pubW, err := w.Public()
	require.NoError(t, err)
	require.NoError(t, f.b.Verify(f.vk, proof, pubW), "valid hyperplonk-nozk proof must verify")

	// bound to the public input
	wrong, err := frontend.NewWitness(&trivialCircuit{X: 1, Y: 43}, ecc.BN254.ScalarField())
	require.NoError(t, err)
	wrongPub, err := wrong.Public()
	require.NoError(t, err)
	require.Error(t, f.b.Verify(f.vk, proof, wrongPub))

	// tampered and truncated proofs are rejected
	for i := 0; i < len(proof); i += max(61, len(proof)/500) {
		bad := append([]byte(nil), proof...)
		bad[i] ^= 1
		require.Error(t, f.b.Verify(f.vk, bad, pubW), "tampered byte %d accepted", i)
	}
	require.Error(t, f.b.Verify(f.vk, proof[:len(proof)/2], pubW))

	// an unsatisfying witness does not yield a proof
	bad, err := frontend.NewWitness(&trivialCircuit{X: 1, Y: 2}, ecc.BN254.ScalarField())
	require.NoError(t, err)
	_, err = f.b.Prove(f.cs, f.pk, bad)
	require.Error(t, err)

	// R1CS is refused
	r1, err := frontend.Compile(ecc.BN254.ScalarField(), r1cs.NewBuilder, &trivialCircuit{})
	require.NoError(t, err)
	_, _, err = f.b.Setup(r1)
	require.Error(t, err)
}

// TestHyperPlonkNoZK_SeparateFromHyperPlonk checks that the variants with and
// without zero-knowledge never accept each other's keys or proofs, neither as
// decoded keys nor as bytes.
func TestHyperPlonkNoZK_SeparateFromHyperPlonk(t *testing.T) {
	zk := newHyperPlonkFixture(t)
	nozk := newHyperPlonkNoZKFixture(t)

	_, err := zk.b.NewProvingKey(nozk.pkBytes)
	require.Error(t, err)
	_, err = zk.b.NewVerifyingKey(nozk.vkBytes)
	require.Error(t, err)
	_, err = nozk.b.NewProvingKey(zk.pkBytes)
	require.Error(t, err)
	_, err = nozk.b.NewVerifyingKey(zk.vkBytes)
	require.Error(t, err)

	w, err := frontend.NewWitness(&trivialCircuit{X: 42, Y: 42}, ecc.BN254.ScalarField())
	require.NoError(t, err)
	pubW, err := w.Public()
	require.NoError(t, err)

	// decoded keys of one variant are refused by the other
	_, err = nozk.b.Prove(nozk.cs, zk.pk, w)
	require.Error(t, err)
	require.Error(t, nozk.b.Verify(zk.vk, nil, pubW))
	_, err = zk.b.Prove(zk.cs, nozk.pk, w)
	require.Error(t, err)
	require.Error(t, zk.b.Verify(nozk.vk, nil, pubW))

	// proofs of one variant do not verify under the other
	pZK, err := zk.b.Prove(zk.cs, zk.pk, w)
	require.NoError(t, err)
	pNoZK, err := nozk.b.Prove(nozk.cs, nozk.pk, w)
	require.NoError(t, err)
	require.Error(t, nozk.b.Verify(nozk.vk, pZK, pubW))
	require.Error(t, zk.b.Verify(zk.vk, pNoZK, pubW))
}
