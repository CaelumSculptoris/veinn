import json
import os
import tempfile
import unittest
from base64 import b64decode
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.core import (
    decrypt_with_public_veinn,
    encrypt_with_public_veinn,
    read_ciphertext_with_iv,
    validate_timestamp,
)
from src.models import VeinnParams
from src.utils.encryption import (
    block_to_bytes,
    bytes_to_block,
    coupling_forward,
    coupling_inverse,
    decrypt_blocks_cbc,
    decrypt_blocks_cfb,
    decrypt_blocks_ctr,
    derive_u16,
    encrypt_blocks_cbc,
    encrypt_blocks_cfb,
    encrypt_blocks_ctr,
    inv_sbox_layer,
    key_from_seed,
    make_shuffle_indices,
    modinv,
    pad_iso7816,
    permute_forward,
    permute_inverse,
    ring_convolution,
    sbox_layer,
    shake,
    shuffle,
    unpad_iso7816,
    unshuffle,
    validate_params,
)
from src.utils.keygen import (
    decaps,
    encaps,
    generate_keypair,
    generate_kyber_keypair,
    sample_small_det,
    veinn_kem_decaps,
    veinn_kem_encaps,
    veinn_kem_keygen,
    veinn_pke_decrypt,
    veinn_pke_encrypt,
    veinn_pke_keygen,
)
from src.utils.keystore import create_keystore, retrieve_key_from_keystore, store_key_in_keystore
from src.utils.menu import options


def small_params():
    return VeinnParams(n=8, rounds=1, layers_per_round=2, shuffle_stride=3)


class TestUtilities(unittest.TestCase):
    def test_shake_is_sized_and_domain_separated(self):
        self.assertEqual(len(shake(17, b"a")), 17)
        self.assertNotEqual(shake(17, b"a", b"bc"), shake(17, b"ab", b"c"))

    def test_padding_round_trip_and_invalid_padding(self):
        for data in (b"", b"hello", b"\x80\x00"):
            padded = pad_iso7816(data, 8)
            self.assertEqual(len(padded) % 8, 0)
            self.assertEqual(unpad_iso7816(padded), data)
        with self.assertRaises(ValueError):
            unpad_iso7816(b"not padded")

    def test_block_conversion_for_16_bit_values(self):
        data = b"hello world"
        self.assertEqual(block_to_bytes(bytes_to_block(data, 8))[:len(data)], data)

    def test_shuffle_and_unshuffle(self):
        values = np.arange(8, dtype=np.int64)
        indices = make_shuffle_indices(8, 3)
        self.assertTrue(np.array_equal(unshuffle(shuffle(values, indices), indices), values))
        with self.assertRaises(ValueError):
            make_shuffle_indices(8, 2)

    def test_modinv_and_sbox(self):
        self.assertEqual((7 * modinv(7, 97)) % 97, 1)
        values = np.array([0, 1, 2, 7, 96], dtype=np.int64)
        self.assertTrue(np.array_equal(inv_sbox_layer(sbox_layer(values, 97), 97), values))

    def test_timestamp_window(self):
        with patch("src.core.time.time", return_value=100.0):
            self.assertTrue(validate_timestamp(95.0, 5))
            self.assertFalse(validate_timestamp(94.9, 5))


class TestTransforms(unittest.TestCase):
    def test_naive_ring_convolution_known_result(self):
        a = np.array([1, 2, 3, 4], dtype=np.int64)
        b = np.array([5, 6, 7, 8], dtype=np.int64)
        expected = np.array([5 - 61, 16 - 52, 34 - 32, 60], dtype=np.int64) % 97
        self.assertTrue(np.array_equal(ring_convolution(a, b, 97, "naive"), expected))

    def test_ntt_matches_naive_ring_convolution(self):
        rng = np.random.default_rng(4)
        a = rng.integers(0, 97, 8, dtype=np.int64)
        b = rng.integers(0, 97, 8, dtype=np.int64)
        self.assertTrue(np.array_equal(
            ring_convolution(a, b, 97, "ntt"),
            ring_convolution(a, b, 97, "naive"),
        ))

    def test_coupling_and_permutation_inverse(self):
        vp = small_params()
        key = key_from_seed(b"test", vp)
        values = np.arange(vp.n, dtype=np.int64)
        cp = key.rounds[0].cpls[0]
        transformed = coupling_forward(values, cp, vp, 0)
        self.assertTrue(np.array_equal(coupling_inverse(transformed, cp, vp, 0), values))
        encrypted = permute_forward(values, key)
        self.assertTrue(np.array_equal(permute_inverse(encrypted, key), values))


class TestBlockModes(unittest.TestCase):
    def setUp(self):
        self.vp = small_params()
        self.key = key_from_seed(b"mode test", self.vp)
        self.blocks = [np.arange(8, dtype=np.int64), np.arange(8, 16, dtype=np.int64)]
        self.iv = b"0123456789abcdef"

    def test_cbc_round_trip(self):
        encrypted = encrypt_blocks_cbc(self.blocks, self.key, self.iv, self.vp)
        decrypted = decrypt_blocks_cbc(encrypted, self.key, self.iv, self.vp)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(self.blocks, decrypted)))

    def test_ctr_round_trip(self):
        encrypted = encrypt_blocks_ctr(self.blocks, self.key, self.iv, self.vp)
        decrypted = decrypt_blocks_ctr(encrypted, self.key, self.iv, self.vp)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(self.blocks, decrypted)))

    def test_cfb_round_trip(self):
        encrypted = encrypt_blocks_cfb(self.blocks, self.key, self.iv, self.vp)
        decrypted = decrypt_blocks_cfb(encrypted, self.key, self.iv, self.vp)
        self.assertTrue(all(np.array_equal(a, b) for a, b in zip(self.blocks, decrypted)))


class TestUserParams(unittest.TestCase):
    """The cipher must round-trip for every parameter set validate_params accepts."""

    MODES = {
        "cbc": (encrypt_blocks_cbc, decrypt_blocks_cbc),
        "ctr": (encrypt_blocks_ctr, decrypt_blocks_ctr),
        "cfb": (encrypt_blocks_cfb, decrypt_blocks_cfb),
    }
    PARAMS = [
        dict(n=8, q=2**31 - 1),              # q != 1 mod 2n
        dict(n=16, q=1049089),               # NTT for the halves only, not the PRF ring
        dict(n=16, q=65537),                 # smallest usable prime
        dict(n=8, q=3037000493),             # largest prime with q^2 < 2^63
        dict(n=8, rounds=256, layers_per_round=1),  # deepest allowed
        dict(n=8, rounds=2, layers_per_round=1),    # shallowest allowed
        dict(n=32, shuffle_stride=7, rounds=3),
    ]

    @staticmethod
    def params(**overrides):
        values = dict(n=8, rounds=2, layers_per_round=2, shuffle_stride=3)
        values.update(overrides)
        return VeinnParams(**values)

    def test_permutation_round_trip_stays_in_field(self):
        rng = np.random.default_rng(0)
        for overrides in self.PARAMS:
            with self.subTest(**overrides):
                vp = self.params(**overrides)
                key = key_from_seed(b"seed", vp)
                x = rng.integers(0, 2**16, vp.n, dtype=np.int64)
                y = permute_forward(x, key)
                self.assertTrue(np.all((y >= 0) & (y < vp.q)))
                self.assertTrue(np.array_equal(permute_inverse(y, key), x))

    def test_scale_inverses_use_the_key_modulus(self):
        vp = self.params(q=1049089)
        for round_params in key_from_seed(b"seed", vp).rounds:
            self.assertTrue(np.all(round_params.ring_scale * round_params.ring_scale_inv % vp.q == 1))

    def test_stream_modes_survive_keystream_near_q(self):
        # With XOR, 1 ^ 65536 == 65537 reduces to 0 mod 65537 and the word is lost.
        vp = self.params(q=65537, rounds=1, layers_per_round=2)
        key = key_from_seed(b"seed", vp)
        block = np.ones(vp.n, dtype=np.int64)
        keystream = np.full(vp.n, vp.q - 1, dtype=np.int64)
        for name in ("ctr", "cfb"):
            encrypt, decrypt = self.MODES[name]
            with self.subTest(mode=name), patch("src.utils.encryption.permute_forward", return_value=keystream):
                decrypted = decrypt(encrypt([block], key, bytes(16), vp), key, bytes(16), vp)
                self.assertTrue(np.array_equal(decrypted[0], block))

    def test_modes_round_trip_for_custom_q(self):
        rng = np.random.default_rng(3)
        for overrides in self.PARAMS:
            vp = self.params(**overrides)
            key = key_from_seed(b"seed", vp)
            blocks = [rng.integers(0, 2**16, vp.n, dtype=np.int64) for _ in range(3)]
            for name, (encrypt, decrypt) in self.MODES.items():
                with self.subTest(mode=name, **overrides):
                    decrypted = decrypt(encrypt(blocks, key, bytes(16), vp), key, bytes(16), vp)
                    self.assertTrue(all(np.array_equal(x, y) for x, y in zip(blocks, decrypted)))

    def test_ctr_keystream_differs_per_block_for_small_n(self):
        vp = self.params()
        key = key_from_seed(b"seed", vp)
        zero = np.zeros(vp.n, dtype=np.int64)
        first, second = encrypt_blocks_ctr([zero, zero], key, bytes(16), vp)
        self.assertFalse(np.array_equal(first, second))

    def _file_round_trip(self, vp, mode, file_type):
        message = "h\u00e9llo w\u00f6rld " * 10
        previous_directory = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                with patch("builtins.print"):
                    path = encrypt_with_public_veinn("seed", file_type, message=message, vp=vp, out_file="c", mode=mode)
                    return message, decrypt_with_public_veinn("seed", file_type, path, 3600)["text"]
            finally:
                os.chdir(previous_directory)

    def test_file_pipeline_recovers_custom_q_from_metadata(self):
        for overrides in (dict(n=8, q=269221889), dict(n=16, q=469762049), dict(n=16, q=3036413953)):
            for mode, file_type in (("tweak", "bin"), ("cbc", "json"), ("ctr", "bin"), ("cfb", "json"), ("ecb", "bin")):
                with self.subTest(mode=mode, **overrides):
                    message, recovered = self._file_round_trip(self.params(**overrides), mode, file_type)
                    self.assertEqual(recovered, message)

    def test_hmac_covers_high_bits_of_ciphertext_words(self):
        vp = self.params(q=469762049)
        previous_directory = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                with patch("builtins.print"):
                    path = encrypt_with_public_veinn("seed", "json", message="secret", vp=vp, out_file="c", mode="cbc")
                    _, _, blocks, *_ = read_ciphertext_with_iv(path, "json")
                    blocks[0][0] ^= 1 << 15
                    with open(path, "w") as file:
                        json.dump({"encrypted": [block.tolist() for block in blocks]}, file)
                    with self.assertRaisesRegex(ValueError, "HMAC"):
                        decrypt_with_public_veinn("seed", "json", path, 3600)
            finally:
                os.chdir(previous_directory)

    def test_invalid_params_are_rejected(self):
        for overrides in (
            dict(q=97),                  # cannot hold 16-bit words
            dict(q=65536),               # composite
            dict(q=2**31),               # composite
            dict(q=3037000507),          # q^2 overflows int64
            dict(n=7, shuffle_stride=3), # not a power of two, unequal halves
            dict(n=12, shuffle_stride=5),# x^12 + 1 is not cyclotomic
            dict(use_lwe=False),         # Ring-LWE is mandatory
            dict(n=0),
            dict(rounds=0),
            dict(rounds=1, layers_per_round=1),  # only two Feistel steps
            dict(layers_per_round=0),
        ):
            with self.subTest(**overrides), self.assertRaises(ValueError):
                validate_params(self.params(**overrides))
        with self.assertRaises(ValueError):
            key_from_seed(b"seed", self.params(q=97))


class TestDerivation(unittest.TestCase):
    def test_ntt_falls_back_when_q_has_no_root_of_unity(self):
        rng = np.random.default_rng(1)
        for q, n in ((2**31 - 1, 8), (1049089, 512)):
            with self.subTest(q=q, n=n):
                a = rng.integers(0, q, n, dtype=np.int64)
                b = rng.integers(0, q, n, dtype=np.int64)
                self.assertTrue(np.array_equal(ring_convolution(a, b, q, "ntt"), ring_convolution(a, b, q, "naive")))

    def test_ring_requires_cyclotomic_dimension(self):
        values = np.arange(6, dtype=np.int64)
        for method in ("ntt", "naive"):
            with self.subTest(method=method), self.assertRaises(ValueError):
                ring_convolution(values, values, 2013265921, method)

    def test_lwe_prf_output_is_not_masked_down(self):
        # "& (q - 1)" left only 16 distinct values for the default q.
        vp = VeinnParams(n=16, rounds=1, layers_per_round=2, shuffle_stride=3)
        values = np.concatenate([derive_u16(16, vp, bytes([i])) for i in range(16)])
        self.assertGreater(len(set(values.tolist())), 200)

    def test_small_samples_are_centered(self):
        vp = VeinnParams(n=16, q=1049089)
        samples = sample_small_det(4096, vp, b"seed", b"tag")
        centered = (samples + 4) % vp.q - 4
        self.assertEqual(set(centered.tolist()), set(range(-4, 5)))

    def test_long_chunks_can_be_hashed(self):
        self.assertEqual(len(shake(8, b"x" * 70000)), 8)


class TestVeinnKem(unittest.TestCase):
    PARAMS = [
        dict(n=32),
        dict(n=64, q=1049089),
        dict(n=32, q=65537),
        dict(n=32, q=2**31 - 1),
    ]

    @staticmethod
    def params(**overrides):
        values = dict(rounds=1, layers_per_round=2, shuffle_stride=3)
        values.update(overrides)
        return VeinnParams(**values)

    def test_pke_round_trip(self):
        for overrides in self.PARAMS:
            with self.subTest(**overrides):
                vp = self.params(**overrides)
                public_key, secret_key = veinn_pke_keygen(vp)
                ciphertext = veinn_pke_encrypt(public_key, b"m" * 32, vp, b"r" * 32)
                self.assertEqual(veinn_pke_decrypt(secret_key, ciphertext, vp), b"m" * 32)

    def test_public_key_is_a_ring_lwe_sample(self):
        for overrides in self.PARAMS:
            with self.subTest(**overrides):
                vp = self.params(**overrides)
                public_key, secret_key = veinn_pke_keygen(vp)
                a, b, s = (np.array(v, dtype=np.int64) for v in (public_key["a"], public_key["b"], secret_key["s"]))
                self.assertGreater(a.max(), 2**15)  # a spans Z_q rather than a small range
                error = (b - ring_convolution(a, s, vp.q) + 4) % vp.q - 4
                self.assertTrue(np.all(np.abs(error) <= 4))
                self.assertTrue(np.all(np.abs((s + 4) % vp.q - 4) <= 4))

    def test_message_pad_is_not_small(self):
        # inn_seed is public, so anyone can compute y for a guessed message. c2 - y must
        # not reveal a guess by landing in the small mask range [-4, 4].
        vp = self.params(n=32)
        public_key, _ = veinn_pke_keygen(vp)
        ciphertext = veinn_pke_encrypt(public_key, b"m" * 32, vp, b"r" * 32)
        inner_key = key_from_seed(b64decode(public_key["inn_seed"]), vp)
        y = permute_forward(bytes_to_block(pad_iso7816(b"m" * 32, 2 * vp.n), vp.n), inner_key)
        difference = (np.array(ciphertext["c2"], dtype=np.int64) - y + 4) % vp.q - 4
        self.assertFalse(np.all(np.abs(difference) <= 4))

    def test_kem_round_trip_and_implicit_rejection(self):
        for overrides in self.PARAMS:
            with self.subTest(**overrides):
                vp = self.params(**overrides)
                public_key, secret_key = veinn_kem_keygen(vp)
                ciphertext, shared_key = veinn_kem_encaps(public_key, vp)
                self.assertEqual(veinn_kem_decaps(secret_key, ciphertext, vp), shared_key)
                ciphertext["c2"][0] = (ciphertext["c2"][0] + 1) % vp.q
                self.assertNotEqual(veinn_kem_decaps(secret_key, ciphertext, vp), shared_key)

    def test_message_larger_than_block_is_rejected(self):
        vp = self.params(n=8)
        public_key, _ = veinn_pke_keygen(vp)
        with self.assertRaises(ValueError):
            veinn_pke_encrypt(public_key, b"m" * 32, vp, b"r" * 32)


class TestKyber(unittest.TestCase):
    def test_standard_ml_kem_round_trip(self):
        keypair = generate_kyber_keypair()
        from kyber_py.ml_kem import ML_KEM_768
        shared_key, ciphertext = ML_KEM_768.encaps(bytes(keypair["ek"]))
        recovered = ML_KEM_768.decaps(bytes(keypair["dk"]), ciphertext)
        self.assertEqual(shared_key, recovered)

    def test_project_kem_wrapper_round_trip(self):
        keypair = generate_keypair()
        shared_key, ciphertext = encaps(bytes(keypair["ek"]))
        self.assertEqual(shared_key, decaps(bytes(keypair["dk"]), ciphertext))


class TestKeystoreAndSerialization(unittest.TestCase):
    def test_keystore_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "keystore.json")
            create_keystore("passphrase", path)
            store_key_in_keystore("passphrase", "key", {"value": "secret"}, path)
            self.assertEqual(retrieve_key_from_keystore("passphrase", "key", path), {"value": "secret"})
            with self.assertRaises(ValueError):
                retrieve_key_from_keystore("wrong", "key", path)

    def test_json_ciphertext_serialization_shape(self):
        from src.core import read_ciphertext_with_iv, write_ciphertext_with_iv

        with tempfile.TemporaryDirectory() as directory:
            path = "cipher.json"
            blocks = [np.arange(8, dtype=np.int64)]
            metadata = {"n": 8, "chaining_mode": "ecb"}
            previous_directory = os.getcwd()
            os.chdir(directory)
            try:
                write_ciphertext_with_iv(path, "json", blocks, metadata, b"seed", "tag", b"iv", 100.0)
                loaded_metadata, seed, loaded_blocks, tag, iv, timestamp, nonce = read_ciphertext_with_iv(path, "json")
            finally:
                os.chdir(previous_directory)
            self.assertEqual(loaded_metadata, metadata)
            self.assertEqual(seed, b"seed")
            self.assertTrue(np.array_equal(loaded_blocks[0], blocks[0]))
            self.assertEqual((tag, iv, timestamp, nonce), ("tag", b"iv", 100.0, None))


class TestMenu(unittest.TestCase):
    def test_options_parses_values(self):
        answers = ["8", "2", "3", "5", "", "97"]
        with patch("builtins.input", side_effect=answers):
            self.assertEqual(options(), (8, 2, 3, 5, None, 97))


if __name__ == "__main__":
    unittest.main()
