"""Tests for the lattice cipher, its file format, and the security estimator."""
import contextlib
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from src.core import decrypt_with_priv, decrypt_with_public_veinn, encrypt_with_pub, encrypt_with_public_veinn
from src.models import CHAINING_MODES, DEFAULT_MODE, FILE_TYPES, VeinnParams
from src.utils.encryption import ring_convolution
from src.utils.keygen import generate_keypair, public_key_file
from src.utils.lattice import (
    LATTICE_P, MIN_LATTICE_Q, MIN_SCRYPT_LOG_N, blocks_to_bytes, bytes_to_blocks, decipher, decrypt_blocks, decrypt_sector, derive_subkeys, encipher,
    encrypt_blocks, encrypt_sector, intt, lattice_key, new_kdf_params, ntt, round_function, round_to_p, stretch_seed, uniform_ring_element,
    validate_lattice_params,
)
from src.utils.security_estimate import estimate_round_function, primal_beta

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "format1"
KEY = b"k" * 32
SMALL = VeinnParams(n=64, rounds=2, layers_per_round=2)
SECTOR = VeinnParams()
VALID_QS = (269221889, 469762049, 998244353, 1811939329, 2013265921, 3036413953)


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


class WorkspaceTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(directory.name)


class TestRingArithmetic(unittest.TestCase):
    def test_ntt_matches_exact_multiplication(self):
        rng = np.random.default_rng(1)
        for q in VALID_QS:
            for h in (4, 16, 128, 1024):
                with self.subTest(q=q, h=h):
                    a, b = rng.integers(0, q, h, dtype=np.int64), rng.integers(0, q, h, dtype=np.int64)
                    self.assertEqual(intt((ntt(a, q) * ntt(b, q)) % q, q).tolist(), ring_convolution(a, b, q, "naive").tolist())

    def test_multiplication_is_negacyclic(self):
        q = VeinnParams.q
        x_to_h_minus_1 = np.zeros(8, dtype=np.int64)
        x_to_h_minus_1[7] = 1
        x = np.zeros(8, dtype=np.int64)
        x[1] = 1
        # x^7 * x = x^8 = -1 in Z_q[X]/(X^8 + 1)
        self.assertEqual(intt((ntt(x_to_h_minus_1, q) * ntt(x, q)) % q, q).tolist(), [q - 1] + [0] * 7)

    def test_largest_q_does_not_overflow(self):
        q = VALID_QS[-1]
        worst = np.full(1024, q - 1, dtype=np.int64)
        self.assertEqual(intt((ntt(worst, q) * ntt(worst, q)) % q, q).tolist(), ring_convolution(worst, worst, q, "naive").tolist())

    def test_rounding_is_exactly_uniform_on_accepted_values(self):
        for q in (269221889, VeinnParams.q):
            k = (q - 1) // LATTICE_P
            self.assertEqual(k * LATTICE_P + 1, q)
            # Every bucket is exactly the k values starting at a multiple of k
            for bucket in (0, 1, 12345, LATTICE_P - 1):
                values = np.array([bucket * k, bucket * k + k - 1], dtype=np.int64)
                self.assertEqual(round_to_p(values, q).tolist(), [bucket, bucket])
            self.assertEqual(round_to_p(np.array([k * LATTICE_P - 1], dtype=np.int64), q).tolist(), [LATTICE_P - 1])
            self.assertIsNone(round_to_p(np.array([0, q - 1], dtype=np.int64), q))

    def test_sampling_is_exactly_uniform_by_rejection(self):
        q = 3036413953  # Rejects about 30% of 32-bit words, the most of any allowed q
        values = uniform_ring_element(5000, q, b"sample")
        self.assertEqual(values.size, 5000)
        self.assertTrue(((values >= 0) & (values < q)).all())
        self.assertEqual(uniform_ring_element(10, q, b"sample").tolist(), values[:10].tolist())
        low_q = 2**28 + 2**16 + 1  # Not prime, but sampling only needs the bound
        self.assertLess(uniform_ring_element(1000, low_q, b"x").max(), low_q)


class TestRoundFunctionIsRingLwr(unittest.TestCase):
    def test_output_is_exactly_a_rounded_ring_product(self):
        """The whole point of the design: nothing hashes the sample, so hardness is Ring-LWR's."""
        vp = VeinnParams(n=64, rounds=1, layers_per_round=2)
        key = lattice_key(KEY, vp)
        x = np.arange(32, dtype=np.uint16)
        for position in ((0, 0, 0), (0, 1, 1)):
            r, l, side = position
            secret = intt(key.secrets[r][l][side], vp.q)
            a = uniform_ring_element(32, vp.q, b"VEINN2-a", b"%d|%d|%d" % position, bytes(8), b"tweak", x.astype("<u2").tobytes())
            product = ring_convolution(a, secret, vp.q, "naive")
            expected = product // ((vp.q - 1) // LATTICE_P)
            self.assertEqual(round_function(key, position, b"tweak", x).tolist(), expected.tolist())

    def test_rejected_sample_retries_with_a_new_public_part(self):
        vp = VeinnParams(n=64, rounds=1, layers_per_round=2)
        key = lattice_key(KEY, vp)
        x = np.arange(32, dtype=np.uint16)
        real_intt = intt
        results = []

        def reject_first(values, q):
            product = real_intt(values, q)
            results.append(product)
            if len(results) == 1:
                product = product.copy()
                product[5] = q - 1
            return product

        with mock.patch("src.utils.lattice.intt", reject_first):
            output = round_function(key, (0, 0, 0), b"t", x)
        self.assertEqual(len(results), 2)
        self.assertFalse(np.array_equal(results[0], results[1]))
        self.assertEqual(output.tolist(), (results[1] // ((vp.q - 1) // LATTICE_P)).tolist())

    def test_secrets_are_uniform_and_distinct(self):
        key = lattice_key(KEY, VeinnParams(n=2048, rounds=2, layers_per_round=2))
        flat = [side for layers in key.secrets for layer in layers for side in layer]
        self.assertEqual(len(flat), 8)
        self.assertEqual(len({element.tobytes() for element in flat}), 8)
        secret = intt(flat[0], key.params.q)
        self.assertAlmostEqual(float(secret.mean()) / key.params.q, 0.5, delta=0.05)

    def test_public_part_depends_on_input_and_tweak_not_key(self):
        q = VeinnParams.q
        base = uniform_ring_element(16, q, b"a", b"x")
        self.assertFalse(np.array_equal(base, uniform_ring_element(16, q, b"a", b"y")))
        self.assertEqual(base.tolist(), uniform_ring_element(16, q, b"a", b"x").tolist())


class TestCipher(unittest.TestCase):
    def test_inverts_for_every_shape_of_parameters(self):
        rng = np.random.default_rng(2)
        for vp in (
            VeinnParams(n=8, rounds=2, layers_per_round=1, shuffle_stride=3),
            VeinnParams(n=8, rounds=1, layers_per_round=2, shuffle_stride=3),
            VeinnParams(n=16, rounds=3, layers_per_round=2, shuffle_stride=7),
            VeinnParams(n=64, rounds=2, layers_per_round=2, shuffle_stride=63),
            VeinnParams(n=256, rounds=1, layers_per_round=3, q=3036413953),
            VeinnParams(),
            VeinnParams(n=8192, rounds=1, layers_per_round=2),
        ):
            with self.subTest(vp=vp):
                key = lattice_key(KEY, vp)
                for block in (rng.integers(0, 2**16, vp.n, dtype=np.uint16), np.zeros(vp.n, dtype=np.uint16), np.full(vp.n, 0xFFFF, dtype=np.uint16)):
                    encrypted = encipher(block, key, b"t")
                    self.assertEqual(encrypted.dtype, np.uint16)
                    self.assertEqual(encrypted.shape, (vp.n,))
                    self.assertFalse(np.array_equal(encrypted, block))
                    self.assertEqual(decipher(encrypted, key, b"t").tolist(), block.tolist())

    def test_wrong_key_or_tweak_does_not_invert(self):
        block = np.arange(64, dtype=np.uint16)
        key = lattice_key(KEY, SMALL)
        encrypted = encipher(block, key, b"a")
        self.assertFalse(np.array_equal(decipher(encrypted, key, b"b"), block))
        self.assertFalse(np.array_equal(decipher(encrypted, lattice_key(b"j" * 32, SMALL), b"a"), block))

    def test_any_changed_word_reaches_the_whole_block(self):
        key = lattice_key(KEY, SECTOR)
        block = np.frombuffer(bytes(4096), dtype=np.uint16).copy()
        base = encipher(block, key)
        for position in (0, 1023, 1024, 2047):
            changed = block.copy()
            changed[position] ^= 1
            self.assertGreater((encipher(changed, key) != base).mean(), 0.99, position)
            ciphertext = base.copy()
            ciphertext[position] ^= 1
            self.assertGreater((decipher(ciphertext, key) != block).mean(), 0.99, position)

    def test_output_words_look_uniform(self):
        key = lattice_key(KEY, VeinnParams(n=256, rounds=2, layers_per_round=2))
        words = np.concatenate([encipher(np.zeros(256, dtype=np.uint16), key, i.to_bytes(4, "big")) for i in range(400)])
        counts = np.bincount(words >> 8, minlength=256)
        expected = words.size / 256
        # 255 degrees of freedom: this bound is about 6 standard deviations above the mean
        self.assertLess(((counts - expected) ** 2 / expected).sum(), 255 + 6 * math.sqrt(2 * 255))

    def test_known_answer(self):
        """Freezes the cipher: a change here makes existing files unreadable."""
        key = lattice_key(hashlib.sha256(b"VEINN known answer").digest(), VeinnParams())
        block = np.arange(2048, dtype=np.uint16)
        self.assertEqual(hashlib.sha256(encipher(block, key, b"known answer").astype("<u2").tobytes()).hexdigest(), "ea9027fee09708067579f33bf041ac6710a769494959745affc2ac9aaed47db3")


class TestParameterRules(unittest.TestCase):
    def test_defaults_are_valid_and_meet_the_recommendation(self):
        vp = VeinnParams()
        validate_lattice_params(vp)
        self.assertTrue(estimate_round_function(vp.n, vp.q)["recommended"])
        self.assertGreaterEqual(2 * vp.rounds * vp.layers_per_round, 4)
        self.assertEqual(2 * vp.n, 4096)

    def test_accepts_valid_moduli(self):
        for q in VALID_QS:
            validate_lattice_params(replace(SMALL, q=q))

    def test_rejects_moduli_it_cannot_use(self):
        for q, message in ((65537, "at least"), (2**31 - 1, "1 mod 65536"), (1049089, "1 mod 65536"), (3037000493, "1 mod 65536"), (2**28 + 1, "prime")):
            with self.subTest(q=q), self.assertRaisesRegex(ValueError, message):
                validate_lattice_params(replace(SMALL, q=q))
        self.assertGreater(MIN_LATTICE_Q, 65537)

    def test_general_rules_still_apply(self):
        for bad in (dict(n=63), dict(n=4), dict(rounds=0), dict(rounds=1, layers_per_round=1), dict(shuffle_stride=2), dict(shuffle_stride=65)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_lattice_params(replace(SMALL, **bad))


class TestKeyDerivation(unittest.TestCase):
    def test_encryption_key_is_bound_to_every_setting(self):
        keys = {derive_subkeys(KEY, SMALL, "tweak")[0]}
        for vp, mode in (
            (SMALL, "cbc"), (replace(SMALL, n=128), "tweak"), (replace(SMALL, rounds=3), "tweak"), (replace(SMALL, layers_per_round=3), "tweak"),
            (replace(SMALL, shuffle_stride=17), "tweak"), (replace(SMALL, q=469762049), "tweak"),
        ):
            keys.add(derive_subkeys(KEY, vp, mode)[0])
        self.assertEqual(len(keys), 7)

    def test_round_keys_are_not_shared_between_depths(self):
        shallow = lattice_key(derive_subkeys(KEY, replace(SMALL, rounds=2), "tweak")[0], replace(SMALL, rounds=2))
        deep = lattice_key(derive_subkeys(KEY, replace(SMALL, rounds=3), "tweak")[0], replace(SMALL, rounds=3))
        self.assertFalse(np.array_equal(shallow.secrets[0][0][0], deep.secrets[0][0][0]))

    def test_encryption_and_mac_keys_differ(self):
        encryption, mac = derive_subkeys(KEY, SMALL, "tweak")
        self.assertNotEqual(encryption, mac)
        self.assertEqual(mac, derive_subkeys(KEY, replace(SMALL, rounds=3), "cbc")[1])

    def test_seed_stretching_uses_salt_and_a_real_cost(self):
        code = "from src.utils.lattice import SCRYPT_LOG_N as n; print(n)"
        cost = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        self.assertGreaterEqual(int(cost), 17)
        one, two = new_kdf_params(b"a" * 16), new_kdf_params(b"b" * 16)
        self.assertNotEqual(stretch_seed("seed", one), stretch_seed("seed", two))
        self.assertEqual(stretch_seed("seed", one), stretch_seed("seed", one))

    def test_stretching_rejects_hostile_settings(self):
        good = new_kdf_params(b"a" * 16)
        for bad in (None, {}, {**good, "log_n": 40}, {**good, "log_n": MIN_SCRYPT_LOG_N - 1}, {**good, "r": 1024}, {**good, "name": "md5"}, {**good, "salt": "zz"}, {**good, "salt": "aa"}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "key derivation"):
                stretch_seed("seed", bad)


class TestSectors(unittest.TestCase):
    def setUp(self):
        self.key = lattice_key(KEY, SECTOR)
        self.data = bytes(range(256)) * 16

    def test_length_preserving_round_trip(self):
        encrypted = encrypt_sector(self.key, 7, self.data)
        self.assertEqual(len(encrypted), 4096)
        self.assertEqual(decrypt_sector(self.key, 7, encrypted), self.data)

    def test_identical_data_differs_by_sector(self):
        self.assertNotEqual(encrypt_sector(self.key, 1, self.data), encrypt_sector(self.key, 2, self.data))
        self.assertNotEqual(decrypt_sector(self.key, 2, encrypt_sector(self.key, 1, self.data)), self.data)

    def test_sectors_are_readable_in_any_order(self):
        contents = {i: self.data[i % 4096:] + self.data[:i % 4096] for i in (0, 5, 2**40 + 9, 2**64 - 1)}
        sectors = {i: encrypt_sector(self.key, i, content) for i, content in contents.items()}
        for number in reversed(list(sectors)):
            self.assertEqual(decrypt_sector(self.key, number, sectors[number]), contents[number])

    def test_rejects_bad_input(self):
        for sector, data in ((-1, self.data), (2**64, self.data), (0, self.data[:-1]), (0, b"")):
            with self.subTest(sector=sector, size=len(data)), self.assertRaises(ValueError):
                encrypt_sector(self.key, sector, data)


class TestModes(unittest.TestCase):
    def test_every_mode_round_trips(self):
        key = lattice_key(KEY, SMALL)
        data = bytes(range(256))
        for mode in CHAINING_MODES:
            with self.subTest(mode=mode):
                encrypted = encrypt_blocks(mode, bytes_to_blocks(data, 64), key, b"n" * 16)
                self.assertEqual(blocks_to_bytes(decrypt_blocks(mode, encrypted, key, b"n" * 16)), data)

    def test_identical_blocks_differ_except_in_ecb(self):
        key = lattice_key(KEY, SMALL)
        blocks = bytes_to_blocks(bytes(128 * 2), 64)
        for mode in CHAINING_MODES:
            with self.subTest(mode=mode):
                first, second = encrypt_blocks(mode, blocks, key, b"n" * 16)
                self.assertEqual(np.array_equal(first, second), mode == "ecb")

    def test_tweak_mode_is_the_default_and_blocks_decrypt_independently(self):
        self.assertEqual(DEFAULT_MODE, "tweak")
        key = lattice_key(KEY, SMALL)
        blocks = bytes_to_blocks(bytes(range(256)) * 2, 64)
        encrypted = encrypt_blocks("tweak", blocks, key, b"n" * 16)
        encrypted[0] = encrypted[0] ^ 1
        decrypted = decrypt_blocks("tweak", encrypted, key, b"n" * 16)
        self.assertEqual(decrypted[3].tolist(), blocks[3].tolist())
        self.assertNotEqual(decrypted[0].tolist(), blocks[0].tolist())


class TestFiles(WorkspaceTestCase):
    def encrypt(self, seed="seed", message="hello lattice", file_type="json", **options):
        with quiet():
            return encrypt_with_public_veinn(seed, file_type, message=message, vp=SMALL, out_file="c", **options)

    def decrypt(self, path="c.json", seed="seed", file_type="json", **options):
        with quiet():
            decrypt_with_public_veinn(seed, file_type, path, 3600, out_path="o", **options)
        return Path("o").read_bytes()

    def test_binary_files_are_length_preserving(self):
        message = "x" * (64 * 2 * 3 - 1)
        self.encrypt(message=message, file_type="bin")
        self.assertEqual(os.path.getsize("c.bin"), 9 + 3 * 128)
        self.assertEqual(self.decrypt("c.bin", file_type="bin"), message.encode())

    def test_metadata_records_the_format_and_no_secrets(self):
        self.encrypt()
        sidecar = json.loads(Path("key_c.json").read_text())
        metadata = sidecar["veinn_metadata"]
        self.assertEqual((metadata["format"], metadata["p"]), (2, LATTICE_P))
        self.assertEqual(metadata["kdf"]["name"], "scrypt")
        self.assertNotIn("seed", json.dumps(sidecar).replace("enc_seed_b64", ""))

    def test_same_seed_and_message_differ_between_files(self):
        self.encrypt()
        first = Path("c.json").read_bytes()
        os.remove("c.json")
        self.encrypt()
        self.assertNotEqual(first, Path("c.json").read_bytes())

    def test_every_mode_and_format(self):
        for mode in CHAINING_MODES:
            for file_type in FILE_TYPES:
                with self.subTest(mode=mode, file_type=file_type):
                    path = self.encrypt(file_type=file_type, mode=mode)
                    self.assertEqual(self.decrypt(path, file_type=file_type), b"hello lattice")

    def test_wrong_seed_fails_authentication(self):
        self.encrypt()
        with self.assertRaisesRegex(ValueError, "HMAC"):
            self.decrypt(seed="wrong")
        self.assertFalse(Path("o").exists())

    def test_tampering_with_any_field_fails_authentication(self):
        original = json.loads(Path(self.encrypt() and "key_c.json").read_text())
        for change in (
            lambda m: m.update(rounds=3),
            lambda m: m.update(n=128),
            lambda m: m.update(chaining_mode="ecb"),
            lambda m: m.update(p=256),
            lambda m: m.update(q=469762049),
        ):
            sidecar = json.loads(json.dumps(original))
            change(sidecar["veinn_metadata"])
            Path("key_c.json").write_text(json.dumps(sidecar))
            with self.assertRaisesRegex(ValueError, "HMAC"):
                self.decrypt()

    def test_ciphertext_words_above_16_bits_are_rejected(self):
        self.encrypt()
        payload = json.loads(Path("c.json").read_text())
        payload["encrypted"][0][0] += 1 << 16
        Path("c.json").write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "HMAC"):
            self.decrypt()

    def test_downgrade_to_the_old_format_is_rejected(self):
        self.encrypt()
        sidecar = json.loads(Path("key_c.json").read_text())
        del sidecar["veinn_metadata"]["format"]
        Path("key_c.json").write_text(json.dumps(sidecar))
        with self.assertRaisesRegex(ValueError, "HMAC"):
            self.decrypt()

    def test_weakening_the_kdf_is_rejected(self):
        self.encrypt()
        sidecar = json.loads(Path("key_c.json").read_text())
        sidecar["veinn_metadata"]["kdf"]["log_n"] = MIN_SCRYPT_LOG_N
        Path("key_c.json").write_text(json.dumps(sidecar))
        with self.assertRaisesRegex(ValueError, "HMAC"):
            self.decrypt()

    def test_unknown_format_is_rejected(self):
        self.encrypt()
        sidecar = json.loads(Path("key_c.json").read_text())
        sidecar["veinn_metadata"]["format"] = 3
        Path("key_c.json").write_text(json.dumps(sidecar))
        with self.assertRaisesRegex(ValueError, "format 3"):
            self.decrypt()

    def test_guessing_a_seed_requires_the_kdf(self):
        self.encrypt()
        with mock.patch("src.core.stretch_seed", wraps=stretch_seed) as stretch, self.assertRaises(ValueError):
            self.decrypt(seed="guess")
        stretch.assert_called_once()

    def test_kem_paths_with_every_kem(self):
        for kem in ("kyber", "veinn"):
            with self.subTest(kem=kem):
                keypair = generate_keypair(kem)
                Path("pub.json").write_text(json.dumps(public_key_file(keypair)))
                Path("priv.json").write_text(json.dumps(keypair))
                with quiet():
                    path = encrypt_with_pub("pub.json", "bin", message=f"via {kem}", vp=SMALL, out_file=kem)
                    result = decrypt_with_priv(None, "priv.json", path, None, None, "bin", 3600, out_path="o")
                self.assertEqual(result["text"], f"via {kem}")
                metadata = json.loads(Path(f"key_{path}").read_text())["veinn_metadata"]
                self.assertEqual((metadata["format"], metadata["kem"]), (2, kem))
                self.assertNotIn("kdf", metadata)

    def test_weak_blocks_warn(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            encrypt_with_public_veinn("seed", "json", message="m", vp=SMALL, out_file="w")
        self.assertIn("WARNING", output.getvalue())
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            encrypt_with_public_veinn("seed", "json", message="m", vp=VeinnParams(), out_file="d")
        self.assertNotIn("WARNING", output.getvalue())


class TestOlderFiles(WorkspaceTestCase):
    """Files written by the cipher before this one, captured from that code, must stay readable."""

    def setUp(self):
        super().setUp()
        for path in FIXTURES.iterdir():
            shutil.copy(path, ".")
        timestamp = json.loads(Path("key_v1_seed.json").read_text())["timestamp"]
        patcher = mock.patch("src.core.time.time", return_value=timestamp + 5)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_seed_json(self):
        with quiet():
            result = decrypt_with_public_veinn("legacy-fixture-seed", "json", "v1_seed.json", 3600, out_path="o")
        self.assertEqual(result["text"], "VEINN format 1 message ✓")

    def test_seed_binary_ctr(self):
        with quiet():
            result = decrypt_with_public_veinn("legacy-fixture-seed", "bin", "v1_seed_bin.bin", 3600, out_path="o")
        self.assertEqual(result["text"], "VEINN format 1 binary ✓")

    def test_kyber(self):
        with quiet():
            result = decrypt_with_priv(None, "v1_private_key.json", "v1_kyber.json", None, None, "json", 3600, out_path="o")
        self.assertEqual(result["text"], "VEINN format 1 kyber ✓")

    def test_wrong_seed_still_fails(self):
        with quiet(), self.assertRaisesRegex(ValueError, "HMAC"):
            decrypt_with_public_veinn("wrong", "json", "v1_seed.json", 3600, out_path="o")


class TestSecurityEstimate(unittest.TestCase):
    def test_reproduces_published_kyber_estimates(self):
        for n, sigma, published in ((512, math.sqrt(1.5), 118), (768, 1.0, 183), (1024, 1.0, 256)):
            with self.subTest(n=n):
                self.assertAlmostEqual(0.292 * primal_beta(n, 3329, sigma), published, delta=2)

    def test_grows_with_block_size(self):
        values = [estimate_round_function(n, VeinnParams.q)["classical"] for n in (256, 512, 1024, 2048, 4096, 8192)]
        self.assertEqual(values, sorted(values))
        self.assertGreater(values[-1], values[0])

    def test_recommendation_boundary(self):
        self.assertFalse(estimate_round_function(512, VeinnParams.q)["recommended"])
        self.assertTrue(estimate_round_function(1024, VeinnParams.q)["recommended"])

    def test_default_is_capped_by_the_key(self):
        estimate = estimate_round_function(VeinnParams.n, VeinnParams.q)
        self.assertGreater(estimate["classical"], 256)
        self.assertEqual(estimate["capped"], 256)
        self.assertGreater(estimate["quantum"], 128)


if __name__ == "__main__":
    unittest.main()
