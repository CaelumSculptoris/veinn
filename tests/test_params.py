"""Parameter validation and round-trip tests, driven through the CLI where possible.

Set VEINN_SLOW_TESTS=1 to add the full-size sweep. VEINN_TEST_WORKERS sets its parallelism.
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from base64 import b64decode, b64encode
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.core import (
    compute_mac,
    decrypt_with_public_veinn,
    encrypt_with_public_veinn,
    parse_nonce,
    read_ciphertext_with_iv,
    validate_ciphertext_blocks,
)
from src.main import main
from src.models import (
    CHAINING_MODES,
    MAX_LAYERS_PER_ROUND,
    MAX_N,
    MAX_Q,
    MAX_ROUNDS,
    MAX_SEED_LEN,
    MAX_SHUFFLE_STRIDE,
    MAX_VALIDITY_WINDOW,
    MIN_N,
    MIN_Q,
    MIN_SEED_LEN,
    VeinnParams,
)
from src.utils.encryption import (
    coupling_forward,
    coupling_inverse,
    decrypt_blocks_cbc,
    decrypt_blocks_cfb,
    decrypt_blocks_ctr,
    encrypt_blocks_cbc,
    encrypt_blocks_cfb,
    encrypt_blocks_ctr,
    key_from_seed,
    lwr_round_function,
    permute_forward,
    permute_inverse,
    ring_convolution,
    round_to_p,
    rounding_modulus,
    shake,
    validate_params,
)
from src.utils.lattice import stretch_seed
from src.utils.keygen import decaps, encaps, generate_keypair, veinn_kem_keygen
from src.utils.keystore import load_or_create_seed, retrieve_seed, store_key_in_keystore
from src.utils.menu import menu_decrypt_with_public_veinn, menu_encrypt_with_public_veinn

ROOT = Path(__file__).resolve().parent.parent
SLOW = os.environ.get("VEINN_SLOW_TESTS") == "1"
MESSAGE = "VEINN parameter test: héllo wörld — " * 8


def small(**overrides):
    values = dict(n=8, rounds=2, layers_per_round=1, shuffle_stride=3)
    values.update(overrides)
    return VeinnParams(**values)


def round_trip_case(case):
    """Round-trip random blocks through the permutation and every chaining mode."""
    started = time.time()
    vp = VeinnParams(**case)
    key = key_from_seed(b"sweep seed", vp)
    rng = np.random.default_rng(vp.n + vp.rounds * 1000 + vp.layers_per_round)
    blocks = [rng.integers(0, 2**16, vp.n, dtype=np.int64) for _ in range(2)]
    iv = bytes(range(16))
    failures = []
    y = permute_forward(blocks[0], key)
    if y.min() < 0 or y.max() >= vp.q:
        failures.append("output left Z_q")
    if not np.array_equal(permute_inverse(y, key), blocks[0]):
        failures.append("permutation")
    for name, encrypt, decrypt in (
        ("cbc", encrypt_blocks_cbc, decrypt_blocks_cbc),
        ("ctr", encrypt_blocks_ctr, decrypt_blocks_ctr),
        ("cfb", encrypt_blocks_cfb, decrypt_blocks_cfb),
    ):
        decrypted = decrypt(encrypt(blocks, key, iv, vp), key, iv, vp)
        if not all(np.array_equal(a, b) for a, b in zip(blocks, decrypted)):
            failures.append(name)
    return case, failures, time.time() - started


def run_cases(test, cases):
    workers = int(os.environ.get("VEINN_TEST_WORKERS", os.cpu_count() or 2))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for case, failures, seconds in pool.map(round_trip_case, cases):
            if SLOW:
                print(f"  {case} {seconds:.1f}s {failures or 'ok'}", file=sys.stderr, flush=True)
            with test.subTest(**case):
                test.assertEqual(failures, [])


class TestValidateParams(unittest.TestCase):
    def assert_rejected(self, **overrides):
        with self.subTest(**overrides), self.assertRaises(ValueError):
            validate_params(small(**overrides))

    def assert_accepted(self, **overrides):
        with self.subTest(**overrides):
            validate_params(small(**overrides))

    def test_defaults_are_valid(self):
        validate_params(VeinnParams())

    def test_defaults_are_valid_at_every_n(self):
        n = MIN_N
        while n <= MAX_N:
            validate_params(replace(VeinnParams(), n=n))
            n *= 2

    def test_n_must_be_power_of_two_in_range(self):
        powers = {2**i for i in range(3, 16)}
        for n in list(range(-2, 300)) + [1000, 2047, 2049, 4095, 32767, 32769, 65536, 2**40]:
            stride = {"shuffle_stride": 3}
            if n in powers:
                self.assert_accepted(n=n, **stride)
            else:
                self.assert_rejected(n=n, **stride)

    def test_rounds_and_layers_bounds(self):
        for field, maximum in (("rounds", MAX_ROUNDS), ("layers_per_round", MAX_LAYERS_PER_ROUND)):
            other = "layers_per_round" if field == "rounds" else "rounds"
            for good in (1, 2, 15, 20, 25, 30, maximum):
                self.assert_accepted(**{field: good, other: 2})
            for bad in (0, -1, -30, maximum + 1, 10**9):
                self.assert_rejected(**{field: bad})
        self.assert_rejected(rounds=1, layers_per_round=1)  # Only two Feistel steps

    def test_shuffle_stride(self):
        for stride in (3, 5, 7, 11, 13, 15, MAX_SHUFFLE_STRIDE - 1):
            self.assert_accepted(shuffle_stride=stride)
        for stride in (0, -3, 2, 4, 8, 16, MAX_SHUFFLE_STRIDE + 1):
            self.assert_rejected(shuffle_stride=stride)
        for stride in (1, 9, 17):  # All 1 mod 8: the shuffle would be the identity
            self.assert_rejected(shuffle_stride=stride)
        self.assert_accepted(n=16, shuffle_stride=9)  # 1 mod 8 but not mod 16

    def test_q(self):
        for q in (MIN_Q, 1049089, 2013265921, 2**31 - 1, MAX_Q):
            self.assert_accepted(q=q)
        for q in (0, -1, 1, 2, 97, 12289, 65521, 65536,  # Too small
                  65539 * 65543, 2**31, 2013265923, 1049091,  # Too large or composite
                  MAX_Q + 1, 3037000507, 2**61 - 1, 10**30):
            self.assert_rejected(q=q)

    def test_seed_len_and_validity(self):
        for good in (MIN_SEED_LEN, 64, MAX_SEED_LEN):
            self.assert_accepted(seed_len=good)
        for bad in (0, -1, MIN_SEED_LEN - 1, MAX_SEED_LEN + 1):
            self.assert_rejected(seed_len=bad)
        for good in (1, 3600, MAX_VALIDITY_WINDOW):
            self.assert_accepted(valid=good)
        for bad in (0, -1, MAX_VALIDITY_WINDOW + 1):
            self.assert_rejected(valid=bad)

    def test_non_integers_are_rejected(self):
        for field in ("n", "rounds", "layers_per_round", "shuffle_stride", "q", "seed_len", "valid"):
            for bad in ("8", 8.0, None, True, [8], float("nan")):
                self.assert_rejected(**{field: bad})

    def test_use_lwe_must_be_true(self):
        for bad in (False, 0, 1, "y", None):
            self.assert_rejected(use_lwe=bad)


class CliCase(unittest.TestCase):
    """Runs src.main in a temp directory holding a keypair and a message file."""

    @classmethod
    def setUpClass(cls):
        cls._directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._directory.cleanup)
        cls.addClassCleanup(os.chdir, os.getcwd())
        os.chdir(cls._directory.name)
        Path("message.txt").write_text(MESSAGE, encoding="utf-8")
        cls.run_main("generate_keypair", "--passphrase", "")

    @staticmethod
    def run_main(*argv):
        """Return (exit code, combined output)."""
        output = io.StringIO()
        code = 0
        with patch.object(sys, "argv", ["veinn", *argv]), contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            try:
                main()
            except SystemExit as exit_info:
                code = exit_info.code or 0
        return code, output.getvalue()

    SMALL = ("--n", "8", "--rounds", "2", "--layers_per_round", "1", "--shuffle_stride", "3")


class TestCliRejectsBadInput(CliCase):
    # Each is (extra arguments, text the error must contain). Values come after SMALL,
    # and argparse lets later options override earlier ones.
    BAD = [
        (("--n", "7"), "n must be"),
        (("--n", "0"), "n must be"),
        (("--n", "-8"), "n must be"),
        (("--n", "4"), "n must be"),
        (("--n", "12"), "power of two"),
        (("--n", "65536"), "n must be"),
        (("--n", "abc"), "invalid int"),
        (("--n", "8.0"), "invalid int"),
        (("--rounds", "0"), "rounds must be"),
        (("--rounds", "-1"), "rounds must be"),
        (("--rounds", str(MAX_ROUNDS + 1)), "rounds must be"),
        (("--rounds", "1.5"), "invalid int"),
        (("--rounds", "1", "--layers_per_round", "1"), "four Feistel steps"),
        (("--layers_per_round", "0"), "layers_per_round must be"),
        (("--layers_per_round", str(MAX_LAYERS_PER_ROUND + 1)), "layers_per_round must be"),
        (("--shuffle_stride", "0"), "shuffle_stride must be"),
        (("--shuffle_stride", "2"), "coprime"),
        (("--shuffle_stride", "1"), "do nothing"),
        (("--shuffle_stride", "9"), "do nothing"),
        (("--q", "97"), "q must be"),
        (("--q", "65536"), "q must be"),
        (("--q", "2147483648"), "q must be prime"),
        (("--q", str(MAX_Q + 1)), "q must be"),
        (("--q", "x"), "invalid int"),
        (("--seed_len", "8"), "seed_len must be"),
        (("--seed_len", str(MAX_SEED_LEN + 1)), "seed_len must be"),
        (("--nonce", "!!!not base64!!!"), "nonce must be valid base64"),
        (("--nonce", b64encode(b"short").decode()), "nonce must be"),
        (("--nonce", b64encode(bytes(2000)).decode()), "nonce must be"),
        (("--mode", "foo"), "invalid choice"),
        (("--mode", "CBC"), "invalid choice"),
        (("--file_type", "xml"), "invalid choice"),
        (("--roundz", "30"), "unrecognized arguments"),
        (("--use_lwe", "False"), "unrecognized arguments"),
    ]

    def test_encrypt_rejects_each_bad_value(self):
        for extra, expected in self.BAD:
            with self.subTest(extra=extra):
                out = Path("rejected.json")
                code, output = self.run_main("public_encrypt", "--in_path", "message.txt", "--out_file", "rejected", *self.SMALL, *extra)
                self.assertNotEqual(code, 0, output)
                self.assertIn(expected, output)
                self.assertNotIn("Traceback", output)
                self.assertFalse(out.exists(), "wrote ciphertext despite bad input")

    def test_public_veinn_rejects_each_bad_cipher_value(self):
        for extra, expected in self.BAD:
            if extra[0] in ("--seed_len", "--nonce", "--mode", "--file_type"):
                continue
            with self.subTest(extra=extra):
                code, output = self.run_main("public_veinn", "--seed", "s", *self.SMALL, *extra)
                self.assertNotEqual(code, 0, output)
                self.assertIn(expected, output)

    def test_public_veinn_rejects_empty_seed(self):
        code, output = self.run_main("public_veinn", "--seed", "", *self.SMALL)
        self.assertEqual(code, 1)
        self.assertIn("seed must not be empty", output)

    def test_decrypt_rejects_bad_options(self):
        code, _ = self.run_main("public_encrypt", "--in_path", "message.txt", "--out_file", "good", *self.SMALL)
        self.assertEqual(code, 0)
        for extra, expected in (
            (("--validity_window", "0"), "validity_window must be"),
            (("--validity_window", "-5"), "validity_window must be"),
            (("--validity_window", str(MAX_VALIDITY_WINDOW + 1)), "validity_window must be"),
            (("--validity_window", "soon"), "invalid int"),
            (("--file_type", "xml"), "invalid choice"),
        ):
            with self.subTest(extra=extra):
                code, output = self.run_main("public_decrypt", "--encfile", "good.json", *extra)
                self.assertNotEqual(code, 0, output)
                self.assertIn(expected, output)

    def test_missing_inputs_fail_cleanly(self):
        for argv, expected in (
            (("public_encrypt", *self.SMALL), "Message required"),
            (("public_encrypt", "--in_path", "absent.txt", *self.SMALL), "absent.txt"),
            (("public_encrypt", "--pubfile", "absent.json", "--in_path", "message.txt", *self.SMALL), "absent.json"),
            (("public_decrypt", "--encfile", "absent.json"), "absent"),
        ):
            with self.subTest(argv=argv):
                code, output = self.run_main(*argv)
                self.assertEqual(code, 1, output)
                self.assertIn(expected, output)


class TestTamperedMetadata(CliCase):
    """Metadata comes from a file, so it gets the same checks as command-line input."""

    def test_bad_metadata_is_rejected(self):
        for field, value in (
            ("n", 12), ("n", 16), ("n", "8"), ("rounds", 0), ("rounds", 10**6),
            ("layers_per_round", -1), ("shuffle_stride", 2), ("q", 97), ("q", 2**31),
            ("q", 10**30), ("use_lwe", False), ("chaining_mode", "rot13"),
            ("chaining_mode", "ecb"), ("rounds", 3), ("q", 65537),
        ):
            with self.subTest(field=field, value=value):
                code, _ = self.run_main("public_encrypt", "--in_path", "message.txt", "--out_file", "t", *self.SMALL)
                self.assertEqual(code, 0)
                key = json.loads(Path("key_t.json").read_text())
                key["veinn_metadata"][field] = value
                Path("key_t.json").write_text(json.dumps(key))
                code, output = self.run_main("public_decrypt", "--encfile", "t.json")
                self.assertEqual(code, 1, output)
                self.assertIn("HMAC", output)
                self.assertNotIn(MESSAGE, output)

    def test_words_outside_field_are_rejected(self):
        vp = small(q=MIN_Q)
        for bad in (np.full(vp.n, vp.q, dtype=np.int64), np.full(vp.n, -1, dtype=np.int64), np.zeros(vp.n + 1, dtype=np.int64)):
            with self.assertRaises(ValueError):
                validate_ciphertext_blocks([bad], vp)
        validate_ciphertext_blocks([np.full(vp.n, vp.q - 1, dtype=np.int64)], vp)

    def test_truncated_binary_file_is_rejected(self):
        with patch("builtins.print"):
            path = encrypt_with_public_veinn("seed", "bin", message="m", vp=small(), out_file="b")
            data = Path(path).read_bytes()
            Path(path).write_bytes(data[:-3])
            with self.assertRaises(ValueError):
                decrypt_with_public_veinn("seed", "bin", path, 3600)


class TestAuthenticationAndSeedSecrecy(CliCase):
    def encrypt_seed(self, name="s", mode="cbc"):
        code, output = self.run_main("veinn_encrypt", "--seed", "top secret seed", "--message", "m", "--out_file", name, "--mode", mode, *self.SMALL)
        self.assertEqual(code, 0, output)
        return Path(f"key_{name}.json")

    def assert_tampering_fails(self, command, change):
        key_path, argv = command
        original = json.loads(key_path.read_text())
        tampered = json.loads(key_path.read_text())
        change(tampered)
        key_path.write_text(json.dumps(tampered))
        code, output = self.run_main(*argv)
        self.assertEqual(code, 1, output)
        self.assertIn("HMAC", output)
        key_path.write_text(json.dumps(original))
        self.assertEqual(self.run_main(*argv)[0], 0)  # The untouched file still decrypts

    def test_every_key_file_field_is_authenticated(self):
        changes = {
            "iv": lambda key: key.update(iv_b64=b64encode(bytes(16)).decode()),
            "timestamp within the same second": lambda key: key.update(timestamp=key["timestamp"] + 1e-4),
            "timestamp": lambda key: key.update(timestamp=key["timestamp"] - 60),
            "mode": lambda key: key["veinn_metadata"].update(chaining_mode="ctr"),
            "rounds": lambda key: key["veinn_metadata"].update(rounds=3),
            "extra metadata": lambda key: key["veinn_metadata"].update(extra=1),
        }
        code, output = self.run_main("public_encrypt", "--message", "m", "--out_file", "a", *self.SMALL)
        self.assertEqual(code, 0, output)
        seed_key = self.encrypt_seed()
        commands = {
            "kem": (Path("key_a.json"), ("public_decrypt", "--encfile", "a.json")),
            "seed": (seed_key, ("veinn_decrypt", "--seed", "top secret seed", "--encfile", "s.json")),
        }
        for command_name, command in commands.items():
            for change_name, change in changes.items():
                with self.subTest(path=command_name, change=change_name):
                    self.assert_tampering_fails(command, change)

    def test_kem_ciphertext_and_blocks_are_authenticated(self):
        code, _ = self.run_main("public_encrypt", "--message", "m", "--out_file", "b", *self.SMALL)
        self.assertEqual(code, 0)
        argv = ("public_decrypt", "--encfile", "b.json")
        path = Path("b.json")
        original = path.read_text()
        for position in (0, 20, 30):  # Low, middle and high bits of a word
            blocks = json.loads(original)
            blocks["encrypted"][0][0] ^= 1 << position
            path.write_text(json.dumps(blocks))
            code, output = self.run_main(*argv)
            self.assertEqual(code, 1, output)
            self.assertIn("HMAC", output)
        path.write_text(original)
        key = json.loads(Path("key_b.json").read_text())
        raw = bytearray(b64decode(key["enc_seed_b64"]))
        raw[0] ^= 1
        Path("key_b.json").write_text(json.dumps(dict(key, enc_seed_b64=b64encode(bytes(raw)).decode())))
        code, output = self.run_main(*argv)
        self.assertEqual(code, 1, output)
        self.assertIn("HMAC", output)

    def test_seed_is_not_written_to_any_output(self):
        for name, file_type in (("sj", "json"), ("sb", "bin")):
            code, _ = self.run_main("veinn_encrypt", "--seed", "top secret seed", "--message", "m", "--out_file", name, "--file_type", file_type, *self.SMALL)
            self.assertEqual(code, 0)
            for path in (Path(f"key_{name}.{file_type}"), Path(f"{name}.{file_type}")):
                data = path.read_bytes()
                self.assertNotIn(b"top secret seed", data)
                self.assertNotIn(b64encode(b"top secret seed"), data)
            self.assertEqual(json.loads(Path(f"key_{name}.{file_type}").read_text())["enc_seed_b64"], "")

    def test_mac_and_cipher_keys_are_separated(self):
        # Decrypting needs the seed; the stored tag must not simply be HMAC(seed, ...)
        self.encrypt_seed("m")
        self.assertEqual(self.run_main("veinn_decrypt", "--seed", "wrong seed", "--encfile", "m.json")[0], 1)
        tag = json.loads(Path("key_m.json").read_text())["hmac"]
        metadata = json.loads(Path("key_m.json").read_text())
        blocks = read_ciphertext_with_iv("m.json", "json")[2]
        mac_input = (metadata["veinn_metadata"], b"", b64decode(metadata["iv_b64"]), metadata["timestamp"], blocks)
        mac_key = shake(32, stretch_seed("top secret seed", metadata["veinn_metadata"]["kdf"]), b"VEINN2-mac")
        self.assertEqual(tag, compute_mac(mac_key, *mac_input))
        self.assertNotEqual(tag, compute_mac(b"top secret seed", *mac_input))
        self.assertNotEqual(tag, compute_mac(b"wrong seed", metadata["veinn_metadata"], b"", b64decode(metadata["iv_b64"]), metadata["timestamp"], read_ciphertext_with_iv("m.json", "json")[2]))


class TestKeystoreSeeds(CliCase):
    def setUp(self):
        Path("store.json").unlink(missing_ok=True)
        self.assertEqual(self.run_main("create_keystore", "--passphrase", "pw", "--keystore_file", "store.json")[0], 0)
        self.options = ("--keystore", "store.json", "--passphrase", "pw", "--key_name", "alice")

    def test_generated_seed_is_random_stable_and_decrypts(self):
        first = load_or_create_seed("pw", "alice", "store.json")
        self.assertNotEqual(first, "alice")
        self.assertGreaterEqual(len(first), 32)
        self.assertEqual(load_or_create_seed("pw", "alice", "store.json"), first)
        self.assertNotEqual(load_or_create_seed("pw", "bob", "store.json"), first)
        code, output = self.run_main("veinn_encrypt", *self.options, "--message", "keystore msg", "--out_file", "k", *self.SMALL)
        self.assertEqual(code, 0, output)
        code, output = self.run_main("veinn_decrypt", *self.options, "--encfile", "k.json")
        self.assertEqual(code, 0, output)
        self.assertEqual(Path("decrypted.txt").read_text(), "keystore msg")
        # Knowing the entry's name must not be enough
        code, output = self.run_main("veinn_decrypt", "--seed", "alice", "--encfile", "k.json")
        self.assertEqual(code, 1)
        self.assertIn("HMAC", output)

    def test_menu_uses_the_random_seed(self):
        answers = ["y", "", "store.json", "pw", "carol", "", "menu keystore", "mk", "", "8", "2", "1", "3", "", ""]
        with patch("builtins.input", side_effect=answers), patch("builtins.print"):
            menu_encrypt_with_public_veinn()
        self.assertNotEqual(load_or_create_seed("pw", "carol", "store.json"), "carol")
        with patch("builtins.input", side_effect=["y", "store.json", "pw", "carol", "mk", "", ""]), patch("builtins.print"):
            menu_decrypt_with_public_veinn()
        self.assertEqual(Path("decrypted.txt").read_text(), "menu keystore")

    def test_seed_stored_under_its_own_name_is_refused(self):
        store_key_in_keystore("pw", "old", {"seed": "old"}, "store.json")
        for function in (load_or_create_seed, retrieve_seed):
            with self.subTest(function=function.__name__), self.assertRaisesRegex(ValueError, "not secret"):
                function("pw", "old", "store.json")

    def test_decrypt_does_not_create_seeds_and_bad_entries_fail(self):
        code, output = self.run_main("veinn_decrypt", *self.options, "--encfile", "absent.json")
        self.assertEqual(code, 1)
        self.assertIn("not found", output)
        store_key_in_keystore("pw", "keypair", {"ek": [1], "dk": [2]}, "store.json")
        with self.assertRaisesRegex(ValueError, "not a seed"):
            retrieve_seed("pw", "keypair", "store.json")
        with self.assertRaises(ValueError):
            retrieve_seed("wrong", "keypair", "store.json")

    def test_seed_option_combinations(self):
        for argv, expected in (
            (("veinn_encrypt", "--message", "m", *self.SMALL), "A seed is required"),
            (("veinn_decrypt",), "A seed is required"),
            (("veinn_encrypt", "--seed", "s", *self.options, "--message", "m", *self.SMALL), "not both"),
            (("veinn_encrypt", "--keystore", "store.json", "--message", "m", *self.SMALL), "A seed is required"),
        ):
            with self.subTest(argv=argv):
                code, output = self.run_main(*argv)
                self.assertEqual(code, 1, output)
                self.assertIn(expected, output)


class TestCliInputsAndOutput(CliCase):
    BINARY = bytes(range(256)) * 9 + b"\xff\xfe\x80\x00"

    def test_message_option(self):
        for command in (("public_encrypt",), ("veinn_encrypt", "--seed", "s")):
            with self.subTest(command=command[0]):
                code, output = self.run_main(*command, "--message", "h\u00e9llo", "--out_file", "o", *self.SMALL)
                self.assertEqual(code, 0, output)
                decrypt = ("public_decrypt",) if command[0] == "public_encrypt" else ("veinn_decrypt", "--seed", "s")
                code, output = self.run_main(*decrypt, "--encfile", "o.json")
                self.assertEqual(code, 0, output)
                self.assertEqual(Path("decrypted.txt").read_text(encoding="utf-8"), "h\u00e9llo")
                self.assertIn("h\u00e9llo", output)

    def test_message_and_file_are_exclusive(self):
        for command in (("public_encrypt",), ("veinn_encrypt", "--seed", "s")):
            code, output = self.run_main(*command, "--message", "m", "--in_path", "message.txt", *self.SMALL)
            self.assertEqual(code, 2)
            self.assertIn("not allowed with", output)

    def test_empty_message_is_rejected(self):
        code, output = self.run_main("veinn_encrypt", "--seed", "s", "--message", "", *self.SMALL)
        self.assertEqual(code, 1)
        self.assertIn("Message required", output)

    def test_binary_files_round_trip_exactly(self):
        Path("data.bin").write_bytes(self.BINARY)
        self.generate_veinn_key()
        paths = (
            (("public_encrypt",), ("public_decrypt",)),
            (("public_encrypt", "--pubfile", "bk_pub.json"), ("public_decrypt", "--privfile", "bk_priv.json")),
            (("veinn_encrypt", "--seed", "s"), ("veinn_decrypt", "--seed", "s")),
        )
        for encrypt, decrypt in paths:
            for mode, file_type in (("cbc", "json"), ("ctr", "bin"), ("cfb", "bin"), ("ecb", "json")):
                with self.subTest(encrypt=encrypt, mode=mode):
                    code, output = self.run_main(*encrypt, "--in_path", "data.bin", "--out_file", "d", "--mode", mode, "--file_type", file_type, *self.SMALL)
                    self.assertEqual(code, 0, output)
                    code, output = self.run_main(*decrypt, "--encfile", f"d.{file_type}", "--file_type", file_type, "--out_path", "restored.bin")
                    self.assertEqual(code, 0, output)
                    self.assertEqual(Path("restored.bin").read_bytes(), self.BINARY)
                    self.assertIn("binary data", output)
                    self.assertNotIn("Traceback", output)

    def generate_veinn_key(self):
        code, output = self.run_main("generate_keypair", "--kem", "veinn", "--n", "64", "--pubfile", "bk_pub.json", "--privfile", "bk_priv.json")
        self.assertEqual(code, 0, output)

    def test_text_output_is_not_json_quoted(self):
        code, _ = self.run_main("public_encrypt", "--in_path", "message.txt", "--out_file", "q", *self.SMALL)
        self.assertEqual(code, 0)
        code, _ = self.run_main("public_decrypt", "--encfile", "q.json", "--out_path", "out.txt")
        self.assertEqual(code, 0)
        self.assertEqual(Path("out.txt").read_bytes(), Path("message.txt").read_bytes())

    def test_empty_file_round_trips(self):
        Path("empty.bin").write_bytes(b"")
        code, _ = self.run_main("veinn_encrypt", "--seed", "s", "--in_path", "empty.bin", "--out_file", "z", *self.SMALL)
        self.assertEqual(code, 0)
        code, _ = self.run_main("veinn_decrypt", "--seed", "s", "--encfile", "z.json", "--out_path", "z.out")
        self.assertEqual(code, 0)
        self.assertEqual(Path("z.out").read_bytes(), b"")

    def test_new_commands_reject_bad_values(self):
        for extra, expected in TestCliRejectsBadInput.BAD:
            if extra[0] == "--seed_len":
                continue
            with self.subTest(extra=extra):
                Path("rej.json").unlink(missing_ok=True)
                code, output = self.run_main("veinn_encrypt", "--seed", "s", "--message", "m", "--out_file", "rej", *self.SMALL, *extra)
                self.assertNotEqual(code, 0, output)
                self.assertIn(expected, output)
                self.assertFalse(Path("rej.json").exists())
        self.assertEqual(self.run_main("veinn_encrypt", "--seed", "s", "--message", "m", "--out_file", "ok", *self.SMALL)[0], 0)
        for extra, expected in ((("--validity_window", "0"), "validity_window must be"), (("--file_type", "xml"), "invalid choice")):
            code, output = self.run_main("veinn_decrypt", "--seed", "s", "--encfile", "ok.json", *extra)
            self.assertNotEqual(code, 0, output)
            self.assertIn(expected, output)

    def test_web_backend_generates_each_kem(self):
        import web
        for kem in ("kyber", "veinn"):
            with self.subTest(kem=kem):
                pubfile = f"w_pub_{kem}.json"
                result = web.run_operation({"operation": "generate_keypair", "kem": kem, "n": 64, "q": VeinnParams.q, "pubfile": pubfile, "privfile": f"w_priv_{kem}.json"})
                self.assertIn(pubfile, result["output"])
                public = json.loads(Path(pubfile).read_text())
                self.assertNotIn("dk", public)
                self.assertEqual(public.get("kem", "kyber"), kem)

    def test_kem_dispatchers_share_an_argument_order(self):
        vp = VeinnParams(n=64, rounds=1, layers_per_round=2)
        public_key, secret_key = veinn_kem_keygen(vp)
        shared_key, ciphertext = encaps(public_key, vp, "veinn")
        self.assertEqual(len(shared_key), 32)
        self.assertEqual(decaps(secret_key, c=ciphertext, vp=vp, keypair="veinn"), shared_key)


class TestLargeModulusArithmetic(unittest.TestCase):
    def test_schoolbook_matches_exact_integers_at_largest_q(self):
        rng = np.random.default_rng(5)
        n, q = 16, MAX_Q
        for a, b in ((rng.integers(0, q, n, dtype=np.int64), rng.integers(0, q, n, dtype=np.int64)), (np.full(n, q - 1, dtype=np.int64), np.full(n, q - 1, dtype=np.int64))):
            expected = [0] * n
            for i in range(n):
                for j in range(n):
                    sign = -1 if i + j >= n else 1
                    expected[(i + j) % n] = (expected[(i + j) % n] + sign * int(a[i]) * int(b[j])) % q
            self.assertEqual(ring_convolution(a, b, q, "naive").tolist(), expected)


class TestCoreValidators(unittest.TestCase):
    def test_unknown_mode_is_not_treated_as_ecb(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            encrypt_with_public_veinn("seed", "json", message="m", vp=small(), out_file=f"{directory}/x", mode="foo")

    def test_unknown_file_type(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            encrypt_with_public_veinn("seed", "xml", message="m", vp=small(), out_file=f"{directory}/x")

    def test_empty_seed(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            encrypt_with_public_veinn("", "json", message="m", vp=small(), out_file=f"{directory}/x")

    def test_parse_nonce(self):
        self.assertIsNone(parse_nonce(None))
        self.assertIsNone(parse_nonce(""))
        self.assertEqual(parse_nonce(b64encode(bytes(16)).decode()), bytes(16))
        for bad in ("@@@@", b64encode(bytes(15)).decode(), b64encode(bytes(16)).decode() + "!"):
            with self.subTest(nonce=bad), self.assertRaises(ValueError):
                parse_nonce(bad)


class TestCliRoundTrip(CliCase):
    def decrypt(self, path, file_type):
        code, output = self.run_main("public_decrypt", "--encfile", path, "--file_type", file_type)
        self.assertEqual(code, 0, output)
        return Path("decrypted.txt").read_text(encoding="utf-8")

    def test_every_mode_and_format(self):
        for mode in CHAINING_MODES:
            for file_type in ("json", "bin"):
                with self.subTest(mode=mode, file_type=file_type):
                    code, output = self.run_main(
                        "public_encrypt", "--in_path", "message.txt", "--out_file", "c",
                        "--mode", mode, "--file_type", file_type, "--n", "32", "--rounds", "3",
                        "--layers_per_round", "3", "--shuffle_stride", "7",
                    )
                    self.assertEqual(code, 0, output)
                    self.assertEqual(self.decrypt(f"c.{file_type}", file_type), MESSAGE)

    def test_boundary_values_of_every_option(self):
        for extra in (
            ("--n", str(MIN_N)),
            ("--n", "64", "--shuffle_stride", str(MAX_SHUFFLE_STRIDE - 1)),
            ("--rounds", str(MAX_ROUNDS)),
            ("--rounds", "1", "--layers_per_round", str(MAX_LAYERS_PER_ROUND)),
            ("--shuffle_stride", "7"),
            ("--q", "269221889"),   # Smallest prime the lattice cipher accepts
            ("--q", "3036413953"),  # Largest
            ("--q", "469762049"),
            ("--seed_len", str(MIN_SEED_LEN)),
            ("--seed_len", str(MAX_SEED_LEN)),
            ("--nonce", b64encode(bytes(range(16))).decode()),
            ("--nonce", b64encode(bytes(1024)).decode()),
        ):
            with self.subTest(extra=extra[:2]):
                code, output = self.run_main("public_encrypt", "--in_path", "message.txt", "--out_file", "b", *self.SMALL, *extra)
                self.assertEqual(code, 0, output)
                self.assertEqual(self.decrypt("b.json", "json"), MESSAGE)

    def test_custom_nonce_is_used(self):
        nonce = bytes(range(16))
        code, _ = self.run_main("public_encrypt", "--in_path", "message.txt", "--out_file", "n", *self.SMALL, "--nonce", b64encode(nonce).decode())
        self.assertEqual(code, 0)
        self.assertEqual(read_ciphertext_with_iv("n.json", "json")[4], nonce)

    def test_message_lengths_around_block_boundaries(self):
        block = 2 * 8
        for length in (1, 2, block - 1, block, block + 1, 2 * block, 3 * block - 1, 1000):
            with self.subTest(length=length):
                Path("edge.txt").write_text("a" * length)
                code, _ = self.run_main("public_encrypt", "--in_path", "edge.txt", "--out_file", "e", *self.SMALL)
                self.assertEqual(code, 0)
                self.assertEqual(self.decrypt("e.json", "json"), "a" * length)

    def test_real_process(self):
        command = [sys.executable, "-m", "src.main"]
        environment = {**os.environ, "PYTHONPATH": str(ROOT)}
        encrypted = subprocess.run(
            [*command, "public_encrypt", "--in_path", "message.txt", "--out_file", "p", *self.SMALL],
            capture_output=True, text=True, env=environment,
        )
        self.assertEqual(encrypted.returncode, 0, encrypted.stdout + encrypted.stderr)
        decrypted = subprocess.run([*command, "public_decrypt", "--encfile", "p.json"], capture_output=True, text=True, env=environment)
        self.assertEqual(decrypted.returncode, 0, decrypted.stdout + decrypted.stderr)
        self.assertEqual(Path("decrypted.txt").read_text(encoding="utf-8"), MESSAGE)
        rejected = subprocess.run([*command, "public_encrypt", "--in_path", "message.txt", "--n", "12"], capture_output=True, text=True, env=environment)
        self.assertEqual(rejected.returncode, 1)
        self.assertNotIn("Traceback", rejected.stdout + rejected.stderr)


class TestMenu(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(directory.name)

    def encrypt(self, mode="", file_type="", nonce="", n="8", q=""):
        answers = ["n", mode, "seed", "", "menu message", "m", file_type, n, "2", "1", "3", nonce, q]
        with patch("builtins.input", side_effect=answers), patch("builtins.print"):
            menu_encrypt_with_public_veinn()

    def test_round_trip_with_custom_q_and_nonce(self):
        nonce = bytes(range(16))
        self.encrypt(mode="CTR", file_type="BIN", nonce=b64encode(nonce).decode(), q="469762049")
        self.assertEqual(read_ciphertext_with_iv("m.bin", "bin")[4], nonce)
        answers = ["n", "seed", "m", "bin", ""]
        with patch("builtins.input", side_effect=answers), patch("builtins.print"):
            menu_decrypt_with_public_veinn()
        self.assertEqual(Path("decrypted.txt").read_text(encoding="utf-8"), "menu message")

    def test_bad_values_are_rejected(self):
        for kwargs in (dict(mode="foo"), dict(file_type="xml"), dict(nonce="@@"), dict(n="12"), dict(q="97")):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self.encrypt(**kwargs)


class TestLatticeCoupling(unittest.TestCase):
    PARAMS = [dict(n=8), dict(n=64), dict(n=64, q=2**31 - 1), dict(n=64, q=MIN_Q), dict(n=64, q=MAX_Q), dict(n=1024)]

    def key(self, **overrides):
        vp = small(**overrides)
        return vp, key_from_seed(b"key one", vp)

    def test_rounding_modulus_discards_about_half_the_bits(self):
        for q, p in ((MIN_Q, 2**8), (1049089, 2**10), (2013265921, 2**15), (MAX_Q, 2**16)):
            with self.subTest(q=q):
                self.assertEqual(rounding_modulus(q), p)

    def test_round_to_p_is_nearest_and_in_range(self):
        for q in (MIN_Q, 2013265921, MAX_Q):
            p = rounding_modulus(q)
            values = np.random.default_rng(0).integers(0, q, 4096, dtype=np.int64)
            rounded = round_to_p(values, q, p)
            self.assertTrue(np.all((rounded >= 0) & (rounded < p)))
            # Lifting back lands within half a step of the input, allowing for wrap-around
            error = (rounded * q / p - values + q / 2) % q - q / 2
            self.assertTrue(np.all(np.abs(error) <= q / p / 2 + 1))

    def test_coupling_inverts_exactly(self):
        rng = np.random.default_rng(1)
        for overrides in self.PARAMS:
            vp, key = self.key(**overrides)
            cp = key.rounds[0].cpls[0]
            for values in (np.zeros(vp.n, dtype=np.int64), np.full(vp.n, vp.q - 1, dtype=np.int64), rng.integers(0, vp.q, vp.n, dtype=np.int64)):
                with self.subTest(**overrides):
                    output = coupling_forward(values, cp, vp, 0)
                    self.assertTrue(np.all((output >= 0) & (output < vp.q)))
                    self.assertTrue(np.array_equal(coupling_inverse(output, cp, vp, 0), values))

    def test_round_function_is_not_linear(self):
        vp, key = self.key(n=64)
        secret = key.rounds[0].cpls[0].mask_a
        rng = np.random.default_rng(2)
        x, y = rng.integers(0, vp.q, (2, 32), dtype=np.int64)
        f = lambda value: lwr_round_function(value, secret, vp.q, 0, b"A")
        self.assertFalse(np.array_equal((f(x) + f(y)) % vp.q, f((x + y) % vp.q)))
        self.assertTrue(f(np.zeros(32, dtype=np.int64)).any())

    def test_round_function_output_depends_only_on_rounded_product(self):
        # Rounding is the lattice part. Low-bit changes to a * s must not reach the output,
        # and a change of a whole rounding step must.
        vp, key = self.key(n=64)
        q, secret = vp.q, key.rounds[0].cpls[0].mask_a
        p = rounding_modulus(q)
        step = q // p
        product = np.random.default_rng(4).integers(0, p - 1, 32, dtype=np.int64) * step
        x = np.arange(32, dtype=np.int64)
        def f(value):
            with patch("src.utils.encryption.ring_convolution", return_value=value):
                return lwr_round_function(x, secret, q, 0, b"A")
        self.assertTrue(np.array_equal(f(product), f(product + 3)))
        moved = product.copy()
        moved[0] += step
        self.assertFalse(np.array_equal(f(product), f(moved)))

    def test_round_function_depends_on_key_layer_and_side(self):
        vp, key = self.key(n=64)
        cp = key.rounds[0].cpls[0]
        x = np.arange(32, dtype=np.int64)
        base = lwr_round_function(x, cp.mask_a, vp.q, 0, b"A")
        for other in (
            lwr_round_function(x, cp.mask_b, vp.q, 0, b"A"),
            lwr_round_function(x, cp.mask_a, vp.q, 1, b"A"),
            lwr_round_function(x, cp.mask_a, vp.q, 0, b"B"),
        ):
            self.assertFalse(np.array_equal(base, other))

    def test_zero_block_is_not_a_fixed_point(self):
        for overrides in ({}, dict(n=64), dict(n=64, rounds=15, layers_per_round=15), dict(n=64, q=MIN_Q)):
            with self.subTest(**overrides):
                vp, key = self.key(**overrides)
                zero = np.zeros(vp.n, dtype=np.int64)
                encrypted = permute_forward(zero, key)
                self.assertGreater(np.mean(encrypted != 0), 0.9)
                other = permute_forward(zero, key_from_seed(b"key two", vp))
                self.assertFalse(np.array_equal(encrypted, other))
                self.assertTrue(np.array_equal(permute_inverse(encrypted, key), zero))

    def test_identical_blocks_at_minimum_depth_differ_from_plaintext(self):
        vp, key = self.key(n=64)
        for word in (0, 1, 65535):
            block = np.full(vp.n, word, dtype=np.int64)
            self.assertGreater(np.mean(permute_forward(block, key) != block), 0.9)

    def test_single_bit_flip_diffuses(self):
        vp, key = self.key(n=64, rounds=4, layers_per_round=2)
        block = np.random.default_rng(3).integers(0, 2**16, vp.n, dtype=np.int64)
        for position in (0, 1, 31, 32, 63):
            flipped = block.copy()
            flipped[position] ^= 1
            a, b = permute_forward(block, key), permute_forward(flipped, key)
            self.assertGreater(np.mean(a != b), 0.95)
            bits = np.unpackbits(((a ^ b) & 0x7FFFFFFF).astype('<u4').view(np.uint8))
            self.assertAlmostEqual(bits.mean(), 0.48, delta=0.05)


class TestKemChoice(CliCase):
    """--kem veinn through the same CLI paths as Kyber."""

    def generate(self, *extra, name="v"):
        return self.run_main("generate_keypair", "--kem", "veinn", "--pubfile", f"{name}_pub.json", "--privfile", f"{name}_priv.json", *extra)

    def test_round_trip_for_each_kem_mode_and_format(self):
        self.assertEqual(self.generate("--n", "64")[0], 0)
        for pubfile, privfile in (("public_key.json", "private_key.json"), ("v_pub.json", "v_priv.json")):
            for mode, file_type in (("cbc", "json"), ("ctr", "bin"), ("cfb", "json"), ("ecb", "bin")):
                with self.subTest(pubfile=pubfile, mode=mode):
                    code, output = self.run_main(
                        "public_encrypt", "--pubfile", pubfile, "--in_path", "message.txt", "--out_file", "k",
                        "--mode", mode, "--file_type", file_type, *self.SMALL,
                    )
                    self.assertEqual(code, 0, output)
                    code, output = self.run_main("public_decrypt", "--privfile", privfile, "--encfile", f"k.{file_type}", "--file_type", file_type)
                    self.assertEqual(code, 0, output)
                    self.assertEqual(Path("decrypted.txt").read_text(encoding="utf-8"), MESSAGE)

    def test_key_files_record_the_kem_and_hide_the_secret(self):
        self.assertEqual(self.generate("--n", "64", "--q", "1049089", name="w")[0], 0)
        public = json.loads(Path("w_pub.json").read_text())
        self.assertEqual((public["kem"], public["params"]), ("veinn", {"n": 64, "q": 1049089}))
        self.assertNotIn("dk", public)
        self.assertIn("dk", json.loads(Path("w_priv.json").read_text()))
        self.assertEqual(set(json.loads(Path("public_key.json").read_text())), {"ek"})

    def test_kem_ring_is_independent_of_cipher_parameters(self):
        self.assertEqual(self.generate("--n", "128", name="i")[0], 0)
        code, output = self.run_main("public_encrypt", "--pubfile", "i_pub.json", "--in_path", "message.txt", "--out_file", "i", "--n", "32", "--rounds", "2", "--layers_per_round", "1", "--shuffle_stride", "5", "--q", "469762049")
        self.assertEqual(code, 0, output)
        code, output = self.run_main("public_decrypt", "--privfile", "i_priv.json", "--encfile", "i.json")
        self.assertEqual(code, 0, output)
        self.assertEqual(Path("decrypted.txt").read_text(encoding="utf-8"), MESSAGE)

    def test_bad_key_options_are_rejected(self):
        for extra, expected in (
            (("--n", "8"), "n >= 32"),
            (("--n", "12"), "n must be"),
            (("--n", "65536"), "n must be"),
            (("--q", "97"), "q must be"),
            (("--q", "2147483648"), "q must be prime"),
            (("--n", "32768", "--q", "65537"), "too small"),
            (("--n", "abc"), "invalid int"),
        ):
            with self.subTest(extra=extra):
                Path("r_pub.json").unlink(missing_ok=True)
                code, output = self.generate(*extra, name="r")
                self.assertNotEqual(code, 0, output)
                self.assertIn(expected, output)
                self.assertFalse(Path("r_pub.json").exists())
        code, output = self.run_main("generate_keypair", "--kem", "rsa")
        self.assertEqual(code, 2)
        self.assertIn("invalid choice", output)
        for extra in (("--n", "64"), ("--q", "65537")):
            code, output = self.run_main("generate_keypair", "--pubfile", "r_pub.json", "--privfile", "r_priv.json", *extra)
            self.assertEqual(code, 1, output)
            self.assertIn("only to the veinn KEM", output)
            self.assertFalse(Path("r_pub.json").exists())

    def test_small_rings_warn_and_default_does_not(self):
        _, output = self.generate("--n", "64", name="s")
        self.assertIn("WARNING", output)
        keypair = generate_keypair("veinn")
        self.assertEqual(keypair["params"], {"n": VeinnParams.n, "q": VeinnParams.q})

    def test_wrong_key_and_tampering_fail(self):
        self.assertEqual(self.generate("--n", "64", name="a")[0], 0)
        self.assertEqual(self.generate("--n", "64", name="b")[0], 0)
        encrypt = ("public_encrypt", "--pubfile", "a_pub.json", "--in_path", "message.txt", "--out_file", "x", *self.SMALL)
        self.assertEqual(self.run_main(*encrypt)[0], 0)
        code, output = self.run_main("public_decrypt", "--privfile", "b_priv.json", "--encfile", "x.json")
        self.assertEqual(code, 1)
        self.assertIn("HMAC", output)
        code, output = self.run_main("public_decrypt", "--privfile", "private_key.json", "--encfile", "x.json")
        self.assertEqual(code, 1)
        self.assertIn("this private key is for kyber", output)
        key = json.loads(Path("key_x.json").read_text())
        ciphertext = json.loads(b64decode(key["enc_seed_b64"]))
        ciphertext["c2"][0] = (ciphertext["c2"][0] + 1) % VeinnParams.q
        tampered = dict(key, enc_seed_b64=b64encode(json.dumps(ciphertext).encode()).decode())
        Path("key_x.json").write_text(json.dumps(tampered))
        code, output = self.run_main("public_decrypt", "--privfile", "a_priv.json", "--encfile", "x.json")
        self.assertEqual(code, 1)  # Implicit rejection gives a different key
        self.assertIn("HMAC", output)
        Path("key_x.json").write_text(json.dumps(dict(key, enc_seed_b64=b64encode(b"not json").decode())))
        code, output = self.run_main("public_decrypt", "--privfile", "a_priv.json", "--encfile", "x.json")
        self.assertEqual(code, 1)
        self.assertIn("Malformed", output)


class TestDepthSweep(unittest.TestCase):
    DEPTHS = [(15, 15), (20, 20), (25, 25), (30, 30), (30, 1), (1, 30), (20, 30), (30, 20)]

    def test_shallowest_allowed_depths(self):
        run_cases(self, [
            dict(n=n, rounds=rounds, layers_per_round=layers)
            for n in (8, 64, 512) for rounds, layers in ((2, 1), (1, 2), (2, 2), (3, 3))
        ])

    def test_small_blocks_at_full_depth(self):
        run_cases(self, [
            dict(n=n, rounds=rounds, layers_per_round=layers)
            for n in (8, 64) for rounds, layers in self.DEPTHS
        ])

    def test_alternate_moduli_at_full_depth(self):
        run_cases(self, [
            dict(n=32, rounds=30, layers_per_round=30, q=q)
            for q in (MIN_Q, 1049089, 2**31 - 1, MAX_Q)
        ])


@unittest.skipUnless(SLOW, "set VEINN_SLOW_TESTS=1 to run the full-size sweep")
class TestFullSizeSweep(CliCase):
    DEPTHS = TestDepthSweep.DEPTHS

    def test_default_parameters_through_the_real_cli(self):
        self._real_cli_round_trip()

    def test_30_by_30_at_default_n_through_the_real_cli(self):
        self._real_cli_round_trip("--rounds", "30", "--layers_per_round", "30")

    def _real_cli_round_trip(self, *extra):
        command = [sys.executable, "-m", "src.main"]
        environment = {**os.environ, "PYTHONPATH": str(ROOT)}
        for mode, file_type in (("cbc", "json"), ("ctr", "bin"), ("cfb", "json"), ("ecb", "bin")):
            with self.subTest(mode=mode, file_type=file_type):
                started = time.time()
                encrypted = subprocess.run(
                    [*command, "public_encrypt", "--in_path", "message.txt", "--out_file", f"f{mode}", "--mode", mode, "--file_type", file_type, *extra],
                    capture_output=True, text=True, env=environment,
                )
                self.assertEqual(encrypted.returncode, 0, encrypted.stdout + encrypted.stderr)
                decrypted = subprocess.run(
                    [*command, "public_decrypt", "--encfile", f"f{mode}.{file_type}", "--file_type", file_type],
                    capture_output=True, text=True, env=environment,
                )
                self.assertEqual(decrypted.returncode, 0, decrypted.stdout + decrypted.stderr)
                self.assertEqual(Path("decrypted.txt").read_text(encoding="utf-8"), MESSAGE)
                print(f"  CLI {extra or 'defaults'} {mode}/{file_type}: {time.time() - started:.1f}s", file=sys.stderr, flush=True)

    def test_veinn_kem_through_the_real_cli(self):
        command = [sys.executable, "-m", "src.main"]
        environment = {**os.environ, "PYTHONPATH": str(ROOT)}
        started = time.time()
        generated = subprocess.run(
            [*command, "generate_keypair", "--kem", "veinn", "--pubfile", "vp.json", "--privfile", "vs.json"],
            capture_output=True, text=True, env=environment,
        )
        self.assertEqual(generated.returncode, 0, generated.stdout + generated.stderr)
        for extra in ((), ("--rounds", "30", "--layers_per_round", "30")):
            encrypted = subprocess.run(
                [*command, "public_encrypt", "--pubfile", "vp.json", "--in_path", "message.txt", "--out_file", "fv", *extra],
                capture_output=True, text=True, env=environment,
            )
            self.assertEqual(encrypted.returncode, 0, encrypted.stdout + encrypted.stderr)
            decrypted = subprocess.run(
                [*command, "public_decrypt", "--privfile", "vs.json", "--encfile", "fv.json"],
                capture_output=True, text=True, env=environment,
            )
            self.assertEqual(decrypted.returncode, 0, decrypted.stdout + decrypted.stderr)
            self.assertEqual(Path("decrypted.txt").read_text(encoding="utf-8"), MESSAGE)
            print(f"  CLI veinn KEM {extra or 'defaults'}: {time.time() - started:.1f}s", file=sys.stderr, flush=True)

    def test_seed_commands_and_binary_file_through_the_real_cli(self):
        command = [sys.executable, "-m", "src.main"]
        environment = {**os.environ, "PYTHONPATH": str(ROOT)}
        Path("full.bin").write_bytes(bytes(range(256)) * 40)
        for extra in ((), ("--rounds", "30", "--layers_per_round", "30")):
            started = time.time()
            encrypted = subprocess.run(
                [*command, "veinn_encrypt", "--seed", "s", "--in_path", "full.bin", "--out_file", "fb", "--file_type", "bin", *extra],
                capture_output=True, text=True, env=environment,
            )
            self.assertEqual(encrypted.returncode, 0, encrypted.stdout + encrypted.stderr)
            decrypted = subprocess.run(
                [*command, "veinn_decrypt", "--seed", "s", "--encfile", "fb.bin", "--file_type", "bin", "--out_path", "full.out"],
                capture_output=True, text=True, env=environment,
            )
            self.assertEqual(decrypted.returncode, 0, decrypted.stdout + decrypted.stderr)
            self.assertEqual(Path("full.out").read_bytes(), Path("full.bin").read_bytes())
            print(f"  CLI seed/binary {extra or 'defaults'}: {time.time() - started:.1f}s", file=sys.stderr, flush=True)

    def test_depth_grid_at_512(self):
        run_cases(self, [dict(n=512, rounds=r, layers_per_round=l) for r, l in self.DEPTHS])

    def test_depth_grid_at_2048(self):
        run_cases(self, [dict(rounds=r, layers_per_round=l) for r, l in self.DEPTHS])

    def test_alternate_moduli_at_2048(self):
        run_cases(self, [dict(rounds=20, layers_per_round=20, q=q) for q in (MIN_Q, 1049089, 2**31 - 1, MAX_Q)])

    def test_every_n_at_default_depth(self):
        run_cases(self, [dict(n=n) for n in (8, 16, 32, 64, 128, 256, 512, 1024, 4096)])

    def test_largest_n_runs(self):
        run_cases(self, [dict(n=MAX_N, rounds=1, layers_per_round=2)])


if __name__ == "__main__":
    unittest.main()
