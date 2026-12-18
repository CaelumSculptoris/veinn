"""Tests for the web interface's backend: the workspace, its operations, and request checks."""
import io
import json
import os
import pickle
import re
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import web
from src.core import decrypt_with_priv, decrypt_with_public_veinn, encrypt_with_pub, encrypt_with_public_veinn
from src.models import VeinnParams
from src.utils.keygen import generate_keypair, public_key_file
from src.utils.keystore import load_keystore

SMALL = {"n": 64, "rounds": 1, "layers_per_round": 2, "shuffle_stride": 15, "q": 2013265921}


class Exploit:
    def __reduce__(self):
        return (Path("pwned").touch, ())


class WorkspaceTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(directory.name)

    def by_name(self):
        return {record["name"]: record for record in web.list_files()["files"]}

    def upload(self, name, content):
        return web.receive_upload(name, io.BytesIO(content), len(content))

    def encrypt_seed(self, out_file="note.txt", message="hello", seed="secret", **options):
        return web.run_operation({"operation": "encrypt_veinn", "seed": seed, "message": message, "out_file": out_file, **SMALL, **options})


class TestFileNames(WorkspaceTestCase):
    def test_rejects_names_that_leave_the_workspace(self):
        for name in ("../x", "/etc/passwd", "a/b", "a\\b", ".hidden", "", " ", "a\nb", None, 7, "x" * 201):
            with self.subTest(name=name), self.assertRaises(ValueError):
                web.workspace_name(name)

    def test_accepts_ordinary_names(self):
        for name in ("photo.jpg", "report (1).pdf", "résumé.txt"):
            self.assertEqual(web.workspace_name(name), name)

    def test_operations_reject_outside_paths(self):
        outside = tempfile.NamedTemporaryFile(suffix=".txt")
        self.addCleanup(outside.close)
        with self.assertRaises(ValueError):
            self.encrypt_seed(message="", in_path=outside.name)
        with self.assertRaises(ValueError):
            self.encrypt_seed(out_file="../escape")
        self.assertFalse(Path("../escape.json").exists())


class TestClassification(WorkspaceTestCase):
    def test_seed_ciphertext_is_grouped_with_its_key_file(self):
        self.encrypt_seed()
        records = self.by_name()
        self.assertEqual(list(records), ["note.txt.json"])
        record = records["note.txt.json"]
        self.assertEqual(record["type"], "ciphertext")
        self.assertEqual(record["sidecar"], "key_note.txt.json")
        self.assertEqual(record["ciphertext"]["method"], "seed")
        self.assertEqual(record["ciphertext"]["params"]["n"], 64)
        self.assertEqual(record["ciphertext"]["format"], 2)
        self.assertLess(abs(record["ciphertext"]["encrypted_at"] - time.time()), 60)

    def test_public_key_ciphertext_reports_its_kem(self):
        web.run_operation({"operation": "generate_keypair", "pubfile": "p.json", "privfile": "s.json"})
        web.run_operation({"operation": "encrypt_public", "pubfile": "p.json", "message": "m", "out_file": "c", **SMALL})
        records = self.by_name()
        self.assertEqual(records["c.json"]["ciphertext"]["method"], "private_key")
        self.assertEqual(records["c.json"]["ciphertext"]["kem"], "kyber")
        self.assertEqual(records["p.json"]["type"], "public_key")
        self.assertEqual(records["s.json"]["type"], "private_key")

    def test_a_ciphertext_missing_either_file_is_incomplete(self):
        for missing, kept in (("key_a.json", "a.json"), ("a.json", "key_a.json")):
            with self.subTest(missing=missing):
                self.encrypt_seed(out_file="a")
                os.remove(missing)
                record = self.by_name()[kept]
                self.assertEqual((record["type"], record["missing"]), ("incomplete", missing))
                os.remove(kept)

    def test_unrelated_and_malformed_files_are_other(self):
        for name, content in (("a.txt", b"text"), ("b.json", b"{broken"), ("c.json", b'{"name": "x"}'), ("d.bin", b"\x80\x04junk"), ("key_e.json", b"{}")):
            Path(name).write_bytes(content)
        self.assertEqual({record["type"] for record in self.by_name().values()}, {"other"})

    def test_keystore_lists_its_entries(self):
        web.run_operation({"operation": "create_keystore", "keystore": "ks", "passphrase": "pw"})
        web.run_operation({"operation": "generate_keypair", "pubfile": "p.json", "keystore": "ks", "passphrase": "pw", "key_name": "me"})
        self.assertEqual(self.by_name()["ks"]["entries"], ["me"])


class TestRoundTrips(WorkspaceTestCase):
    def test_seed_message(self):
        self.encrypt_seed()
        result = web.run_operation({"operation": "decrypt_veinn", "seed": "secret", "enc_file": "note.txt.json", "out_path": "out.txt", "validity_window": 3600})
        self.assertEqual(result["preview"], "hello")
        self.assertTrue(result["is_text"])
        self.assertEqual(Path("out.txt").read_text(), "hello")

    def test_binary_file_in_binary_format(self):
        original = bytes(range(256)) * 3
        self.upload("data.bin", original)
        web.run_operation({"operation": "encrypt_veinn", "seed": "s", "in_path": "data.bin", "out_file": "enc", "file_type": "bin", **SMALL})
        result = web.run_operation({"operation": "decrypt_veinn", "seed": "s", "enc_file": "enc.bin", "out_path": "back.bin", "validity_window": 3600})
        self.assertFalse(result["is_text"])
        self.assertIsNone(result["preview"])
        self.assertEqual(Path("back.bin").read_bytes(), original)

    def test_keypair_in_new_keystore(self):
        result = web.run_operation({"operation": "generate_keypair", "pubfile": "p.json", "keystore": "ks", "new_keystore": True, "passphrase": "pw", "key_name": "me"})
        self.assertEqual(result["public_key"], "p.json")
        self.assertNotIn("dk", json.loads(Path("p.json").read_text()))
        web.run_operation({"operation": "encrypt_public", "pubfile": "p.json", "message": "m", "out_file": "c", **SMALL})
        decrypted = web.run_operation({"operation": "decrypt_private", "enc_file": "c.json", "keystore": "ks", "passphrase": "pw", "key_name": "me", "out_path": "o", "validity_window": 60})
        self.assertEqual(decrypted["preview"], "m")

    def test_seed_saved_in_keystore(self):
        web.run_operation({"operation": "create_keystore", "keystore": "ks", "passphrase": "pw"})
        login = {"keystore": "ks", "passphrase": "pw", "key_name": "shared"}
        web.run_operation({"operation": "encrypt_veinn", "message": "m", "out_file": "c", **login, **SMALL})
        self.assertEqual(self.by_name()["ks"]["entries"], ["shared"])
        decrypted = web.run_operation({"operation": "decrypt_veinn", "enc_file": "c.json", "out_path": "o", "validity_window": 60, **login})
        self.assertEqual(decrypted["preview"], "m")

    def test_long_text_preview_is_truncated(self):
        original = web.MAX_PREVIEW_CHARS
        web.MAX_PREVIEW_CHARS = 10
        self.addCleanup(setattr, web, "MAX_PREVIEW_CHARS", original)
        self.encrypt_seed(message="x" * 50)
        result = web.run_operation({"operation": "decrypt_veinn", "seed": "secret", "enc_file": "note.txt.json", "out_path": "o", "validity_window": 60})
        self.assertEqual(len(result["preview"]), 10)
        self.assertTrue(result["truncated"])


class TestProtectedFiles(WorkspaceTestCase):
    def test_encrypt_refuses_to_replace_files(self):
        self.encrypt_seed(out_file="c")
        before = Path("c.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self.encrypt_seed(out_file="c")
        self.assertEqual(Path("c.json").read_bytes(), before)

    def test_decrypt_refuses_to_replace_files(self):
        self.encrypt_seed(out_file="c")
        Path("taken.txt").write_text("keep")
        with self.assertRaises(FileExistsError):
            web.run_operation({"operation": "decrypt_veinn", "seed": "secret", "enc_file": "c.json", "out_path": "taken.txt", "validity_window": 60})
        self.assertEqual(Path("taken.txt").read_text(), "keep")

    def test_keystore_and_keypair_refuse_to_replace_files(self):
        web.run_operation({"operation": "create_keystore", "keystore": "ks", "passphrase": "pw"})
        before = Path("ks").read_bytes()
        with self.assertRaises(FileExistsError):
            web.run_operation({"operation": "create_keystore", "keystore": "ks", "passphrase": "other"})
        self.assertEqual(Path("ks").read_bytes(), before)
        web.run_operation({"operation": "generate_keypair", "pubfile": "p.json", "privfile": "s.json"})
        with self.assertRaises(FileExistsError):
            web.run_operation({"operation": "generate_keypair", "pubfile": "p2.json", "privfile": "s.json"})
        self.assertFalse(Path("p2.json").exists())

    def test_keystore_entry_is_not_replaced(self):
        login = {"keystore": "ks", "passphrase": "pw", "key_name": "me"}
        web.run_operation({"operation": "generate_keypair", "pubfile": "p.json", "new_keystore": True, **login})
        before = Path("ks").read_bytes()
        with self.assertRaises(FileExistsError):
            web.run_operation({"operation": "generate_keypair", "pubfile": "p2.json", **login})
        self.assertEqual(Path("ks").read_bytes(), before)

    def test_wrong_passphrase_cannot_add_to_a_keystore(self):
        web.run_operation({"operation": "generate_keypair", "pubfile": "p.json", "keystore": "ks", "new_keystore": True, "passphrase": "pw", "key_name": "me"})
        with self.assertRaisesRegex(ValueError, "passphrase"):
            web.run_operation({"operation": "generate_keypair", "pubfile": "p2.json", "keystore": "ks", "passphrase": "typo", "key_name": "two"})
        with self.assertRaisesRegex(ValueError, "passphrase"):
            web.run_operation({"operation": "encrypt_veinn", "message": "m", "out_file": "c", "keystore": "ks", "passphrase": "typo", "key_name": "new", **SMALL})
        self.assertEqual(self.by_name()["ks"]["entries"], ["me"])

    def test_private_material_is_owner_only(self):
        web.run_operation({"operation": "generate_keypair", "pubfile": "p.json", "privfile": "s.json"})
        web.run_operation({"operation": "create_keystore", "keystore": "ks", "passphrase": "pw"})
        for name in ("s.json", "ks"):
            self.assertEqual(os.stat(name).st_mode & 0o077, 0, name)

    def test_keystore_with_code_in_it_does_not_run(self):
        Path("evil").write_bytes(pickle.dumps(Exploit()))
        self.assertEqual(self.by_name()["evil"]["type"], "other")
        with self.assertRaisesRegex(ValueError, "not a keystore"):
            load_keystore("pw", "evil")
        self.assertFalse(Path("pwned").exists())


class TestUploads(WorkspaceTestCase):
    def test_saves_and_tolerates_identical_reupload(self):
        self.assertEqual(self.upload("a.txt", b"one")["files"], ["a.txt"])
        self.assertEqual(self.upload("a.txt", b"one")["files"], ["a.txt"])
        self.assertEqual(Path("a.txt").read_bytes(), b"one")

    def test_different_file_with_same_name_is_refused(self):
        self.upload("a.txt", b"one")
        with self.assertRaises(FileExistsError):
            self.upload("a.txt", b"two")
        self.assertEqual(Path("a.txt").read_bytes(), b"one")

    def test_oversized_and_truncated_uploads_leave_nothing(self):
        with self.assertRaisesRegex(ValueError, "at most"):
            web.receive_upload("big", io.BytesIO(b""), web.MAX_UPLOAD_BYTES + 1)
        with self.assertRaisesRegex(ValueError, "ended early"):
            web.receive_upload("short", io.BytesIO(b"abc"), 10)
        self.assertEqual(os.listdir("."), [])

    def test_bundle_round_trip(self):
        self.encrypt_seed(out_file="c")
        bundle = web.bundle_bytes("c.json")
        web.delete_file("c.json")
        self.assertEqual(os.listdir("."), [])
        self.assertEqual(sorted(self.upload("c.json.zip", bundle)["files"]), ["c.json", "key_c.json"])
        self.assertEqual(self.by_name()["c.json"]["type"], "ciphertext")
        self.assertEqual(sorted(os.listdir(".")), ["c.json", "key_c.json"])

    def test_other_zip_is_kept_whole(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("a.txt", "a")
            archive.writestr("b.txt", "b")
        self.upload("photos.zip", buffer.getvalue())
        self.assertEqual(os.listdir("."), ["photos.zip"])

    def test_bundle_cannot_write_outside_the_workspace(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("../x.json", "a")
            archive.writestr("key_../x.json", "b")
        with self.assertRaises(ValueError):
            self.upload("evil.zip", buffer.getvalue())
        self.assertEqual(os.listdir("."), [])


class TestErrors(WorkspaceTestCase):
    def test_wrong_seed(self):
        self.encrypt_seed(out_file="c")
        with self.assertRaises(ValueError) as caught:
            web.run_operation({"operation": "decrypt_veinn", "seed": "wrong", "enc_file": "c.json", "out_path": "o", "validity_window": 60})
        self.assertEqual(web.describe_error(caught.exception)["code"], "authentication")
        self.assertFalse(Path("o").exists())

    def test_expired_file(self):
        self.encrypt_seed(out_file="c")
        sidecar = json.loads(Path("key_c.json").read_text())
        sidecar["timestamp"] -= 7200
        Path("key_c.json").write_text(json.dumps(sidecar))
        with self.assertRaises(ValueError) as caught:
            web.run_operation({"operation": "decrypt_veinn", "seed": "secret", "enc_file": "c.json", "out_path": "o", "validity_window": 3600})
        self.assertEqual(web.describe_error(caught.exception)["code"], "expired")

    def test_messages_have_no_terminal_colours(self):
        with self.assertRaises(ValueError) as caught:
            web.run_operation({"operation": "validate_options", **SMALL, "n": 63})
        self.assertNotIn("\x1b", web.describe_error(caught.exception)["error"])

    def test_validate_options(self):
        strong = web.run_operation({"operation": "validate_options", **SMALL, "n": 2048})
        self.assertTrue(strong["security"]["recommended"])
        self.assertEqual(strong["security"]["capped"], 256)
        self.assertFalse(web.run_operation({"operation": "validate_options", **SMALL})["security"]["recommended"])
        for bad in ({"n": 63}, {"n": "abc"}, {"q": 65538}, {"q": 65537}, {"q": 2147483647}, {"shuffle_stride": 2}, {"mode": "xts"}, {"nonce": "short"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                web.run_operation({"operation": "validate_options", **SMALL, **bad})


class TestOverlappingJobs(WorkspaceTestCase):
    """A job keeps running if its page closes, so a retry can overlap with it."""

    def start_blocked_encrypt(self, **options):
        release, started, results = threading.Event(), threading.Event(), {}
        real = web.encrypt_with_public_veinn

        def blocked(**arguments):
            started.set()
            release.wait(30)
            return real(**arguments)

        patcher = mock.patch.object(web, "encrypt_with_public_veinn", blocked)
        patcher.start()
        self.addCleanup(patcher.stop)
        thread = threading.Thread(target=lambda: results.update(first=self.encrypt_seed(seed="first", message="first", **options)))
        thread.start()
        self.assertTrue(started.wait(30))
        return release, thread, results

    def test_later_job_cannot_take_a_name_in_use(self):
        release, thread, results = self.start_blocked_encrypt(out_file="same")
        try:
            with self.assertRaisesRegex(FileExistsError, "still being written"):
                self.encrypt_seed(seed="second", message="second", out_file="same")
        finally:
            release.set()
            thread.join()
        self.assertEqual(results["first"]["output"], "same.json")
        decrypted = web.run_operation({"operation": "decrypt_veinn", "seed": "first", "enc_file": "same.json", "out_path": "o", "validity_window": 60})
        self.assertEqual(decrypted["preview"], "first")

    def test_name_is_released_after_a_job(self):
        self.encrypt_seed(out_file="a")
        web.delete_file("a.json")
        self.encrypt_seed(out_file="a")
        with mock.patch.object(web, "encrypt_with_public_veinn", side_effect=ValueError("boom")), self.assertRaises(ValueError):
            self.encrypt_seed(out_file="b")
        self.encrypt_seed(out_file="b")
        self.assertEqual(web._reserved_outputs, set())

    def test_decrypt_output_is_reserved(self):
        self.encrypt_seed(out_file="c")
        with web.reserved_outputs("o"), self.assertRaisesRegex(FileExistsError, "still being written"):
            web.run_operation({"operation": "decrypt_veinn", "seed": "secret", "enc_file": "c.json", "out_path": "o", "validity_window": 60})

    def test_failed_write_leaves_no_partial_pair(self):
        self.encrypt_seed(out_file="c")
        before = {name: Path(name).read_bytes() for name in os.listdir(".")}
        real_dump = json.dump
        calls = []

        def fail_on_payload(*args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise OSError("disk full")
            return real_dump(*args, **kwargs)

        vp = VeinnParams(**SMALL)
        with mock.patch("src.core.json.dump", fail_on_payload), self.assertRaises(OSError):
            encrypt_with_public_veinn("other", "json", message="m", vp=vp, out_file="c")
        self.assertEqual({name: Path(name).read_bytes() for name in os.listdir(".")}, before)


class TestCipherSettingsOverride(WorkspaceTestCase):
    def decrypt(self, **options):
        return web.run_operation({"operation": "decrypt_veinn", "seed": "secret", "enc_file": "c.json", "out_path": "o", "validity_window": 60, **options})

    def test_the_files_own_values_are_not_an_override(self):
        self.encrypt_seed(out_file="c")
        result = self.decrypt(params_override={key: str(value) for key, value in SMALL.items()})
        self.assertFalse(result["settings_overridden"])
        self.assertEqual(result["preview"], "hello")

    def test_a_correct_decrypt_is_not_flagged(self):
        self.encrypt_seed(out_file="c")
        self.assertFalse(self.decrypt()["settings_overridden"])

    def test_override_reaches_the_cipher_and_changes_the_result(self):
        self.encrypt_seed(out_file="c")
        try:
            result = self.decrypt(params_override={**SMALL, "rounds": 2})
        except ValueError as error:
            self.assertEqual(web.describe_error(error)["code"], "settings")
            self.assertFalse(Path("o").exists())
        else:
            # Meaningless bytes can pass the padding check by chance, about 1 time in 256
            self.assertTrue(result["settings_overridden"])
            self.assertNotEqual(result["preview"], "hello")

    def test_wrong_block_size_is_explained(self):
        for file_type in ("json", "bin"):
            with self.subTest(file_type=file_type):
                self.encrypt_seed(out_file=f"c_{file_type}", file_type=file_type)
                with self.assertRaises(ValueError) as caught:
                    self.decrypt(enc_file=f"c_{file_type}.{file_type}", params_override={**SMALL, "n": 128})
                self.assertEqual(web.describe_error(caught.exception)["code"], "settings")

    def test_invalid_override_is_rejected(self):
        self.encrypt_seed(out_file="c")
        for bad in ({"n": 63}, {"q": 65538}, {"shuffle_stride": 2}, {"rounds": "many"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.decrypt(params_override={**SMALL, **bad})
        self.assertFalse(Path("o").exists())

    def test_override_does_not_bypass_authentication(self):
        self.encrypt_seed(out_file="c")
        with self.assertRaises(ValueError) as caught:
            self.decrypt(seed="wrong", params_override={**SMALL, "rounds": 2})
        self.assertEqual(web.describe_error(caught.exception)["code"], "authentication")
        sidecar = json.loads(Path("key_c.json").read_text())
        sidecar["veinn_metadata"]["rounds"] = 2
        Path("key_c.json").write_text(json.dumps(sidecar))
        with self.assertRaises(ValueError) as caught:
            self.decrypt()
        self.assertEqual(web.describe_error(caught.exception)["code"], "authentication")

    def test_private_key_decrypt_accepts_override(self):
        web.run_operation({"operation": "generate_keypair", "pubfile": "p.json", "privfile": "s.json"})
        web.run_operation({"operation": "encrypt_public", "pubfile": "p.json", "message": "m", "out_file": "c", **SMALL})
        decrypt = {"operation": "decrypt_private", "enc_file": "c.json", "privfile": "s.json", "out_path": "o", "validity_window": 60}
        self.assertEqual(web.run_operation({**decrypt, "params_override": SMALL})["preview"], "m")
        os.remove("o")
        try:
            result = web.run_operation({**decrypt, "params_override": {**SMALL, "rounds": 2}})
        except ValueError as error:
            self.assertEqual(web.describe_error(error)["code"], "settings")
        else:
            self.assertTrue(result["settings_overridden"])


class TestCustomParameterRoundTrips(WorkspaceTestCase):
    """Custom settings through the same backend calls the wizard makes, as the strings its form sends."""

    def test_round_trips(self):
        message = bytes(range(256)) * 3 + b"\xff\xff\x80\x00tail"
        Path("in").write_bytes(message)
        cases = [
            {"n": 8, "rounds": "2", "layers_per_round": "1", "shuffle_stride": "3", "q": "269221889"},
            {"n": 16, "rounds": "1", "layers_per_round": "2", "shuffle_stride": "15", "q": "469762049"},
            {"n": 64, "rounds": "2", "layers_per_round": "2", "shuffle_stride": "17", "q": "998244353"},
            {"n": 128, "rounds": "3", "layers_per_round": "1", "shuffle_stride": "255", "q": "1811939329"},
            {"n": 32, "rounds": "2", "layers_per_round": "2", "shuffle_stride": "32767", "q": "3036413953"},
            {"n": 256, "rounds": "1", "layers_per_round": "3", "shuffle_stride": "5", "q": "2013265921"},
        ]
        for index, case in enumerate(cases):
            for file_type in ("json", "bin"):
                for mode in ("tweak", "cbc", "ctr", "cfb", "ecb"):
                    with self.subTest(case=case, file_type=file_type, mode=mode):
                        web.run_operation({"operation": "validate_options", **case, "mode": mode})
                        name = f"e{index}{mode}"
                        output = web.run_operation({"operation": "encrypt_veinn", "seed": "s", "in_path": "in", "out_file": name, "file_type": file_type, "mode": mode, **case})["output"]
                        web.run_operation({"operation": "decrypt_veinn", "seed": "s", "enc_file": output, "out_path": f"{output}.out", "validity_window": 60})
                        self.assertEqual(Path(f"{output}.out").read_bytes(), message)


class TestDefaultParameters(WorkspaceTestCase):
    """The real VeinnParams defaults, end to end."""
    message = bytes(range(256)) * 16 + b"\xff\xff\x80\x00 past one block"

    def test_web_defaults_match_veinnparams(self):
        self.assertEqual(web._params({}), VeinnParams())
        source = (Path(__file__).parent.parent / "web" / "flows" / "Encrypt.jsx").read_text()
        standard = re.search(r"const STANDARD = \{(.*?)\}", source).group(1)
        for key in ("n", "rounds", "layers_per_round", "shuffle_stride", "q"):
            self.assertEqual(int(re.search(rf"\b{key}: (\d+)", standard).group(1)), getattr(VeinnParams(), key), key)

    def test_shared_secret(self):
        Path("in").write_bytes(self.message)
        output = encrypt_with_public_veinn("secret", "json", in_path="in", vp=VeinnParams(), out_file="c")
        self.assertEqual(json.loads(Path(f"key_{output}").read_text())["veinn_metadata"]["n"], VeinnParams.n)
        decrypt_with_public_veinn("secret", "json", output, VeinnParams.valid, out_path="out")
        self.assertEqual(Path("out").read_bytes(), self.message)

    def test_kyber_public_key_binary_format(self):
        keypair = generate_keypair()
        Path("pub.json").write_text(json.dumps(public_key_file(keypair)))
        Path("priv.json").write_text(json.dumps(keypair))
        output = encrypt_with_pub("pub.json", "bin", message="default kyber ✓", vp=VeinnParams(), out_file="c")
        result = decrypt_with_priv(None, "priv.json", output, None, None, "bin", VeinnParams.valid, out_path="out")
        self.assertEqual(result["text"], "default kyber ✓")

    def test_veinn_kem_with_default_ring(self):
        keypair = generate_keypair("veinn")
        self.assertEqual(keypair["params"], {"n": VeinnParams.n, "q": VeinnParams.q})
        Path("pub.json").write_text(json.dumps(public_key_file(keypair)))
        Path("priv.json").write_text(json.dumps(keypair))
        output = encrypt_with_pub("pub.json", "json", message="default veinn kem", vp=VeinnParams(), out_file="c")
        result = decrypt_with_priv(None, "priv.json", output, None, None, "json", VeinnParams.valid, out_path="out")
        self.assertEqual(result["text"], "default veinn kem")


class TestRequestChecks(unittest.TestCase):
    def test_request_allowed(self):
        allowed = web.LOCAL_HOSTS
        for host, origin, expected in (
            ("127.0.0.1:8765", None, True),
            ("localhost:5173", "http://localhost:5173", True),
            ("[::1]:8765", "http://[::1]:8765", True),
            ("127.0.0.1:8765", "https://evil.example", False),
            ("evil.example", None, False),
            ("evil.example:8765", "http://evil.example:8765", False),
            ("127.0.0.1.evil.example", None, False),
            (None, None, False),
            ("[bad", None, False),
        ):
            with self.subTest(host=host, origin=origin):
                self.assertEqual(web.request_allowed(host, origin, allowed), expected)


if __name__ == "__main__":
    unittest.main()
