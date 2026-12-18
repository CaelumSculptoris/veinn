"""Local browser interface for the VEINN research prototype."""

from __future__ import annotations

import filecmp
import io
import json
import mimetypes
import os
import re
import sys
import tempfile
import threading
import traceback
import zipfile
from base64 import b64decode
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from cryptography.fernet import InvalidToken

from src.core import (
    decrypt_with_priv,
    decrypt_with_public_veinn,
    encrypt_with_pub,
    encrypt_with_public_veinn,
    parse_nonce,
    validate_mode,
    veinn_from_seed,
)
from src.models import DEFAULT_MODE, VeinnParams
from src.utils.keygen import generate_keypair, public_key_file
from src.utils.lattice import validate_lattice_params
from src.utils.security_estimate import estimate_round_function
from src.utils.keystore import (
    create_keystore,
    load_keystore,
    load_or_create_seed,
    read_keystore_file,
    retrieve_seed,
    store_key_in_keystore,
)

ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "web" / "dist"
DEFAULT_DATA_DIR = ROOT / "workspace"
MAX_UPLOAD_BYTES = 64 * 1024 * 1024
MAX_PREVIEW_CHARS = 200_000
MAX_KEY_FILE_BYTES = 8 * 1024 * 1024  # Larger JSON files are never keys, so they are not parsed
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")


# -----------------------------
# Workspace files
# -----------------------------
# Every file the interface touches is named relative to the workspace, the current
# directory of the server, so requests cannot reach anything outside it.
def workspace_name(name: object, label: str = "File name") -> str:
    """Return name if it is a single visible file name, otherwise raise ValueError."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label} is required.")
    invalid = (
        name != os.path.basename(name)
        or "\\" in name
        or name.startswith(".")
        or any(ord(character) < 32 for character in name)
        or len(name.encode("utf-8")) > 200
    )
    if invalid:
        raise ValueError(f"{label} must be a plain file name, without folders or a leading dot.")
    return name


def existing_file(name: object, label: str = "File") -> str:
    name = workspace_name(name, label)
    if not os.path.isfile(name):
        raise ValueError(f"{name} is not in the workspace.")
    return name


def ensure_free(*names: str) -> None:
    """Refuse to replace a file: keys and ciphertexts cannot be recovered once overwritten."""
    for name in names:
        if os.path.lexists(name):
            raise FileExistsError(f"{name} already exists. Choose another name.")


_reserved_outputs: set[str] = set()
_reserved_lock = threading.Lock()


@contextmanager
def reserved_outputs(*names: str):
    """
    Claim output names for the length of a job.

    Jobs can run for minutes and keep going if the page that started them is closed. A
    name only checked at the start would let an earlier job overwrite a later one's output.
    """
    with _reserved_lock:
        for name in names:
            if name in _reserved_outputs:
                raise FileExistsError(f"{name} is still being written by an earlier job. Choose another name, or wait for that job to finish.")
        ensure_free(*names)
        _reserved_outputs.update(names)
    try:
        yield
    finally:
        with _reserved_lock:
            _reserved_outputs.difference_update(names)


def sidecar_name(name: str) -> str:
    return f"key_{name}"


def write_private_json(name: str, data: dict) -> None:
    """Create a JSON file only the owner can read, refusing to replace an existing one."""
    with os.fdopen(os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
        json.dump(data, file)


def read_sidecar(name: str) -> dict | None:
    """Return the parsed key_ file for a ciphertext, or None if it is not one."""
    try:
        with open(name) as file:
            sidecar = json.load(file)
        b64decode(sidecar["enc_seed_b64"], validate=True)
        valid = isinstance(sidecar["veinn_metadata"], dict) and isinstance(sidecar["timestamp"], (int, float))
        return sidecar if valid else None
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None


def ciphertext_summary(name: str, sidecar: dict) -> dict:
    """Describe a ciphertext for display. Nothing here is authenticated until decryption."""
    metadata = sidecar["veinn_metadata"]
    needs_private_key = bool(sidecar["enc_seed_b64"])
    return {
        "method": "private_key" if needs_private_key else "seed",
        "kem": metadata.get("kem", "kyber") if needs_private_key else None,
        "encrypted_at": sidecar["timestamp"],
        "file_type": name.rsplit(".", 1)[-1],
        "format": metadata.get("format", 1),
        "chaining_mode": metadata.get("chaining_mode", "ecb"),
        "params": {key: metadata.get(key) for key in ("n", "rounds", "layers_per_round", "shuffle_stride", "q")},
    }


def classify_file(name: str, entries: set[str]) -> dict | None:
    """Work out what a workspace file is. Returns None for a key_ file listed with its ciphertext."""
    stat = os.stat(name)
    record = {"name": name, "type": "other", "size": stat.st_size, "modified": stat.st_mtime}
    has_ciphertext_extension = name.endswith((".json", ".bin"))
    with open(name, "rb") as file:
        head = file.read(16)

    if name.startswith("key_") and has_ciphertext_extension and stat.st_size <= MAX_KEY_FILE_BYTES and read_sidecar(name):
        partner = name.removeprefix("key_")
        if partner in entries:
            return None
        return {**record, "type": "incomplete", "missing": partner}

    if has_ciphertext_extension and sidecar_name(name) in entries:
        sidecar_path = sidecar_name(name)
        sidecar = read_sidecar(sidecar_path) if os.path.getsize(sidecar_path) <= MAX_KEY_FILE_BYTES else None
        if sidecar:
            return {
                **record,
                "type": "ciphertext",
                "sidecar": sidecar_path,
                "size": stat.st_size + os.path.getsize(sidecar_path),
                "ciphertext": ciphertext_summary(name, sidecar),
            }

    if has_ciphertext_extension and head.startswith((b'{"encrypted"', b"VEINN")):
        return {**record, "type": "incomplete", "missing": sidecar_name(name)}

    if head.startswith(b"\x80"):
        try:
            return {**record, "type": "keystore", "entries": sorted(read_keystore_file(name)["keys"])}
        except ValueError:
            return record

    if head.startswith(b"{") and stat.st_size <= MAX_KEY_FILE_BYTES:
        try:
            with open(name) as file:
                data = json.load(file)
        except (ValueError, RecursionError):
            return record
        if isinstance(data, dict) and "ek" in data:
            return {**record, "type": "private_key" if "dk" in data else "public_key", "kem": data.get("kem", "kyber")}
    return record


def list_files() -> dict:
    names = {entry.name for entry in os.scandir(".") if entry.is_file() and not entry.name.startswith(".")}
    records = []
    for name in names:
        try:
            record = classify_file(name, names)
        except OSError:
            continue
        if record:
            records.append(record)
    records.sort(key=lambda record: record["modified"], reverse=True)
    return {"workspace": os.getcwd(), "files": records}


def delete_file(name: object) -> dict:
    name = existing_file(name)
    record = classify_file(name, {entry.name for entry in os.scandir(".")})
    os.remove(name)
    if record and record.get("sidecar"):
        os.remove(record["sidecar"])
    return {"deleted": name}


def bundle_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo] | None:
    """Return the members if the archive is exactly a ciphertext and its key_ file."""
    members = archive.infolist()
    if len(members) != 2:
        return None
    first, second = sorted(members, key=lambda member: len(member.filename))
    return members if second.filename == sidecar_name(first.filename) else None


def store_upload(name: str, source: Path) -> None:
    """Move a finished upload into place. Re-sending an identical file is not an error."""
    if os.path.lexists(name):
        if not filecmp.cmp(name, source, shallow=False):
            raise FileExistsError(f"A different file named {name} is already in the workspace. Rename or delete one of them.")
        return
    os.replace(source, name)


def unpack_bundle(archive: zipfile.ZipFile, members: list[zipfile.ZipInfo]) -> list[str]:
    if sum(member.file_size for member in members) > 4 * MAX_UPLOAD_BYTES:
        raise ValueError("This bundle is too large to unpack.")
    names = [workspace_name(member.filename) for member in members]
    for member, name in zip(members, names):
        with tempfile.NamedTemporaryFile(dir=".", prefix=".upload-", delete=False) as temporary:
            temporary.write(archive.read(member))
        path = Path(temporary.name)
        try:
            store_upload(name, path)
        finally:
            path.unlink(missing_ok=True)
    return names


def receive_upload(name: object, stream: io.BufferedIOBase, size: int) -> dict:
    """Save an uploaded file. A VEINN bundle is unpacked into its two files; other zips are kept whole."""
    name = workspace_name(name)
    if size > MAX_UPLOAD_BYTES:
        raise ValueError(f"Files can be at most {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    with tempfile.NamedTemporaryFile(dir=".", prefix=".upload-", delete=False) as temporary:
        path = Path(temporary.name)
        remaining = size
        while remaining:
            chunk = stream.read(min(remaining, 1024 * 1024))
            if not chunk:
                break
            temporary.write(chunk)
            remaining -= len(chunk)
    try:
        if remaining:
            raise ValueError("The upload ended early.")
        if name.endswith(".zip") and zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                members = bundle_members(archive)
                if members:
                    return {"files": unpack_bundle(archive, members)}
        store_upload(name, path)
        return {"files": [name]}
    finally:
        path.unlink(missing_ok=True)


def bundle_bytes(name: str) -> bytes:
    """Zip a ciphertext with its key_ file: decryption needs both."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(name)
        archive.write(existing_file(sidecar_name(name)))
    return buffer.getvalue()


# -----------------------------
# Operations
# -----------------------------
def _whole_number(payload: dict, key: str, default: int) -> int:
    value = payload.get(key, default)
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError(f"{key} must be a whole number.")
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a whole number.") from None


def _params(payload: dict) -> VeinnParams:
    return VeinnParams(
        n=_whole_number(payload, "n", VeinnParams.n),
        rounds=_whole_number(payload, "rounds", VeinnParams.rounds),
        layers_per_round=_whole_number(payload, "layers_per_round", VeinnParams.layers_per_round),
        shuffle_stride=_whole_number(payload, "shuffle_stride", VeinnParams.shuffle_stride),
        q=_whole_number(payload, "q", VeinnParams.q),
    )


def _optional_nonce(payload: dict) -> bytes | None:
    return parse_nonce(str(payload.get("nonce") or "").strip())


def _verify_passphrase(passphrase: str, keystore_file: str) -> None:
    """
    Check a passphrase against a keystore before writing to it.

    Keystores accept any passphrase on load, so a typo would otherwise add an entry
    that the real passphrase cannot open. An empty keystore has nothing to check against.
    """
    keystore, fernet = load_keystore(passphrase, keystore_file)
    for token in keystore["keys"].values():
        try:
            fernet.decrypt(token.encode())
            return
        except InvalidToken:
            continue
    if keystore["keys"]:
        raise ValueError("That passphrase does not open this keystore.")


def _keystore_login(payload: dict) -> tuple[str, str, str]:
    keystore = existing_file(payload.get("keystore"), "Keystore")
    passphrase = payload.get("passphrase")
    key_name = payload.get("key_name")
    if not passphrase:
        raise ValueError("The keystore passphrase is required.")
    if not key_name or not str(key_name).strip():
        raise ValueError("A keystore entry name is required.")
    return passphrase, str(key_name).strip(), keystore


def _seed(payload: dict, lookup) -> str:
    """Resolve the shared seed: given directly, or held in a keystore."""
    if payload.get("keystore"):
        passphrase, key_name, keystore = _keystore_login(payload)
        _verify_passphrase(passphrase, keystore)
        return lookup(passphrase, key_name, keystore)
    return str(payload.get("seed") or "")


def _encryption_inputs(payload: dict) -> dict:
    """Collect and check what both kinds of encryption share, before any slow work."""
    file_type = payload.get("file_type", "json")
    out_file = workspace_name(payload.get("out_file"), "Output name")
    in_path = payload.get("in_path") or None
    message = payload.get("message") or None
    if in_path and message:
        raise ValueError("Choose a message or a file, not both.")
    if in_path:
        in_path = existing_file(in_path, "Input file")
    return {
        "file_type": file_type,
        "message": message,
        "in_path": in_path,
        "vp": _params(payload),
        "out_file": out_file,
        "nonce": _optional_nonce(payload),
        "mode": str(payload.get("mode", DEFAULT_MODE)),
    }


def _decryption_inputs(payload: dict) -> dict:
    enc_file = existing_file(payload.get("enc_file"), "Encrypted file")
    if not enc_file.endswith((".json", ".bin")):
        raise ValueError("Encrypted files end in .json or .bin.")
    existing_file(sidecar_name(enc_file), "Key file")
    out_path = workspace_name(payload.get("out_path"), "Output name")
    return {
        "vp_override": _params_override(payload, enc_file),
        "enc_file": enc_file,
        "out_path": out_path,
        "file_type": enc_file.rsplit(".", 1)[-1],
        "validity_window": _whole_number(payload, "validity_window", VeinnParams.valid),
    }


def _params_override(payload: dict, enc_file: str) -> VeinnParams | None:
    """Return the requested cipher parameters, or None if they are the file's own."""
    if not payload.get("params_override"):
        return None
    requested = _params(payload["params_override"])
    sidecar = read_sidecar(sidecar_name(enc_file))
    metadata = sidecar["veinn_metadata"] if sidecar else {}
    same = all(metadata.get(key) == getattr(requested, key) for key in ("n", "rounds", "layers_per_round", "shuffle_stride", "q"))
    return None if same else requested


def _encryption_outputs(inputs: dict) -> tuple[str, str]:
    output = f"{inputs['out_file']}.{inputs['file_type']}"
    return output, sidecar_name(output)


def _decrypted(result: dict, inputs: dict) -> dict:
    text = result["text"]
    return {
        "message": "Decryption complete.",
        "settings_overridden": inputs["vp_override"] is not None,
        "output": result["file"],
        "size": os.path.getsize(result["file"]),
        "is_text": text is not None,
        "preview": text[:MAX_PREVIEW_CHARS] if text is not None else None,
        "truncated": text is not None and len(text) > MAX_PREVIEW_CHARS,
    }


def _create_keystore(passphrase: str, keystore: str) -> None:
    create_keystore(passphrase, keystore)
    os.chmod(keystore, 0o600)


def _generate_keypair(payload: dict) -> dict:
    kem = str(payload.get("kem", "kyber"))
    pubfile = workspace_name(payload.get("pubfile") or "public_key.json", "Public key file")
    keystore = payload.get("keystore") or None
    if keystore:
        keystore = workspace_name(keystore, "Keystore")
        passphrase = payload.get("passphrase")
        key_name = str(payload.get("key_name") or "").strip()
        if not passphrase or not key_name:
            raise ValueError("A passphrase and key name are required to use a keystore.")
        ensure_free(pubfile)
        if payload.get("new_keystore"):
            ensure_free(keystore)
        else:
            existing_file(keystore, "Keystore")
            _verify_passphrase(passphrase, keystore)
            if key_name in read_keystore_file(keystore)["keys"]:
                raise FileExistsError(f"{keystore} already has an entry named {key_name}. Choose another name.")
    else:
        privfile = workspace_name(payload.get("privfile") or "private_key.json", "Private key file")
        ensure_free(pubfile, privfile)

    if kem == "veinn":
        keypair = generate_keypair(kem, _whole_number(payload, "n", VeinnParams.n), _whole_number(payload, "q", VeinnParams.q))
    else:
        keypair = generate_keypair(kem)

    if keystore:
        if payload.get("new_keystore"):
            _create_keystore(passphrase, keystore)
        store_key_in_keystore(passphrase, key_name, keypair, keystore)
        stored = [pubfile, keystore]
        message = "Keypair created. The private key is in your keystore."
    else:
        write_private_json(privfile, keypair)
        stored = [pubfile, privfile]
        message = "Keypair created."
    with open(pubfile, "w") as file:
        json.dump(public_key_file(keypair), file)
    return {"message": message, "output": ", ".join(stored), "files": stored, "public_key": pubfile}


def run_operation(payload: dict) -> dict:
    operation = payload.get("operation")
    if operation == "validate_options":
        params = _params(payload)
        validate_lattice_params(params)
        validate_mode(str(payload.get("mode", DEFAULT_MODE)))
        _optional_nonce(payload)
        return {"message": "Settings are valid.", "security": estimate_round_function(params.n, params.q)}
    if operation == "encrypt_veinn":
        inputs = _encryption_inputs(payload)
        with reserved_outputs(*_encryption_outputs(inputs)):
            output = encrypt_with_public_veinn(seed_input=_seed(payload, load_or_create_seed), **inputs)
        return {"message": "Encryption complete.", "output": output, "sidecar": sidecar_name(output)}
    if operation == "encrypt_public":
        inputs = _encryption_inputs(payload)
        with reserved_outputs(*_encryption_outputs(inputs)):
            output = encrypt_with_pub(pubfile=existing_file(payload.get("pubfile"), "Public key"), **inputs)
        return {"message": "Encryption complete.", "output": output, "sidecar": sidecar_name(output)}
    if operation == "decrypt_veinn":
        inputs = _decryption_inputs(payload)
        with reserved_outputs(inputs["out_path"]):
            return _decrypted(decrypt_with_public_veinn(seed_input=_seed(payload, retrieve_seed), **inputs), inputs)
    if operation == "decrypt_private":
        inputs = _decryption_inputs(payload)
        if payload.get("keystore"):
            passphrase, key_name, keystore = _keystore_login(payload)
            key_source = {"keystore": keystore, "passphrase": passphrase, "key_name": key_name, "privfile": None}
        else:
            privfile = existing_file(payload.get("privfile"), "Private key")
            key_source = {"keystore": None, "passphrase": None, "key_name": None, "privfile": privfile}
        with reserved_outputs(inputs["out_path"]):
            arguments = {name: value for name, value in inputs.items() if name != "enc_file"}
            return _decrypted(decrypt_with_priv(encfile=inputs["enc_file"], **key_source, **arguments), inputs)
    if operation == "create_keystore":
        keystore = workspace_name(payload.get("keystore"), "Keystore name")
        if not payload.get("passphrase"):
            raise ValueError("A passphrase is required.")
        ensure_free(keystore)
        _create_keystore(str(payload["passphrase"]), keystore)
        return {"message": "Keystore created.", "output": keystore}
    if operation == "generate_keypair":
        return _generate_keypair(payload)
    raise ValueError("Unknown operation.")


def describe_error(error: Exception) -> dict:
    """Turn a failure into a message that says what to do next."""
    message = ANSI_ESCAPE.sub("", str(error))
    if "Timestamp outside validity window" in message:
        return {
            "code": "expired",
            "error": "This file is outside the allowed age. If you trust where it came from, allow an older file and try again.",
        }
    if "HMAC verification failed" in message:
        return {
            "code": "authentication",
            "error": "The secret or key does not match this file, or the file has been changed. Nothing was decrypted.",
        }
    if "Invalid padding" in message or "Ciphertext block has shape" in message or "outside the range 0 to q - 1" in message:
        return {
            "code": "settings",
            "error": "These cipher settings don't match the ones used to encrypt this file, so it couldn't be decrypted. Reset them to the file's settings.",
        }
    return {"code": "invalid", "error": message or "The operation failed."}


def run_self_test() -> dict:
    checks = []
    derived = veinn_from_seed("startup-self-test", VeinnParams(n=64, rounds=1, layers_per_round=2, shuffle_stride=3))
    checks.append({"name": "VEINN key derivation", "passed": bool(derived)})
    with tempfile.TemporaryDirectory(prefix="veinn-self-test-") as directory:
        keystore = os.path.join(directory, "keystore.json")
        create_keystore("startup-test-passphrase", keystore)
        checks.append({"name": "Encrypted keystore creation", "passed": os.path.isfile(keystore)})
        keypair = generate_keypair()
        checks.append({"name": "Kyber keypair generation", "passed": bool(keypair.get("ek") and keypair.get("dk"))})
    return {"passed": all(check["passed"] for check in checks), "checks": checks}


# -----------------------------
# HTTP
# -----------------------------
def request_allowed(host: str | None, origin: str | None, allowed: set[str]) -> bool:
    """
    Accept API requests only when addressed to this machine and sent from its own pages.

    The Host check stops DNS rebinding and the Origin check stops other websites posting
    to the server. Either would otherwise let any page the browser opens use local keys.
    """
    if not host:
        return False
    try:
        if urlparse(f"//{host}").hostname not in allowed:
            return False
        return origin is None or urlparse(origin).hostname in allowed
    except ValueError:
        return False


class InterfaceHandler(BaseHTTPRequestHandler):
    allowed_hosts = LOCAL_HOSTS | {name.strip() for name in os.environ.get("VEINN_ALLOWED_HOSTS", "").split(",") if name.strip()}

    def _send_json(self, body: dict, status: int = 200) -> None:
        encoded = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def _send_download(self, name: str, content: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(name)}")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _api_guard(self) -> bool:
        if request_allowed(self.headers.get("Host"), self.headers.get("Origin"), self.allowed_hosts):
            return True
        self._send_json({"code": "forbidden", "error": "This address is not allowed to use the VEINN API."}, 403)
        return False

    def _query(self) -> dict:
        return {key: values[0] for key, values in parse_qs(urlparse(self.path).query).items()}

    def _run(self, action) -> None:
        try:
            self._send_json(action())
        except Exception as error:
            if not isinstance(error, (ValueError, OSError)):
                traceback.print_exc()
            self._send_json(describe_error(error), 400)

    def do_POST(self) -> None:
        if not self._api_guard():
            return
        route = urlparse(self.path).path
        size = int(self.headers.get("Content-Length") or 0)
        if route == "/api/operate":
            self._run(lambda: run_operation(json.loads(self.rfile.read(size))))
        elif route == "/api/files":
            if size > MAX_UPLOAD_BYTES:
                # The body is left unread, so the connection cannot be reused
                self.close_connection = True
            self._run(lambda: receive_upload(self._query().get("name"), self.rfile, size))
        else:
            self._send_json({"error": "Not found."}, 404)

    def do_DELETE(self) -> None:
        if not self._api_guard():
            return
        if urlparse(self.path).path == "/api/files":
            self._run(lambda: delete_file(self._query().get("name")))
        else:
            self._send_json({"error": "Not found."}, 404)

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        if route.startswith("/api/"):
            if self._api_guard():
                self._get_api(route)
            return
        relative = "index.html" if route == "/" else route.removeprefix("/")
        requested = (WEB_ROOT / relative).resolve()
        if WEB_ROOT not in requested.parents or not requested.is_file():
            self.send_error(404)
            return
        content = requested.read_bytes()
        self.send_response(200)
        content_type = mimetypes.guess_type(str(requested))[0]
        if requested.suffix == ".js":
            content_type = "text/javascript"
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _get_api(self, route: str) -> None:
        if route == "/api/self-test":
            try:
                self._send_json(run_self_test())
            except Exception as error:
                self._send_json({"passed": False, "error": str(error)}, 500)
        elif route == "/api/files":
            self._run(list_files)
        elif route == "/api/files/download":
            query = self._query()
            try:
                name = existing_file(query.get("name"))
                if query.get("bundle"):
                    self._send_download(f"{name}.zip", bundle_bytes(name))
                else:
                    self._send_download(name, Path(name).read_bytes())
            except (ValueError, OSError) as error:
                self._send_json(describe_error(error), 404)
        else:
            self._send_json({"error": "Not found."}, 404)

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    data_dir = Path(os.environ.get("VEINN_DATA_DIR", DEFAULT_DATA_DIR)).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(data_dir)
    host = os.environ.get("VEINN_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8765"))
    server = ThreadingHTTPServer((host, port), InterfaceHandler)
    print(f"VEINN: http://{host}:{port}\nWorkspace: {data_dir}", flush=True)
    # The cipher functions print decrypted messages, which must not reach a server's logs
    sys.stdout = open(os.devnull, "w")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
