import binascii
import json
import hashlib
import hmac
import os
import secrets
import tempfile
import numpy as np
import time
from typing import Optional
from base64 import b64encode, b64decode
from src.models import (
    VeinnParams, bcolors, CHAINING_MODES, DEFAULT_MODE, FILE_TYPES, MIN_NONCE_LEN, MAX_NONCE_LEN,
    MIN_SEED_LEN, MAX_SEED_LEN, MAX_VALIDITY_WINDOW
)
from src.utils.keygen import (kem_encapsulate, kem_decapsulate)
from src.utils.encryption import (
    key_from_seed, pad_iso7816, unpad_iso7816, bytes_to_block, block_to_bytes, ciphertext_to_bytes, permute_forward, shake,
    permute_inverse, encrypt_blocks_cbc, encrypt_blocks_cfb, encrypt_blocks_ctr, 
    decrypt_blocks_cbc, decrypt_blocks_cfb, decrypt_blocks_ctr, check_int_range, validate_params
)
from src.utils.keystore import (retrieve_key_from_keystore)
from src.utils.lattice import (
    FORMAT_VERSION, LATTICE_P, SALT_BYTES, blocks_to_bytes, bytes_to_blocks, decrypt_blocks, derive_subkeys,
    encrypt_blocks, lattice_key, new_kdf_params, stretch_seed, validate_lattice_params
)
from src.utils.security_estimate import estimate_round_function

# -----------------------------
# Input Validation
# -----------------------------
def validate_mode(mode: str) -> None:
    """Reject unknown chaining modes, which would otherwise be treated as ECB."""
    if mode not in CHAINING_MODES:
        raise ValueError(f"{bcolors.FAIL}mode must be one of {', '.join(CHAINING_MODES)}, got {mode!r}{bcolors.ENDC}")

def validate_file_type(file_type: str) -> None:
    """Reject unknown file formats, which would otherwise write no ciphertext at all."""
    if file_type not in FILE_TYPES:
        raise ValueError(f"{bcolors.FAIL}file_type must be one of {', '.join(FILE_TYPES)}, got {file_type!r}{bcolors.ENDC}")

def validate_seed(seed_input: str) -> None:
    """Reject an empty seed, which would derive one fixed, publicly computable key."""
    if not isinstance(seed_input, str) or not seed_input:
        raise ValueError(f"{bcolors.FAIL}seed must not be empty{bcolors.ENDC}")

def validate_nonce(nonce: Optional[bytes]) -> None:
    """Check a caller-supplied nonce. None means one is generated."""
    if nonce is not None and not MIN_NONCE_LEN <= len(nonce) <= MAX_NONCE_LEN:
        raise ValueError(f"{bcolors.FAIL}nonce must be {MIN_NONCE_LEN} to {MAX_NONCE_LEN} bytes, got {len(nonce)}{bcolors.ENDC}")

def parse_nonce(nonce_str: Optional[str]) -> Optional[bytes]:
    """Decode a base64 nonce strictly: the default decoder silently skips invalid characters."""
    if not nonce_str:
        return None
    try:
        nonce = b64decode(nonce_str, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError(f"{bcolors.FAIL}nonce must be valid base64: {error}{bcolors.ENDC}") from error
    validate_nonce(nonce)
    return nonce

def validate_ciphertext_blocks(blocks: list, vp: VeinnParams) -> None:
    """Check that each block has n words in Z_q before any of them reach the cipher."""
    for block in blocks:
        if block.shape != (vp.n,):
            raise ValueError(f"{bcolors.FAIL}Ciphertext block has shape {block.shape}, expected ({vp.n},){bcolors.ENDC}")
        if block.min() < 0 or block.max() >= vp.q:
            raise ValueError(f"{bcolors.FAIL}Ciphertext word is outside the range 0 to q - 1{bcolors.ENDC}")

# -----------------------------
# Authentication and Output
# -----------------------------
def compute_mac(secret: bytes, metadata: dict, kem_ciphertext: bytes, iv: bytes, timestamp: float, blocks: list) -> str:
    """
    Authenticate everything a decryption depends on.

    Covers the cipher parameters, chaining mode, IV, exact timestamp, KEM ciphertext and
    ciphertext blocks. The MAC key is derived with domain separation, so it differs from
    the key material passed to key_from_seed.
    """
    header = json.dumps(
        {"metadata": metadata, "iv": b64encode(iv).decode(), "timestamp": timestamp},
        sort_keys=True, separators=(",", ":"),
    ).encode()
    mac = hmac.new(shake(32, secret, b"VEINN-MAC"), digestmod=hashlib.sha256)
    # Length prefixes keep the boundaries between the variable-length fields unambiguous
    for field in (header, kem_ciphertext):
        mac.update(len(field).to_bytes(8, 'big'))
        mac.update(field)
    mac.update(ciphertext_to_bytes(blocks))
    return mac.hexdigest()

def verify_mac(expected: str, *mac_args) -> None:
    """Check a MAC in constant time, before any field it covers is acted on."""
    if not hmac.compare_digest(compute_mac(*mac_args), expected):
        raise ValueError(f"{bcolors.FAIL}HMAC verification failed{bcolors.ENDC}")

def write_plaintext(plaintext: bytes, out_path: str) -> dict:
    """
    Write the exact recovered bytes to out_path, so files of any type round-trip.

    Returns:
        dict: 'text' holds the decoded message, or None if the bytes are not UTF-8
    """
    with open(out_path, "wb") as f:
        f.write(plaintext)
    try:
        text = plaintext.decode('utf-8')
        print("Decrypted message:", text)
    except UnicodeDecodeError:
        text = None
        print(f"Decrypted {len(plaintext)} bytes of binary data to {out_path}")
    return {"text": text, "file": out_path}

# -----------------------------
# Lattice Cipher Files (Format 2)
# -----------------------------
def warn_if_weak(vp: VeinnParams) -> None:
    """Say so when a block is too small for the Ring-LWR problem behind the cipher to be hard."""
    estimate = estimate_round_function(vp.n, vp.q)
    if not estimate["recommended"]:
        print(f"{bcolors.WARNING}WARNING: n={vp.n} gives about {estimate['classical']} bits against known lattice attacks. Use n >= 1024 to protect anything{bcolors.ENDC}")

def read_input(message: Optional[str], in_path: Optional[str]) -> bytes:
    """Return the plaintext from a file or a text message."""
    if in_path:
        with open(in_path, "rb") as f:
            return f.read()
    if not message:
        raise ValueError(f"{bcolors.FAIL}Message required for text mode{bcolors.ENDC}")
    return message.encode('utf-8')

def write_lattice_ciphertext(master: bytes, message_bytes: bytes, vp: VeinnParams, mode: str, nonce: Optional[bytes], file_type: str, out_file: str, kem_ciphertext: bytes, extra_metadata: dict) -> str:
    """Encrypt with the lattice cipher, authenticate everything, and write the file pair."""
    nonce = nonce or secrets.token_bytes(16)
    encryption_key, mac_key = derive_subkeys(master, vp, mode)
    blocks = bytes_to_blocks(pad_iso7816(message_bytes, vp.n * 2), vp.n)
    encrypted = encrypt_blocks(mode, blocks, lattice_key(encryption_key, vp), nonce)
    metadata = {
        "format": FORMAT_VERSION,
        "n": vp.n,
        "rounds": vp.rounds,
        "layers_per_round": vp.layers_per_round,
        "shuffle_stride": vp.shuffle_stride,
        "q": vp.q,
        "p": LATTICE_P,
        "chaining_mode": mode,
        **extra_metadata,
    }
    timestamp = time.time()
    hmac_value = compute_mac(mac_key, metadata, kem_ciphertext, nonce, timestamp, encrypted)
    path = out_file + "." + file_type
    write_ciphertext_with_iv(path, file_type, encrypted, metadata, kem_ciphertext, hmac_value, nonce, timestamp)
    return path

def read_lattice_ciphertext(master: bytes, metadata: dict, kem_ciphertext: bytes, enc_blocks: list, hmac_value: str, iv: bytes, timestamp: float, out_path: str, vp_override: Optional[VeinnParams]) -> dict:
    """Verify the MAC over the file as written, then decrypt and write the plaintext."""
    mode = metadata.get("chaining_mode")
    # The MAC key depends only on the secret, so this check runs before any field is trusted
    verify_mac(hmac_value, shake(32, master, b"VEINN2-mac"), metadata, kem_ciphertext, iv, timestamp, enc_blocks)
    validate_mode(mode)
    vp = vp_override or VeinnParams(
        n=metadata["n"],
        rounds=metadata["rounds"],
        layers_per_round=metadata["layers_per_round"],
        shuffle_stride=metadata["shuffle_stride"],
        q=metadata["q"],
    )
    validate_lattice_params(vp)
    validate_ciphertext_blocks(enc_blocks, vp)
    for block in enc_blocks:
        if block.max() >= LATTICE_P:
            raise ValueError(f"{bcolors.FAIL}Ciphertext word is outside the range 0 to q - 1{bcolors.ENDC}")
    encryption_key, _ = derive_subkeys(master, vp, mode)
    decrypted = decrypt_blocks(mode, [block.astype(np.uint16) for block in enc_blocks], lattice_key(encryption_key, vp), iv)
    return write_plaintext(unpad_iso7816(blocks_to_bytes(decrypted)), out_path)

def check_format(metadata: dict) -> int:
    """Return the file's format: 1 for files from before the lattice cipher, which record none."""
    version = metadata.get("format", 1)
    if version not in (1, FORMAT_VERSION):
        raise ValueError(f"{bcolors.FAIL}This file uses format {version!r}, which this version of VEINN can't read{bcolors.ENDC}")
    return version

# -----------------------------
# Encryption/Decryption
# -----------------------------

def validate_timestamp(timestamp: float, validity_window: int) -> bool:
    """
    Validates message freshness using timestamp comparison.
    
    Prevents replay attacks by ensuring messages are within an acceptable
    time window. This is a common technique in authenticated protocols.
    
    Args:
        timestamp (float): Message timestamp to validate
        validity_window (int): Maximum age in seconds
    
    Returns:
        bool: True if timestamp is within validity window
    
    Cryptographic principles:
    - Replay attack prevention: Time-based message freshness
    - Temporal authentication: Ensures messages are recent
    """
    current_time = time.time()
    return abs(current_time - timestamp) <= validity_window

def veinn_from_seed(seed_input: str, vp: VeinnParams):
    """
    Derives a Veinn key from a seed string for demonstration purposes.
    
    Shows how Veinn keys are generated from string seeds, useful for
    understanding the key derivation process in the custom cipher.
    
    Args:
        seed_input (str): String seed for key derivation
        vp (VeinnParams): Veinn cipher parameters
    
    Cryptographic principles:
    - Deterministic key derivation: Same seed produces same key
    - Custom cipher: Non-standard construction
    """
    validate_seed(seed_input)
    # Unsalted, so it shows the key schedule rather than the key any particular file uses
    encryption_key, _ = derive_subkeys(seed_input.encode('utf-8'), vp, DEFAULT_MODE)
    k = lattice_key(encryption_key, vp)
    estimate = estimate_round_function(vp.n, vp.q)
    print(f"Derived VEINN key with params: n={vp.n}, rounds={vp.rounds}, layers_per_round={vp.layers_per_round}, shuffle_stride={vp.shuffle_stride}, q={vp.q}")
    print(f"Estimated security against known lattice attacks: {estimate['classical']} bits classical, {estimate['quantum']} bits quantum, capped at 256 by the key")
    return k
    
def encrypt_with_pub(pubfile: str, file_type: str, message: Optional[str] = None, in_path: Optional[str] = None, vp: VeinnParams = VeinnParams(), seed_len: int = 32, nonce: Optional[bytes] = None, out_file: str = "enc_pub", mode: str = DEFAULT_MODE) -> str:
    """
    Hybrid encryption: a lattice KEM (Kyber or VEINN Ring-LWE) wraps a fresh secret for the
    lattice cipher.

    Args:
        pubfile (str): Recipient's public key file
        file_type (str): Output format (json/bin)
        message (str, optional): Text message to encrypt
        in_path (str, optional): File path to encrypt
        vp (VeinnParams): Cipher parameters
        seed_len (int): Accepted for compatibility; the KEM fixes the secret's length
        nonce (bytes, optional): Custom nonce for encryption
        out_file (str): Output file prefix
        mode (str): Chaining mode

    Returns:
        str: Path to encrypted output file
    """
    validate_lattice_params(vp)
    validate_mode(mode)
    validate_file_type(file_type)
    validate_nonce(nonce)
    check_int_range("seed_len", seed_len, MIN_SEED_LEN, MAX_SEED_LEN)
    warn_if_weak(vp)

    with open(pubfile, "r") as f:
        pub = json.load(f)
    message_bytes = read_input(message, in_path)

    # The KEM's shared secret is already uniform, so it needs no stretching
    secret, kem_ciphertext = kem_encapsulate(pub)
    return write_lattice_ciphertext(secret, message_bytes, vp, mode, nonce, file_type, out_file, kem_ciphertext, {"kem": pub.get("kem", "kyber")})

def decrypt_with_priv(keystore: Optional[str], privfile: Optional[str], encfile: str, passphrase: Optional[str], key_name: Optional[str], file_type: str, validity_window: int, out_path: str = "decrypted.txt", vp_override: Optional[VeinnParams] = None):
    """
    Decrypts hybrid-encrypted ciphertext using private key.
    
    Reverses the hybrid encryption process:
    1. Load private key from keystore or file
    2. Verify timestamp freshness (replay protection)
    3. Decapsulate symmetric key using Kyber (KEM)
    4. Verify HMAC authentication
    5. Decrypt message blocks using Veinn (DEM)
    6. Remove padding and recover plaintext
    
    Args:
        keystore (str, optional): Path to encrypted keystore
        privfile (str, optional): Path to private key file
        encfile (str): Encrypted file to decrypt
        passphrase (str, optional): Keystore passphrase
        key_name (str, optional): Key name in keystore
        file_type (str): Ciphertext format (json/bin)
        validity_window (int): Maximum message age in seconds
        out_path (str): File to write the recovered bytes to
        vp_override (VeinnParams, optional): Cipher parameters to use instead of the
            file's. The HMAC still covers the file's own parameters, so it does not
            vouch for the output when these differ from them.
    
    Cryptographic principles:
    - Hybrid decryption: Reverses KEM + DEM process
    - Kyber decapsulation: Recovers symmetric key from KEM ciphertext
    - HMAC verification: Ensures ciphertext integrity before decryption
    - Timestamp validation: Prevents replay attacks
    - Authenticated decryption: Verify then decrypt pattern
    """
    validate_file_type(file_type)
    check_int_range("validity_window", validity_window, 1, MAX_VALIDITY_WINDOW)

    # Load private key from keystore or file
    if keystore and passphrase and key_name:
        privkey = retrieve_key_from_keystore(passphrase, key_name, keystore)
    else:
        with open(privfile, "r") as f:
            privkey = json.load(f)
    
    # Read ciphertext components
    metadata, enc_seed_bytes, enc_blocks, hmac_value, iv, timestamp, nonce = read_ciphertext_with_iv(encfile, file_type)
    
    # The private key decides which KEM runs, so a file cannot select a different one
    if metadata.get("kem", "kyber") != privkey.get("kem", "kyber"):
        raise ValueError(f"{bcolors.FAIL}Ciphertext used the {metadata.get('kem', 'kyber')} KEM, but this private key is for {privkey.get('kem', 'kyber')}{bcolors.ENDC}")

    # Type verification for security
    assert isinstance(enc_seed_bytes, bytes), "Encrypted seed must be bytes"
    if nonce is not None:
        assert isinstance(nonce, bytes), "Nonce must be bytes"
    
    # Replay attack prevention: validate message freshness
    if not validate_timestamp(timestamp, validity_window):
        raise ValueError(f"{bcolors.FAIL}Timestamp outside validity window{bcolors.ENDC}")
    
    # Decapsulate ephemeral symmetric key
    # This recovers the symmetric key used for message encryption
    ephemeral_seed = kem_decapsulate(privkey, enc_seed_bytes)

    if check_format(metadata) == FORMAT_VERSION:
        return read_lattice_ciphertext(ephemeral_seed, metadata, enc_seed_bytes, enc_blocks, hmac_value, iv, timestamp, out_path, vp_override)
    
    # Files from before the lattice cipher
    # HMAC verification: nothing in the file is trusted until this passes
    verify_mac(hmac_value, ephemeral_seed, metadata, enc_seed_bytes, iv, timestamp, enc_blocks)
    
    # Reconstruct Veinn parameters from metadata
    vp = vp_override or VeinnParams(
        n=metadata["n"],
        rounds=metadata["rounds"],
        layers_per_round=metadata["layers_per_round"],
        shuffle_stride=metadata["shuffle_stride"],
        use_lwe=metadata["use_lwe"],
        q=metadata["q"]
    )
    validate_params(vp)
    validate_ciphertext_blocks(enc_blocks, vp)
    
    # Derive same symmetric key from ephemeral seed
    k = key_from_seed(ephemeral_seed, vp)
    
    # Decrypt using appropriate chaining mode
    chaining_mode = metadata.get("chaining_mode", "ecb")  # Default to ECB for backwards compatibility
    validate_mode(chaining_mode)
    
    if chaining_mode == "cbc":
        dec_blocks = decrypt_blocks_cbc(enc_blocks, k, iv, vp)
    elif chaining_mode == "ctr":
        dec_blocks = decrypt_blocks_ctr(enc_blocks, k, iv, vp)
    elif chaining_mode == "cfb":
        dec_blocks = decrypt_blocks_cfb(enc_blocks, k, iv, vp)
    else:
        # Legacy ECB mode (independent block decryption)
        dec_blocks = [permute_inverse(b, k) for b in enc_blocks]
    
    # Reconstruct message from decrypted blocks
    dec_bytes = b"".join(block_to_bytes(b) for b in dec_blocks)
    
    # Remove ISO 7816-4 padding to recover original message
    dec_bytes = unpad_iso7816(dec_bytes)
    
    return write_plaintext(dec_bytes, out_path)

def encrypt_with_public_veinn(seed_input: str, file_type: str, message: Optional[str] = None, in_path: Optional[str] = None, vp: VeinnParams = VeinnParams(), out_file: str = "enc_pub_veinn.json", bytes_per_number: Optional[int] = None, nonce: Optional[bytes] = None, mode: str = DEFAULT_MODE) -> str:
    """
    Symmetric encryption using a seed shared between the parties.

    Anyone holding the seed can decrypt, so it must be kept secret and is never written
    to the output files. It may be human-chosen, so it is stretched with a salted KDF.

    Args:
        seed_input: Secret seed string shared with the recipient
        file_type: Output format ("json" or "bin")
        message: Text message to encrypt (optional)
        in_path: Input file path (alternative to message)
        vp: Cipher parameters
        out_file: Output file name prefix
        bytes_per_number: Accepted for compatibility; blocks are always 16-bit words
        nonce: Optional nonce, unique per message under one seed
        mode: Chaining mode

    Returns:
        Path to generated ciphertext file
    """
    validate_lattice_params(vp)
    validate_seed(seed_input)
    validate_mode(mode)
    validate_file_type(file_type)
    validate_nonce(nonce)
    warn_if_weak(vp)
    message_bytes = read_input(message, in_path)

    kdf = new_kdf_params(secrets.token_bytes(SALT_BYTES))
    output = write_lattice_ciphertext(stretch_seed(seed_input, kdf), message_bytes, vp, mode, nonce, file_type, out_file, b"", {"kdf": kdf})
    print(f"Encrypted to {output}")
    return output

def decrypt_with_public_veinn(seed_input: str, file_type: str, enc_file: str, validity_window: int, out_path: str = "decrypted.txt", vp_override: Optional[VeinnParams] = None):
    """
    Decryption using a shared secret seed.
    
    Reverses the encryption process:
    1. Read encrypted data and validate timestamp
    2. Derive VEINN key from the shared seed
    3. Verify HMAC authenticity tag
    4. Decrypt blocks using derived key
    5. Remove padding and output plaintext
    
    Security validations match encryption function for consistency.
    
    Args:
        seed_input: Same secret seed used for encryption
        file_type: Input file format
        enc_file: Encrypted file path
        validity_window: Timestamp validity window in seconds
        out_path: File to write the recovered bytes to
        vp_override: Cipher parameters to use instead of the file's. The HMAC still
            covers the file's own parameters, so it does not vouch for the output when
            these differ from them.
    """
    validate_seed(seed_input)
    validate_file_type(file_type)
    check_int_range("validity_window", validity_window, 1, MAX_VALIDITY_WINDOW)

    seed = seed_input.encode('utf-8')
    
    # Read encrypted data
    metadata, enc_seed_bytes, enc_blocks, hmac_value, iv, timestamp, nonce = read_ciphertext_with_iv(enc_file, file_type)
    
    # Timestamp validation (replay protection)
    if not validate_timestamp(timestamp, validity_window):
        raise ValueError(f"{bcolors.FAIL}Timestamp outside validity window{bcolors.ENDC}")

    if check_format(metadata) == FORMAT_VERSION:
        master = stretch_seed(seed_input, metadata.get("kdf"))
        return read_lattice_ciphertext(master, metadata, b"", enc_blocks, hmac_value, iv, timestamp, out_path, vp_override)
    
    # Files from before the lattice cipher
    # HMAC verification (authenticity check)
    verify_mac(hmac_value, seed, metadata, b"", iv, timestamp, enc_blocks)
    
    # Reconstruct VEINN parameters and key
    vp = vp_override or VeinnParams(
        n=metadata["n"],
        rounds=metadata["rounds"],
        layers_per_round=metadata["layers_per_round"],
        shuffle_stride=metadata["shuffle_stride"],
        use_lwe=metadata["use_lwe"],
        q=metadata["q"]
    )
    validate_params(vp)
    validate_ciphertext_blocks(enc_blocks, vp)

    k = key_from_seed(seed, vp)
    
    # Decrypt using appropriate chaining mode
    chaining_mode = metadata.get("chaining_mode", "ecb")  # Default to ECB for backwards compatibility
    validate_mode(chaining_mode)
    
    if chaining_mode == "cbc":
        dec_blocks = decrypt_blocks_cbc(enc_blocks, k, iv, vp)
    elif chaining_mode == "ctr":
        dec_blocks = decrypt_blocks_ctr(enc_blocks, k, iv, vp)
    elif chaining_mode == "cfb":
        dec_blocks = decrypt_blocks_cfb(enc_blocks, k, iv, vp)
    else:
        # Legacy ECB mode (independent block decryption)
        dec_blocks = [permute_inverse(b, k) for b in enc_blocks]

    dec_bytes = b"".join(block_to_bytes(b) for b in dec_blocks)
    
    # Remove padding and display result
    dec_bytes = unpad_iso7816(dec_bytes)
    return write_plaintext(dec_bytes, out_path)

def write_ciphertext_with_iv(path: str, file_type: str, encrypted_blocks: list, metadata: dict, 
                            enc_seed_bytes: bytes, hmac_value: str, iv: bytes, timestamp: float):
    """
    Enhanced serialization that includes IV/nonce for chained modes.

    The two files only work as a pair, so both are finished under temporary names before
    either appears. A failed or overlapping write cannot leave a mismatched or partial pair.
    """
    key = {
        "veinn_metadata": metadata,
        "enc_seed_b64": b64encode(enc_seed_bytes).decode(),
        "hmac": hmac_value,
        "iv_b64": b64encode(iv).decode(),  # Store IV separately
        "timestamp": timestamp
    }
    
    key_path = os.path.join(os.path.dirname(path), "key_" + os.path.basename(path))
    directory = os.path.dirname(path) or "."
    staged = []
    def stage(mode):
        file = tempfile.NamedTemporaryFile(mode, dir=directory, prefix=".veinn-", delete=False)
        staged.append(file.name)
        return file

    try:
        with stage("w") as f:
            json.dump(key, f)
        if file_type == "json":
            payload = {
                "encrypted": [[int(x) for x in blk.tolist()] for blk in encrypted_blocks]
            }
            with stage("w") as f:
                json.dump(payload, f)
        elif file_type == "bin":
            with stage("wb") as f:
                f.write(b"VEINN")
                f.write(len(encrypted_blocks).to_bytes(4, 'big'))
                for blk in encrypted_blocks:
                    f.write(blk.astype("<u2").tobytes() if metadata.get("format") == FORMAT_VERSION else blk.tobytes())
        os.replace(staged[1], path)
        os.replace(staged[0], key_path)
    finally:
        for name in staged:
            if os.path.exists(name):
                os.remove(name)


def read_ciphertext_with_iv(path: str, file_type: str):
    """
    Enhanced deserialization that reads IV for chained modes.
    """
    key_path = os.path.join(os.path.dirname(path), "key_" + os.path.basename(path))
    with open(key_path, "r") as f:
        key = json.load(f)
        hmac_value = key["hmac"]
        iv = b64decode(key["iv_b64"])  # Read IV
        nonce = b64decode(key.get("nonce_b64", "")) if key.get("nonce_b64") else None
        timestamp = key["timestamp"]
        enc_seed = b64decode(key["enc_seed_b64"])
        metadata = key["veinn_metadata"]

    if file_type == "json":
        with open(path, "r") as f:
            encrypted = json.load(f)
        enc_blocks = [np.array([int(x) for x in blk], dtype=np.int64) for blk in encrypted["encrypted"]]
    elif file_type == "bin":
        with open(path, "rb") as f:
            magic = f.read(5)
            if magic != b"VEINN":
                raise ValueError("Invalid file format")
            num_blocks = int.from_bytes(f.read(4), 'big')
            n = metadata["n"]
            enc_blocks = []
            for _ in range(num_blocks):
                if metadata.get("format") == FORMAT_VERSION:
                    block = np.frombuffer(f.read(n * 2), dtype="<u2").astype(np.int64)
                else:
                    block = np.frombuffer(f.read(n * 8), dtype=np.int64)
                enc_blocks.append(block)
    
    return metadata, enc_seed, enc_blocks, hmac_value, iv, timestamp, nonce
