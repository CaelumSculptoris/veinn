import binascii
import json
import hashlib
import hmac
import os
import secrets
import numpy as np
import time
from typing import Optional
from base64 import b64encode, b64decode
from src.models import (
    VeinnParams, bcolors, CHAINING_MODES, FILE_TYPES, MIN_NONCE_LEN, MAX_NONCE_LEN,
    MIN_SEED_LEN, MAX_SEED_LEN, MAX_VALIDITY_WINDOW
)
from src.utils.keygen import (kem_encapsulate, kem_decapsulate)
from src.utils.encryption import (
    key_from_seed, pad_iso7816, unpad_iso7816, bytes_to_block, block_to_bytes, ciphertext_to_bytes, permute_forward, shake,
    permute_inverse, encrypt_blocks_cbc, encrypt_blocks_cfb, encrypt_blocks_ctr, 
    decrypt_blocks_cbc, decrypt_blocks_cfb, decrypt_blocks_ctr, check_int_range, validate_params
)
from src.utils.keystore import (retrieve_key_from_keystore)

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
    seed = seed_input.encode('utf-8')
    k = key_from_seed(seed, vp)  # Custom key derivation function
    print(f"Derived VEINN key with params: n={vp.n}, rounds={vp.rounds}, layers_per_round={vp.layers_per_round}, shuffle_stride={vp.shuffle_stride}, use_lwe={vp.use_lwe}")    
    return k
    
def encrypt_with_pub(pubfile: str, file_type: str, message: Optional[str] = None, in_path: Optional[str] = None, vp: VeinnParams = VeinnParams(), seed_len: int = 32, nonce: Optional[bytes] = None, out_file: str = "enc_pub", mode: str = "cbc") -> str:
    """
    Implements hybrid encryption using a lattice KEM (Kyber or VEINN Ring-LWE) + Veinn cipher.
    
    This follows the standard hybrid encryption pattern:
    1. Generate ephemeral symmetric key
    2. Encrypt symmetric key with recipient's public key (KEM)
    3. Encrypt message with symmetric key (DEM)
    4. Combine both ciphertexts with authentication
    
    Args:
        pubfile (str): Recipient's public key file
        file_type (str): Output format (json/bin)
        message (str, optional): Text message to encrypt
        in_path (str, optional): File path to encrypt
        vp (VeinnParams): Veinn cipher parameters
        seed_len (int): Length of derived seed
        nonce (bytes, optional): Custom nonce for encryption
        out_file (str): Output file prefix
    
    Returns:
        str: Path to encrypted output file
    
    Cryptographic principles:
    - Hybrid encryption: Combines asymmetric KEM with symmetric DEM
    - Kyber KEM: Post-quantum secure key encapsulation
    - ISO 7816-4 padding: Standard padding scheme for block ciphers
    - HMAC authentication: Ensures ciphertext integrity and authenticity
    - Ephemeral keys: Fresh symmetric key for each encryption
    """
    validate_params(vp)
    validate_mode(mode)
    validate_file_type(file_type)
    validate_nonce(nonce)
    check_int_range("seed_len", seed_len, MIN_SEED_LEN, MAX_SEED_LEN)

    # Load recipient's public key
    with open(pubfile, "r") as f:
        pub = json.load(f)

    # Prepare message data
    if in_path:
        with open(in_path, "rb") as f:
            message_bytes = f.read()
            
    else:
        if not message:
            raise ValueError(f"{bcolors.FAIL}Message required for text mode{bcolors.ENDC}")
        message_bytes = message.encode('utf-8')

    # Apply ISO 7816-4 padding to message for block cipher compatibility
    message_bytes = pad_iso7816(message_bytes, vp.n * 2)
    
    # Generate random nonce if not provided
    nonce = nonce or secrets.token_bytes(16)
    
    # Encapsulate ephemeral symmetric key using the KEM the public key belongs to
    # This is the "KEM" part of hybrid encryption
    ephemeral_seed, ct = kem_encapsulate(pub)

    # Derive Veinn symmetric key from ephemeral seed
    # This connects the KEM output to symmetric encryption
    k = key_from_seed(ephemeral_seed, vp)
    
    # Split message into blocks for Veinn block cipher
    blocks = [bytes_to_block(message_bytes[i:i + vp.n * 2], vp.n) for i in range(0, len(message_bytes), vp.n * 2)]
    for b in blocks:
        assert b.shape == (vp.n,)  # Verify block structure

    # Encrypt each block using Veinn forward permutation
    # This is the "DEM" (Data Encapsulation Mechanism) part
    # Encrypt blocks using selected chaining mode
    if mode == "cbc":
        enc_blocks = encrypt_blocks_cbc(blocks, k, nonce, vp)
    elif mode == "ctr":
        enc_blocks = encrypt_blocks_ctr(blocks, k, nonce, vp)
    elif mode == "cfb":
        enc_blocks = encrypt_blocks_cfb(blocks, k, nonce, vp)
    else:
        enc_blocks = [permute_forward(b, k) for b in blocks]

    # Store encryption metadata
    metadata = {
        "n": vp.n,
        "rounds": vp.rounds,
        "layers_per_round": vp.layers_per_round,
        "shuffle_stride": vp.shuffle_stride,
        "use_lwe": vp.use_lwe,
        "q": vp.q,
        "kem": pub.get("kem", "kyber"),
        "chaining_mode": mode,  # Store the chaining mode
        "bytes_per_number": vp.n * 2
    }
    
    # Add timestamp for replay attack prevention
    timestamp = time.time()
    
    # Authenticate the parameters, IV, timestamp, KEM ciphertext and ciphertext
    hmac_value = compute_mac(ephemeral_seed, metadata, ct, nonce, timestamp, enc_blocks)
    
    # Write ciphertext with metadata
    out_file = out_file + "." + file_type
    write_ciphertext_with_iv(out_file, file_type, enc_blocks, metadata, ct, hmac_value, nonce, timestamp)
    return out_file

def decrypt_with_priv(keystore: Optional[str], privfile: Optional[str], encfile: str, passphrase: Optional[str], key_name: Optional[str], file_type: str, validity_window: int, out_path: str = "decrypted.txt"):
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
    
    # HMAC verification: nothing in the file is trusted until this passes
    verify_mac(hmac_value, ephemeral_seed, metadata, enc_seed_bytes, iv, timestamp, enc_blocks)
    
    # Reconstruct Veinn parameters from metadata
    vp = VeinnParams(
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

def encrypt_with_public_veinn(seed_input: str, file_type: str, message: Optional[str] = None, in_path: Optional[str] = None, vp: VeinnParams = VeinnParams(), out_file: str = "enc_pub_veinn.json", bytes_per_number: Optional[int] = None, nonce: Optional[bytes] = None, mode: str = "cbc") -> str:
    """
    Symmetric encryption using a seed shared between the parties.

    Anyone holding the seed can decrypt, so it must be kept secret and is never written
    to the output files. A fresh random nonce makes each encryption of the same message
    different, unless the caller supplies one.

        Args:
        seed_input: Secret seed string shared with the recipient
        file_type: Output format ("json" or "bin")
        message: Text message to encrypt (optional)
        in_path: Input file path (alternative to message)
        vp: VEINN cipher parameters
        out_file: Output file name prefix
        mode: Operation mode (compatibility parameter)
        bytes_per_number: Block size parameter (optional)
        nonce: Optional nonce for additional randomness
        
    Returns:
        Path to generated ciphertext file
    """
    validate_params(vp)
    validate_seed(seed_input)
    validate_mode(mode)
    validate_file_type(file_type)
    validate_nonce(nonce)

    # Convert seed to bytes for key derivation
    seed = seed_input.encode('utf-8')
    k = key_from_seed(seed, vp)
    
    # Prepare input data
    if in_path:
        with open(in_path, "rb") as f:
            message_bytes = f.read()
    else:
        if not message:
            raise ValueError(f"{bcolors.FAIL}Message required for text mode{bcolors.ENDC}")
        message_bytes = message.encode('utf-8')
    
    # Pad and encrypt message
    message_bytes = pad_iso7816(message_bytes, vp.n * 2)
    nonce = nonce or secrets.token_bytes(16)
    
    # Split into blocks and encrypt
    blocks = [bytes_to_block(message_bytes[i:i + vp.n * 2], vp.n) for i in range(0, len(message_bytes), vp.n * 2)]
    for b in blocks:
        assert b.shape == (vp.n,), f"Block shape mismatch: expected {(vp.n,)}, got {b.shape}"
    
    # Encrypt each block using Veinn forward permutation
    # This is the "DEM" (Data Encapsulation Mechanism) part
    # Encrypt blocks using selected chaining mode
    if mode == "cbc":
        enc_blocks = encrypt_blocks_cbc(blocks, k, nonce, vp)
    elif mode == "ctr":
        enc_blocks = encrypt_blocks_ctr(blocks, k, nonce, vp)
    elif mode == "cfb":
        enc_blocks = encrypt_blocks_cfb(blocks, k, nonce, vp)
    else:
        enc_blocks = [permute_forward(b, k) for b in blocks]
    
    # Package metadata
    metadata = {
        "n": vp.n,
        "rounds": vp.rounds,
        "layers_per_round": vp.layers_per_round,
        "shuffle_stride": vp.shuffle_stride,
        "use_lwe": vp.use_lwe,
        "q": vp.q,
        "chaining_mode": mode  # Store the chaining mode
    }        
   
    # Add authenticity and replay protection
    timestamp = time.time()
    hmac_value = compute_mac(seed, metadata, b"", nonce, timestamp, enc_blocks)
    
    # Write encrypted data
    out_file = out_file + "." + file_type
    # The seed is the secret here, so it must never be written alongside the ciphertext
    write_ciphertext_with_iv(out_file, file_type, enc_blocks, metadata, b"", hmac_value, nonce, timestamp)
    print(f"Encrypted to {out_file}")
    return out_file

def decrypt_with_public_veinn(seed_input: str, file_type: str, enc_file: str, validity_window: int, out_path: str = "decrypted.txt"):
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
    
    # HMAC verification (authenticity check)
    verify_mac(hmac_value, seed, metadata, b"", iv, timestamp, enc_blocks)
    
    # Reconstruct VEINN parameters and key
    vp = VeinnParams(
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
    """
    key = {
        "veinn_metadata": metadata,
        "enc_seed_b64": b64encode(enc_seed_bytes).decode(),
        "hmac": hmac_value,
        "iv_b64": b64encode(iv).decode(),  # Store IV separately
        "timestamp": timestamp
    }
    
    key_path = os.path.join(os.path.dirname(path), "key_" + os.path.basename(path))
    with open(key_path, "w") as f:
        json.dump(key, f)

    if file_type == "json":
        payload = {
            "encrypted": [[int(x) for x in blk.tolist()] for blk in encrypted_blocks]
        }
        with open(path, "w") as f:
            json.dump(payload, f)
    elif file_type == "bin":
        with open(path, "wb") as f:
            f.write(b"VEINN")
            f.write(len(encrypted_blocks).to_bytes(4, 'big'))
            for blk in encrypted_blocks:
                f.write(blk.tobytes())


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
                block_data = f.read(n * 8)
                block = np.frombuffer(block_data, dtype=np.int64)
                enc_blocks.append(block)
    
    return metadata, enc_seed, enc_blocks, hmac_value, iv, timestamp, nonce
