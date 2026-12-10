import hmac
import json
import math
import secrets
import numpy as np
from typing import Optional
from base64 import b64encode, b64decode
from kyber_py.ml_kem import ML_KEM_768  # Using ML_KEM_768 for ~128-bit security

from src.models import (VeinnParams, KEMS)
from src.utils.encryption import (
    shake, derive_u16, ring_convolution, key_from_seed, permute_forward, permute_inverse,
    pad_iso7816, unpad_iso7816, block_to_bytes, bytes_to_block, validate_params
)

def generate_keypair(keypair: str = "kyber", n: Optional[int] = None, q: Optional[int] = None) -> dict:
    """
    Generate a keypair for the chosen KEM.

    Args:
        keypair: "kyber" or "veinn"
        n, q: Ring parameters for the VEINN KEM. Kyber's are fixed, so it rejects them.
    """
    match keypair:
        case "kyber":
            if n is not None or q is not None:
                raise ValueError("n and q apply only to the veinn KEM: Kyber's parameters are fixed")
            return generate_kyber_keypair()
        case "veinn":
            return generate_veinn_keypair(VeinnParams.n if n is None else n, VeinnParams.q if q is None else q)
        case _:
            raise ValueError(f"KEM must be one of {', '.join(KEMS)}, got {keypair!r}")

def generate_kyber_keypair() -> dict:
    """
    Generates a ML-KEM-768 (Kyber) key pair for post-quantum key encapsulation.
    
    Kyber is a lattice-based KEM selected by NIST for post-quantum cryptography.
    It's based on the hardness of the Module Learning With Errors (MLWE) problem.
    
    Returns:
        dict: Key pair with 'ek' (encapsulation key) and 'dk' (decapsulation key)
    
    Cryptographic principles:
    - Post-quantum cryptography: Secure against quantum computer attacks
    - ML-KEM-768: NIST standardized parameter set (security level 3)
    - Module-LWE: Mathematical foundation based on lattice problems
    - Key Encapsulation Mechanism: Hybrid crypto building block for encrypting symmetric keys
    """
    # Generate Kyber-768 keypair using NIST ML-KEM standard
    ek, dk = ML_KEM_768.keygen()
    
    # Convert to lists for JSON serialization (binary data -> list of integers)
    return {"ek": list(ek), "dk": list(dk)}

def generate_veinn_keypair(n: int = VeinnParams.n, q: int = VeinnParams.q) -> dict:
    """
    Generate a Ring-LWE keypair for the VEINN KEM.

    The key records its ring parameters, which are independent of the parameters the
    sender later picks for the block cipher.

    Args:
        n: Ring dimension
        q: Modulus

    Returns:
        dict: Key pair with 'kem', 'params', 'ek' and 'dk' entries, ready for JSON
    """
    pk, sk = veinn_kem_keygen(kem_params(n, q))
    return {"kem": "veinn", "params": {"n": n, "q": q}, "ek": pk, "dk": sk}

def public_key_file(keypair: dict) -> dict:
    """Return the part of a keypair that is safe to publish."""
    return {name: value for name, value in keypair.items() if name != "dk"}

# -----------------------------
# Sampling Helpers (for LWE noise generation)
# -----------------------------
def sample_small_det(size: int, vp: VeinnParams, rand_seed: bytes, tag: bytes) -> np.ndarray:
    """
    Sample small integers from discrete distribution for LWE noise.
    
    Generates small error terms for LWE construction:
    - Uses centered binomial-like distribution
    - Range [-4, 4] approximates discrete Gaussian
    - Deterministic from seed for reproducibility
    
    Args:
        size: Number of samples needed
        vp: VEINN parameters
        rand_seed: Random seed for sampling
        tag: Domain separation tag
        
    Returns:
        Array of small integers (LWE error terms)
    """
    raw = shake(size, rand_seed, tag)
    # Widen before subtracting: in uint8, values below 4 would wrap to 252..255
    e = np.frombuffer(raw, dtype=np.uint8)[:size].astype(np.int64)
    # Map to [-4, 4] range (approximates small Gaussian)
    e = ((e % 9) - 4) % vp.q
    return e

# -----------------------------
# VEINN PKE (IND-CPA Public Key Encryption)
# -----------------------------
# The mask v has 9 possible values per coefficient ([-4, 4]). c1 carries it scaled up
# by delta = q // 9, leaving room for the Ring-LWE noise e*r + e1 - e0*s, which rounding
# removes on decryption. The noise is around 10*sqrt(n), far below delta/2 for valid q.
# Ring-LWE hides v, and c2 is masked by a uniform pad hashed from v, since v itself has
# coefficients too small to hide anything.
MASK_SYMBOLS = 9
KEM_MIN_N = 32  # Smallest power of two whose block holds a padded 32-byte KEM message
KEM_RECOMMENDED_N = 2048  # Below this, q around 2^31 falls short of 128-bit Ring-LWE estimates

# The PKE's inner permutation uses a public seed, so it adds no secrecy and stays minimal.
KEM_ROUNDS = 1
KEM_LAYERS_PER_ROUND = 2
KEM_SHUFFLE_STRIDE = 15

# Standard deviation of the decryption noise e*r + e1 - e0*s is about sigma^2 * sqrt(2n)
# with sigma^2 = 20/3 for samples in [-4, 4]. Requiring delta/2 to be this many standard
# deviations makes a failure negligible, since FO-style KEMs depend on it.
KEM_NOISE_MARGIN = 14

def kem_params(n: int, q: int) -> VeinnParams:
    """Build and check the parameters for a VEINN KEM key."""
    vp = VeinnParams(n=n, rounds=KEM_ROUNDS, layers_per_round=KEM_LAYERS_PER_ROUND, shuffle_stride=KEM_SHUFFLE_STRIDE, q=q)
    validate_params(vp)
    if n < KEM_MIN_N:
        raise ValueError(f"The KEM's 32-byte message needs n >= {KEM_MIN_N}, got n={n}")
    noise = (20 / 3) * math.sqrt(2 * n)
    if (q // MASK_SYMBOLS) / 2 < KEM_NOISE_MARGIN * noise:
        raise ValueError(f"q={q} is too small for n={n}: decryption noise could exceed the margin. Use a larger q or smaller n")
    return vp

def kem_encapsulate(public_key: dict) -> tuple[bytes, bytes]:
    """
    Encapsulate to a public key file of either KEM.

    Returns:
        Tuple of (shared_key, ciphertext_bytes)
    """
    match public_key.get("kem", "kyber"):
        case "kyber":
            return ML_KEM_768.encaps(bytes(public_key["ek"]))
        case "veinn":
            vp = kem_params(public_key["params"]["n"], public_key["params"]["q"])
            ciphertext, shared_key = veinn_kem_encaps(public_key["ek"], vp)
            return shared_key, json.dumps(ciphertext).encode()
        case other:
            raise ValueError(f"Unknown KEM {other!r}")

def kem_decapsulate(private_key: dict, ciphertext: bytes) -> bytes:
    """Recover the shared key using a private key file of either KEM."""
    match private_key.get("kem", "kyber"):
        case "kyber":
            return ML_KEM_768.decaps(bytes(private_key["dk"]), ciphertext)
        case "veinn":
            vp = kem_params(private_key["params"]["n"], private_key["params"]["q"])
            try:
                parsed = json.loads(ciphertext)
                valid = all(len(parsed[part]) == vp.n for part in ("c0", "c1", "c2"))
            except (ValueError, KeyError, TypeError):
                valid = False
            if not valid:
                raise ValueError("Malformed VEINN KEM ciphertext")
            return veinn_kem_decaps(private_key["dk"], parsed, vp)
        case other:
            raise ValueError(f"Unknown KEM {other!r}")

def mask_pad(v: np.ndarray, vp: VeinnParams) -> np.ndarray:
    """Expand the Ring-LWE protected mask v into a pad that is uniform modulo q."""
    raw = shake(vp.n * 8, v.astype('<i8').tobytes(), b"VEINN-PKE-PAD")
    return np.frombuffer(raw, dtype='<i8') % vp.q

def encode_mask(v: np.ndarray, q: int) -> np.ndarray:
    """Scale a mask with coefficients in [-4, 4] (stored mod q) to multiples of q // 9."""
    return ((v + 4) % q) * (q // MASK_SYMBOLS)

def decode_mask(w: np.ndarray, q: int) -> np.ndarray:
    """Round a noisy encode_mask() value to the nearest multiple of q // 9, recovering v."""
    delta = q // MASK_SYMBOLS
    digits = ((2 * w + delta) // (2 * delta)) % MASK_SYMBOLS
    return (digits - 4) % q

def veinn_pke_keygen(vp: VeinnParams) -> tuple[dict, dict]:
    """
    Generate VEINN public key encryption keypair.
    
    Implements Ring-LWE based public key encryption:
    1. Sample secret polynomial s and error e (small)
    2. Generate uniform public polynomial a
    3. Compute b = a*s + e (Ring-LWE sample)
    4. Public key: (a, b), Secret key: s
    
    Security based on Ring-LWE hardness: given (a, b), hard to find s
    even with quantum computers (assuming appropriate parameters).
    
    Args:
        vp: VEINN parameters
        
    Returns:
        Tuple of (public_key, secret_key) as dictionaries
    """
    validate_params(vp)
    n = vp.n
    
    # Generate inner VEINN key for message transformation
    inn_seed = secrets.token_bytes(vp.seed_len)
    
    # Sample Ring-LWE keypair
    a_seed = secrets.token_bytes(32)
    a = derive_u16(n, vp, a_seed, b"a")  # Uniform polynomial
    
    # Sample secret and error from small distribution
    s = sample_small_det(n, vp, secrets.token_bytes(32), b"s")
    e = sample_small_det(n, vp, secrets.token_bytes(32), b"e")
    
    # Compute Ring-LWE sample: b = a*s + e
    b = (ring_convolution(a, s, vp.q) + e) % vp.q
    
    # Package keys (convert to JSON-serializable format)
    pk = {
        "a": a.tolist(),
        "b": b.tolist(),
        "inn_seed": b64encode(inn_seed).decode()
    }
    sk = {
        "s": s.tolist(),
        "inn_seed": b64encode(inn_seed).decode()
    }
    return pk, sk

def veinn_pke_encrypt(pk: dict, m: bytes, vp: VeinnParams, rand_seed: bytes) -> dict:
    """
    VEINN PKE encryption using Ring-LWE.
    
    Encryption process:
    1. Apply inner VEINN transformation to message (confusion)
    2. Encrypt transformed message using Ring-LWE encryption
    3. Ciphertext: (c0, c1, c2) where c0, c1 are LWE, c2 is masked message
    
    Ring-LWE encryption:
    - Sample ephemeral secret r and errors e0, e1
    - c0 = a*r + e0 (fresh LWE sample)
    - c1 = b*r + e1 + encode(v) (mask scaled by q // 9, hidden by the public key)
    - c2 = message + H(v) (pad derived from the LWE-protected mask)
    
    Args:
        pk: Public key from keygen
        m: Message bytes to encrypt
        vp: VEINN parameters
        rand_seed: Randomness for encryption
        
    Returns:
        Ciphertext dictionary
    """
    n = vp.n
    
    # Reconstruct inner VEINN key
    inn_seed_bytes = b64decode(pk["inn_seed"])
    inn_key = key_from_seed(inn_seed_bytes, vp)
    
    # Apply inner VEINN transformation (message confusion)
    padded_m = pad_iso7816(m, 2 * n)
    if len(padded_m) != 2 * n:
        raise ValueError(f"Message of {len(m)} bytes needs n >= {len(m) // 2 + 1} to fit in one block, got n={n}")
    x = bytes_to_block(padded_m, n)
    y = permute_forward(x, inn_key)
    
    # Sample ephemeral values for Ring-LWE encryption
    v = sample_small_det(n, vp, rand_seed, b"v")    # LWE mask
    r = sample_small_det(n, vp, rand_seed, b"r")    # Ephemeral secret
    e0 = sample_small_det(n, vp, rand_seed, b"e0")  # Error term 0
    e1 = sample_small_det(n, vp, rand_seed, b"e1")  # Error term 1
    
    # Retrieve public key components
    a = np.array(pk["a"], dtype=np.int64)
    b = np.array(pk["b"], dtype=np.int64)
    
    # Ring-LWE encryption: c0 = a*r + e0, c1 = b*r + e1 + encode(v)
    c0 = (ring_convolution(a, r, vp.q) + e0) % vp.q
    c1 = (ring_convolution(b, r, vp.q) + e1 + encode_mask(v, vp.q)) % vp.q
    
    # Pad the message with a uniform value only the secret key holder can derive
    c2 = (y + mask_pad(v, vp)) % vp.q
    
    ct = {
        "c0": c0.tolist(),
        "c1": c1.tolist(),
        "c2": c2.tolist()
    }
    return ct

def veinn_pke_decrypt(sk: dict, ct: dict, vp: VeinnParams) -> bytes:
    """
    VEINN PKE decryption using Ring-LWE.
    
    Decryption process:
    1. Recover LWE mask: v' = decode(c1 - c0*s)
    2. Recover transformed message: y' = c2 - H(v')
    3. Apply inverse VEINN transformation
    4. Remove padding to get original message
    
    Ring-LWE decryption correctness:
    - c1 - c0*s = (b*r + e1 + encode(v)) - (a*r + e0)*s
    - Since b = a*s + e_pk, this equals encode(v) + e_pk*r + e1 - e0*s
    - The noise is small relative to q // 9, so rounding recovers v exactly
    
    Args:
        sk: Secret key from keygen
        ct: Ciphertext from encryption
        vp: VEINN parameters
        
    Returns:
        Decrypted message bytes
    """
    n = vp.n
    
    # Retrieve secret key and ciphertext components
    s = np.array(sk["s"], dtype=np.int64)
    c0 = np.array(ct["c0"], dtype=np.int64)
    c1 = np.array(ct["c1"], dtype=np.int64)
    c2 = np.array(ct["c2"], dtype=np.int64)
    
    # Recover LWE mask: v' = decode(c1 - c0*s)
    v_prime = decode_mask((c1 - ring_convolution(c0, s, vp.q)) % vp.q, vp.q)
    
    # Recover transformed message: y' = c2 - H(v')
    y_prime = (c2 - mask_pad(v_prime, vp)) % vp.q
    
    # Apply inverse VEINN transformation
    inn_seed_bytes = b64decode(sk["inn_seed"])
    inn_key = key_from_seed(inn_seed_bytes, vp)
    x_prime = permute_inverse(y_prime, inn_key)
    
    # Convert back to bytes and remove padding
    padded_m = block_to_bytes(x_prime)
    try:
        m = unpad_iso7816(padded_m)
    except ValueError:
        m = b""  # Decryption failure (negligible probability)
    return m

# -----------------------------
# VEINN KEM (IND-CCA Key Encapsulation via FO Transform)
# -----------------------------
def veinn_kem_keygen(vp: VeinnParams) -> tuple[dict, dict]:
    """
    Generate VEINN KEM keypair using Fujisaki-Okamoto transform.
    
    KEM provides key encapsulation for hybrid encryption:
    - Encapsulates symmetric key using public key crypto
    - Symmetric key used for bulk data encryption
    - FO transform converts IND-CPA PKE to IND-CCA2 KEM
    
    The secret key includes:
    - Underlying PKE secret key
    - Public key (for re-encryption check)
    - Random value z (for implicit rejection)
    
    Args:
        vp: VEINN parameters
        
    Returns:
        Tuple of (public_key, secret_key)
    """
    pk, sk_pke = veinn_pke_keygen(vp)
    z = secrets.token_bytes(32)  # For implicit rejection in FO transform
    h_pk = shake(32, json.dumps(pk).encode())  # H(public_key)
    
    sk = {
        "sk_pke": sk_pke,
        "pk": pk,  # Store for re-encryption check
        "z": b64encode(z).decode(),
        "h_pk": b64encode(h_pk).decode()
    }
    return pk, sk

def encaps(pk: dict, vp: Optional[VeinnParams] = None, keypair: str = "kyber") -> dict:
    match keypair:
        case "kyber":
            return ML_KEM_768.encaps(pk)
        case "veinn":
            c, K = veinn_kem_encaps(pk, vp)
            return K, c  # Same order as ML_KEM_768.encaps: (shared key, ciphertext)

def veinn_kem_encaps(pk: dict, vp: VeinnParams) -> tuple[dict, bytes]:
    """
    VEINN KEM encapsulation using Fujisaki-Okamoto transform.
    
    FO transform process:
    1. Sample random message m
    2. Derive (K_bar, r) = G(m || H(pk)) where G is hash function
    3. Encrypt m using randomness r: c = Encrypt(pk, m; r)
    4. Derive final key: K = J(K_bar || H(c))
    
    This provides IND-CCA2 security by:
    - Binding randomness to message (prevents malleability)
    - Including ciphertext hash in key derivation (authenticity)
    - Deterministic re-encryption check during decapsulation
    
    Args:
        pk: Public key for encapsulation
        vp: VEINN parameters
        
    Returns:
        Tuple of (ciphertext, shared_key)
    """
    # Sample random message for KEM
    m = secrets.token_bytes(32)
    h_pk = shake(32, json.dumps(pk).encode())  # H(public_key)
    
    # Derive key and randomness: G(m || H(pk))
    g_out = shake(64, m + h_pk)
    K_bar = g_out[:32]      # Pre-key
    r = g_out[32:]          # Encryption randomness
    
    # Encrypt message with derived randomness (deterministic)
    c = veinn_pke_encrypt(pk, m, vp, r)
    
    # Derive final shared key: J(K_bar || H(ciphertext))
    K = shake(32, K_bar + shake(32, json.dumps(c).encode()))
    
    return c, K

def decaps(sk: dict, enc_seed_bytes: Optional[bytes] = None, c: Optional[dict] = None, vp: Optional[VeinnParams] = None, keypair: str = "kyber") -> dict:
    match keypair:
        case "kyber":
            return ML_KEM_768.decaps(sk, enc_seed_bytes)
        case "veinn":
            return veinn_kem_decaps(sk, c, vp)

def veinn_kem_decaps(sk: dict, c: dict, vp: VeinnParams) -> bytes:
    """
    VEINN KEM decapsulation with FO transform and implicit rejection.
    
    Decapsulation with security checks:
    1. Decrypt ciphertext to get m'
    2. Re-derive (K_bar', r') = G(m' || H(pk))
    3. Re-encrypt: c' = Encrypt(pk, m'; r')
    4. If c' = c: return K = J(K_bar' || H(c)) (success)
    5. Else: return K = J(z || H(c)) (implicit rejection)
    
    Implicit rejection prevents adaptive chosen ciphertext attacks by:
    - Returning pseudorandom key for invalid ciphertexts
    - Attacker cannot distinguish rejection from random key
    - Maintains constant-time operation
    
    Args:
        sk: Secret key from keygen
        c: Ciphertext to decapsulate
        vp: VEINN parameters
        
    Returns:
        Shared key (either real or pseudorandom for invalid ciphertexts)
    """
    # Decrypt ciphertext
    m_prime = veinn_pke_decrypt(sk["sk_pke"], c, vp)
    h_pk = b64decode(sk["h_pk"])
    
    # Re-derive key and randomness
    g_out = shake(64, m_prime + h_pk)
    K_bar_prime = g_out[:32]
    r_prime = g_out[32:]
    
    # Re-encrypt for authenticity check
    c_prime = veinn_pke_encrypt(sk["pk"], m_prime, vp, r_prime)
    h_c = shake(32, json.dumps(c).encode())
    
    # Constant-time comparison and key derivation
    if hmac.compare_digest(json.dumps(c_prime).encode(), json.dumps(c).encode()):
        # Valid ciphertext: return real key
        K = shake(32, K_bar_prime + h_c)
    else:
        # Invalid ciphertext: implicit rejection with pseudorandom key
        z = b64decode(sk["z"])
        K = shake(32, z + h_c)
    return K