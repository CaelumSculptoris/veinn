import math
import hashlib
import numbers
import secrets
import numpy as np
from kyber_py.ml_kem import ML_KEM_768  # Using ML_KEM_768 for ~128-bit security

from src.models import (
    VeinnParams, VeinnKey, CouplingParams, RoundParams, bcolors,
    MIN_N, MAX_N, MAX_ROUNDS, MAX_LAYERS_PER_ROUND, MIN_TOTAL_LAYERS, MAX_SHUFFLE_STRIDE, MIN_Q, MAX_Q,
    MIN_SEED_LEN, MAX_SEED_LEN, MAX_VALIDITY_WINDOW
)

# -----------------------------
# Ring Convolution with Iterative NTT
# -----------------------------
def ring_convolution(a, b, q, method="ntt"):
    """
    Compute polynomial multiplication in quotient ring R_q = Z_q[x]/(x^n + 1).
    
    This implements the core algebraic operation for Ring-LWE cryptography:
    - Polynomial multiplication modulo x^n + 1 (cyclotomic polynomial)
    - Coefficient reduction modulo q
    - Uses NTT for O(n log n) complexity vs O(n^2) naive method
    
    The ring structure provides:
    - Compact representation for lattice problems
    - Efficient computation via Number Theoretic Transform
    - Security based on Ring-LWE hardness assumption
    
    Args:
        a, b: Input polynomials (coefficient vectors)
        q: Coefficient modulus (should be NTT-friendly: q ≡ 1 (mod 2n))
        method: "ntt" for fast transform, "naive" for direct computation
        
    Returns:
        Product polynomial a * b mod (x^n + 1, q)
    """
    n = len(a)
    if n == 0 or n & (n - 1):
        raise ValueError(f"{bcolors.FAIL}Ring dimension must be a power of two so x^n + 1 is cyclotomic, got {n}{bcolors.ENDC}")
    a = np.array(a, dtype=np.int64) % q
    b = np.array(b, dtype=np.int64) % q
    
    if method not in ("naive", "ntt"):
        raise ValueError("method must be one of: naive, ntt")

    # The transform below only exists when Z_q contains a primitive 2n-th root of
    # unity. Any other q would silently compute a wrong product, so those fall back to
    # exact schoolbook multiplication in the same ring.
    if method == "naive" or not ntt_supported(n, q):
        # Direct O(n^2) convolution with reduction mod (x^n + 1)
        dtype = np.int64 if q * q < 2**63 else object
        wide_b = b.astype(dtype)
        res = np.zeros(2*n, dtype=dtype)
        for i in range(n):
            # Reduce the product first: only the product is guaranteed to fit in int64
            res[i:i+n] = (res[i:i+n] + (int(a[i]) * wide_b) % q) % q
        # Reduce modulo x^n + 1: coefficients of x^n and higher become negative
        res = (res[:n] - res[n:]) % q
        return res.astype(np.int64)

    else:
        # Fast O(n log n) convolution using Number Theoretic Transform
        # Pad to 2n for full convolution, then reduce
        a_padded = np.zeros(2*n, dtype=np.int64)
        a_padded[:n] = a
        b_padded = np.zeros(2*n, dtype=np.int64)
        b_padded[:n] = b
        
        # Find primitive 2n-th root of unity for NTT
        root = pow(find_primitive_root(q), (q - 1) // (2 * n), q)
        
        # Forward NTT, pointwise multiply, inverse NTT
        A = iterative_ntt(a_padded, root, q)
        B = iterative_ntt(b_padded, root, q)
        C = mod_mul(A, B, q)
        res = iterative_intt(C, root, q)
        
        # Reduce modulo x^n + 1
        res = (res[:n] - res[n:]) % q
        return res.astype(np.int64)

def ntt_supported(n: int, q: int) -> bool:
    """
    Report whether ring_convolution can use the NTT for length n modulo q.

    Requires q = 1 (mod 2n) so a primitive 2n-th root of unity exists, and q^2 to fit
    in int64 for the butterfly multiplications.
    """
    return (q - 1) % (2 * n) == 0 and q * q < 2**63

def iterative_ntt(a: np.ndarray, root: int, q: int) -> np.ndarray:
    """
    Iterative Number Theoretic Transform for fast polynomial multiplication.
    
    NTT is the discrete analog of FFT over finite fields:
    - Converts coefficient representation to evaluation representation
    - Enables O(n log n) polynomial multiplication
    - Essential for efficient Ring-LWE operations
    
    Uses Cooley-Tukey decimation-in-time algorithm adapted for finite fields.
    
    Args:
        a: Input polynomial coefficients
        root: Primitive n-th root of unity mod q
        q: Field modulus (must have root of appropriate order)
        
    Returns:
        NTT transform of input polynomial
    """
    n = len(a)
    if n == 0 or n & (n - 1):
        raise ValueError("NTT length must be a non-zero power of two")

    values = np.array(a, dtype=np.int64, copy=True) % q

    # Iterative Cooley-Tukey requires bit-reversed input ordering.
    bit_count = n.bit_length() - 1
    for index in range(n):
        reversed_index = int(f"{index:0{bit_count}b}"[::-1], 2)
        if index < reversed_index:
            values[index], values[reversed_index] = values[reversed_index], values[index]

    length = 2
    while length <= n:
        stage_root = pow(root, n // length, q)
        half_length = length // 2
        for start in range(0, n, length):
            twiddle = 1
            for index in range(start, start + half_length):
                even = values[index]
                odd = (values[index + half_length] * twiddle) % q
                values[index] = (even + odd) % q
                values[index + half_length] = (even - odd) % q
                twiddle = (twiddle * stage_root) % q
        length *= 2

    return values

def iterative_intt(A: np.ndarray, root: int, q: int) -> np.ndarray:
    """
    Inverse Number Theoretic Transform for coefficient recovery.
    
    Converts from evaluation back to coefficient representation.
    Uses inverse root of unity and scales by 1/n to complete inversion.
    
    Args:
        A: NTT-transformed polynomial
        root: Original primitive root used in forward NTT
        q: Field modulus
        
    Returns:
        Original polynomial coefficients
    """
    n = len(A)
    if n == 0:
        raise ValueError("INTT length must be non-zero")
    root_inv = pow(root, q - 2, q)
    values = iterative_ntt(A, root_inv, q)
    inv_n = pow(n, q - 2, q)
    return (values * inv_n) % q

def mod_mul(a: np.ndarray, b: np.ndarray, q: int) -> np.ndarray:
    """
    Element-wise modular multiplication of vectors.
    
    Computes (a[i] * b[i]) mod q for all i. Used in NTT-based convolution
    for pointwise multiplication in evaluation domain.
    
    Args:
        a, b: Input vectors
        q: Modulus
        
    Returns:
        Element-wise product modulo q
    """
    return ((a.astype(object) * b.astype(object)) % q).astype(np.int64)

def find_primitive_root(q):
    """
    Find a primitive root modulo q (generator of multiplicative group).
    
    A primitive root g generates all non-zero elements: g^i mod q covers
    {1, 2, ..., q-1}. Essential for NTT construction. Uses trial division
    to test candidates (naive but sufficient for cryptographic-sized q).
    
    Args:
        q: Prime modulus
        
    Returns:
        Primitive root modulo q, or None if not found
    """
    factors = factorize(q-1)
    for g in range(2, q):
        ok = True
        # Check if g has full multiplicative order
        for f in factors:
            if pow(g, (q-1)//f, q) == 1:
                ok = False
                break
        if ok:
            return g
    return None

def factorize(n):
    """
    Simple trial division factorization.
    
    Finds all prime factors of n. Used by primitive root finder
    to check multiplicative order. Not optimized for large n.
    
    Args:
        n: Integer to factorize
        
    Returns:
        List of prime factors
    """
    factors = set()
    d = 2
    while d*d <= n:
        while n % d == 0:
            factors.add(d)
            n //= d
        d += 1
    if n > 1:
        factors.add(n)
    return list(factors)

def sample_binomial(k: int, size: int, q: int) -> np.ndarray:
    """
    Sample centered binomial distribution for VEINN's integer system.
    
    Generates integers approximating a Gaussian with sigma = sqrt(k/2).
    Matches Kyber's error sampling for PQ security.
    
    Args:
        k: Number of bit pairs (e.g., 8 for sigma ≈ 2)
        size: Number of samples (e.g., n=512)
        q: Modulus (e.g., 1049089)
    
    Returns:
        np.ndarray: Array of size integers in [-k, k], reduced mod q
    """
    # Need k bits per sample, size samples, split into a and b (one bit per byte drawn)
    bits = np.frombuffer(secrets.token_bytes(size * k), dtype=np.uint8) & 1
    # Reshape into size x k for a and b
    a = bits[::2][:size * k//2].reshape(size, k//2).sum(axis=1)
    b = bits[1::2][:size * k//2].reshape(size, k//2).sum(axis=1)
    samples = (a - b).astype(np.int64)
    return samples % q

# -----------------------------
# Coupling Layer
# -----------------------------
def rounding_modulus(q: int) -> int:
    """
    Choose the Ring-LWR rounding modulus p for a given q.

    p is about sqrt(q), so rounding discards about half the bits of every coefficient.
    Those discarded bits play the part of the error term in Ring-LWE.
    """
    return 1 << (q.bit_length() // 2)


def round_to_p(values: np.ndarray, q: int, p: int) -> np.ndarray:
    """Round coefficients from Z_q to Z_p: the nearest integer to (p / q) * v, mod p."""
    return ((2 * p * values + q) // (2 * q)) % p


def expand_to_field(count: int, q: int, *chunks: bytes) -> np.ndarray:
    """Hash to count values modulo q. 64-bit reduction leaves a negligible bias."""
    return np.frombuffer(shake(count * 8, *chunks), dtype='<i8') % q


def lwr_round_function(x: np.ndarray, secret: np.ndarray, q: int, layer_idx: int, side: bytes) -> np.ndarray:
    """
    Keyed Ring-LWR function used as the coupling network's round function.

    Computes f(x) = H2(round_p(H1(x) * s)) in Z_q[X]/(X^h + 1):
    1. H1 maps x to a uniform ring element a, the public half of a Ring-LWR sample.
    2. The product a * s with the secret ring element s is rounded down to Z_p. The
       rounding makes the function lossy and non-linear, which is the source of the
       lattice hardness, and is why it cannot be applied to the data directly.
    3. H2 expands the rounded value to a uniform mask modulo q.

    The coupling layer never has to invert f, so being lossy costs nothing.

    Args:
        x: The half of the block that stays unchanged in this step, reduced mod q
        secret: Secret ring element for this step
        q: Field modulus
        layer_idx: Layer index for domain separation
        side: Domain separation between the two steps of a layer

    Returns:
        Array the same length as x, uniform modulo q
    """
    h = x.shape[0]
    p = rounding_modulus(q)
    tag = b"VEINN-LWR|" + side + b"|%d" % layer_idx
    a = expand_to_field(h, q, tag, b"a", x.astype('<i8').tobytes())
    rounded = round_to_p(ring_convolution(a, secret, q), q, p)
    return expand_to_field(h, q, tag, b"f", rounded.astype('<i8').tobytes())

# -----------------------------
# Shuffle
# -----------------------------
def make_shuffle_indices(n: int, stride: int) -> np.ndarray:
    """
    Generate deterministic permutation indices for diffusion layer.
    
    Creates a permutation π(i) = (i * stride) mod n. For cryptographic security:
    - stride must be coprime to n (ensures full permutation)
    - provides linear diffusion across block positions
    - deterministic for encryption/decryption consistency
    
    This implements the "permutation" component of Shannon's diffusion principle.
    
    Args:
        n: Block size (number of elements)
        stride: Multiplicative step size (must be coprime to n)
        
    Returns:
        Permutation indices for shuffle operation
        
    Raises:
        ValueError: If stride is not coprime to n (incomplete permutation)
    """
    if math.gcd(stride, n) != 1:
        raise ValueError(f"{bcolors.FAIL}shuffle_stride must be coprime with n{bcolors.ENDC}")
    return np.array([(i * stride) % n for i in range(n)], dtype=np.int64)

def shuffle(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """
    Apply permutation to input array (diffusion layer).
    
    Reorders elements according to precomputed indices. Provides:
    - Linear diffusion across block positions
    - Fast O(n) operation
    - Perfect invertibility with inverse permutation
    
    Args:
        x: Input array to permute
        idx: Permutation indices
        
    Returns:
        Permuted array
    """
    assert x.shape[0] == idx.shape[0], f"Shuffle shape mismatch: input {x.shape}, indices {idx.shape}"
    return x[idx].astype(np.int64)

def unshuffle(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """
    Apply inverse permutation to reverse shuffle operation.
    
    Computes and applies the inverse permutation to restore original order.
    Essential for correct decryption.
    
    Args:
        x: Permuted array to restore
        idx: Original permutation indices
        
    Returns:
        Array in original order
    """
    assert x.shape[0] == idx.shape[0], f"Unshuffle shape mismatch: input {x.shape}, indices {idx.shape}"
    # Compute inverse permutation
    inv = np.empty_like(idx)
    inv[idx] = np.arange(len(idx))
    return x[inv].astype(np.int64)

# Primary S-box: modular inverse (0 -> 0). Clean, bijective if q is prime (or for units).
def sbox_val_modinv(x, q: int):
    """
    Primary S-box using modular multiplicative inverse.
    
    Implements the S-box S(x) = x^(-1) mod q, a cryptographically strong
    nonlinear transformation. Maps 0 -> 0 and provides high algebraic degree.
    This is the inverse function over the finite field F_q.
    
    Args:
        x: Input value
        q: Modulus (should be prime for field properties)
        
    Returns:
        Modular inverse of x, or def create_keystore(passphrase: str, keystore_file: str):
    """
    x = int(x) % q  # force to plain int
    if x == 0:
        return 0
    try:
        return pow(x, -1, q)  # Python int only
    except ValueError:
        return None  # no modular inverse

# Fallback S-box: exponentiation
def sbox_val_pow(x, q: int, e: int = 3):
    """
    Fallback S-box using modular exponentiation.
    
    Implements S(x) = x^e mod q as a nonlinear transformation.
    Used when modular inverse is not available (q is not prime).
    Provides algebraic nonlinearity for cryptographic strength.
    
    Args:
        x: Input value
        q: Modulus
        e: Exponent (default 3 for cubic S-box)
        
    Returns:
        x^e mod q
    """
    x = int(x) % q
    if x == 0:
        return 0
    return pow(x, e, q)

# Wrapper: try modinv, otherwise fallback
def sbox_val(x, q: int, fallback_e: int = 3):
    """
    Adaptive S-box with fallback mechanism.
    
    Tries modular inverse first (strongest nonlinearity), falls back to
    power function if inverse doesn't exist. Provides consistent nonlinear
    transformation regardless of modulus properties.
    
    Args:
        x: Input value
        q: Modulus
        fallback_e: Fallback exponent
        
    Returns:
        Nonlinearly transformed value
    """
    v = sbox_val_modinv(x, q)
    if v is not None:
        return v
    return sbox_val_pow(x, q, fallback_e)

# Vectorized layer
def sbox_layer(vec, q: int, fallback_e: int = 3):
    """
    Apply S-box transformation to entire vector (confusion layer).
    
    Implements the confusion component of Shannon's cipher principles.
    Applies nonlinear S-box to each element independently, providing
    resistance to linear and differential cryptanalysis.
    
    Args:
        vec: Input vector or array
        q: Modulus for field operations
        fallback_e: Fallback exponent for power S-box
        
    Returns:
        Vector with S-box applied element-wise
    """
    if isinstance(vec, np.ndarray):
        out = np.empty_like(vec, dtype=np.int64)
        it = np.nditer(vec, flags=['multi_index'])
        while not it.finished:
            out[it.multi_index] = sbox_val(int(it[0]), q, fallback_e)
            it.iternext()
        return out % q
    else:
        return [sbox_val(int(x), q, fallback_e) for x in vec]

# Inverse S-box
def inv_sbox_val(x, q: int, fallback_e: int = 3):
    """
    Inverse S-box transformation for decryption.
    
    Computes the inverse of the S-box function. For modular inverse S-box,
    this is the S-box itself (since (x^(-1))^(-1) = x). For power S-box,
    uses appropriate inverse exponent.
    
    Args:
        x: S-box output to invert
        q: Modulus
        fallback_e: Original exponent (for computing inverse)
        
    Returns:
        Original input that produced x via S-box
    """
    x = int(x) % q
    try:
        return sbox_val_modinv(x, q) or sbox_val_pow(x, q, fallback_e)
    except Exception:
        return sbox_val_pow(x, q, fallback_e)

def inv_sbox_layer(vec, q: int, fallback_e: int = 3):
    """
    Apply inverse S-box to entire vector for decryption.
    
    Reverses the confusion layer by applying inverse S-box element-wise.
    Essential for correct decryption in the cipher construction.
    
    Args:
        vec: S-box output vector to invert
        q: Modulus
        fallback_e: Original S-box exponent
        
    Returns:
        Original vector before S-box transformation
    """
    if isinstance(vec, np.ndarray):
        out = np.empty_like(vec, dtype=np.int64)
        it = np.nditer(vec, flags=['multi_index'])
        while not it.finished:
            out[it.multi_index] = inv_sbox_val(int(it[0]), q, fallback_e)
            it.iternext()
        return out % q
    else:
        return [inv_sbox_val(int(x), q, fallback_e) for x in vec]

# -----------------------------
# Modular inverse helpers for finite field operations
# -----------------------------
def modinv(a: int, m: int) -> int:
    """
    Compute modular multiplicative inverse using Extended Euclidean Algorithm.
    
    Finds x such that a*x ≡ 1 (mod m). Essential for invertible operations
    in finite field arithmetic. Uses extended GCD for efficiency.
    
    Args:
        a: Element to invert
        m: Modulus
        
    Returns:
        Modular inverse of a
        
    Raises:
        ValueError: If gcd(a,m) != 1 (no inverse exists)
    """
    # Extended Euclidean Algorithm
    def egcd(aa: int, bb: int):
        if aa == 0:
            return bb, 0, 1
        g, x1, y1 = egcd(bb % aa, aa)
        return g, y1 - (bb // aa) * x1, x1
    g, x, _ = egcd(a, m)
    if g != 1:
        raise ValueError(f"{bcolors.FAIL}Modular inverse does not exist{bcolors.ENDC}")
    return x % m

def inv_vec_mod_q(arr: np.ndarray, q: int) -> np.ndarray:
    """
    Compute modular inverse for each element in array.
    
    Vectorized computation of modular inverses. Used to precompute
    inverse scaling factors for efficient decryption.
    
    Args:
        arr: Array of elements to invert
        q: Modulus
        
    Returns:
        Array of modular inverses
    """
    out = np.zeros_like(arr, dtype=np.int64)
    for i, v in enumerate(arr.astype(int).tolist()):
        out[i] = modinv(v, q)
    return out

def ensure_coprime_to_q_vec(vec, q):
    """
    Ensure all vector elements are coprime to modulus q.
    
    Replaces any multiples of q with 1 to guarantee invertibility.
    Necessary for scaling operations in the cipher construction.
    
    Args:
        vec: Input vector
        q: Modulus
        
    Returns:
        Vector with all elements coprime to q
    """
    # Change any multiples of q to 1 to ensure invertibility
    vec = np.where(vec % q == 0, 1, vec)
    return vec

# -----------------------------
# Utilities
# -----------------------------
def shake(expand_bytes: int, *chunks: bytes) -> bytes:
    """
    SHAKE-256 extendable output function for cryptographic key derivation.
    
    This implements the NIST-standardized SHAKE-256 XOF, which provides:
    - Variable-length output from fixed input
    - Domain separation through length prefixing
    - Cryptographic security for key derivation
    
    Args:
        expand_bytes: Number of output bytes to generate
        *chunks: Input data chunks to hash (length-prefixed for domain separation)
        
    Returns:
        Pseudorandom bytes of specified length
    """
    xof = hashlib.shake_256()
    # Domain separation: prefix each chunk with its length. Chunks too long for the
    # 2-byte prefix (e.g. serialized keys at large n) use an escape plus 8 bytes.
    for c in chunks:
        if len(c) < 0xFFFF:
            xof.update(len(c).to_bytes(2, 'big'))
        else:
            xof.update(b"\xff\xff" + len(c).to_bytes(8, 'big'))
        xof.update(c)
    return xof.digest(expand_bytes)

def derive_u16(count: int, vp: VeinnParams, *chunks: bytes) -> np.ndarray:
    """
    Derive pseudorandom integers modulo q using the Ring-LWE PRF.
    
    Bases the output on the Ring Learning With Errors problem, a well-studied
    lattice problem believed to resist quantum attacks.
    
    Args:
        count: Number of integers to generate
        vp: VEINN parameters
        *chunks: Input data for key derivation
        
    Returns:
        Array of pseudorandom integers modulo q
    """
    return lwe_prf_expand(shake(32, *chunks), count, vp)

def pad_iso7816(data: bytes, blocksize: int) -> bytes:
    """
    ISO 7816-4 padding scheme for block cipher input.
    
    Adds padding bytes: 0x80 followed by zero bytes to reach block boundary.
    This padding is unambiguous and allows exact plaintext recovery.
    Standard padding used in smart card cryptography.
    
    Args:
        data: Input data to pad
        blocksize: Target block size in bytes
        
    Returns:
        Padded data aligned to block boundary
    """
    padlen = (-len(data)) % blocksize
    if padlen == 0:
        padlen = blocksize
    return data + b"\x80" + b"\x00"*(padlen-1)

def unpad_iso7816(padded: bytes) -> bytes:
    """
    Remove ISO 7816-4 padding from decrypted data.
    
    Locates the 0x80 padding byte and removes it plus trailing zeros.
    Validates padding format to detect corruption/tampering.
    
    Args:
        padded: Padded data from decryption
        
    Returns:
        Original unpadded data
        
    Raises:
        ValueError: If padding format is invalid
    """
    i = padded.rfind(b"\x80")
    if i == -1 or any(b != 0 for b in padded[i+1:]):
        raise ValueError("Invalid padding")

    return padded[:i]

def lwe_prf_expand(seed: bytes, out_n: int, vp: VeinnParams) -> np.ndarray:
    """
    LWE-based Pseudorandom Function for post-quantum key derivation.
    
    Implements a PRF based on the Ring Learning With Errors problem:
    1. Sample secret polynomial s and public polynomial a
    2. Compute b = a * s + e where e is small error
    3. Output comes from the "noisy" product b
    
    Security relies on Ring-LWE hardness assumption:
    - Classical computers: exponential time to distinguish from random
    - Quantum computers: no known polynomial-time algorithm
    
    This provides post-quantum security for key derivation, unlike
    classical PRFs based on factoring or discrete log.
    
    Args:
        seed: PRF seed (acts as key)
        out_n: Number of output values needed
        vp: VEINN parameters including ring dimension and modulus
        
    Returns:
        Pseudorandom array derived from LWE instance
    """
    n = vp.n
    # Derive LWE parameters from seed with domain separation
    # Reduce with % q: q - 1 is not an all-ones mask, so "& (q - 1)" would keep only
    # the set bits of q - 1 (just 4 bits per word for the default q).
    s = np.frombuffer(shake(n * 8, seed, b"s"), dtype=np.int64)[:n] % vp.q
    a = np.frombuffer(shake(n * 8, seed, b"A"), dtype=np.int64)[:n] % vp.q
    
    # Sample small error from discrete Gaussian approximation
    raw = shake(n, seed, b"e")
    e = np.frombuffer(raw, dtype=np.uint8)[:n].astype(np.int64)    
    e = ((e % 9) - 4).astype(np.int64) % vp.q  # Small error in [-4, 4]    
    #e = sample_binomial(k=8, size=n, q=vp.q)
    
    # Validate dimensions for Ring-LWE structure
    assert s.shape == (n,) and a.shape == (n,) and e.shape == (n,), f"LWE parameter shape mismatch{e.shape, a.shape, s.shape}"
    
    # Compute b = a * s + e (Ring-LWE sample)
    b = ring_convolution(a, s, vp.q, 'ntt').astype(np.int64)
    b = (b + e) % vp.q
    
    # Expand output by cycling through b
    out = np.zeros(out_n, dtype=np.int64)
    for i in range(out_n):
        out[i] = int(b[i % n])
    
    assert out.shape == (out_n,), f"Expected output shape {(out_n,)}, got {out.shape}"
    return out

def coupling_forward(x: np.ndarray, cp: CouplingParams, key: VeinnParams, layer_idx: int) -> np.ndarray:
    """
    Forward coupling layer: two Feistel steps over Z_q with a Ring-LWR round function.

    1. x1' = x1 + f_a(x2)
    2. x2' = x2 + f_b(x1')

    Each half is updated from the other, so the layer inverts exactly even though the
    round function is lossy. Noise cannot be added to the data itself without destroying
    invertibility, so this is where the lattice problem enters the data path.

    Args:
        x (np.ndarray): Input vector of length n, with words in Z_q
        cp (CouplingParams): Secret ring elements for the two steps
        key (VeinnParams): Parameters including modulus q
        layer_idx (int): Layer index for domain separation

    Returns:
        np.ndarray: Transformed vector of same length as input
    """
    h = x.shape[0] // 2
    q = key.q
    x = x.astype(np.int64) % q
    x1, x2 = x[:h], x[h:]
    y1 = (x1 + lwr_round_function(x2, cp.mask_a, q, layer_idx, b"A")) % q
    y2 = (x2 + lwr_round_function(y1, cp.mask_b, q, layer_idx, b"B")) % q
    return np.concatenate([y1, y2])


def coupling_inverse(y: np.ndarray, cp: CouplingParams, key: VeinnParams, layer_idx: int) -> np.ndarray:
    """
    Inverse coupling layer: undoes the two steps of coupling_forward in reverse order.

    1. x2 = x2' - f_b(x1')
    2. x1 = x1' - f_a(x2)

    Args:
        y (np.ndarray): Transformed vector, with words in Z_q
        cp (CouplingParams): Same secret ring elements used in the forward direction
        key (VeinnParams): Parameters including modulus q
        layer_idx (int): Same layer index used in the forward direction

    Returns:
        np.ndarray: Recovered original vector
    """
    h = y.shape[0] // 2
    q = key.q
    y = y.astype(np.int64) % q
    y1, y2 = y[:h], y[h:]
    x2 = (y2 - lwr_round_function(y1, cp.mask_b, q, layer_idx, b"B")) % q
    x1 = (y1 - lwr_round_function(x2, cp.mask_a, q, layer_idx, b"A")) % q
    return np.concatenate([x1, x2])

def check_int_range(name: str, value, low: int, high: int) -> None:
    """Raise ValueError unless value is an integer (not a bool) in [low, high]."""
    if not isinstance(value, numbers.Integral) or isinstance(value, bool):
        raise ValueError(f"{bcolors.FAIL}{name} must be an integer, got {value!r}{bcolors.ENDC}")
    if not low <= value <= high:
        raise ValueError(f"{bcolors.FAIL}{name} must be between {low} and {high}, got {value}{bcolors.ENDC}")

def validate_params(vp: VeinnParams) -> None:
    """
    Reject parameters that break Ring-LWE or stop the cipher being a bijection on its blocks.

    - use_lwe must be True: key material always comes from the Ring-LWE PRF.
    - n must be a power of two: Ring-LWE needs x^n + 1 to be cyclotomic, and coupling
      layers split the block into equal halves in the ring of dimension n / 2.
    - rounds and layers_per_round must be at least 1, and their product at least 2. Each
      layer is two Feistel steps, and Luby-Rackoff needs four for a strong permutation.
    - shuffle_stride must be coprime with n to be a permutation, and not 1 mod n, which
      would leave every word in place.
    - q must be prime: the S-box and the scaling layer need inverses for all non-zero
      elements. It must hold a 16-bit plaintext word, and q^2 must fit in int64 because
      products of two residues are computed in int64.
    - seed_len and valid must be in range, though they do not affect invertibility.

    Raises:
        ValueError: If any requirement is not met
    """
    if vp.use_lwe is not True:
        raise ValueError(f"{bcolors.FAIL}Ring-LWE is required: use_lwe cannot be disabled{bcolors.ENDC}")
    check_int_range("n", vp.n, MIN_N, MAX_N)
    if vp.n & (vp.n - 1):
        raise ValueError(f"{bcolors.FAIL}n must be a power of two so x^n + 1 is cyclotomic, got {vp.n}{bcolors.ENDC}")
    check_int_range("rounds", vp.rounds, 1, MAX_ROUNDS)
    check_int_range("layers_per_round", vp.layers_per_round, 1, MAX_LAYERS_PER_ROUND)
    if vp.rounds * vp.layers_per_round < MIN_TOTAL_LAYERS:
        raise ValueError(f"{bcolors.FAIL}rounds * layers_per_round must be at least {MIN_TOTAL_LAYERS}: a block needs four Feistel steps, got {vp.rounds} * {vp.layers_per_round}{bcolors.ENDC}")
    check_int_range("shuffle_stride", vp.shuffle_stride, 1, MAX_SHUFFLE_STRIDE)
    if math.gcd(vp.shuffle_stride, vp.n) != 1:
        raise ValueError(f"{bcolors.FAIL}shuffle_stride must be coprime with n (odd), got {vp.shuffle_stride}{bcolors.ENDC}")
    if vp.shuffle_stride % vp.n == 1:
        raise ValueError(f"{bcolors.FAIL}shuffle_stride {vp.shuffle_stride} is 1 mod n={vp.n}, so the shuffle would do nothing{bcolors.ENDC}")
    check_int_range("q", vp.q, MIN_Q, MAX_Q)  # Bounded first: primality testing is trial division
    if factorize(vp.q) != [vp.q]:
        raise ValueError(f"{bcolors.FAIL}q must be prime, got {vp.q}{bcolors.ENDC}")
    check_int_range("seed_len", vp.seed_len, MIN_SEED_LEN, MAX_SEED_LEN)
    check_int_range("valid", vp.valid, 1, MAX_VALIDITY_WINDOW)

def key_from_seed(seed: bytes, vp: VeinnParams) -> VeinnKey:
    """
    Derive complete VEINN key from seed using cryptographic KDF.
    
    Implements hierarchical key derivation:
    1. Generate permutation parameters (deterministic)
    2. For each round, derive coupling masks using domain separation
    3. Generate invertible scaling factors with precomputed inverses
    
    Uses domain separation tags to ensure independent randomness for each component.
    All randomness derived from LWE-based PRF for post-quantum security.
    
    Args:
        seed: Master key seed (cryptographically random)
        vp: VEINN cipher parameters
        
    Returns:
        Complete cipher key with all round parameters
    """
    validate_params(vp)

    n = vp.n
    h = n // 2
    
    # Generate permutation indices (must be coprime for full permutation)
    shuffle_idx = make_shuffle_indices(n, vp.shuffle_stride)
    
    rounds = []
    for r in range(vp.rounds):
        # Derive coupling layer parameters for this round
        cpls = []
        for l in range(vp.layers_per_round):
            # Domain separation: unique tag for each layer
            tag = b"VEINN|r%d|l%d" % (r, l)
            
            # Derive the layer's secret ring elements using the Ring-LWE PRF
            mask_a = derive_u16(h, vp, seed, tag, b"A")
            mask_b = derive_u16(h, vp, seed, tag, b"B")
            
            assert mask_a.shape == (h,) and mask_b.shape == (h,), f"Mask shape mismatch: expected {(h,)}, got {mask_a.shape}, {mask_b.shape}"
            cpls.append(CouplingParams(mask_a, mask_b))

        # Derive invertible per-element scaling factors
        round_tag = r.to_bytes(max(1, (r.bit_length() + 7) // 8), 'big')
        scale = derive_u16(n, vp, seed, b"ring", round_tag)
        scale = scale.astype(np.int64)
        
        # Ensure all scaling factors are coprime to this key's q (invertible)
        scale = ensure_coprime_to_q_vec(scale, vp.q) % vp.q
        
        # Precompute modular inverses for decryption efficiency
        scale_inv = inv_vec_mod_q(scale, vp.q)

        assert scale.shape == (n,), f"Ring scale shape mismatch: expected {(n,)}, got {scale.shape}"
        assert scale_inv.shape == (n,), f"Ring inv shape mismatch: expected {(n,)}, got {scale_inv.shape}"
        
        rounds.append(RoundParams(cpls, scale, scale_inv))
        
    return VeinnKey(seed=seed, params=vp, shuffle_idx=shuffle_idx, rounds=rounds)


# -----------------------------
# Permutation (Block Cipher Core)
# -----------------------------
def permute_forward(x: np.ndarray, key: VeinnKey) -> np.ndarray:
    """
    VEINN block cipher encryption (forward permutation).
    
    Implements a Feistel-like structure with multiple rounds:
    1. Coupling layers (Feistel steps with a Ring-LWR round function)
    2. Invertible element-wise scaling (algebraic complexity)
    3. S-box layer (confusion via nonlinear substitution)
    4. Shuffle layer (diffusion via permutation)
    
    Each round provides:
    - Nonlinearity (S-boxes, coupling)
    - Diffusion (shuffle, ring convolution)
    - Key-dependent operations (all parameters derived from key)
    
    Security relies on:
    - Multiple rounds prevent differential/linear cryptanalysis
    - Large block size (4KB) provides wide diffusion
    - Post-quantum key derivation (LWE-based PRF)
    
    Args:
        x: Plaintext block (n elements)
        key: Complete VEINN cipher key
        
    Returns:
        Ciphertext block (same dimensions)
    """
    vp = key.params    
    idx = key.shuffle_idx
    
    assert x.shape == (vp.n,), f"Expected input shape {(vp.n,)}, got {x.shape}"
    
    y = x.copy()

    # Apply multiple cipher rounds
    for r in range(vp.rounds):
        # Coupling layers: invertible nonlinear mixing
        for i, cp in enumerate(key.rounds[r].cpls):
            y = coupling_forward(y, cp, vp, i)

        # Invertible element-wise scaling (adds algebraic complexity)
        y = (y.astype(np.int64) * key.rounds[r].ring_scale.astype(np.int64)) % vp.q
        
        # S-box layer: nonlinear substitution (confusion)
        y = np.array(sbox_layer(y, vp.q), dtype=np.int64)

        # Shuffle layer: linear permutation (diffusion)
        y = shuffle(y, idx)
        
    return y.astype(np.int64)

def permute_inverse(x: np.ndarray, key: VeinnKey) -> np.ndarray:
    """
    VEINN block cipher decryption (inverse permutation).
    
    Reverses the encryption process by applying all operations in reverse order:
    1. Inverse shuffle (restore original positions)
    2. Inverse S-box (reverse nonlinear substitution)
    3. Inverse scaling (using precomputed inverses)
    4. Inverse coupling layers (in reverse order)
    
    Exact inversion guaranteed by:
    - Invertible S-box construction
    - Precomputed scaling inverses
    - Coupling layer invertibility
    - Permutation invertibility
    
    Args:
        x: Ciphertext block to decrypt
        key: Same key used for encryption
        
    Returns:
        Original plaintext block
    """
    vp = key.params
    idx = key.shuffle_idx
    
    assert x.shape == (vp.n,), f"Expected input shape {(vp.n,)}, got {x.shape}"
    
    y = x.copy()
    
    # Apply rounds in reverse order
    for r in reversed(range(vp.rounds)):
        # Reverse shuffle layer
        y = unshuffle(y, idx)

        # Reverse S-box layer
        y = np.array(inv_sbox_layer(y, vp.q), dtype=np.int64)
        
        # Reverse scaling using precomputed inverses
        y = (y.astype(np.int64) * key.rounds[r].ring_scale_inv.astype(np.int64)) % vp.q
        
        # Reverse coupling layers in reverse order
        for i in reversed(range(len(key.rounds[r].cpls))):
            cp = key.rounds[r].cpls[i]
            y = coupling_inverse(y, cp, vp, i)
    return y.astype(np.int64)

# -----------------------------
# Block Helpers
# -----------------------------
def bytes_to_block(b: bytes, n: int) -> np.ndarray:
    """
    Convert byte string to cipher block format.
    
    Pads bytes to required length and interprets as array of 16-bit integers.
    Block format provides efficient vectorized operations.
    
    Args:
        b: Input bytes
        n: Target block size (number of 16-bit words)
        
    Returns:
        Block as array of integers
    """
    
    padded = b.ljust(2 * n, b'\x00')  # Pad with zeros to 2n bytes    
    arr = np.frombuffer(padded, dtype='<u2')[:n].copy()
    return arr.astype(np.int64)

def ciphertext_to_bytes(blocks: list) -> bytes:
    """
    Serialize ciphertext blocks for authentication.

    Ciphertext words are residues mod q and can exceed 16 bits, so block_to_bytes
    (which is for plaintext blocks) would drop their high bits from the HMAC input.
    """
    return b"".join(np.asarray(b).astype('<i8').tobytes() for b in blocks)

def block_to_bytes(x: np.ndarray) -> bytes:
    """
    Convert plaintext block back to byte string.
    
    Interprets integer array as 16-bit words and converts to bytes.
    Inverse of bytes_to_block operation.
    
    Args:
        x: Block as integer array
        
    Returns:
        Byte representation
    """
    return x.astype('<u2').tobytes()

# -----------------------------
# Serialization and File I/O
# -----------------------------

def nonce_to_block(material: bytes, vp: VeinnParams) -> np.ndarray:
    """
    Map an IV or counter value onto one block.

    Material that does not fit in a block is hashed down rather than truncated, so
    small blocks never lose the bytes (such as a CTR counter) that keep them distinct.
    """
    if len(material) > vp.n * 2:
        material = shake(vp.n * 2, material)
    return bytes_to_block(material, vp.n)

# Chaining combines words with addition mod q, not XOR. Words are residues mod q, and
# XOR can produce a value >= q, which reduction then maps onto a different word so that
# decryption cannot recover it. Addition is a bijection on Z_q for every q.

def encrypt_blocks_cbc(blocks: list, key: VeinnKey, iv: bytes, vp: VeinnParams) -> list:
    """
    Cipher Block Chaining (CBC) mode encryption.
    
    CBC Mode: C[i] = Encrypt(P[i] + C[i-1] mod q), where C[0] = IV
    
    Each plaintext block is added to the previous ciphertext block before encryption.
    This creates interdependence between blocks, fixing the ECB vulnerability.
    
    Security properties:
    - Bit changes propagate to all subsequent blocks
    - Identical plaintext blocks produce different ciphertext
    - Requires IV for first block (stored with ciphertext)
    """
    if not blocks:
        return []
    
    # Convert IV to block format for chaining
    iv_block = nonce_to_block(iv, vp)
    
    encrypted_blocks = []
    prev_ciphertext = iv_block  # Start with IV
    
    for i, plaintext_block in enumerate(blocks):
        # CBC: add previous ciphertext to plaintext
        chained_input = (plaintext_block + prev_ciphertext) % vp.q
        
        # Encrypt the chained input
        ciphertext_block = permute_forward(chained_input, key)
        encrypted_blocks.append(ciphertext_block)
        
        # Update previous ciphertext for next iteration
        prev_ciphertext = ciphertext_block
    
    return encrypted_blocks


def decrypt_blocks_cbc(enc_blocks: list, key: VeinnKey, iv: bytes, vp: VeinnParams) -> list:
    """
    CBC mode decryption: P[i] = Decrypt(C[i]) - C[i-1] mod q
    """
    if not enc_blocks:
        return []
    
    iv_block = nonce_to_block(iv, vp)
    
    decrypted_blocks = []
    prev_ciphertext = iv_block
    
    for ciphertext_block in enc_blocks:
        # Decrypt the ciphertext
        decrypted_intermediate = permute_inverse(ciphertext_block, key)
        
        # Subtract previous ciphertext to get plaintext
        plaintext_block = (decrypted_intermediate - prev_ciphertext) % vp.q
        decrypted_blocks.append(plaintext_block)
        
        # Update for next iteration
        prev_ciphertext = ciphertext_block
    
    return decrypted_blocks


def encrypt_blocks_ctr(blocks: list, key: VeinnKey, nonce: bytes, vp: VeinnParams) -> list:
    """
    Counter (CTR) mode encryption.
    
    CTR Mode: C[i] = P[i] + Encrypt(Nonce || Counter[i]) mod q
    
    Encrypts a counter value and adds it to the plaintext. This creates a stream cipher
    from a block cipher. Each block uses a different counter value.
    
    Security properties:
    - Parallel encryption/decryption possible
    - No error propagation between blocks
    - Requires unique nonce for each message
    """
    encrypted_blocks = []
    
    for i, plaintext_block in enumerate(blocks):
        # Create counter block: nonce + block index
        counter_block = nonce_to_block(nonce + i.to_bytes(8, 'big'), vp)
        
        # Encrypt counter to create keystream
        keystream_block = permute_forward(counter_block, key)
        
        # Add keystream to plaintext
        ciphertext_block = (plaintext_block + keystream_block) % vp.q
        encrypted_blocks.append(ciphertext_block)
    
    return encrypted_blocks


def decrypt_blocks_ctr(enc_blocks: list, key: VeinnKey, nonce: bytes, vp: VeinnParams) -> list:
    """
    CTR mode decryption: P[i] = C[i] - Encrypt(Nonce || Counter[i]) mod q
    """
    decrypted_blocks = []
    
    for i, ciphertext_block in enumerate(enc_blocks):
        counter_block = nonce_to_block(nonce + i.to_bytes(8, 'big'), vp)
        keystream_block = permute_forward(counter_block, key)
        decrypted_blocks.append((ciphertext_block - keystream_block) % vp.q)
    
    return decrypted_blocks


def encrypt_blocks_cfb(blocks: list, key: VeinnKey, iv: bytes, vp: VeinnParams) -> list:
    """
    Cipher Feedback (CFB) mode encryption.
    
    CFB Mode: C[i] = P[i] + Encrypt(C[i-1]) mod q, where C[0] = IV
    
    Encrypts the previous ciphertext block and XORs with current plaintext.
    Creates a self-synchronizing stream cipher.
    
    Security properties:
    - Error recovery after one block
    - Sequential operation required
    - Bit errors in ciphertext cause limited plaintext corruption
    """
    if not blocks:
        return []
    
    iv_block = nonce_to_block(iv, vp)
    
    encrypted_blocks = []
    feedback_register = iv_block  # Start with IV
    
    for plaintext_block in blocks:
        # Encrypt the feedback register
        keystream_block = permute_forward(feedback_register, key)
        
        # Add keystream to plaintext to get ciphertext
        ciphertext_block = (plaintext_block + keystream_block) % vp.q
        encrypted_blocks.append(ciphertext_block)
        
        # Update feedback register with current ciphertext
        feedback_register = ciphertext_block
    
    return encrypted_blocks

def decrypt_blocks_cfb(enc_blocks: list, key: VeinnKey, iv: bytes, vp: VeinnParams) -> list:
    """
    CFB mode decryption: P[i] = C[i] - Encrypt(C[i-1]) mod q
    """
    if not enc_blocks:
        return []
    
    iv_block = nonce_to_block(iv, vp)
    
    decrypted_blocks = []
    feedback_register = iv_block
    
    for ciphertext_block in enc_blocks:
        # Encrypt the feedback register
        keystream_block = permute_forward(feedback_register, key)
        
        # Subtract keystream from ciphertext to get plaintext
        plaintext_block = (ciphertext_block - keystream_block) % vp.q
        decrypted_blocks.append(plaintext_block)
        
        # Update feedback register with current ciphertext
        feedback_register = ciphertext_block
    
    return decrypted_blocks