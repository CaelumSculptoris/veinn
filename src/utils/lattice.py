"""
The VEINN lattice cipher: a tweakable, length-preserving wide-block cipher whose round
function is a Ring-LWR sample.

A block is n 16-bit words split into two halves. Each coupling layer applies two steps:

    y1 = x1 + F_a(T, x2)  mod 2^16
    y2 = x2 + F_b(T, y1)  mod 2^16

where F_s(T, x) = round_p(H(T, x) * s) in Z_q[X]/(X^(n/2) + 1), with p = 2^16. The output
of F is used directly: nothing hashes it, so distinguishing F from random means solving
decision Ring-LWR. Sampling and rounding are exactly uniform, so no statistical term
enters the argument. See docs/lattice-design.md for that argument and its limits.
"""
import hashlib
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import count

import numpy as np

from src.models import VeinnParams, bcolors
from src.utils.encryption import find_primitive_root, shake, validate_params

FORMAT_VERSION = 2
LATTICE_P = 2**16       # Rounding modulus: outputs are exactly one 16-bit data word per coefficient
MIN_LATTICE_Q = 2**28   # Below this, rounding keeps too few bits per coefficient to act as noise
SCRYPT_LOG_N = 17       # scrypt cost for human-chosen seeds: 128 MiB, a few hundred milliseconds
SCRYPT_R = 8
SCRYPT_P = 1
MIN_SCRYPT_LOG_N = 10
MAX_SCRYPT_LOG_N = 22   # Read from unauthenticated files, so this bounds the memory they can demand
SALT_BYTES = 16


def fail(message: str) -> ValueError:
    return ValueError(f"{bcolors.FAIL}{message}{bcolors.ENDC}")


def validate_lattice_params(vp: VeinnParams) -> None:
    """
    Check the cipher's parameters, on top of the general rules in validate_params.

    - q = 1 mod 2^16 splits Z_q into p equal buckets and one extra element, which the
      round function rejects, so its output is exactly uniform. It also makes the
      negacyclic NTT available for every allowed n, since 2 * (n / 2) <= 2^16.
    - q >= 2^28 leaves at least 12 bits per coefficient to be rounded away.

    Raises:
        ValueError: If any requirement is not met
    """
    validate_params(vp)
    if (vp.q - 1) % LATTICE_P != 0:
        raise fail(f"q must be 1 mod 65536 for the lattice cipher, got {vp.q}. The default is {VeinnParams.q}")
    if vp.q < MIN_LATTICE_Q:
        raise fail(f"q must be at least {MIN_LATTICE_Q} for the lattice cipher, got {vp.q}")


# -----------------------------
# Key Derivation
# -----------------------------
def new_kdf_params(salt: bytes) -> dict:
    return {"name": "scrypt", "log_n": SCRYPT_LOG_N, "r": SCRYPT_R, "p": SCRYPT_P, "salt": salt.hex()}


def stretch_seed(seed: str, kdf: dict) -> bytes:
    """
    Derive a 32-byte master secret from a seed the user may have chosen.

    Checking a guess at a seed must cost more than a MAC computation, or a weak seed can
    be searched offline at hundreds of thousands of guesses per second.

    Raises:
        ValueError: If the parameters are not ones this code would accept
    """
    try:
        log_n, r, p, salt = kdf["log_n"], kdf["r"], kdf["p"], bytes.fromhex(kdf["salt"])
        valid = kdf["name"] == "scrypt" and (r, p) == (SCRYPT_R, SCRYPT_P) and MIN_SCRYPT_LOG_N <= log_n <= MAX_SCRYPT_LOG_N and len(salt) == SALT_BYTES
    except (KeyError, TypeError, ValueError):
        valid = False
    if not valid:
        raise fail("The file's key derivation settings are not valid")
    n = 1 << log_n
    return hashlib.scrypt(seed.encode("utf-8"), salt=salt, n=n, r=r, p=p, maxmem=256 * n * r, dklen=32)


def derive_subkeys(master: bytes, vp: VeinnParams, mode: str) -> tuple[bytes, bytes]:
    """
    Split a master secret into an encryption key and a MAC key.

    The encryption key depends on every parameter and the mode, so the same secret never
    shares round keys between two configurations of the cipher.
    """
    configuration = {key: value for key, value in asdict(vp).items() if key in ("n", "rounds", "layers_per_round", "shuffle_stride", "q")}
    bound = json.dumps({**configuration, "mode": mode, "p": LATTICE_P}, sort_keys=True, separators=(",", ":")).encode()
    return shake(32, master, b"VEINN2-enc", bound), shake(32, master, b"VEINN2-mac")


# -----------------------------
# Ring Arithmetic
# -----------------------------
@lru_cache(maxsize=16)
def _ntt_tables(h: int, q: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Powers of a primitive 2h-th root of unity in bit-reversed order, and their inverses."""
    psi = pow(find_primitive_root(q), (q - 1) // (2 * h), q)
    bits = h.bit_length() - 1
    powers = [pow(psi, int(f"{i:0{bits}b}"[::-1], 2) if bits else 0, q) for i in range(h)]
    return (
        np.array(powers, dtype=np.int64),
        np.array([pow(power, -1, q) for power in powers], dtype=np.int64),
        pow(h, -1, q),
    )


def ntt(a: np.ndarray, q: int) -> np.ndarray:
    """Negacyclic NTT, one vectorized layer at a time. Products fit in int64 because q^2 < 2^63."""
    zetas = _ntt_tables(len(a), q)[0]
    a = a.copy()
    groups = 1
    while groups < len(a):
        half = len(a) // (2 * groups)
        view = a.reshape(groups, 2 * half)
        upper = view[:, :half].copy()
        lower = (view[:, half:] * zetas[groups:2 * groups, None]) % q
        view[:, :half] = (upper + lower) % q
        view[:, half:] = (upper - lower) % q
        groups *= 2
    return a


def intt(a: np.ndarray, q: int) -> np.ndarray:
    """Inverse of ntt."""
    _, inverse_zetas, inverse_h = _ntt_tables(len(a), q)
    a = a.copy()
    groups = len(a) // 2
    while groups >= 1:
        half = len(a) // (2 * groups)
        view = a.reshape(groups, 2 * half)
        upper = view[:, :half].copy()
        lower = view[:, half:].copy()
        view[:, :half] = (upper + lower) % q
        view[:, half:] = ((upper - lower) % q * inverse_zetas[groups:2 * groups, None]) % q
        groups //= 2
    return (a * inverse_h) % q


def uniform_ring_element(count: int, q: int, *chunks: bytes) -> np.ndarray:
    """
    Hash to count values exactly uniform modulo q, by rejection sampling as Kyber does.

    Takes 32-bit words and keeps those below q once masked to q's bit length. Reducing
    modulo q instead would leave a small bias that a security proof has to pay for.
    """
    mask = (1 << q.bit_length()) - 1
    size = count * 8
    while True:
        words = np.frombuffer(shake(size, *chunks), dtype="<u4").astype(np.int64) & mask
        accepted = words[words < q]
        if accepted.size >= count:
            return accepted[:count]
        size *= 2  # Extendable output: the first words stay the same


def round_to_p(values: np.ndarray, q: int) -> np.ndarray | None:
    """
    Map Z_q to Z_p, or return None if any coefficient is q - 1.

    With q = kp + 1, floor division by k sends exactly k elements to each of 0 to p - 1,
    and only q - 1 to p. Rejecting that one value makes the result exactly uniform when
    the input is. A reduction sees the same out-of-range value in the sample, so it can
    reject identically.
    """
    rounded = values // ((q - 1) // LATTICE_P)
    return None if rounded.max() >= LATTICE_P else rounded.astype(np.uint16)


# -----------------------------
# Block Cipher
# -----------------------------
@dataclass
class LatticeKey:
    """Round keys in NTT form, indexed by round, layer and side, plus the fixed shuffle."""
    params: VeinnParams
    secrets: list
    shuffle_idx: np.ndarray
    unshuffle_idx: np.ndarray


def _position(round_index: int, layer: int, side: int) -> bytes:
    return b"%d|%d|%d" % (round_index, layer, side)


def lattice_key(encryption_key: bytes, vp: VeinnParams) -> LatticeKey:
    """Expand an encryption key into uniform secret ring elements, one per Feistel step."""
    validate_lattice_params(vp)
    h = vp.n // 2
    secrets = [[[
        ntt(uniform_ring_element(h, vp.q, encryption_key, b"secret", _position(r, l, side)), vp.q)
        for side in (0, 1)] for l in range(vp.layers_per_round)] for r in range(vp.rounds)]
    shuffle_idx = np.array([(i * vp.shuffle_stride) % vp.n for i in range(vp.n)], dtype=np.int64)
    return LatticeKey(vp, secrets, shuffle_idx, np.argsort(shuffle_idx))


def round_function(key: LatticeKey, position: tuple[int, int, int], tweak: bytes, x: np.ndarray) -> np.ndarray:
    """F_s(T, x) = round_p(a * s), where a = H(position, T, x) is the public part of the sample."""
    q = key.params.q
    r, l, side = position
    data = x.astype("<u2").tobytes()
    for attempt in count():
        a = uniform_ring_element(len(x), q, b"VEINN2-a", _position(r, l, side), attempt.to_bytes(8, "big"), tweak, data)
        rounded = round_to_p(intt((ntt(a, q) * key.secrets[r][l][side]) % q, q), q)
        if rounded is not None:
            return rounded


def encipher(block: np.ndarray, key: LatticeKey, tweak: bytes = b"") -> np.ndarray:
    """Apply the cipher to one block of n 16-bit words. Addition wraps modulo 2^16."""
    h = key.params.n // 2
    y = block.astype(np.uint16)
    for r in range(key.params.rounds):
        for l in range(key.params.layers_per_round):
            left = y[:h] + round_function(key, (r, l, 0), tweak, y[h:])
            right = y[h:] + round_function(key, (r, l, 1), tweak, left)
            y = np.concatenate([left, right])
        y = y[key.shuffle_idx]
    return y


def decipher(block: np.ndarray, key: LatticeKey, tweak: bytes = b"") -> np.ndarray:
    """Inverse of encipher, with the same tweak."""
    h = key.params.n // 2
    y = block.astype(np.uint16)
    for r in reversed(range(key.params.rounds)):
        y = y[key.unshuffle_idx]
        for l in reversed(range(key.params.layers_per_round)):
            right = y[h:] - round_function(key, (r, l, 1), tweak, y[:h])
            left = y[:h] - round_function(key, (r, l, 0), tweak, right)
            y = np.concatenate([left, right])
    return y


# -----------------------------
# Sectors: Length-Preserving Random Access
# -----------------------------
def _sector_tweak(sector: int) -> bytes:
    return b"sector" + sector.to_bytes(8, "big")


def _check_sector(key: LatticeKey, sector: int, data: bytes) -> None:
    if not 0 <= sector < 2**64:
        raise ValueError("Sector numbers must fit in 64 bits")
    if len(data) != 2 * key.params.n:
        raise ValueError(f"A sector must be exactly {2 * key.params.n} bytes for n={key.params.n}, got {len(data)}")


def encrypt_sector(key: LatticeKey, sector: int, data: bytes) -> bytes:
    """Encrypt one sector in place of itself: same size, and independent of every other sector."""
    _check_sector(key, sector, data)
    return encipher(np.frombuffer(data, dtype="<u2"), key, _sector_tweak(sector)).astype("<u2").tobytes()


def decrypt_sector(key: LatticeKey, sector: int, data: bytes) -> bytes:
    """Inverse of encrypt_sector for the same sector number."""
    _check_sector(key, sector, data)
    return decipher(np.frombuffer(data, dtype="<u2"), key, _sector_tweak(sector)).astype("<u2").tobytes()


# -----------------------------
# Modes for Files
# -----------------------------
def bytes_to_blocks(data: bytes, n: int) -> list[np.ndarray]:
    """Split padded data into blocks of n 16-bit words."""
    words = np.frombuffer(data, dtype="<u2")
    return [words[i:i + n] for i in range(0, len(words), n)]


def blocks_to_bytes(blocks: list[np.ndarray]) -> bytes:
    return b"".join(block.astype("<u2").tobytes() for block in blocks)


def _indexed_tweak(label: bytes, nonce: bytes, index: int) -> bytes:
    return label + index.to_bytes(8, "big") + nonce


def _iv_block(nonce: bytes, n: int) -> np.ndarray:
    """Expand a nonce over the whole block, so chaining masks every word of the first block."""
    return np.frombuffer(shake(2 * n, b"VEINN2-iv", nonce), dtype="<u2")


def encrypt_blocks(mode: str, blocks: list[np.ndarray], key: LatticeKey, nonce: bytes) -> list[np.ndarray]:
    """Encrypt under a chaining mode. Words combine by addition modulo 2^16."""
    zero = np.zeros(key.params.n, dtype=np.uint16)
    output = []
    previous = _iv_block(nonce, key.params.n)
    for index, block in enumerate(blocks):
        match mode:
            case "tweak":
                encrypted = encipher(block, key, _indexed_tweak(b"twk", nonce, index))
            case "cbc":
                encrypted = encipher(block + previous, key, b"cbc")
            case "ctr":
                encrypted = block + encipher(zero, key, _indexed_tweak(b"ctr", nonce, index))
            case "cfb":
                encrypted = block + encipher(previous, key, b"cfb")
            case "ecb":
                encrypted = encipher(block, key, b"ecb")
            case _:
                raise fail(f"Unknown mode {mode!r}")
        output.append(encrypted)
        previous = encrypted
    return output


def decrypt_blocks(mode: str, blocks: list[np.ndarray], key: LatticeKey, nonce: bytes) -> list[np.ndarray]:
    """Inverse of encrypt_blocks with the same mode, key and nonce."""
    zero = np.zeros(key.params.n, dtype=np.uint16)
    output = []
    previous = _iv_block(nonce, key.params.n)
    for index, block in enumerate(blocks):
        match mode:
            case "tweak":
                decrypted = decipher(block, key, _indexed_tweak(b"twk", nonce, index))
            case "cbc":
                decrypted = decipher(block, key, b"cbc") - previous
            case "ctr":
                decrypted = block - encipher(zero, key, _indexed_tweak(b"ctr", nonce, index))
            case "cfb":
                decrypted = block - encipher(previous, key, b"cfb")
            case "ecb":
                decrypted = decipher(block, key, b"ecb")
            case _:
                raise fail(f"Unknown mode {mode!r}")
        output.append(decrypted)
        previous = block
    return output
