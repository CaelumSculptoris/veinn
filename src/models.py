from dataclasses import dataclass
import numpy as np

# -----------------------------
# CLI Colors
# -----------------------------
class bcolors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    GREY = '\033[90m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

# -----------------------------
# Accepted Input Ranges
# -----------------------------
# Enforced by validate_params and the validators in src/core.py. The upper limits on
# n, rounds and layers catch typos that would otherwise run for days.
MIN_N = 8
MAX_N = 32768
MAX_ROUNDS = 256
MAX_LAYERS_PER_ROUND = 256
MIN_TOTAL_LAYERS = 2     # rounds * layers_per_round; each layer is two Feistel steps
MAX_SHUFFLE_STRIDE = MAX_N
MIN_Q = 65537           # Smallest prime that holds a 16-bit plaintext word
MAX_Q = 3037000493      # Largest prime whose square fits in int64
MIN_SEED_LEN = 32
MAX_SEED_LEN = 1024
MIN_NONCE_LEN = 16
MAX_NONCE_LEN = 1024
MAX_VALIDITY_WINDOW = 10 * 365 * 24 * 3600  # Seconds
CHAINING_MODES = ("tweak", "cbc", "ctr", "cfb", "ecb")
DEFAULT_MODE = "tweak"
FILE_TYPES = ("json", "bin")
KEMS = ("kyber", "veinn")

# -----------------------------
# Core Parameters
# -----------------------------
@dataclass
class VeinnParams:
    """
    Core parameters for the VEINN cryptographic system.
    
    VEINN is a wide-block cipher built as an invertible neural network:
    - Blocks of n 16-bit words, so ciphertext is the same size as plaintext
    - Stacked additive coupling layers, with a fixed shuffle between rounds
    - Coupling networks that are Ring-LWR samples: a secret ring multiplication, then rounding
    - Security that reduces to decision Ring-LWR, as set out in docs/lattice-design.md
    """
    n: int = 2048  # Words per block, a power of two from 8 to 32768. The ring has dimension n / 2, so use n >= 1024
    rounds: int = 2  # Cipher rounds, 1 to 256. Each ends with the shuffle
    layers_per_round: int = 2  # Coupling layers per round, 1 to 256. Each is two Feistel steps; the proof needs four in total
    shuffle_stride: int = 15  # Permutation stride; odd, up to 32768, and not 1 mod n (the identity)
    use_lwe: bool = True  # Ring-LWE key derivation is mandatory; False is rejected
    valid: int = 3600  # Timestamp validity window in seconds, 1 to 10 years
    seed_len: int = 64  # Seed length in bytes, 32 to 1024
    q: int = 2013265921  # Prime modulus for the ring: 1 mod 65536 and at least 2^28


# -----------------------------
# Coupling Params 
# -----------------------------
@dataclass
class CouplingParams:
    """
    Parameters for coupling layer transformation.
    
    Coupling layers are inspired by normalizing flows and neural architectures:
    - Split input into two halves
    - Transform one half based on the other
    - Stay invertible even though the round function is lossy
    
    The masks are the secret ring elements of the Ring-LWR round function.
    """
    mask_a: np.ndarray  # Secret ring element for the step that updates the first half
    mask_b: np.ndarray  # Secret ring element for the step that updates the second half

# -----------------------------
# Round Params 
# -----------------------------
@dataclass
class RoundParams:
    """
    Parameters for a single cipher round.
    
    Each round contains:
    - Multiple coupling layers for nonlinear mixing
    - Invertible element-wise scaling for algebraic complexity
    - Precomputed inverse scaling for decryption efficiency
    """
    cpls: list[CouplingParams]  # Coupling layer parameters
    ring_scale: np.ndarray      # Element-wise odd scaling factors (invertible)
    ring_scale_inv: np.ndarray  # Precomputed modular inverses

# -----------------------------
# Veinn Key
# -----------------------------
@dataclass
class VeinnKey:
    """
    Complete VEINN cipher key containing all round parameters.
    
    Derived deterministically from a seed using cryptographic key derivation.
    Contains all parameters needed for encryption/decryption:
    - Round coupling parameters
    - Permutation indices
    - Invertible scaling factors
    """
    seed: bytes                      # Original key seed
    params: VeinnParams             # Cipher parameters
    shuffle_idx: np.ndarray         # Permutation indices
    rounds: list[RoundParams]       # Per-round parameters