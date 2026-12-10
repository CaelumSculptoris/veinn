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
CHAINING_MODES = ("cbc", "ctr", "cfb", "ecb")
FILE_TYPES = ("json", "bin")
KEMS = ("kyber", "veinn")

# -----------------------------
# Core Parameters
# -----------------------------
@dataclass
class VeinnParams:
    """
    Core parameters for the VEINN cryptographic system.
    
    The VEINN construction is a custom block cipher using:
    - Large block sizes (n * 8 bytes) for post-quantum security
    - Multiple rounds with coupling layers (inspired by neural network architectures)
    - A Ring-LWR round function, so the data path rests on a lattice problem
    - Ring-LWE pseudorandom function for key derivation
    - Modular arithmetic over prime field for algebraic security
    """
    n: int = 2048  # Number of words per block; a power of two from 8 to 32768, so x^n + 1 is cyclotomic
    rounds: int = 15  # Number of cipher rounds, 1 to 256
    layers_per_round: int = 15  # Coupling layers per round, 1 to 256
    shuffle_stride: int = 15  # Permutation stride; odd, up to 32768, and not 1 mod n (the identity)
    use_lwe: bool = True  # Ring-LWE key derivation is mandatory; False is rejected
    valid: int = 3600  # Timestamp validity window in seconds, 1 to 10 years
    seed_len: int = 64  # Seed length in bytes, 32 to 1024
    q: int = 2013265921  # Prime modulus, 65537 to 3037000493 (q = 1 mod 2n enables the NTT, others use exact multiplication)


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