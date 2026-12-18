"""
Concrete security estimates for the lattice cipher's round function.

Uses the core-SVP method of Alkim et al. (2016), the one Kyber and Saber report: find the
smallest BKZ block size beta that lets the primal or dual attack succeed, and price one
SVP call at 2^(0.292 beta) classically or 2^(0.265 beta) quantumly. It gives 119, 182 and
255 bits for the Kyber parameter sets, against published values of 118, 183 and 256.

This is a lower-bound style model of known attacks, not a proof. The ring structure and
the fact that an attacker never sees a raw sample are both ignored.
"""
import math
from functools import lru_cache

from src.utils.lattice import LATTICE_P

CLASSICAL_COST = 0.292
QUANTUM_COST = 0.265
MIN_BETA = 50
RECOMMENDED_BITS = 128
KEY_BITS = 256  # Round keys come from a 256-bit key, which caps security however large n is


def _root_hermite_factor(beta: int) -> float:
    return ((math.pi * beta) ** (1 / beta) * beta / (2 * math.pi * math.e)) ** (1 / (2 * (beta - 1)))


def _smallest_beta(dimension: int, succeeds) -> int | None:
    """
    Binary search: an attack that works at some beta also works at any larger one.

    Returns None if the attack fails even at full dimension, which means this number of
    samples cannot work at all, not that it costs a full-dimension reduction.
    """
    low, high = MIN_BETA, dimension
    if high <= low:
        return MIN_BETA
    if not succeeds(high):
        return None
    while low < high:
        middle = (low + high) // 2
        if succeeds(middle):
            high = middle
        else:
            low = middle + 1
    return low


def primal_beta(n: int, q: int, sigma: float) -> int:
    """Smallest block size for the primal uSVP attack, over the attacker's choice of samples."""
    best = None
    for m in range(max(8, n // 8), 2 * n + 1, max(1, n // 64)):
        d = n + m + 1

        def succeeds(beta: int) -> bool:
            return sigma * math.sqrt(beta) <= _root_hermite_factor(beta) ** (2 * beta - d - 1) * q ** (m / d)

        beta = _smallest_beta(d, succeeds)
        if beta is not None:
            best = beta if best is None else min(best, beta)
    return 3 * n if best is None else best


def dual_beta(n: int, q: int, sigma: float) -> int:
    """Smallest block size for the dual attack, reusing one sieve's short vectors."""
    best = None
    for m in range(max(8, n // 8), 2 * n + 1, max(1, n // 64)):
        d = n + m

        def succeeds(beta: int) -> bool:
            tau = _root_hermite_factor(beta) ** (d - 1) * q ** (n / d) * sigma / q
            if tau >= 20:
                return False
            advantage = 4 * math.exp(-2 * math.pi ** 2 * tau ** 2)
            return advantage > 0 and -2 * math.log2(advantage) <= 0.2075 * beta

        beta = _smallest_beta(d, succeeds)
        if beta is not None:
            best = beta if best is None else min(best, beta)
    return 3 * n if best is None else best


@lru_cache(maxsize=64)
def estimate_round_function(n: int, q: int) -> dict:
    """
    Estimate the bit security of decision Ring-LWR for a block of n words.

    The round function works in dimension n / 2, and rounding from q to p behaves like
    uniform noise with standard deviation (q / p) / sqrt(12).

    Returns:
        dict: 'classical' and 'quantum' lattice attack estimates in bits, 'capped' at the
            key size, and whether the classical estimate reaches RECOMMENDED_BITS
    """
    dimension = n // 2
    sigma = (q / LATTICE_P) / math.sqrt(12)
    beta = min(primal_beta(dimension, q, sigma), dual_beta(dimension, q, sigma))
    classical, quantum = round(CLASSICAL_COST * beta), round(QUANTUM_COST * beta)
    return {
        "classical": classical,
        "quantum": quantum,
        "capped": min(classical, KEY_BITS),
        "recommended": classical >= RECOMMENDED_BITS,
    }
