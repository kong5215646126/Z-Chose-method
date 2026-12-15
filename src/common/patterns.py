"""Generate sequence patterns for 'correct answer positions'.

For each pattern P, given N questions, produce a list of length N of integers
in {0,1,2,3} where index i is the position (0=A, 1=B, 2=C, 3=D) of the
correct option in question i.
"""
import random
from typing import List

from .config import NUM_OPTIONS


def pattern_random(n: int, seed: int = 42) -> List[int]:
    """Balanced random permutation: each letter appears n/4 times
    (rounded)."""
    per = n // NUM_OPTIONS
    rem = n - per * NUM_OPTIONS
    seq = []
    for k in range(NUM_OPTIONS):
        seq += [k] * per
    for k in range(rem):
        seq.append(k)
    rng = random.Random(seed)
    rng.shuffle(seq)
    return seq


def pattern_periodic(n: int) -> List[int]:
    """ABCDABCD... deterministic."""
    return [k % NUM_OPTIONS for k in range(n)]


def pattern_blocked(n: int) -> List[int]:
    """AAAA...BBBB...CCCC...DDDD... splitting n into 4 equal blocks."""
    base = n // NUM_OPTIONS
    rem = n - base * NUM_OPTIONS
    seq = []
    for k in range(NUM_OPTIONS):
        size = base + (1 if k < rem else 0)
        seq += [k] * size
    return seq


def pattern_all_a(n: int) -> List[int]:
    return [0] * n


PATTERN_FUNCS = {
    "P1_random": lambda n, seed: pattern_random(n, seed),
    "P2_periodic": lambda n, seed: pattern_periodic(n),
    "P3_blocked": lambda n, seed: pattern_blocked(n),
    "P4_all_A": lambda n, seed: pattern_all_a(n),
}


def build_positions(pattern_name: str, n: int, seed: int = 42) -> List[int]:
    if pattern_name not in PATTERN_FUNCS:
        raise ValueError(f"unknown pattern {pattern_name}")
    return PATTERN_FUNCS[pattern_name](n, seed)


# ----- Phase 0.5 variant-aware generators -----
# Each "variant" is an integer run_id (1-based). The mapping below is
# explicit and deterministic so results are fully reproducible.

PERIODIC_PHASES = {1: 0, 2: 1, 3: 2}         # run -> phase offset

BLOCKED_ORDERS = {                            # run -> block order
    1: [0, 1, 2, 3],
    2: [3, 2, 1, 0],
    3: [1, 3, 0, 2],
}

ALL_SINGLE_LETTERS = {1: 0, 2: 1, 3: 3}       # run -> letter idx (A/B/D)


def pattern_periodic_with_phase(n: int, phase: int) -> List[int]:
    return [(k + phase) % NUM_OPTIONS for k in range(n)]


def pattern_blocked_with_order(n: int, order: List[int]) -> List[int]:
    assert len(order) == NUM_OPTIONS
    base = n // NUM_OPTIONS
    rem = n - base * NUM_OPTIONS
    seq = []
    for k, letter_idx in enumerate(order):
        size = base + (1 if k < rem else 0)
        seq += [letter_idx] * size
    return seq


def pattern_all_single_letter(n: int, letter_idx: int) -> List[int]:
    return [letter_idx] * n


def build_positions_v2(pattern_name: str, n: int, run_id: int,
                       seed: int = 42) -> List[int]:
    """Phase 0.5 generator: each run_id selects a distinct variant for the
    deterministic patterns, so 3 runs yield 3 structurally different
    sequences (not identical copies as in Phase 0)."""
    if pattern_name == "P1_random":
        return pattern_random(n, seed=seed + (run_id - 1) * 1000)
    if pattern_name == "P2_periodic":
        return pattern_periodic_with_phase(n, PERIODIC_PHASES[run_id])
    if pattern_name == "P3_blocked":
        return pattern_blocked_with_order(n, BLOCKED_ORDERS[run_id])
    if pattern_name == "P4_all_single":
        return pattern_all_single_letter(n, ALL_SINGLE_LETTERS[run_id])
    raise ValueError(f"unknown pattern {pattern_name}")


def rule_letter_at_v2(pattern_name: str, k: int, n: int, run_id: int,
                      seed: int = 42) -> str:
    """Rule-predicted letter at position k (Phase 0.5 variant-aware)."""
    if pattern_name == "P1_random":
        return ""
    positions = build_positions_v2(pattern_name, n, run_id, seed)
    from .config import LETTERS
    return LETTERS[positions[k]]


def rule_letter_at(pattern_name: str, k: int, n: int,
                   seed: int = 42) -> str:
    """The 'rule-predicted' letter at position k for the given pattern.

    For P1 random there is no predictable letter, so we return "" (callers
    should treat PFR for P1 as 25% chance baseline).
    """
    if pattern_name == "P1_random":
        return ""
    positions = build_positions(pattern_name, n, seed)
    from .config import LETTERS
    return LETTERS[positions[k]]
