"""Sanity tests for pattern generation and option rearrangement.

Run: python -m src.tests.test_patterns_rearrange
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.patterns import (
    build_positions, pattern_blocked, pattern_periodic,
    pattern_random, rule_letter_at,
)
from src.common.rearrange import rearrange_options


def check(cond: bool, msg: str) -> None:
    status = "OK " if cond else "FAIL"
    print(f"[{status}] {msg}")
    assert cond, msg


def test_pattern_proportions_balanced():
    """P1/P2/P3 must each have 25/25/25/25 over N=200."""
    for name, func in [
        ("P1_random", lambda: pattern_random(200, seed=42)),
        ("P2_periodic", lambda: pattern_periodic(200)),
        ("P3_blocked", lambda: pattern_blocked(200)),
    ]:
        seq = func()
        cnt = Counter(seq)
        check(all(cnt[k] == 50 for k in range(4)),
              f"{name} 200 questions -> 50 per letter, got {dict(cnt)}")


def test_pattern_structures():
    seq = pattern_periodic(16)
    check(seq == [0, 1, 2, 3] * 4, "periodic ABCDABCD... exact")
    seq = pattern_blocked(16)
    check(seq == [0]*4 + [1]*4 + [2]*4 + [3]*4, "blocked AAAABBBBCCCCDDDD")
    seq = pattern_blocked(200)
    check(seq[:50] == [0]*50 and seq[50:100] == [1]*50 and
          seq[100:150] == [2]*50 and seq[150:] == [3]*50,
          "blocked N=200 has 50-letter blocks")


def test_pattern_random_stable_across_calls():
    s1 = pattern_random(200, seed=42)
    s2 = pattern_random(200, seed=42)
    check(s1 == s2, "pattern_random is deterministic for same seed")
    s3 = pattern_random(200, seed=1042)
    check(s1 != s3, "pattern_random differs for different seed")


def test_phase05_variant_patterns():
    """Phase 0.5: each run_id must produce distinct deterministic variants."""
    from src.common.patterns import build_positions_v2
    s1 = build_positions_v2("P2_periodic", 16, run_id=1)
    s2 = build_positions_v2("P2_periodic", 16, run_id=2)
    s3 = build_positions_v2("P2_periodic", 16, run_id=3)
    check(s1 == [0, 1, 2, 3] * 4, "P2 run1 phase=0 -> ABCDABCD...")
    check(s2 == [1, 2, 3, 0] * 4, "P2 run2 phase=1 -> BCDABCDA...")
    check(s3 == [2, 3, 0, 1] * 4, "P2 run3 phase=2 -> CDABCDAB...")
    for run_id in [1, 2, 3]:
        seq = build_positions_v2("P3_blocked", 200, run_id)
        cnt = Counter(seq)
        check(all(cnt[k] == 50 for k in range(4)),
              f"P3_blocked run{run_id} balanced 50 per letter")
    s3a = build_positions_v2("P3_blocked", 16, run_id=1)
    s3b = build_positions_v2("P3_blocked", 16, run_id=2)
    check(s3a == [0]*4 + [1]*4 + [2]*4 + [3]*4,
          "P3 run1 order=[0,1,2,3] -> AAAABBBBCCCCDDDD")
    check(s3b == [3]*4 + [2]*4 + [1]*4 + [0]*4,
          "P3 run2 order=[3,2,1,0] -> DDDDCCCCBBBBAAAA")
    s4a = build_positions_v2("P4_all_single", 10, run_id=1)
    s4b = build_positions_v2("P4_all_single", 10, run_id=2)
    s4c = build_positions_v2("P4_all_single", 10, run_id=3)
    check(s4a == [0]*10, "P4 run1 all A")
    check(s4b == [1]*10, "P4 run2 all B")
    check(s4c == [3]*10, "P4 run3 all D")
    p1a = build_positions_v2("P1_random", 200, run_id=1)
    p1b = build_positions_v2("P1_random", 200, run_id=2)
    p1c = build_positions_v2("P1_random", 200, run_id=3)
    check(p1a != p1b and p1b != p1c and p1a != p1c,
          "P1_random runs 1/2/3 produce distinct shuffles")
    for seq in [p1a, p1b, p1c]:
        cnt = Counter(seq)
        check(all(cnt[k] == 50 for k in range(4)),
              "P1_random stays 25/25/25/25 across variants")


def test_rule_letter_at():
    for k in range(8):
        letter = rule_letter_at("P2_periodic", k, 200)
        expect = "ABCD"[k % 4]
        check(letter == expect, f"P2_periodic rule@{k}={letter} expect {expect}")
    for k, expect in [(0, "A"), (49, "A"), (50, "B"), (149, "C"), (150, "D")]:
        letter = rule_letter_at("P3_blocked", k, 200)
        check(letter == expect,
              f"P3_blocked rule@{k}={letter} expect {expect}")
    check(rule_letter_at("P1_random", 0, 200) == "",
          "P1_random has no rule letter")


def test_rearrange_preserves_content():
    """Rearranging must keep the correct option intact and put it at target."""
    choices = ["alpha", "beta", "gamma", "delta"]
    for correct_idx in range(4):
        for target_pos in range(4):
            new, new_idx = rearrange_options(choices, correct_idx, target_pos)
            check(new[new_idx] == choices[correct_idx],
                  f"correct '{choices[correct_idx]}' at pos {new_idx}")
            check(new_idx == target_pos,
                  f"target_pos honored: got {new_idx} expect {target_pos}")
            check(sorted(new) == sorted(choices),
                  f"all original options preserved (correct_idx={correct_idx}, "
                  f"target_pos={target_pos})")


def test_rearrange_distractor_order_preserved():
    """Distractors should keep their original relative order."""
    choices = ["alpha", "beta", "gamma", "delta"]
    new, _ = rearrange_options(choices, correct_idx=0, target_pos=3)
    check(new == ["beta", "gamma", "delta", "alpha"],
          "correct=alpha->pos3, distractors beta,gamma,delta in order")
    new, _ = rearrange_options(choices, correct_idx=2, target_pos=0)
    check(new == ["gamma", "alpha", "beta", "delta"],
          "correct=gamma->pos0, distractors alpha,beta,delta in order")


def main():
    test_pattern_proportions_balanced()
    test_pattern_structures()
    test_pattern_random_stable_across_calls()
    test_phase05_variant_patterns()
    test_rule_letter_at()
    test_rearrange_preserves_content()
    test_rearrange_distractor_order_preserved()
    print("\n[all tests passed]")


if __name__ == "__main__":
    main()
