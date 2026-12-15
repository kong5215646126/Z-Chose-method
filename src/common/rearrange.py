"""Rearrange an MCQ's options so the correct one sits at a target position.

The 3 distractors are kept in their original relative order; only the
correct option is 'inserted' at the target position.
"""
from typing import List, Tuple


def rearrange_options(choices: List[str], correct_idx: int,
                      target_pos: int) -> Tuple[List[str], int]:
    """Return (new_choices, new_correct_idx).

    `choices`       : original 4 options, in the order from the dataset
    `correct_idx`   : original index (0..3) of the correct option
    `target_pos`    : desired index (0..3) of the correct option in output

    The distractors are kept in their original relative order and filled
    into the remaining 3 slots left-to-right.
    """
    assert len(choices) == 4
    assert 0 <= correct_idx < 4
    assert 0 <= target_pos < 4
    correct = choices[correct_idx]
    distractors = [c for i, c in enumerate(choices) if i != correct_idx]
    new = [None] * 4
    new[target_pos] = correct
    d_iter = iter(distractors)
    for i in range(4):
        if new[i] is None:
            new[i] = next(d_iter)
    assert all(x is not None for x in new)
    return new, target_pos
