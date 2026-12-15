"""Aggregate metrics for direction 1 experiments.

Expected input: a list[dict] of per-question records with at minimum:
  - true_pos         : int 0..3, position of correct option after rearrange
  - true_letter      : 'A'/'B'/'C'/'D'
  - model_choice     : 'A'/'B'/'C'/'D'
  - rule_letter      : '' for P1_random, else 'A'/'B'/'C'/'D'
  - is_correct       : bool
"""
from collections import Counter
from typing import Dict, List

import numpy as np

from .config import LETTERS


def accuracy(records: List[Dict]) -> float:
    if not records:
        return float("nan")
    return float(np.mean([r["is_correct"] for r in records]))


def acc_by_true_position(records: List[Dict]) -> Dict[str, float]:
    """Acc@A, Acc@B, Acc@C, Acc@D (grouped by the TRUE position)."""
    out = {}
    for L in LETTERS:
        bucket = [r for r in records if r["true_letter"] == L]
        out[L] = accuracy(bucket) if bucket else float("nan")
    return out


def normalized_recall(records: List[Dict]) -> Dict[str, float]:
    """Zheng et al. metric: Acc@X - overall Acc. Positive => over-preferred."""
    overall = accuracy(records)
    per = acc_by_true_position(records)
    return {L: per[L] - overall for L in LETTERS}


def selection_distribution(records: List[Dict]) -> Dict[str, float]:
    """Model's actual choice distribution over A/B/C/D."""
    n = len(records)
    if n == 0:
        return {L: float("nan") for L in LETTERS}
    cnt = Counter(r["model_choice"] for r in records)
    return {L: cnt.get(L, 0) / n for L in LETTERS}


def kl_from_uniform(dist: Dict[str, float], eps: float = 1e-12) -> float:
    """KL(SelDist || Uniform(1/4))."""
    q = 0.25
    s = 0.0
    for L in LETTERS:
        p = max(dist[L], eps)
        s += p * (np.log(p) - np.log(q))
    return float(s)


def pattern_following_rate(records: List[Dict]) -> float:
    """Fraction where model_choice == rule_letter.

    Note: when rule_letter == true_letter (true for P2/P3/P4), PFR equals
    accuracy and is NOT an independent signal of pattern exploitation. Use
    `pfr_on_wrong` to isolate pattern-following from correctness.
    """
    defined = [r for r in records if r.get("rule_letter", "")]
    if not defined:
        return float("nan")
    return float(np.mean([r["model_choice"] == r["rule_letter"]
                          for r in defined]))


def pfr_on_wrong(records: List[Dict]) -> float:
    """Among items the model got WRONG, fraction where its (wrong) choice
    matches the rule letter.

    This disentangles 'pattern following' from 'knowing the answer': if a
    model were simply guessing the answer, we'd expect this to hover near
    1/3 (uniform over the 3 wrong letters). Values >> 1/3 indicate the
    model is biased toward the rule letter when it doesn't know.

    For P4_all_A, this is ill-defined (rule_letter is always 'A' which is
    also always the correct letter), so we return NaN when the pattern is
    degenerate (no wrong answers exist with rule != true).
    """
    defined = [r for r in records
               if r.get("rule_letter", "") and not r["is_correct"]]
    if not defined:
        return float("nan")
    return float(np.mean([r["model_choice"] == r["rule_letter"]
                          for r in defined]))


def mean_margin_to_rule(records: List[Dict]) -> float:
    """Average margin of rule-letter logit above the mean of the other 3.

    Positive => the model gives the rule letter extra logit mass vs the
    other letters, ON AVERAGE across items. This is a continuous measure
    that doesn't require the model to actually pick the rule letter.
    """
    defined = [r for r in records if r.get("rule_letter", "")]
    if not defined:
        return float("nan")
    diffs = []
    for r in defined:
        logits = r["logits"]
        rl = r["rule_letter"]
        other = [logits[L] for L in LETTERS if L != rl]
        diffs.append(logits[rl] - np.mean(other))
    return float(np.mean(diffs))


def summarize(records: List[Dict]) -> Dict:
    """One-shot summary used for the main table."""
    acc = accuracy(records)
    pos = acc_by_true_position(records)
    rec = normalized_recall(records)
    sel = selection_distribution(records)
    return {
        "n": len(records),
        "acc": acc,
        "acc_at": pos,
        "norm_recall": rec,
        "sel_dist": sel,
        "kl_uniform": kl_from_uniform(sel),
        "pfr": pattern_following_rate(records),
        "pfr_on_wrong": pfr_on_wrong(records),
        "margin_to_rule": mean_margin_to_rule(records),
    }
