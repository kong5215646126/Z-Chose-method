"""Per-variant P4 analysis and position-resolved letter drift.

Outputs (results/phase05/tables/):
  ext_p4_variants.csv   per (model, dataset, target letter): S1/S2 acc, delta,
                        flips, McNemar p, bootstrap 95% CI
  ext_selA_by_pos.csv   S2-S1 sel_A by position-in-session bin (P1-P3 pooled)

Usage:
  python -m src.phase05.p4_variant_analysis
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "results/phase05/logs"
OUT = ROOT / "results/phase05/tables"
TARGET = {1: "A", 2: "B", 3: "D"}
BINS = [(0, 1), (1, 10), (10, 20), (20, 30), (30, 40)]


def load(model, dataset, pattern, serving, run):
    path = LOG / f"{model}__{dataset}__{pattern}__{serving}__run{run}.jsonl"
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    return pd.DataFrame([r for r in recs if "_meta" not in r]).sort_values("idx")


def main():
    rng = np.random.default_rng(0)
    models = ["qwen2.5-7b", "llama3.1-8b", "gemma2-9b"]
    rows = []
    for m in models:
        for d in ["mmlu", "arc"]:
            for run, L in TARGET.items():
                s1 = load(m, d, "P4_all_single", "S1_independent", run)
                s2 = load(m, d, "P4_all_single", "S2_sequential", run)
                c1, c2 = s1.is_correct.values.astype(int), s2.is_correct.values.astype(int)
                b, c = int(((c1 == 1) & (c2 == 0)).sum()), int(((c1 == 0) & (c2 == 1)).sum())
                diff = c2 - c1
                boots = rng.choice(diff, size=(10000, len(diff))).mean(axis=1)
                rows.append(dict(model=m, dataset=d, target=L, acc_s1=c1.mean(), acc_s2=c2.mean(),
                                 delta=diff.mean(), ci_lo=np.percentile(boots, 2.5),
                                 ci_hi=np.percentile(boots, 97.5), s1c_s2w=b, s1w_s2c=c,
                                 mcnemar_p=binomtest(min(b, c), b + c, 0.5).pvalue))
    p4 = pd.DataFrame(rows)
    p4["mcnemar_p_bonf18"] = np.minimum(p4.mcnemar_p * len(p4), 1.0)
    p4.to_csv(OUT / "ext_p4_variants.csv", index=False)

    pos_rows = []
    for m in models:
        for d in ["mmlu", "arc"]:
            for pat in ["P1_random", "P2_periodic", "P3_blocked"]:
                for run in (1, 2, 3):
                    s1 = load(m, d, pat, "S1_independent", run)
                    s2 = load(m, d, pat, "S2_sequential", run)
                    pos = np.arange(len(s1)) % 40
                    for lo, hi in BINS:
                        k = (pos >= lo) & (pos < hi)
                        pos_rows.append(dict(model=m, dataset=d, pattern=pat, run=run,
                                             bin=f"{lo}-{hi - 1}",
                                             dselA=(s2.model_choice.values[k] == "A").mean()
                                             - (s1.model_choice.values[k] == "A").mean(),
                                             dacc=s2.is_correct.values[k].mean()
                                             - s1.is_correct.values[k].mean()))
    pos_df = pd.DataFrame(pos_rows)
    agg = pos_df.groupby(["model", "dataset", "bin"])[["dselA", "dacc"]].mean().reset_index()
    agg.to_csv(OUT / "ext_selA_by_pos.csv", index=False)

    first_rows = []
    for m in models:
        for d in ["mmlu", "arc"]:
            for first in (True, False):
                da, dsel = [], []
                for pat in ["P1_random", "P2_periodic", "P3_blocked"]:
                    for run in (1, 2, 3):
                        s1 = load(m, d, pat, "S1_independent", run)
                        s2 = load(m, d, pat, "S2_sequential", run)
                        pos = np.arange(len(s1)) % 40
                        k = (pos == 0) if first else (pos > 0)
                        da.append(s2.is_correct.values[k].astype(int) - s1.is_correct.values[k].astype(int))
                        dsel.append((s2.model_choice.values[k] == "A").astype(int)
                                    - (s1.model_choice.values[k] == "A").astype(int))
                for metric, arr in (("dacc", np.concatenate(da)), ("dselA", np.concatenate(dsel))):
                    boots = rng.choice(arr, size=(10000, len(arr))).mean(axis=1)
                    first_rows.append(dict(model=m, dataset=d,
                                           position="first" if first else "rest",
                                           metric=metric, n=len(arr), value=arr.mean(),
                                           ci_lo=np.percentile(boots, 2.5),
                                           ci_hi=np.percentile(boots, 97.5)))
    first_df = pd.DataFrame(first_rows)
    first_df.to_csv(OUT / "ext_first_item.csv", index=False)

    pos4 = []
    for m in models:
        for d in ["mmlu", "arc"]:
            for run, L in TARGET.items():
                s1 = load(m, d, "P4_all_single", "S1_independent", run)
                s2 = load(m, d, "P4_all_single", "S2_sequential", run)
                pos = np.arange(len(s1)) % 40
                for name, k in (("1-19", (pos >= 1) & (pos < 20)), ("20-39", pos >= 20)):
                    diff = s2.is_correct.values[k].astype(int) - s1.is_correct.values[k].astype(int)
                    boots = rng.choice(diff, size=(5000, len(diff))).mean(axis=1)
                    pos4.append(dict(model=m, dataset=d, target=L, bin=name, delta=diff.mean(),
                                     ci_lo=np.percentile(boots, 2.5), ci_hi=np.percentile(boots, 97.5)))
    pd.DataFrame(pos4).to_csv(OUT / "ext_p4_by_pos.csv", index=False)

    pd.set_option("display.width", 200)
    print(first_df.round(4).to_string())
    print(p4.round(4).to_string())
    print(agg.pivot_table(index=["model", "dataset"], columns="bin", values="dselA").round(3))
    print(agg.pivot_table(index=["model", "dataset"], columns="bin", values="dacc").round(3))


if __name__ == "__main__":
    main()
