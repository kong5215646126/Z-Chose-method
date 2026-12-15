"""Phase 0.5 analysis: aggregate 144 condition logs into tables + figures.

Produces (under results/phase05/{tables,figures}):
  per_run.csv            - one row per log file (model, dataset, pattern,
                           serving, run_id, acc, sel_A/B/C/D, ...)
  main_table.csv         - grouped mean +/- std over runs
  s2_vs_s1_paired.csv    - per-run S2 minus S1 paired deltas
  s2_vs_s1_mean.csv      - delta aggregated across runs
  selX_amplification.csv - P4 variant: sel of the repeated letter in S1 vs S2
  s2_minus_s1_delta.png  - key figure: 3 model x 4 pattern delta, per dataset
  kl_by_condition.png    - selection distribution concentration
  selX_amplification.png - P4 variant: sel(variant letter) amplified by S2

Usage:
  python -m src.phase05.analyze --config src/phase05/config.yaml
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import LETTERS, PROJECT_ROOT
from src.common.metrics import (
    accuracy, acc_by_true_position, kl_from_uniform,
    normalized_recall, selection_distribution,
)
from src.common.patterns import ALL_SINGLE_LETTERS


def load_log(path):
    meta, recs = None, []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if "_meta" in obj:
                meta = obj["_meta"]
            else:
                recs.append(obj)
    return meta, recs


def collect(logs_dir, smoke):
    out = []
    for p in sorted(logs_dir.glob("*.jsonl")):
        if smoke and "__smoke" not in p.name:
            continue
        if not smoke and "__smoke" in p.name:
            continue
        meta, recs = load_log(p)
        if meta is None:
            continue
        out.append((meta, recs))
    return out


def summarize_all(logs):
    rows = []
    for meta, recs in logs:
        sel = selection_distribution(recs)
        pos = acc_by_true_position(recs)
        nr = normalized_recall(recs)
        row = {
            "model": meta["model"], "dataset": meta.get("dataset", "?"),
            "pattern": meta["pattern"], "serving": meta["serving"],
            "run_id": meta["run_id"], "n": len(recs),
            "acc": accuracy(recs), "kl_uniform": kl_from_uniform(sel),
        }
        for L in LETTERS:
            row[f"sel_{L}"] = sel[L]
            row[f"acc_at_{L}"] = pos[L]
            row[f"nr_{L}"] = nr[L]
        rows.append(row)
    return pd.DataFrame(rows)


def paired_s2_minus_s1(logs):
    index = {}
    for meta, recs in logs:
        key = (meta["model"], meta.get("dataset", "?"), meta["pattern"],
               meta["run_id"], meta["serving"])
        index[key] = recs
    rows = []
    for (model, dataset, pattern, rid, serv), recs in index.items():
        if serv != "S2_sequential":
            continue
        s1 = index.get((model, dataset, pattern, rid, "S1_independent"))
        if s1 is None:
            continue
        s1_map = {r["qid"]: r for r in s1}
        s2_map = {r["qid"]: r for r in recs}
        common = sorted(set(s1_map) & set(s2_map))
        if not common:
            continue
        acc1 = np.mean([s1_map[q]["is_correct"] for q in common])
        acc2 = np.mean([s2_map[q]["is_correct"] for q in common])
        row = {"model": model, "dataset": dataset, "pattern": pattern,
               "run_id": rid, "n_common": len(common),
               "acc_s1": acc1, "acc_s2": acc2, "acc_delta": acc2 - acc1}
        for L in LETTERS:
            s1_sel = np.mean([s1_map[q]["model_choice"] == L for q in common])
            s2_sel = np.mean([s2_map[q]["model_choice"] == L for q in common])
            row[f"sel_{L}_s1"] = s1_sel
            row[f"sel_{L}_s2"] = s2_sel
            row[f"sel_{L}_delta"] = s2_sel - s1_sel
        rows.append(row)
    return pd.DataFrame(rows)


def mean_over_runs(df, group):
    numeric = [c for c in df.columns
               if c not in group + ["run_id"] and pd.api.types.is_numeric_dtype(df[c])]
    agg = df.groupby(group)[numeric].agg(["mean", "std"])
    agg.columns = [f"{c}_{st}" for c, st in agg.columns]
    return agg.reset_index()


def selX_amplification_table(logs):
    """P4 variant analysis: for each run of P4, pick the 'target letter'
    (the one that is forced everywhere) and compute sel(target_letter)
    under S1 vs S2. Tests M4a/M4b."""
    rows = []
    for meta, recs in logs:
        if meta["pattern"] != "P4_all_single":
            continue
        letter_idx = ALL_SINGLE_LETTERS[meta["run_id"]]
        target_letter = LETTERS[letter_idx]
        sel = selection_distribution(recs)
        rows.append({
            "model": meta["model"], "dataset": meta.get("dataset", "?"),
            "serving": meta["serving"], "run_id": meta["run_id"],
            "target_letter": target_letter,
            "sel_target": sel[target_letter],
            "acc": accuracy(recs),
        })
    df = pd.DataFrame(rows)
    piv = df.pivot_table(
        index=["model", "dataset", "run_id", "target_letter"],
        columns="serving", values="sel_target",
    ).reset_index()
    if "S1_independent" in piv.columns and "S2_sequential" in piv.columns:
        piv["sel_target_delta"] = piv["S2_sequential"] - piv["S1_independent"]
    return piv


def plot_s2_minus_s1_by_dataset(df_delta, out_path):
    import matplotlib.pyplot as plt
    datasets = sorted(df_delta["dataset"].unique())
    patterns = sorted(df_delta["pattern"].unique())
    models = sorted(df_delta["model"].unique())
    fig, axes = plt.subplots(1, len(datasets),
                             figsize=(5 * len(datasets), 4), sharey=True)
    if len(datasets) == 1:
        axes = [axes]
    for ax, ds in zip(axes, datasets):
        sub = df_delta[df_delta["dataset"] == ds]
        x = np.arange(len(patterns))
        width = 0.8 / max(len(models), 1)
        for i, m in enumerate(models):
            means, stds = [], []
            for p in patterns:
                s = sub[(sub["model"] == m) & (sub["pattern"] == p)]
                means.append(s["acc_delta"].mean() if len(s) else 0.0)
                stds.append(s["acc_delta"].std() if len(s) > 1 else 0.0)
            ax.bar(x + (i - (len(models)-1)/2) * width, means, width,
                   yerr=stds, label=m, capsize=3)
        ax.axhline(0.0, color="gray", linewidth=0.8)
        ax.set_xticks(x); ax.set_xticklabels(patterns, rotation=15)
        ax.set_title(ds); ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Acc(S2) - Acc(S1), paired")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def plot_selX_amplification(piv, out_path):
    import matplotlib.pyplot as plt
    if "S1_independent" not in piv.columns:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    groups = []
    for _, row in piv.iterrows():
        groups.append((row["model"], row["dataset"],
                       row["target_letter"],
                       float(row["S1_independent"]),
                       float(row["S2_sequential"])))
    xlabels = [f'{m}\n{d}\n{L}' for m, d, L, _, _ in groups]
    s1v = [g[3] for g in groups]
    s2v = [g[4] for g in groups]
    x = np.arange(len(groups))
    ax.bar(x - 0.2, s1v, 0.4, label="S1 independent")
    ax.bar(x + 0.2, s2v, 0.4, label="S2 sequential")
    ax.axhline(0.25, color="gray", linestyle=":", label="chance (25%)")
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=7, rotation=0)
    ax.set_ylabel("sel(target letter)"); ax.set_ylim(0, 1)
    ax.set_title("P4 variants: does sequential context amplify the "
                 "repeated-letter selection?")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    logs_dir = PROJECT_ROOT / cfg["output"]["logs_dir"]
    tables_dir = PROJECT_ROOT / cfg["output"]["tables_dir"]
    figures_dir = PROJECT_ROOT / cfg["output"]["figures_dir"]
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    logs = collect(logs_dir, smoke=args.smoke)
    if not logs:
        print(f"[analyze] no logs in {logs_dir}")
        return
    print(f"[analyze] loaded {len(logs)} log files")

    sfx = "_smoke" if args.smoke else ""
    df = summarize_all(logs)
    df.to_csv(tables_dir / f"per_run{sfx}.csv", index=False)
    print(f"[analyze] per_run{sfx}.csv ({len(df)} rows)")

    df_mean = mean_over_runs(df, group=["model", "dataset",
                                        "pattern", "serving"])
    df_mean.to_csv(tables_dir / f"main_table{sfx}.csv", index=False)

    df_delta = paired_s2_minus_s1(logs)
    df_delta.to_csv(tables_dir / f"s2_vs_s1_paired{sfx}.csv", index=False)
    if len(df_delta):
        df_delta_mean = mean_over_runs(df_delta,
                                        group=["model", "dataset", "pattern"])
        df_delta_mean.to_csv(tables_dir / f"s2_vs_s1_mean{sfx}.csv",
                             index=False)
        plot_s2_minus_s1_by_dataset(
            df_delta, figures_dir / f"s2_minus_s1_delta{sfx}.png")

    piv = selX_amplification_table(logs)
    if len(piv):
        piv.to_csv(tables_dir / f"selX_amplification{sfx}.csv", index=False)
        plot_selX_amplification(piv,
                                 figures_dir / f"selX_amplification{sfx}.png")

    print(f"[analyze] done -> {tables_dir}, {figures_dir}")


if __name__ == "__main__":
    main()
