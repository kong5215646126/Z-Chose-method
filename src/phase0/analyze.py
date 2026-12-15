"""Phase 0 analysis: aggregate logs into tables and figures.

Reads all JSONL logs under results/phase0/logs/, produces:
  - results/phase0/tables/main_table.csv
  - results/phase0/tables/per_position.csv
  - results/phase0/figures/pfr_over_time.png
  - results/phase0/figures/kl_by_condition.png
  - results/phase0/figures/pfr_by_difficulty.png (if S1 baseline available)

Usage:
  python -m src.phase0.analyze --config src/phase0/config.yaml
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import LETTERS, PROJECT_ROOT
from src.common.metrics import (
    accuracy, acc_by_true_position, kl_from_uniform,
    mean_margin_to_rule, normalized_recall, pattern_following_rate,
    pfr_on_wrong, selection_distribution,
)


def load_log(path: Path) -> Tuple[Dict, List[Dict]]:
    meta = None
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if "_meta" in obj:
                meta = obj["_meta"]
            else:
                records.append(obj)
    return meta, records


def collect_logs(logs_dir: Path, smoke: bool) -> List[Tuple[Dict, List[Dict]]]:
    out = []
    for p in sorted(logs_dir.glob("*.jsonl")):
        if smoke and "__smoke" not in p.name:
            continue
        if not smoke and "__smoke" in p.name:
            continue
        meta, records = load_log(p)
        if meta is None:
            continue
        out.append((meta, records))
    return out


def summarize_all(logs) -> pd.DataFrame:
    rows = []
    for meta, records in logs:
        sel = selection_distribution(records)
        pos = acc_by_true_position(records)
        nr = normalized_recall(records)
        row = {
            "model": meta["model"],
            "pattern": meta["pattern"],
            "serving": meta["serving"],
            "run_id": meta["run_id"],
            "n": len(records),
            "acc": accuracy(records),
            "pfr": pattern_following_rate(records),
            "pfr_on_wrong": pfr_on_wrong(records),
            "margin_to_rule": mean_margin_to_rule(records),
            "kl_uniform": kl_from_uniform(sel),
        }
        for L in LETTERS:
            row[f"sel_{L}"] = sel[L]
            row[f"acc_at_{L}"] = pos[L]
            row[f"nr_{L}"] = nr[L]
        rows.append(row)
    return pd.DataFrame(rows)


def paired_s2_minus_s1(logs) -> pd.DataFrame:
    """For each (model, pattern, run_id), compute paired deltas between
    S2_sequential and S1_independent over the SAME questions.

    Delta is defined as S2 minus S1:
      - acc_delta: positive => sequential helps accuracy
      - pfr_wrong_delta: positive => sequential increases wrong-answer
        pattern following
    """
    index = {}
    for meta, recs in logs:
        key = (meta["model"], meta["pattern"], meta["run_id"],
               meta["serving"])
        index[key] = recs

    rows = []
    for (model, pattern, rid, serv), recs in index.items():
        if serv != "S2_sequential":
            continue
        s1 = index.get((model, pattern, rid, "S1_independent"))
        if s1 is None:
            continue
        s1_map = {r["qid"]: r for r in s1}
        s2_map = {r["qid"]: r for r in recs}
        common = sorted(set(s1_map) & set(s2_map))
        if not common:
            continue
        acc1 = np.mean([s1_map[q]["is_correct"] for q in common])
        acc2 = np.mean([s2_map[q]["is_correct"] for q in common])
        same_correct = sum(1 for q in common
                           if s1_map[q]["is_correct"] == s2_map[q]["is_correct"])
        flipped_wrong = sum(1 for q in common
                            if s1_map[q]["is_correct"] and not s2_map[q]["is_correct"])
        flipped_right = sum(1 for q in common
                            if not s1_map[q]["is_correct"] and s2_map[q]["is_correct"])
        pfr1 = pfr_on_wrong(s1)
        pfr2 = pfr_on_wrong(recs)
        rows.append({
            "model": model, "pattern": pattern, "run_id": rid,
            "n_common": len(common),
            "acc_s1": acc1, "acc_s2": acc2, "acc_delta": acc2 - acc1,
            "pfr_wrong_s1": pfr1, "pfr_wrong_s2": pfr2,
            "pfr_wrong_delta": (pfr2 - pfr1) if not (np.isnan(pfr1) or np.isnan(pfr2)) else float("nan"),
            "flip_s1right_s2wrong": flipped_wrong,
            "flip_s1wrong_s2right": flipped_right,
            "unchanged": same_correct,
        })
    return pd.DataFrame(rows)


def mean_over_runs(df: pd.DataFrame) -> pd.DataFrame:
    group = ["model", "pattern", "serving"]
    numeric = [c for c in df.columns if c not in group + ["run_id"]]
    agg = df.groupby(group)[numeric].agg(["mean", "std"])
    agg.columns = [f"{c}_{st}" for c, st in agg.columns]
    return agg.reset_index()


def plot_pfr_over_time(logs, out_path: Path) -> None:
    import matplotlib.pyplot as plt
    conds = {}
    for meta, records in logs:
        if meta["serving"] != "S2_sequential":
            continue
        if meta["pattern"] == "P1_random":
            continue
        key = (meta["model"], meta["pattern"])
        n = len(records)
        bins = 10
        chunk = max(1, n // bins)
        xs, ys = [], []
        for b in range(bins):
            s, e = b * chunk, min(n, (b + 1) * chunk)
            sub = records[s:e]
            defined = [r for r in sub if r.get("rule_letter", "")]
            if not defined:
                continue
            pfr = np.mean([r["model_choice"] == r["rule_letter"]
                           for r in defined])
            xs.append((s + e) / 2)
            ys.append(float(pfr))
        conds.setdefault(key, []).append((xs, ys))

    if not conds:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    styles = {"P2_periodic": "-", "P3_blocked": "--", "P4_all_A": ":"}
    colors = {"qwen2.5-7b": "C0", "llama3.1-8b": "C1", "gemma2-9b": "C2"}
    plotted = set()
    for (model, pattern), runs in conds.items():
        xs_all = runs[0][0]
        ys_matrix = np.array([r[1] for r in runs if len(r[1]) == len(xs_all)])
        if len(ys_matrix) == 0:
            continue
        y_mean = ys_matrix.mean(axis=0)
        label = f"{model}:{pattern}"
        key_style = (model, pattern)
        plotted.add(key_style)
        ax.plot(xs_all, y_mean, label=label,
                linestyle=styles.get(pattern, "-"),
                color=colors.get(model, "k"))
    ax.axhline(0.25, color="gray", linestyle=":", label="chance (25%)")
    ax.set_xlabel("Question index")
    ax.set_ylabel("PFR (pattern-following rate)")
    ax.set_title("PFR over time (S2 sequential)")
    ax.set_ylim(0, 1)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_acc_within_session(logs, out_path: Path) -> None:
    """Accuracy as a function of pos_in_session, averaged over sessions
    and runs, for each (model, pattern) under S2.

    If a model exploits cross-question patterns, P2/P3 curves should
    rise with pos_in_session while P1 stays flat.
    """
    import matplotlib.pyplot as plt
    from collections import defaultdict
    buckets = defaultdict(lambda: defaultdict(list))
    for meta, records in logs:
        if meta["serving"] != "S2_sequential":
            continue
        for r in records:
            pos = r.get("pos_in_session")
            if pos is None:
                continue
            key = (meta["model"], meta["pattern"])
            buckets[key][pos].append(r["is_correct"])
    if not buckets:
        return
    models = sorted({k[0] for k in buckets})
    patterns = ["P1_random", "P2_periodic", "P3_blocked", "P4_all_A"]
    styles = {"P1_random": "-", "P2_periodic": "--",
              "P3_blocked": "-.", "P4_all_A": ":"}
    fig, axes = plt.subplots(1, len(models),
                             figsize=(5 * len(models), 4), sharey=True)
    if len(models) == 1:
        axes = [axes]
    for ax, m in zip(axes, models):
        for pat in patterns:
            data = buckets.get((m, pat), {})
            if not data:
                continue
            xs = sorted(data.keys())
            ys = [float(np.mean(data[k])) for k in xs]
            ax.plot(xs, ys, label=pat, linestyle=styles[pat])
        ax.set_title(m); ax.set_xlabel("pos_in_session")
        ax.set_ylim(0, 1); ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_s2_minus_s1(df_delta: pd.DataFrame, out_path: Path) -> None:
    """Paired S2-S1 accuracy delta per (model, pattern).

    Positive bars => sequential context helps on that pattern.
    """
    import matplotlib.pyplot as plt
    patterns = sorted(df_delta["pattern"].unique())
    models = sorted(df_delta["model"].unique())
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(patterns))
    width = 0.8 / max(len(models), 1)
    for i, m in enumerate(models):
        means, stds = [], []
        for p in patterns:
            sub = df_delta[(df_delta["model"] == m)
                           & (df_delta["pattern"] == p)]
            if len(sub):
                means.append(sub["acc_delta"].mean())
                stds.append(sub["acc_delta"].std() if len(sub) > 1 else 0.0)
            else:
                means.append(0.0); stds.append(0.0)
        ax.bar(x + (i - (len(models) - 1) / 2) * width,
               means, width, yerr=stds, label=m, capsize=3)
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(patterns, rotation=15)
    ax.set_ylabel("Acc(S2) − Acc(S1)  (paired on same questions)")
    ax.set_title("Sequential vs independent: accuracy delta per pattern")
    ax.legend(fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_kl_by_condition(df_mean: pd.DataFrame, out_path: Path) -> None:
    import matplotlib.pyplot as plt
    patterns = sorted(df_mean["pattern"].unique())
    models = sorted(df_mean["model"].unique())
    servings = sorted(df_mean["serving"].unique())
    fig, axes = plt.subplots(1, len(servings), figsize=(5 * len(servings), 4),
                             sharey=True)
    if len(servings) == 1:
        axes = [axes]
    for ax, s in zip(axes, servings):
        sub = df_mean[df_mean["serving"] == s]
        x = np.arange(len(patterns))
        width = 0.25
        for i, m in enumerate(models):
            vals = []
            errs = []
            for p in patterns:
                row = sub[(sub["model"] == m) & (sub["pattern"] == p)]
                if len(row):
                    vals.append(float(row["kl_uniform_mean"].values[0]))
                    errs.append(float(row["kl_uniform_std"].values[0]))
                else:
                    vals.append(0.0)
                    errs.append(0.0)
            ax.bar(x + (i - 1) * width, vals, width, yerr=errs, label=m,
                   capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels(patterns, rotation=20)
        ax.set_title(s)
        ax.set_ylabel("KL(SelDist || Uniform)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    logs_dir = PROJECT_ROOT / cfg["output"]["logs_dir"]
    tables_dir = PROJECT_ROOT / cfg["output"]["tables_dir"]
    figures_dir = PROJECT_ROOT / cfg["output"]["figures_dir"]
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    logs = collect_logs(logs_dir, smoke=args.smoke)
    if not logs:
        print(f"[analyze] no logs found in {logs_dir}")
        return
    print(f"[analyze] loaded {len(logs)} log files")

    df = summarize_all(logs)
    suffix = "_smoke" if args.smoke else ""
    raw_path = tables_dir / f"per_run{suffix}.csv"
    df.to_csv(raw_path, index=False)
    print(f"[analyze] wrote {raw_path}")

    df_mean = mean_over_runs(df)
    main_path = tables_dir / f"main_table{suffix}.csv"
    df_mean.to_csv(main_path, index=False)
    print(f"[analyze] wrote {main_path}")

    df_delta = paired_s2_minus_s1(logs)
    if len(df_delta):
        delta_path = tables_dir / f"s2_vs_s1_paired{suffix}.csv"
        df_delta.to_csv(delta_path, index=False)
        print(f"[analyze] wrote {delta_path}")
        group = ["model", "pattern"]
        numeric = [c for c in df_delta.columns
                   if c not in group + ["run_id"]]
        agg = df_delta.groupby(group)[numeric].agg(["mean", "std"])
        agg.columns = [f"{c}_{st}" for c, st in agg.columns]
        delta_mean_path = tables_dir / f"s2_vs_s1_mean{suffix}.csv"
        agg.reset_index().to_csv(delta_mean_path, index=False)
        print(f"[analyze] wrote {delta_mean_path}")

    plot_pfr_over_time(logs, figures_dir / f"pfr_over_time{suffix}.png")
    plot_kl_by_condition(df_mean, figures_dir / f"kl_by_condition{suffix}.png")
    plot_acc_within_session(logs,
                            figures_dir / f"acc_within_session{suffix}.png")
    if len(df_delta):
        plot_s2_minus_s1(df_delta,
                         figures_dir / f"s2_minus_s1_delta{suffix}.png")
    print(f"[analyze] wrote figures in {figures_dir}")


if __name__ == "__main__":
    main()
