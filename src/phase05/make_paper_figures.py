"""Figures for the CVPR paper, drawn from the extended-analysis CSVs.

Usage:
  python -m src.phase05.make_paper_figures
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T05 = ROOT / "results/phase05/tables"
OUT = ROOT / "cvpr2026_submission/author-kit-CVPR2026-v1-latex-/figures"

MODELS = [("qwen2.5-7b", "Qwen2.5-7B", "#2a78d6"),
          ("llama3.1-8b", "Llama-3.1-8B", "#eb6834"),
          ("gemma2-9b", "Gemma-2-9B", "#1baf7a")]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
})


def fig_balanced_ci():
    ps = pd.read_csv(T05 / "ext_paired_stats.csv")
    ps = ps[ps.pattern != "P4_all_single"]
    pats = [("P1_random", "P1 random"), ("P2_periodic", "P2 periodic"), ("P3_blocked", "P3 blocked")]
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.85), sharey=True)
    for ax, (dk, dn) in zip(axes, [("mmlu", "MMLU"), ("arc", "ARC-Challenge")]):
        ax.axhline(0, color=INK2, lw=0.6, zorder=1)
        for j, (mk, mn, col) in enumerate(MODELS):
            for i, (pk, _) in enumerate(pats):
                r = ps[(ps.model == mk) & (ps.dataset == dk) & (ps.pattern == pk)].iloc[0]
                x = i + (j - 1) * 0.24
                ax.plot([x, x], [r.ci_lo * 100, r.ci_hi * 100], color=col, lw=1.6,
                        solid_capstyle="round", zorder=2)
                ax.scatter([x], [r.delta * 100], s=14, color=col, edgecolor="white",
                           linewidth=0.8, zorder=3, label=mn if i == 0 else None)
        ax.set_xticks(range(3))
        ax.set_xticklabels([p[1].replace(" ", "\n") for p in pats])
        ax.set_title(dn, fontsize=7.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("S2 $-$ S1 accuracy (pp)")
    axes[0].set_ylim(-3.6, 2.4)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.55, 1.02), handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.4)
    fig.savefig(OUT / "fig_balanced_ci.pdf")
    plt.close(fig)


def fig_shift_predicts_p4():
    pr = pd.read_csv(T05 / "ext_prior_vs_shift.csv")
    p4 = pd.read_csv(T05 / "ext_p4_variants.csv")
    m = p4.merge(pr.rename(columns={"letter": "target"}), on=["model", "dataset", "target"])
    r = np.corrcoef(m.s2_shift, m.delta)[0, 1]
    fig, ax = plt.subplots(figsize=(3.35, 2.3))
    lim = (-8.5, 6.5)
    ax.plot(lim, lim, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.axhline(0, color=GRID, lw=0.6, zorder=0)
    ax.axvline(0, color=GRID, lw=0.6, zorder=0)
    for mk, mn, col in MODELS:
        for dk, mark in (("mmlu", "o"), ("arc", "s")):
            g = m[(m.model == mk) & (m.dataset == dk)]
            ax.errorbar(g.s2_shift * 100, g.delta * 100,
                        yerr=[(g.delta - g.ci_lo) * 100, (g.ci_hi - g.delta) * 100],
                        fmt="none", ecolor=col, elinewidth=0.8, alpha=0.6, zorder=2)
            ax.scatter(g.s2_shift * 100, g.delta * 100, s=24, marker=mark, color=col,
                       edgecolor="white", linewidth=0.8, zorder=3)
            for _, row in g.iterrows():
                if abs(row.delta) >= 0.035:
                    ax.annotate(f"all-{row.target}", (row.s2_shift * 100, row.delta * 100),
                                xytext=(4, -2), textcoords="offset points", fontsize=6.3, color=INK2)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=n, markersize=4.5)
               for _, n, c in MODELS]
    handles += [plt.Line2D([], [], marker="o", ls="", color=INK2, label="MMLU", markersize=4.5),
                plt.Line2D([], [], marker="s", ls="", color=INK2, label="ARC", markersize=4.5)]
    ax.legend(handles=handles, loc="upper left", fontsize=6.3, handletextpad=0.1,
              labelspacing=0.25, borderaxespad=0.1)
    ax.text(0.98, 0.04, f"Pearson $r={r:.2f}$, $n=18$", transform=ax.transAxes,
            ha="right", fontsize=6.8, color=INK)
    ax.set_xlim(-5.5, 5.5)
    ax.set_ylim(lim)
    ax.set_xlabel(r"S2 shift of sel$_X$ on balanced patterns P1–P3 (pp)")
    ax.set_ylabel(r"P4 all-$X$: S2 $-$ S1 accuracy (pp)")
    ax.grid(color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "fig_shift_predicts_p4.pdf")
    plt.close(fig)


def fig_position():
    a = pd.read_csv(T05 / "ext_selA_by_pos.csv")
    bins = ["0-0", "1-9", "10-19", "20-29", "30-39"]
    labels = ["0", "1–9", "10–19", "20–29", "30–39"]
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.75), sharey=True)
    for ax, (dk, dn) in zip(axes, [("mmlu", "MMLU"), ("arc", "ARC-Challenge")]):
        ax.axhline(0, color=INK2, lw=0.6, zorder=1)
        for mk, mn, col in MODELS:
            g = a[(a.model == mk) & (a.dataset == dk)].set_index("bin").loc[bins]
            ax.plot(range(5), g.dselA * 100, color=col, lw=2, marker="o", markersize=4,
                    markeredgecolor="white", markeredgewidth=0.8, label=mn, zorder=2)
        ax.set_xticks(range(5))
        ax.set_xticklabels(labels, fontsize=6.3)
        ax.set_title(dn, fontsize=7.5, color=INK)
        ax.set_xlabel("position in session")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(r"S2 $-$ S1 sel$_A$ (pp)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.55, 1.02), handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=0.4)
    fig.savefig(OUT / "fig_position.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    fig_position()
    fig_balanced_ci()
    fig_shift_predicts_p4()
    print("wrote", sorted(p.name for p in OUT.glob("fig_*.pdf")))


if __name__ == "__main__":
    main()
