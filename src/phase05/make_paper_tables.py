"""Generate the LaTeX tables used in the CVPR paper directly from result CSVs.

Run after analyze.py, extended_analysis.py and p4_variant_analysis.py.

Usage:
  python -m src.phase05.make_paper_tables
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
T05 = ROOT / "results/phase05/tables"
T0 = ROOT / "results/phase0/tables"
OUT = ROOT / "cvpr2026_submission/author-kit-CVPR2026-v1-latex-/tables"

MODELS = [("qwen2.5-7b", "Qwen2.5-7B"), ("llama3.1-8b", "Llama-3.1-8B"), ("gemma2-9b", "Gemma-2-9B")]
DATASETS = [("mmlu", "MMLU"), ("arc", "ARC")]
PATTERNS = [("P1_random", "P1"), ("P2_periodic", "P2"), ("P3_blocked", "P3")]


def f3(x):
    s = f"{x:+.3f}".replace("0.", ".")
    return "$0$" if abs(x) < 5e-4 else f"${s}$"


def pval(p):
    if p < 0.001:
        return "$<$.001"
    return f"{p:.3f}".lstrip("0")


def write(name, body):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(body, encoding="utf-8")


def table_phase0():
    s = pd.read_csv(T0 / "s2_vs_s1_mean.csv")
    m = pd.read_csv(T0 / "main_table.csv").pivot_table(
        index=["model", "pattern"], columns="serving", values="sel_A_mean")
    pats = ["P1_random", "P2_periodic", "P3_blocked", "P4_all_A"]
    lines = []
    for key, name in MODELS:
        acc, sel = [], []
        for p in pats:
            r = s[(s.model == key) & (s.pattern == p)].iloc[0]
            b, c = round(r.flip_s1right_s2wrong_mean), round(r.flip_s1wrong_s2right_mean)
            pv = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
            cell = f3(r.acc_delta_mean) + (r"$^{\dagger}$" if pv < 0.05 else "")
            acc.append(cell)
            sel.append(f3(m.loc[(key, p), "S2_sequential"] - m.loc[(key, p), "S1_independent"]))
        lines.append(f"{name.split('-')[0]} & " + " & ".join(acc) + " & " + " & ".join(sel) + r" \\")
    write("tab_phase0.tex", "\n".join(lines))


def table_first():
    f = pd.read_csv(T05 / "ext_first_item.csv").set_index(["model", "dataset", "position", "metric"])
    lines = []
    for key, name in MODELS:
        for dk, dn in DATASETS:
            cells = []
            for metric in ("dselA", "dacc"):
                for pos in ("first", "rest"):
                    r = f.loc[(key, dk, pos, metric)]
                    star = r"$^{*}$" if (r.ci_lo > 0 or r.ci_hi < 0) else ""
                    cells.append(f3(r.value) + star)
            lines.append(f"{name} & {dn} & " + " & ".join(cells) + r" \\")
    write("tab_first.tex", "\n".join(lines))


def appendix_contrast():
    c = pd.read_csv(T05 / "ext_structure_contrast.csv")
    lines = []
    for key, name in MODELS:
        for dk, dn in DATASETS:
            cells = []
            for pk in ("P2_periodic", "P3_blocked"):
                r = c[(c.model == key) & (c.dataset == dk) & (c.pattern == pk)].iloc[0]
                cells.append(f"{f3(r.contrast)} & [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]")
            lines.append(f"{name} & {dn} & " + " & ".join(cells) + r" \\")
    write("app_contrast.tex", "\n".join(lines))


def table_delta05():
    ps = pd.read_csv(T05 / "ext_paired_stats.csv")
    sm = pd.read_csv(T05 / "s2_vs_s1_mean.csv")
    lines = []
    for key, name in MODELS:
        for dk, dn in DATASETS:
            cells = []
            for pk, _ in PATTERNS:
                r = ps[(ps.model == key) & (ps.dataset == dk) & (ps.pattern == pk)].iloc[0]
                sd = sm[(sm.model == key) & (sm.dataset == dk) & (sm.pattern == pk)].acc_delta_std.iloc[0]
                mark = r"$^{*}$" if r.ci_excludes_zero else ""
                cells.append(f"{f3(r.delta)}{mark}{{\\scriptsize$\\pm${sd:.3f}}}".replace("0.", "."))
            lines.append(f"{name} & {dn} & " + " & ".join(cells) + r" \\")
    write("tab_delta05.tex", "\n".join(lines))


def table_p4():
    p4 = pd.read_csv(T05 / "ext_p4_variants.csv")
    lines = []
    for key, name in MODELS:
        for dk, dn in DATASETS:
            cells = []
            for L in "ABD":
                r = p4[(p4.model == key) & (p4.dataset == dk) & (p4.target == L)].iloc[0]
                star = r"$^{**}$" if r.mcnemar_p_bonf18 < 0.05 else ""
                cell = f3(r.delta) + star
                cells.append(f"\\textbf{{{cell}}}" if star else cell)
            lines.append(f"{name} & {dn} & " + " & ".join(cells) + r" \\")
    write("tab_p4.tex", "\n".join(lines))


def table_prior():
    pr = pd.read_csv(T05 / "ext_prior_vs_shift.csv")
    lines = []
    for key, name in MODELS:
        for dk, dn in DATASETS:
            g = pr[(pr.model == key) & (pr.dataset == dk)].set_index("letter")
            bias = " & ".join(f3(g.loc[L, "s1_bias"]) for L in "ABCD")
            shift = " & ".join(f3(g.loc[L, "s2_shift"]) for L in "ABCD")
            r = np.corrcoef(g.s1_bias, g.s2_shift)[0, 1]
            lines.append(f"{name} & {dn} & {bias} & {shift} & ${r:+.2f}$" + r" \\")
    write("app_prior.tex", "\n".join(lines))


def table_position():
    a = pd.read_csv(T05 / "ext_selA_by_pos.csv")
    bins = ["0-0", "1-9", "10-19", "20-29", "30-39"]
    lines = []
    for key, name in MODELS:
        for dk, dn in DATASETS:
            g = a[(a.model == key) & (a.dataset == dk)].set_index("bin")
            acc = " & ".join(f3(g.loc[b, "dacc"]) for b in bins)
            sel = " & ".join(f3(g.loc[b, "dselA"]) for b in bins)
            lines.append(f"{name} & {dn} & {acc} & {sel}" + r" \\")
    write("app_position.tex", "\n".join(lines))


def appendix_p4():
    p4 = pd.read_csv(T05 / "ext_p4_variants.csv")
    pos = pd.read_csv(T05 / "ext_p4_by_pos.csv").set_index(["model", "dataset", "target", "bin"])
    lines = []
    for key, name in MODELS:
        for dk, dn in DATASETS:
            for L in "ABD":
                r = p4[(p4.model == key) & (p4.dataset == dk) & (p4.target == L)].iloc[0]
                early, late = pos.loc[(key, dk, L, "1-19"), "delta"], pos.loc[(key, dk, L, "20-39"), "delta"]
                lines.append(
                    f"{name} & {dn} & all-{L} & {r.acc_s1:.3f} & {r.acc_s2:.3f} & {f3(r.delta)} & "
                    f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] & {r.s1c_s2w} & {r.s1w_s2c} & {pval(r.mcnemar_p)} & "
                    f"{f3(early)} & {f3(late)}" + r" \\")
    write("app_p4.tex", "\n".join(lines))


def appendix_paired():
    ps = pd.read_csv(T05 / "ext_paired_stats.csv")
    lines = []
    for key, name in MODELS:
        for dk, dn in DATASETS:
            for pk, pn in PATTERNS + [("P4_all_single", "P4")]:
                r = ps[(ps.model == key) & (ps.dataset == dk) & (ps.pattern == pk)].iloc[0]
                lines.append(
                    f"{name} & {dn} & {pn} & {f3(r.delta)} & [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] & "
                    f"{r.s1_correct_s2_wrong} & {r.s1_wrong_s2_correct} & {pval(r.mcnemar_p)} & "
                    f"{r.answer_change_rate:.3f}" + r" \\")
    write("app_paired.tex", "\n".join(lines))


def appendix_absacc():
    mt = pd.read_csv(T05 / "main_table.csv")
    lines = []
    for key, name in MODELS:
        for dk, dn in DATASETS:
            for sk, sn in [("S1_independent", "S1"), ("S2_sequential", "S2")]:
                cells = []
                for pk in ["P1_random", "P2_periodic", "P3_blocked", "P4_all_single"]:
                    r = mt[(mt.model == key) & (mt.dataset == dk) & (mt.pattern == pk) & (mt.serving == sk)].iloc[0]
                    cells.append(f"{r.acc_mean:.3f}{{\\scriptsize$\\pm${r.acc_std:.3f}}}")
                lines.append(f"{name} & {dn} & {sn} & " + " & ".join(cells) + r" \\")
    write("app_absacc.tex", "\n".join(lines))


def appendix_mech():
    rr = pd.read_csv(T05 / "ext_repeat_rate.csv")
    rep = rr.groupby(["model", "dataset", "pattern", "serving"]).repeat_rate.mean().unstack()
    suc = rr.groupby(["model", "dataset", "pattern", "serving"]).successor_rate.mean().unstack()
    tr = pd.read_csv(T05 / "ext_session_trend.csv").groupby(
        ["model", "dataset", "pattern", "serving"]).late_minus_early.mean().unstack()
    mt = pd.read_csv(T05 / "main_table.csv").pivot_table(
        index=["model", "dataset", "pattern"], columns="serving", values="kl_uniform_mean")
    lines = []
    for key, name in MODELS:
        for dk, dn in DATASETS:
            for pk, pn in PATTERNS + [("P4_all_single", "P4")]:
                i = (key, dk, pk)
                lines.append(
                    f"{name} & {dn} & {pn} & {rep.loc[i, 'S1']:.3f} & {rep.loc[i, 'S2']:.3f} & "
                    f"{suc.loc[i, 'S1']:.3f} & {suc.loc[i, 'S2']:.3f} & "
                    f"{f3(tr.loc[i, 'S1'])} & {f3(tr.loc[i, 'S2'])} & "
                    f"{mt.loc[i, 'S1_independent']:.3f} & {mt.loc[i, 'S2_sequential']:.3f}" + r" \\")
    write("app_mech.tex", "\n".join(lines))


def appendix_phase0_abs():
    mt = pd.read_csv(T0 / "main_table.csv")
    lines = []
    for key, name in MODELS:
        for sk, sn in [("S1_independent", "S1"), ("S2_sequential", "S2")]:
            cells = []
            for pk in ["P1_random", "P2_periodic", "P3_blocked", "P4_all_A"]:
                r = mt[(mt.model == key) & (mt.pattern == pk) & (mt.serving == sk)].iloc[0]
                cells.append(f"{r.acc_mean:.3f} & {r.sel_A_mean:.3f} & {r.kl_uniform_mean:.3f}".replace("0.", "."))
            lines.append(f"{name} & {sn} & " + " & ".join(cells) + r" \\")
    write("app_phase0.tex", "\n".join(lines))


def main():
    for old in OUT.glob("*.tex"):
        old.unlink()
    table_phase0()
    table_first()
    appendix_contrast()
    table_delta05()
    table_p4()
    table_prior()
    table_position()
    appendix_p4()
    appendix_paired()
    appendix_absacc()
    appendix_mech()
    appendix_phase0_abs()
    print("wrote", sorted(p.name for p in OUT.glob("*.tex")))


if __name__ == "__main__":
    main()
