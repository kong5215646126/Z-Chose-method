"""Phase 0.5 extended analyses computed directly from the per-item JSONL logs.

Outputs (results/phase05/tables/):
  ext_paired_stats.csv   per (model, dataset, pattern): pooled paired delta,
                         bootstrap 95% CI, flip counts, McNemar p, answer-change rate
  ext_s1_acc_range.csv   S1 accuracy per pattern + span (null control)
  ext_session_trend.csv  early (pos 0-9) vs late (pos 30-39) accuracy, S1 vs S2
  ext_repeat_rate.csv    P(answer_k == answer_{k-1}) within session, S1 vs S2
  ext_summary.json       headline scalars quoted in the paper

Usage:
  python -m src.phase05.extended_analysis
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
LOG05 = ROOT / "results/phase05/logs"
LOG0 = ROOT / "results/phase0/logs"
OUT = ROOT / "results/phase05/tables"
SESSION = 40
N_BOOT = 10000


def load(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if "_meta" not in r:
                recs.append(r)
    df = pd.DataFrame(recs).sort_values("idx").reset_index(drop=True)
    return df


def parse(name, with_dataset=True):
    parts = name.replace(".jsonl", "").split("__")
    if with_dataset:
        model, dataset, pattern, serving, run = parts
    else:
        model, pattern, serving, run = parts
        dataset = "mmlu"
    return model, dataset, pattern, serving, int(run.replace("run", ""))


def mcnemar_p(b, c):
    n = b + c
    return 1.0 if n == 0 else binomtest(min(b, c), n, 0.5).pvalue


def main():
    rng = np.random.default_rng(0)
    logs = {}
    for p in sorted(LOG05.glob("*.jsonl")):
        if "smoke" in p.name:
            continue
        logs[parse(p.name)] = load(p)
    assert len(logs) == 144, len(logs)

    keys = sorted({(m, d, pat) for (m, d, pat, s, r) in logs})
    paired_rows, range_rows, trend_rows, repeat_rows = [], [], [], []
    diff_by_cell = {}

    for m, d, pat in keys:
        diffs, b_tot, c_tot, change_tot, n_tot = [], 0, 0, 0, 0
        for run in (1, 2, 3):
            s1 = logs[(m, d, pat, "S1_independent", run)]
            s2 = logs[(m, d, pat, "S2_sequential", run)]
            assert (s1.qid.values == s2.qid.values).all()
            c1, c2 = s1.is_correct.values.astype(int), s2.is_correct.values.astype(int)
            diffs.append(c2 - c1)
            b_tot += int(((c1 == 1) & (c2 == 0)).sum())
            c_tot += int(((c1 == 0) & (c2 == 1)).sum())
            change_tot += int((s1.model_choice.values != s2.model_choice.values).sum())
            n_tot += len(s1)

            pos = np.arange(len(s1)) % SESSION
            for serv, df in (("S1", s1), ("S2", s2)):
                early = df.is_correct.values[pos < 10].mean()
                late = df.is_correct.values[pos >= 30].mean()
                trend_rows.append(dict(model=m, dataset=d, pattern=pat, run=run,
                                       serving=serv, acc_early=early, acc_late=late,
                                       late_minus_early=late - early))
                ch = df.model_choice.values
                same = (ch[1:] == ch[:-1]) & (pos[1:] != 0)
                valid = pos[1:] != 0
                idx = np.array(["ABCD".index(c) for c in ch])
                succ = (idx[1:] == (idx[:-1] + 1) % 4) & valid
                repeat_rows.append(dict(model=m, dataset=d, pattern=pat, run=run,
                                        serving=serv,
                                        repeat_rate=same.sum() / valid.sum(),
                                        successor_rate=succ.sum() / valid.sum()))
        diff = np.concatenate(diffs)
        diff_by_cell[(m, d, pat)] = diff
        boots = rng.choice(diff, size=(N_BOOT, len(diff)), replace=True).mean(axis=1)
        paired_rows.append(dict(
            model=m, dataset=d, pattern=pat, n_pairs=len(diff),
            delta=diff.mean(), ci_lo=np.percentile(boots, 2.5),
            ci_hi=np.percentile(boots, 97.5),
            s1_correct_s2_wrong=b_tot, s1_wrong_s2_correct=c_tot,
            mcnemar_p=mcnemar_p(b_tot, c_tot),
            answer_change_rate=change_tot / n_tot))

        s1_accs = [logs[(m, d, pat, "S1_independent", r)].is_correct.mean() for r in (1, 2, 3)]
        range_rows.append(dict(model=m, dataset=d, pattern=pat, s1_acc=np.mean(s1_accs)))

    contrast_rows = []
    for m, d in sorted({(k[0], k[1]) for k in diff_by_cell}):
        base = diff_by_cell[(m, d, "P1_random")]
        for pat in ("P2_periodic", "P3_blocked"):
            c = diff_by_cell[(m, d, pat)] - base
            idx = rng.integers(0, len(c), size=(N_BOOT, len(c)))
            boots = c[idx].mean(axis=1)
            contrast_rows.append(dict(model=m, dataset=d, pattern=pat, contrast=c.mean(),
                                      ci_lo=np.percentile(boots, 2.5),
                                      ci_hi=np.percentile(boots, 97.5)))
    contrast = pd.DataFrame(contrast_rows)
    contrast.to_csv(OUT / "ext_structure_contrast.csv", index=False)

    paired = pd.DataFrame(paired_rows)
    paired["ci_excludes_zero"] = (paired.ci_lo > 0) | (paired.ci_hi < 0)
    m_tests = len(paired)
    paired["mcnemar_p_bonf"] = np.minimum(paired.mcnemar_p * m_tests, 1.0)
    paired.to_csv(OUT / "ext_paired_stats.csv", index=False)

    rng_df = pd.DataFrame(range_rows)
    rng_df.to_csv(OUT / "ext_s1_acc_range.csv", index=False)
    span = rng_df[rng_df.pattern != "P4_all_single"].groupby(["model", "dataset"]).s1_acc.agg(["min", "max"])
    span["span"] = span["max"] - span["min"]

    trend = pd.DataFrame(trend_rows)
    trend.to_csv(OUT / "ext_session_trend.csv", index=False)
    tr = trend.groupby(["model", "dataset", "pattern", "serving"]).late_minus_early.mean().unstack()
    tr["did"] = tr["S2"] - tr["S1"]

    rep = pd.DataFrame(repeat_rows)
    rep.to_csv(OUT / "ext_repeat_rate.csv", index=False)
    rp = rep.groupby(["model", "dataset", "pattern", "serving"]).repeat_rate.mean().unstack()
    rp["diff"] = rp["S2"] - rp["S1"]
    sc = rep.groupby(["model", "dataset", "pattern", "serving"]).successor_rate.mean().unstack()
    sc["diff"] = sc["S2"] - sc["S1"]
    did_contrast = []
    for (mm, dd), g in tr.groupby(level=[0, 1]):
        g = g.droplevel([0, 1])
        did_contrast.append(dict(model=mm, dataset=dd,
                                 P2_minus_P1=g.loc["P2_periodic", "did"] - g.loc["P1_random", "did"],
                                 P3_minus_P1=g.loc["P3_blocked", "did"] - g.loc["P1_random", "did"]))
    did_contrast = pd.DataFrame(did_contrast)
    did_contrast.to_csv(OUT / "ext_did_contrast.csv", index=False)

    s2s1 = pd.read_csv(OUT / "s2_vs_s1_mean.csv")
    m0 = pd.read_csv(ROOT / "results/phase0/tables/main_table.csv")
    m0 = m0.pivot_table(index=["model", "pattern"], columns="serving", values="sel_A_mean")
    s2s1_0 = pd.DataFrame({"sel_A_delta_mean": m0["S2_sequential"] - m0["S1_independent"]})
    main05 = pd.read_csv(OUT / "main_table.csv")
    kl = main05.pivot_table(index=["model", "dataset", "pattern"], columns="serving",
                            values="kl_uniform_mean")
    kl["diff"] = kl["S2_sequential"] - kl["S1_independent"]

    prior_rows = []
    for (mm, dd), g in s2s1.groupby(["model", "dataset"]):
        p1 = g[g.pattern == "P1_random"].iloc[0]
        uni = g[g.pattern.isin(["P1_random", "P2_periodic", "P3_blocked"])]
        for L in "ABCD":
            prior_rows.append(dict(model=mm, dataset=dd, letter=L,
                                   s1_bias=p1[f"sel_{L}_s1_mean"] - 0.25,
                                   s2_shift=uni[f"sel_{L}_delta_mean"].mean()))
    prior = pd.DataFrame(prior_rows)
    prior.to_csv(OUT / "ext_prior_vs_shift.csv", index=False)
    prior_corr = {f"{mm}/{dd}": float(np.corrcoef(g.s1_bias, g.s2_shift)[0, 1])
                  for (mm, dd), g in prior.groupby(["model", "dataset"])}

    summary = dict(
        prior_shift_corr=prior_corr,
        structure_contrast=contrast.to_dict("records"),
        structure_contrast_abs_max=float(contrast.contrast.abs().max()),
        structure_contrast_n_ci_excl0=int(((contrast.ci_lo > 0) | (contrast.ci_hi < 0)).sum()),
        abs_delta_max=float(s2s1.acc_delta_mean.abs().max()),
        abs_delta_median=float(s2s1.acc_delta_mean.abs().median()),
        n_ci_excludes_zero=int(paired.ci_excludes_zero.sum()),
        cells_ci_excludes_zero=paired.loc[paired.ci_excludes_zero,
                                          ["model", "dataset", "pattern", "delta", "ci_lo", "ci_hi"]
                                          ].to_dict("records"),
        n_mcnemar_bonf_sig=int((paired.mcnemar_p_bonf < 0.05).sum()),
        min_mcnemar_p=float(paired.mcnemar_p.min()),
        answer_change_rate_range=[float(paired.answer_change_rate.min()),
                                  float(paired.answer_change_rate.max())],
        flips_total_s1c_s2w=int(paired.s1_correct_s2_wrong.sum()),
        flips_total_s1w_s2c=int(paired.s1_wrong_s2_correct.sum()),
        s1_span=span.reset_index().to_dict("records"),
        n_dselA_nonneg_05=int((s2s1.sel_A_delta_mean >= 0).sum()),
        n_dselA_cells_05=int(len(s2s1)),
        median_abs_dselA_05=float(s2s1.sel_A_delta_mean.abs().median()),
        n_dselA_nonneg_0=int((s2s1_0.sel_A_delta_mean >= 0).sum()),
        median_abs_dselA_0=float(s2s1_0.sel_A_delta_mean.abs().median()),
        did_abs_max=float(tr["did"].abs().max()),
        did_abs_median=float(tr["did"].abs().median()),
        did_P2P3=tr.loc[(slice(None), slice(None), ["P2_periodic", "P3_blocked"]), "did"]
            .reset_index().to_dict("records"),
        repeat_diff=rp["diff"].reset_index().to_dict("records"),
        repeat_abs_diff_max=float(rp["diff"].abs().max()),
        repeat_P3=rp.loc[(slice(None), slice(None), ["P3_blocked"])].reset_index().to_dict("records"),
        successor_P2=sc.loc[(slice(None), slice(None), ["P2_periodic"])].reset_index().to_dict("records"),
        successor_abs_diff_max=float(sc["diff"].abs().max()),
        did_contrast=did_contrast.to_dict("records"),
        did_contrast_abs_max=float(did_contrast[["P2_minus_P1", "P3_minus_P1"]].abs().max().max()),
        repeat_S1_range=[float(rp["S1"].min()), float(rp["S1"].max())],
        repeat_S2_range=[float(rp["S2"].min()), float(rp["S2"].max())],
        kl_abs_diff_max_P1to3=float(kl.loc[(slice(None), slice(None),
                                            ["P1_random", "P2_periodic", "P3_blocked"]), "diff"].abs().max()),
        kl_abs_diff_max_P4=float(kl.loc[(slice(None), slice(None), ["P4_all_single"]), "diff"].abs().max()),
    )
    with open(OUT / "ext_summary.json", "w") as f:
        json.dump(summary, f, indent=1, default=float)

    pd.set_option("display.width", 200)
    print(paired.round(4).to_string())
    print(span.round(4))
    print(tr.round(4))
    print(rp.round(4))
    print(kl.round(4))
    print(json.dumps({k: v for k, v in summary.items()
                      if not isinstance(v, list) or k.endswith("range")}, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
