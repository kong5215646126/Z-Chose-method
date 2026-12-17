# Answer History Shifts Letter Preferences but Not Pattern Use

Code, data and per-item logs for a CVPR 2026 submission on sequential multiple-choice evaluation of instruction-tuned LLMs.

**Paper (PDF, main text + supplementary):** [`cvpr2026_submission/author-kit-CVPR2026-v1-latex-/main.pdf`](cvpr2026_submission/author-kit-CVPR2026-v1-latex-/main.pdf)

## Summary

We hold each correct letter at 25% of items and vary only the order of correct letters across questions (random, periodic ABCD..., blocked A...B...C...D...), then compare independent answering (S1) with sequential answering in 40-item sessions where the model sees its own earlier answers (S2). Models: Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Gemma-2-9B-it.

Confirmatory study (1000 MMLU + 1000 ARC-Challenge items, 144 conditions):

- **No pattern learning.** On balanced patterns S2 changes accuracy by at most 1.7 points. Periodic and blocked orders give no gain over random order (12 contrasts, all 95% CIs include zero).
- **S2 shifts letter preferences.** 5–20% of answers change. The large shifts are already present on the first item of each session, before any history exists, so they come mainly from the multi-question prompt format.
- **The shift decides single-letter outcomes.** When every correct answer is one letter, S2 changes accuracy by −7.3 to +5.0 points (7 of 18 cells significant after Bonferroni), predicted by the drift on balanced data (Pearson r = 0.97).

## Layout

```
cvpr2026_submission/author-kit-CVPR2026-v1-latex-/   LaTeX sources, figures, generated tables, main.pdf
src/common/        sampling, pattern generation, option rearrangement, prompts, logit-based inference, metrics
src/phase0/        pilot study (n=200 MMLU, 72 conditions)
src/phase05/       confirmatory study (144 conditions) and all paper analyses:
                     analyze.py               aggregate tables
                     extended_analysis.py     paired bootstrap CIs, McNemar, structure contrasts, sequence stats
                     p4_variant_analysis.py   single-letter variants, first-item and position analyses
                     make_paper_tables.py     writes every LaTeX table in the paper from the CSVs
                     make_paper_figures.py    writes every figure in the paper
src/tests/         87 checks for patterns, variants and rearrangement
scripts/           sweep drivers
data/              sampled items (seed 42)
results/phase0/    72 per-item JSONL logs + tables
results/phase05/   144 per-item JSONL logs + tables (ext_*.csv come from the analysis scripts)
method/, writing/  research plans and the working manuscript (Chinese)
```

## Reproduce

Requires one GPU with at least 24 GB and local copies of the three models (paths in `src/common/config.py`).

```bash
export HF_HOME=/path/to/hf_cache
pip install -r src/requirements.txt

# experiments (~2 h pilot, ~9 h confirmatory on one A40)
python -m src.phase0.sample_data --n 200 --seed 42 --out data/phase0/mmlu_sample_N200_seed42.jsonl
bash scripts/run_phase0_all.sh
python -m src.phase05.sample_data --config src/phase05/config.yaml
bash scripts/run_phase05_all.sh

# analysis, tables and figures (CPU only, from the released logs)
python -m src.phase0.analyze --config src/phase0/config.yaml
python -m src.phase05.analyze --config src/phase05/config.yaml
python -m src.phase05.extended_analysis
python -m src.phase05.p4_variant_analysis
python -m src.phase05.make_paper_tables
python -m src.phase05.make_paper_figures

# paper
cd cvpr2026_submission/author-kit-CVPR2026-v1-latex- && tectonic main.tex   # or: latexmk -pdf main.tex
```

Tests: `python -m src.tests.test_patterns_rearrange`

## License

Code: MIT. MMLU and ARC-Challenge keep their original licenses.
