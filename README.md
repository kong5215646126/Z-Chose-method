# Are 7–9B Instruction-Tuned LLMs Robust to Cross-Question Answer Sequence Patterns?

Code and data for a CVPR 2026 submission studying whether LLMs can exploit **cross-question answer-sequence structure** when answering a stream of MCQs sequentially.

**Paper PDF:** [`cvpr2026_submission/author-kit-CVPR2026-v1-latex-/main.pdf`](cvpr2026_submission/author-kit-CVPR2026-v1-latex-/main.pdf)

## TL;DR

We test three mainstream open-source 7–9B instruction-tuned LLMs (Qwen2.5-7B, Llama-3.1-8B, Gemma-2-9B) on MMLU and ARC-Challenge, under a **proportion-fixed, structure-varied** paradigm: A/B/C/D are held at 25/25/25/25 while the arrangement of correct letters is varied (random/periodic/blocked/single-letter). We compare independent (S1) vs. sequential (S2) answering.

- **Phase 0 (pilot, n=200 MMLU, 72 conditions)** produced an intriguing +6.5pp S2–S1 gain for Llama in the all-A anchor condition, suggesting "context amplifies selection bias".
- **Phase 0.5 (confirmatory, n=1000 × {MMLU, ARC}, 144 conditions, 3 real variants per pattern)** overturned this: the Llama all-A gain collapses to −0.002, and all 24 (model × dataset × pattern) cells have |Δ| ≤ 0.017.
- **Conclusion:** current 7–9B instruct LLMs are robust to cross-question answer-sequence context. They neither exploit genuinely predictable structure nor have their letter priors systematically amplified by self-history.

## Repository layout

```
Z-Chose-method/
├── cvpr2026_submission/          CVPR 2026 LaTeX sources + compiled PDF
│   └── author-kit-CVPR2026-v1-latex-/
│       ├── main.tex              Top-level LaTeX file
│       ├── main.pdf              Compiled paper (7 pages)
│       ├── sec/                  Section files (abstract, intro, related, setup, ...)
│       ├── figures/              Figures used in the paper
│       └── main.bib              Bibliography
├── method/                        Research-plan documents (markdown)
│   ├── overall_plan.md
│   ├── direction1_experiment_v2.md
│   └── phase05_confirmation.md
├── writing/
│   └── manuscript.md             Living-document version of the manuscript
├── src/
│   ├── common/                   Shared modules
│   │   ├── config.py
│   │   ├── data_loader.py        MMLU + ARC-Challenge loaders with stratified sampling
│   │   ├── patterns.py           Pattern generation (P1/P2/P3/P4 + Phase-0.5 variants)
│   │   ├── rearrange.py          Option rearrangement
│   │   ├── prompts.py            S1 / S2 prompt templates
│   │   ├── inference.py          Model loading + logit-based letter reading
│   │   └── metrics.py            Acc / NR / sel_X / KL metrics
│   ├── phase0/                   Phase 0 pilot: sample_data / run_experiment / analyze
│   ├── phase05/                  Phase 0.5 confirmatory: same four scripts
│   └── tests/                    87 sanity assertions (7 test functions)
├── scripts/
│   ├── run_phase0_all.sh
│   └── run_phase05_all.sh
├── data/
│   ├── phase0/mmlu_sample_N200_seed42.jsonl        Fixed 200-item stratified sample
│   ├── phase05/mmlu_N1000_seed42.jsonl             1000-item MMLU sample
│   └── phase05/arc_N1000_seed42.jsonl              1000-item ARC-Challenge sample
└── results/
    ├── phase0/                   72 raw JSONL logs + aggregated tables + figures + report.md
    └── phase05/                  144 raw JSONL logs + aggregated tables + figures + report.md
```

## Reproducing

Prerequisites: a single GPU with ≥24 GB, local copies of the three model weights, and the HuggingFace cache pointed at a writable directory.

```bash
# Set up environment (we used conda env "Qwen_FineTuing" with transformers 4.49, torch 2.5)
export HF_HOME=/path/to/huggingface_cache

# ---- Phase 0 (≈2 h on A40) ----
python -m src.phase0.sample_data --n 200 --seed 42 \
    --out data/phase0/mmlu_sample_N200_seed42.jsonl
CUDA_VISIBLE_DEVICES=0 bash scripts/run_phase0_all.sh
python -m src.phase0.analyze --config src/phase0/config.yaml

# ---- Phase 0.5 (≈9 h on A40) ----
python -m src.phase05.sample_data --config src/phase05/config.yaml
CUDA_VISIBLE_DEVICES=0 bash scripts/run_phase05_all.sh
python -m src.phase05.analyze --config src/phase05/config.yaml

# Run any single condition
python -m src.phase05.run_experiment \
    --config src/phase05/config.yaml \
    --model qwen2.5-7b --dataset arc \
    --pattern P3_blocked --serving S2_sequential --run_id 2
```

Model paths used in our runs (edit in `src/common/config.py`):
- `Qwen/Qwen2.5-7B-Instruct`
- `meta-llama/Meta-Llama-3.1-8B-Instruct`
- `google/gemma-2-9b-it`

## Rebuilding the paper

The paper is a stock CVPR 2026 LaTeX template. With `tectonic`:

```bash
cd cvpr2026_submission/author-kit-CVPR2026-v1-latex-
tectonic main.tex
```

With a conventional TeXLive:

```bash
cd cvpr2026_submission/author-kit-CVPR2026-v1-latex-
latexmk -pdf main.tex
```

Expected output: 7-page `main.pdf`.

## Key tables & figures

- Phase-0 S2−S1 paired delta: `results/phase0/tables/s2_vs_s1_mean.csv`
- Phase-0.5 S2−S1 paired delta: `results/phase05/tables/s2_vs_s1_mean.csv`
- Phase-0.5 letter-level amplification (selX): `results/phase05/tables/selX_amplification.csv`
- Phase-0.5 delta plot: `results/phase05/figures/s2_minus_s1_delta.png`
- Phase-0.5 selX amplification plot: `results/phase05/figures/selX_amplification.png`

## Citation

```bibtex
@inproceedings{anon2026chose,
  title = {Are 7--9B Instruction-Tuned LLMs Robust to Cross-Question Answer Sequence Patterns? A Confirmatory Study on MMLU and ARC-Challenge},
  author = {Anonymous},
  booktitle = {CVPR (submission under review)},
  year = {2026}
}
```

## License

Code: MIT. The reference PDF papers under `paper/` (excluded from this repo) retain their original licenses.
