"""Phase 0 data sampling: pick N stratified MMLU questions.

Usage:
  python -m src.phase0.sample_data \
    --n 200 --seed 42 \
    --out data/phase0/mmlu_sample_N200_seed42.jsonl
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import PROJECT_ROOT
from src.common.data_loader import (
    load_mmlu_test, stratified_sample, save_sample,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min_per_subject", type=int, default=2)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    out_path = (PROJECT_ROOT / args.out) if not args.out.startswith("/") \
        else Path(args.out)

    print(f"[sample] loading MMLU test ...")
    df = load_mmlu_test()
    print(f"[sample] total test questions: {len(df)}")

    print(f"[sample] stratified sampling n={args.n} seed={args.seed} "
          f"min_per_subject={args.min_per_subject}")
    sample = stratified_sample(
        df, n=args.n, seed=args.seed,
        min_per_subject=args.min_per_subject,
    )
    print(f"[sample] sampled {len(sample)} questions over "
          f"{sample['subject'].nunique()} subjects")
    print(f"[sample] answer distribution in sample:")
    print(sample["answer"].value_counts().sort_index().to_string())

    save_sample(sample, out_path)
    print(f"[sample] saved to {out_path}")


if __name__ == "__main__":
    main()
