"""Phase 0.5 sampling: produce MMLU and ARC-Challenge JSONL subsets.

Usage:
  python -m src.phase05.sample_data --config src/phase05/config.yaml
  python -m src.phase05.sample_data --config src/phase05/config.yaml \
      --dataset mmlu  # only sample MMLU
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import PROJECT_ROOT
from src.common.data_loader import (
    load_arc_challenge_test, load_mmlu_test,
    save_sample, stratified_sample,
)


def do_sample(df, cfg_item, seed):
    n = int(cfg_item["n"])
    min_per_subject = int(cfg_item.get("min_per_subject", 2))
    sample = stratified_sample(df, n=n, seed=seed,
                               min_per_subject=min_per_subject)
    return sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--dataset", type=str, default="all",
                    choices=["all", "mmlu", "arc"])
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seed = int(cfg["seed"])
    ds_cfg = cfg["datasets"]

    if args.dataset in ("all", "mmlu"):
        print("[sample] loading MMLU test ...")
        df = load_mmlu_test()
        print(f"[sample]   total MMLU rows: {len(df)}")
        sample = do_sample(df, ds_cfg["mmlu"], seed)
        out_path = PROJECT_ROOT / ds_cfg["mmlu"]["out_path"]
        save_sample(sample, out_path)
        print(f"[sample]   saved {len(sample)} to {out_path}")

    if args.dataset in ("all", "arc"):
        print("[sample] loading ARC-Challenge test ...")
        df = load_arc_challenge_test()
        print(f"[sample]   total ARC 4-opt rows: {len(df)}")
        target_n = int(ds_cfg["arc"]["n"])
        if len(df) < target_n:
            print(f"[sample]   WARNING: ARC pool ({len(df)}) < target "
                  f"({target_n}); using full pool")
            target_n = len(df)
            local_cfg = dict(ds_cfg["arc"]); local_cfg["n"] = target_n
        else:
            local_cfg = ds_cfg["arc"]
        sample = do_sample(df, local_cfg, seed)
        out_path = PROJECT_ROOT / ds_cfg["arc"]["out_path"]
        save_sample(sample, out_path)
        print(f"[sample]   saved {len(sample)} to {out_path}")


if __name__ == "__main__":
    main()
