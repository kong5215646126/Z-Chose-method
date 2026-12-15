"""Phase 0.5 main runner. Supports:
  - two datasets (mmlu / arc)
  - variant-aware patterns (P2 phase / P3 block perm / P4 letter)
  - 3-run factorial sweep per model

Usage (single condition):
  python -m src.phase05.run_experiment \
    --config src/phase05/config.yaml \
    --model qwen2.5-7b --dataset mmlu \
    --pattern P2_periodic --serving S2_sequential --run_id 1

Sweep all conditions for one model:
  python -m src.phase05.run_experiment \
    --config src/phase05/config.yaml \
    --model qwen2.5-7b --sweep
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.config import LETTERS, MODELS, PROJECT_ROOT
from src.common.data_loader import load_sample
from src.common.inference import MCQInferencer
from src.common.patterns import build_positions_v2, rule_letter_at_v2
from src.common.prompts import (
    build_prompt_independent, build_prompt_sequential,
)
from src.common.rearrange import rearrange_options


PATTERNS = ["P1_random", "P2_periodic", "P3_blocked", "P4_all_single"]
SERVINGS = ["S1_independent", "S2_sequential"]
DATASETS = ["mmlu", "arc"]


def load_cfg(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_rearranged_items(questions, positions):
    out = []
    for q, pos in zip(questions, positions):
        new_choices, new_correct_idx = rearrange_options(
            q["choices"], q["answer"], pos,
        )
        out.append({
            "qid": q["qid"],
            "subject": q["subject"],
            "question": q["question"],
            "choices": new_choices,
            "true_pos": new_correct_idx,
            "true_letter": LETTERS[new_correct_idx],
        })
    return out


def run_independent(inferencer, items, rule_letters):
    records = []
    for k, item in enumerate(items):
        prompt = build_prompt_independent(item["question"], item["choices"])
        choice, logits = inferencer.choose(prompt)
        records.append(_rec(k, item, choice, logits, rule_letters[k],
                            session_id=None, pos_in_session=None))
    return records


def run_sequential(inferencer, items, rule_letters, session_size):
    records = []
    n = len(items)
    session_id = 0
    for start in range(0, n, session_size):
        end = min(start + session_size, n)
        session_items = items[start:end]
        prev_answers = []
        for j, item in enumerate(session_items):
            partial = session_items[:j + 1]
            prompt = build_prompt_sequential(partial, prev_answers)
            choice, logits = inferencer.choose(prompt)
            prev_answers.append(choice)
            k = start + j
            records.append(_rec(k, item, choice, logits, rule_letters[k],
                                session_id=session_id,
                                pos_in_session=j))
        session_id += 1
    return records


def _rec(idx, item, choice, logits, rule_letter, session_id, pos_in_session):
    return {
        "idx": idx, "qid": item["qid"], "subject": item["subject"],
        "true_pos": item["true_pos"], "true_letter": item["true_letter"],
        "model_choice": choice,
        "is_correct": choice == item["true_letter"],
        "logits": {L: float(logits[L]) for L in LETTERS},
        "rule_letter": rule_letter,
        "session_id": session_id, "pos_in_session": pos_in_session,
    }


def run_one_condition(inferencer, questions, pattern, serving, run_id,
                      seed, session_size):
    n = len(questions)
    positions = build_positions_v2(pattern, n, run_id=run_id, seed=seed)
    items = build_rearranged_items(questions, positions)
    rule_letters = [rule_letter_at_v2(pattern, k, n, run_id=run_id, seed=seed)
                    for k in range(n)]
    if serving == "S1_independent":
        return run_independent(inferencer, items, rule_letters)
    if serving == "S2_sequential":
        return run_sequential(inferencer, items, rule_letters, session_size)
    raise ValueError(f"unknown serving {serving}")


def log_path(logs_dir, model, dataset, pattern, serving, run_id):
    return (logs_dir /
            f"{model}__{dataset}__{pattern}__{serving}__run{run_id}.jsonl")


def save_log(path, meta, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--model", type=str, required=True,
                    choices=list(MODELS.keys()))
    ap.add_argument("--dataset", type=str, default=None, choices=DATASETS)
    ap.add_argument("--pattern", type=str, default=None, choices=PATTERNS)
    ap.add_argument("--serving", type=str, default=None, choices=SERVINGS)
    ap.add_argument("--run_id", type=int, default=None)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="use only the first 40 questions (smoke test)")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    seed = int(cfg["seed"])
    session_size = int(cfg["session"]["size"])
    logs_dir = PROJECT_ROOT / cfg["output"]["logs_dir"]

    print(f"[run] loading model {args.model} ...")
    t0 = time.time()
    inferencer = MCQInferencer(
        MODELS[args.model],
        dtype=cfg["inference"]["dtype"],
        device_map=cfg["inference"]["device_map"],
    )
    print(f"[run] model loaded in {time.time()-t0:.1f}s on {inferencer.device}")

    ds_paths = {k: PROJECT_ROOT / cfg["datasets"][k]["out_path"]
                for k in DATASETS}
    questions_by_ds = {k: load_sample(ds_paths[k]) for k in DATASETS}
    for k, q in questions_by_ds.items():
        print(f"[run] dataset {k}: {len(q)} questions")

    if args.sweep:
        conditions = []
        for ds in DATASETS:
            for p in cfg["patterns"]:
                for s in cfg["serving_modes"]:
                    for r in cfg["runs"]:
                        conditions.append((ds, p, s, r["run_id"]))
    else:
        if not (args.dataset and args.pattern and args.serving and args.run_id):
            raise SystemExit("must give --dataset --pattern --serving "
                             "--run_id or use --sweep")
        conditions = [(args.dataset, args.pattern, args.serving, args.run_id)]

    for ds, p, s, rid in conditions:
        questions = questions_by_ds[ds]
        if args.smoke:
            questions = questions[:40]
        out = log_path(logs_dir, args.model, ds, p, s, rid)
        if args.smoke:
            out = out.with_name(out.stem + "__smoke" + out.suffix)
        print(f"[run] -> {args.model} | {ds} | {p} | {s} | run{rid}")
        t = time.time()
        records = run_one_condition(inferencer, questions, p, s, rid,
                                    seed, session_size)
        meta = {
            "phase": "phase05", "model": args.model, "dataset": ds,
            "pattern": p, "serving": s, "run_id": rid, "seed": seed,
            "n_questions": len(questions),
            "session_size": session_size, "smoke": args.smoke,
            "elapsed_sec": round(time.time()-t, 2),
        }
        save_log(out, meta, records)
        acc = sum(r["is_correct"] for r in records)/len(records)
        print(f"[run]    saved -> {out.name} acc={acc:.3f} "
              f"{meta['elapsed_sec']}s")

    inferencer.unload()
    print("[run] done")


if __name__ == "__main__":
    main()
