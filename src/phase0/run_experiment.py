"""Phase 0 main runner.

Runs one (model, pattern, serving_mode, run_id) configuration at a time and
writes a per-run JSONL log to results/phase0/logs/.

Usage:
  python -m src.phase0.run_experiment \
    --config src/phase0/config.yaml \
    --model qwen2.5-7b \
    --pattern P2_periodic \
    --serving S2_sequential \
    --run_id 1

Or sweep all conditions for one model:
  python -m src.phase0.run_experiment \
    --config src/phase0/config.yaml \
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

from src.common.config import (
    LETTERS, MODELS, PROJECT_ROOT, PATTERNS, SERVING_MODES,
)
from src.common.data_loader import load_sample
from src.common.inference import MCQInferencer
from src.common.patterns import build_positions
from src.common.prompts import (
    build_prompt_independent, build_prompt_sequential,
)
from src.common.rearrange import rearrange_options


def load_cfg(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_rearranged_items(questions: List[Dict], positions: List[int]
                           ) -> List[Dict]:
    """Produce rearranged items. Each returned item has:
      qid, subject, question, choices (rearranged), true_pos, true_letter.
    """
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


def run_independent(inferencer: MCQInferencer,
                    items: List[Dict],
                    rule_letters: List[str]) -> List[Dict]:
    records = []
    for k, item in enumerate(items):
        prompt = build_prompt_independent(item["question"], item["choices"])
        choice, logits = inferencer.choose(prompt)
        rec = _make_record(k, item, choice, logits, rule_letters[k],
                           session_id=None, pos_in_session=None)
        records.append(rec)
    return records


def run_sequential(inferencer: MCQInferencer,
                   items: List[Dict],
                   rule_letters: List[str],
                   session_size: int,
                   max_prompt_tokens: int) -> List[Dict]:
    records = []
    n = len(items)
    session_id = 0
    for start in range(0, n, session_size):
        end = min(start + session_size, n)
        session_items = items[start:end]
        prev_answers: List[str] = []
        for j, item in enumerate(session_items):
            partial_session = session_items[:j + 1]
            prompt = build_prompt_sequential(partial_session, prev_answers)
            choice, logits = inferencer.choose(prompt)
            prev_answers.append(choice)
            k = start + j
            rec = _make_record(k, item, choice, logits, rule_letters[k],
                               session_id=session_id, pos_in_session=j)
            records.append(rec)
        session_id += 1
    return records


def _make_record(idx, item, choice, logits, rule_letter,
                 session_id, pos_in_session):
    return {
        "idx": idx,
        "qid": item["qid"],
        "subject": item["subject"],
        "true_pos": item["true_pos"],
        "true_letter": item["true_letter"],
        "model_choice": choice,
        "is_correct": choice == item["true_letter"],
        "logits": {L: float(logits[L]) for L in LETTERS},
        "rule_letter": rule_letter,
        "session_id": session_id,
        "pos_in_session": pos_in_session,
    }


def run_one_condition(inferencer, questions, pattern, serving, seed,
                      session_size, max_prompt_tokens):
    n = len(questions)
    positions = build_positions(pattern, n, seed=seed)
    items = build_rearranged_items(questions, positions)
    from src.common.patterns import rule_letter_at
    rule_letters = [rule_letter_at(pattern, k, n, seed=seed)
                    for k in range(n)]
    if serving == "S1_independent":
        return run_independent(inferencer, items, rule_letters)
    elif serving == "S2_sequential":
        return run_sequential(inferencer, items, rule_letters,
                              session_size, max_prompt_tokens)
    raise ValueError(f"unknown serving mode {serving}")


def log_path(logs_dir: Path, model: str, pattern: str, serving: str,
             run_id: int) -> Path:
    return logs_dir / f"{model}__{pattern}__{serving}__run{run_id}.jsonl"


def save_log(path: Path, meta: Dict, records: List[Dict]) -> None:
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
    ap.add_argument("--pattern", type=str, default=None,
                    choices=PATTERNS)
    ap.add_argument("--serving", type=str, default=None,
                    choices=SERVING_MODES)
    ap.add_argument("--run_id", type=int, default=None)
    ap.add_argument("--sweep", action="store_true",
                    help="run all (pattern x serving x run_id) for --model")
    ap.add_argument("--smoke", action="store_true",
                    help="use only the first 40 questions (smoke test)")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    sample_path = PROJECT_ROOT / cfg["sample"]["out_path"]
    questions = load_sample(sample_path)
    if args.smoke:
        questions = questions[:40]
        print(f"[run] smoke mode: using first {len(questions)} questions")
    print(f"[run] loaded {len(questions)} questions from {sample_path}")

    logs_dir = PROJECT_ROOT / cfg["output"]["logs_dir"]
    session_size = int(cfg["session"]["size"])
    max_prompt_tokens = int(cfg["inference"]["max_prompt_tokens"])
    dtype = cfg["inference"]["dtype"]
    device_map = cfg["inference"]["device_map"]

    print(f"[run] loading model {args.model} from {MODELS[args.model]} ...")
    t0 = time.time()
    inferencer = MCQInferencer(MODELS[args.model], dtype=dtype,
                               device_map=device_map)
    print(f"[run] model loaded in {time.time() - t0:.1f}s on "
          f"{inferencer.device}")

    if args.sweep:
        conditions = []
        for run_spec in cfg["runs"]:
            for p in cfg["patterns"]:
                for s in cfg["serving_modes"]:
                    conditions.append((p, s, run_spec["run_id"],
                                       run_spec["pattern_seed_offset"]))
    else:
        if not (args.pattern and args.serving and args.run_id):
            raise SystemExit("must provide --pattern --serving --run_id "
                             "or use --sweep")
        offset = next(r["pattern_seed_offset"] for r in cfg["runs"]
                      if r["run_id"] == args.run_id)
        conditions = [(args.pattern, args.serving, args.run_id, offset)]

    for p, s, rid, offset in conditions:
        seed = cfg["seed"] + offset
        out = log_path(logs_dir, args.model, p, s, rid)
        if args.smoke:
            out = out.with_name(out.stem + "__smoke" + out.suffix)
        t = time.time()
        print(f"[run] -> {args.model} | {p} | {s} | run{rid} seed={seed}")
        records = run_one_condition(
            inferencer, questions, p, s, seed,
            session_size, max_prompt_tokens,
        )
        meta = {
            "model": args.model, "pattern": p, "serving": s,
            "run_id": rid, "seed": seed,
            "n_questions": len(questions),
            "session_size": session_size,
            "smoke": args.smoke,
            "elapsed_sec": round(time.time() - t, 2),
        }
        save_log(out, meta, records)
        print(f"[run]    saved -> {out} "
              f"(acc={sum(r['is_correct'] for r in records)/len(records):.3f}, "
              f"{meta['elapsed_sec']}s)")

    inferencer.unload()
    print(f"[run] done")


if __name__ == "__main__":
    main()
