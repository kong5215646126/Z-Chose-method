"""Load MMLU and do stratified sampling."""
import json
from pathlib import Path
from typing import List, Dict

import pandas as pd

from .config import MMLU_TEST_PARQUET


def load_mmlu_test() -> pd.DataFrame:
    """Load the MMLU 'all' test split as a DataFrame.

    Columns: question (str), subject (str), choices (list[str] of length 4),
    answer (int in 0..3).
    """
    df = pd.read_parquet(MMLU_TEST_PARQUET)
    df["choices"] = df["choices"].apply(list)
    return df


def stratified_sample(df: pd.DataFrame, n: int, seed: int = 42,
                      min_per_subject: int = 2) -> pd.DataFrame:
    """Sample `n` questions, keeping at least `min_per_subject` per subject
    when possible.

    Returns a DataFrame reset to a stable ordering: shuffled once by
    (seed+1) so subjects don't cluster.
    """
    rng = pd.Series(range(len(df))).sample(frac=1, random_state=seed).values
    df = df.iloc[rng].reset_index(drop=True)

    subjects = df["subject"].unique().tolist()
    picked = []
    for s in subjects:
        sub = df[df["subject"] == s].head(min_per_subject)
        picked.append(sub)
    guaranteed = pd.concat(picked, ignore_index=True)

    remaining_n = n - len(guaranteed)
    if remaining_n > 0:
        picked_idx = set(guaranteed.index.tolist())
        pool = df[~df.index.isin(picked_idx)]
        extra = pool.sample(n=remaining_n, random_state=seed)
        out = pd.concat([guaranteed, extra], ignore_index=True)
    else:
        out = guaranteed.head(n)

    out = out.sample(frac=1, random_state=seed + 1).reset_index(drop=True)
    out["qid"] = out.index.astype(int)
    return out[["qid", "subject", "question", "choices", "answer"]]


def save_sample(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            rec = {
                "qid": int(row["qid"]),
                "subject": row["subject"],
                "question": row["question"],
                "choices": list(row["choices"]),
                "answer": int(row["answer"]),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_sample(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ----- Phase 0.5: ARC-Challenge support -----

ARC_CHALLENGE_PARQUET_CANDIDATES = [
    Path("/data/sdb2/kdl/.cache/huggingface/hub/datasets--allenai--ai2_arc"),
]


def _find_arc_parquet() -> Path:
    """Locate a usable ARC-Challenge test parquet under the HF cache."""
    for root in ARC_CHALLENGE_PARQUET_CANDIDATES:
        if not root.exists():
            continue
        for p in root.rglob("*.parquet"):
            name = p.name.lower()
            parent = p.parent.name.lower()
            if ("challenge" in str(p).lower()
                    and ("test" in name or "test" in parent)):
                return p
    raise FileNotFoundError(
        "ARC-Challenge test parquet not found; will try live HF load.")


def load_arc_challenge_test() -> pd.DataFrame:
    """Return ARC-Challenge test split as a DataFrame with columns matching
    MMLU: question (str), subject (str, synthetic), choices (list[str]),
    answer (int in 0..3). Filters to 4-option questions only."""
    try:
        parquet = _find_arc_parquet()
        df = pd.read_parquet(parquet)
    except FileNotFoundError:
        from datasets import load_dataset
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        df = ds.to_pandas()

    rows = []
    for _, r in df.iterrows():
        ch = r["choices"]
        labels = list(ch["label"])
        texts = list(ch["text"])
        if len(labels) != 4:
            continue
        ans_key = str(r["answerKey"]).strip()
        if ans_key not in labels:
            continue
        if labels != ["A", "B", "C", "D"]:
            pairs = sorted(zip(labels, texts), key=lambda p: p[0])
            labels = [p[0] for p in pairs]
            texts = [p[1] for p in pairs]
            if labels != ["A", "B", "C", "D"]:
                continue
        rows.append({
            "question": r["question"],
            "subject": "arc_challenge",
            "choices": texts,
            "answer": labels.index(ans_key),
        })
    return pd.DataFrame(rows)
