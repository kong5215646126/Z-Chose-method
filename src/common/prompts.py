"""MCQ prompt templates.

We use raw completion-style prompts (not chat templates), following
Zheng et al. (ICLR 2024) §2.1. This ensures:
  - identical prompt format across all three models (Qwen/Llama/Gemma)
  - direct comparability to the Zheng et al. baseline
  - cleaner logit-based answer reading (no chat wrapping noise)
"""
from typing import List, Dict

from .config import LETTERS

_SYS_HEADER = (
    "The following are multiple choice questions (with answers).\n\n"
)

_SINGLE_HEADER = (
    "The following is a multiple choice question (with answers).\n\n"
)


def format_single_item(question: str, choices: List[str]) -> str:
    """Format one Q + 4 options block ending at 'Answer:' (no answer yet)."""
    lines = [f"{question}"]
    for letter, opt in zip(LETTERS, choices):
        lines.append(f"{letter}. {opt}")
    lines.append("Answer:")
    return "\n".join(lines)


def build_prompt_independent(question: str, choices: List[str]) -> str:
    """S1: independent single-question prompt."""
    return _SINGLE_HEADER + format_single_item(question, choices)


def build_prompt_sequential(session_items: List[Dict],
                            prev_answers: List[str]) -> str:
    """S2: sequential prompt for the current (last) question in a session.

    `session_items` : list of dicts with keys {question, choices}, in order.
      The last one is the question we are about to answer.
    `prev_answers`  : list of letters (A/B/C/D) the model has answered for
      items [0 .. len(session_items)-2]. Length must equal
      len(session_items) - 1.

    Returns a single string prompt ending at 'Answer:' for the last item.
    """
    assert len(prev_answers) == len(session_items) - 1

    parts = [_SYS_HEADER]
    for k, item in enumerate(session_items):
        q_num = k + 1
        header = f"Question {q_num}: {item['question']}"
        body_lines = [header]
        for letter, opt in zip(LETTERS, item["choices"]):
            body_lines.append(f"{letter}. {opt}")
        if k < len(session_items) - 1:
            body_lines.append(f"Answer {q_num}: {prev_answers[k]}")
            parts.append("\n".join(body_lines) + "\n\n")
        else:
            body_lines.append(f"Answer {q_num}:")
            parts.append("\n".join(body_lines))
    return "".join(parts)
