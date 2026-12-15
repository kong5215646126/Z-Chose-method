"""Model loading + logit-based answer reading.

Core idea (following Zheng et al. ICLR 2024 §2.1): feed a prompt ending in
'Answer:' or 'Answer k:', do one forward pass, and compare the logits at
the final position for the four tokens that correspond to A/B/C/D.

We take the MAX logit across common tokenizer variants (' A', 'A', ' a',
'a', etc.) so the comparison is robust across Qwen/Llama/Gemma tokenizers.
"""
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import LETTERS


class MCQInferencer:
    def __init__(self, model_path: Path, dtype: str = "bfloat16",
                 device_map: str = "auto"):
        self.model_path = Path(model_path)
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        self.dtype = dtype_map[dtype]
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=self.dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.letter_token_ids = self._build_letter_token_table()

    def _build_letter_token_table(self) -> Dict[str, List[int]]:
        """For each letter A/B/C/D, collect candidate single-token ids
        across common variants: ' A', 'A', ' a', 'a'.
        Only token ids whose decoded form is exactly that variant and
        whose encoding is a single token are kept.
        """
        table: Dict[str, List[int]] = {L: [] for L in LETTERS}
        for L in LETTERS:
            variants = [f" {L}", L, f" {L.lower()}", L.lower()]
            seen = set()
            for v in variants:
                ids = self.tokenizer.encode(v, add_special_tokens=False)
                if len(ids) == 1:
                    tid = ids[0]
                    if tid not in seen:
                        table[L].append(tid)
                        seen.add(tid)
            if not table[L]:
                raise RuntimeError(
                    f"tokenizer at {self.model_path} has no single-token "
                    f"form for letter {L!r}"
                )
        return table

    @torch.no_grad()
    def read_abcd_logits(self, prompt: str,
                         max_prompt_tokens: int = 8192) -> Dict[str, float]:
        """Return {'A': logit_A, 'B': ..., 'C': ..., 'D': ...} at the
        next-token position after `prompt`.

        We take the MAX logit across each letter's token variants.
        """
        enc = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=True,
            truncation=True, max_length=max_prompt_tokens,
        ).to(self.device)
        out = self.model(**enc, use_cache=False)
        last_logits = out.logits[0, -1, :]  # [vocab]
        result: Dict[str, float] = {}
        for L in LETTERS:
            tids = self.letter_token_ids[L]
            vals = last_logits[tids]
            result[L] = float(vals.max().item())
        return result

    def choose(self, prompt: str) -> Tuple[str, Dict[str, float]]:
        """Return (chosen_letter, full_logits_dict)."""
        logits = self.read_abcd_logits(prompt)
        chosen = max(LETTERS, key=lambda L: logits[L])
        return chosen, logits

    def unload(self) -> None:
        del self.model
        torch.cuda.empty_cache()
