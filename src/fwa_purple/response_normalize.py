"""Normalize model text before returning to the benchmark (improves json_match scoring)."""

from __future__ import annotations

import re


def normalize_final_answer(text: str) -> str:
    """Strip noise and extract JSON from markdown fences if the model wrapped it.

    FieldWorkArena often uses ``json_match`` on the raw string; models frequently
    wrap JSON in ```json ... ``` which would otherwise score 0.
    """
    if not text:
        return text
    out = text.strip()
    if "```" not in out:
        return out
    # Prefer first fenced block that looks like JSON
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)\s*```", out):
        inner = m.group(1).strip()
        if inner.startswith("{") or inner.startswith("["):
            return inner
    return out
