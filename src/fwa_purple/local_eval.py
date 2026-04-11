"""Approximate offline scores for local benchmark JSONL (not official FieldWorkArena metrics)."""

from __future__ import annotations

import re
from difflib import SequenceMatcher


def _first_number(s: str) -> float | None:
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s.replace(",", ""))
    if not m:
        return None
    try:
        return float(m.group())
    except ValueError:
        return None


def approximate_local_score(
    eval_func: str | None,
    model_answer: str,
    ground_truth: str,
) -> float | None:
    """Return a rough similarity or match score in [0, 1], or None if not applicable."""
    if not eval_func or not model_answer or ground_truth is None:
        return None
    pred = model_answer.strip()
    truth = str(ground_truth).strip()
    if not pred or not truth:
        return None

    if eval_func == "fuzzy_match":
        a = " ".join(pred.split())
        b = " ".join(truth.split())
        return SequenceMatcher(None, a.lower(), b.lower()).ratio()

    if eval_func == "numerical_match":
        if pred.lower() == truth.lower():
            return 1.0
        pn, tn = _first_number(pred), _first_number(truth)
        if pn is not None and tn is not None:
            if pn == tn:
                return 1.0
            denom = max(abs(tn), 1e-9)
            rel = abs(pn - tn) / denom
            if rel < 1e-6:
                return 1.0
            return max(0.0, 1.0 - min(rel, 1.0))
        return SequenceMatcher(None, pred.lower(), truth.lower()).ratio()

    return None
