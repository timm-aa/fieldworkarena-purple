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


def _token_bag_f1(pred: str, truth: str) -> float:
    """Bag-of-words F1 on alphanumeric tokens (diagnostic: overlap vs paraphrase)."""
    def words(s: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", s.lower()))

    p, t = words(pred), words(truth)
    if not p and not t:
        return 1.0
    if not p or not t:
        return 0.0
    inter = len(p & t)
    prec = inter / len(p)
    rec = inter / len(t)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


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


def approximate_local_metrics(
    eval_func: str | None,
    model_answer: str,
    ground_truth: str,
) -> dict[str, float]:
    """Offline diagnostics: string ratio plus token-bag F1 for fuzzy (explains paraphrase vs typo)."""
    out: dict[str, float] = {}
    base = approximate_local_score(eval_func, model_answer, ground_truth)
    if base is not None:
        out["approx_score"] = round(base, 4)
    pred = (model_answer or "").strip()
    truth = str(ground_truth or "").strip()
    if eval_func == "fuzzy_match" and pred and truth:
        out["approx_token_f1"] = round(_token_bag_f1(pred, truth), 4)
    return out
