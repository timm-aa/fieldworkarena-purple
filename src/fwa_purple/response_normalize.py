"""Normalize model text before returning to the benchmark (improves json_match scoring)."""

from __future__ import annotations

import json
import re


def _extract_balanced_json(text: str) -> str | None:
    """Return the first top-level JSON object or array substring, or None."""
    s = text.strip()
    start = -1
    for i, c in enumerate(s):
        if c in "{[":
            start = i
            break
    if start == -1:
        return None
    stack: list[str] = []
    in_string = False
    escape = False
    for i in range(start, len(s)):
        c = s[i]
        if in_string:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                in_string = False
            continue
        if c == '"':
            in_string = True
            continue
        if c == "{":
            stack.append("}")
        elif c == "[":
            stack.append("]")
        elif c in "}]":
            if not stack or stack[-1] != c:
                return None
            stack.pop()
            if not stack:
                return s[start : i + 1]
    return None


def normalize_final_answer(text: str) -> str:
    """Strip markdown fences or preamble; avoid rewriting JSON the model already got right.

    Some benchmarks compare strings or are sensitive to spacing / key formatting. We only
    ``json.dumps`` when we had to unwrap fences or cut JSON out of surrounding prose.
    """
    if not text:
        return text
    out = text.strip()
    fixed = False

    if "```" in out:
        for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)\s*```", out):
            inner = m.group(1).strip()
            if inner.startswith("{") or inner.startswith("["):
                out = inner
                fixed = True
                break

    if not (out.startswith("{") or out.startswith("[")):
        extracted = _extract_balanced_json(out)
        if extracted:
            out = extracted
            fixed = True

    if out.startswith("{") or out.startswith("["):
        try:
            parsed = json.loads(out)
        except json.JSONDecodeError:
            return out
        if fixed:
            return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
        return out

    return out
