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
    """Strip noise and normalize JSON for evaluators that use ``json_match``.

    - Strips markdown ```json ... ``` wrappers.
    - If the reply still has leading prose, extracts the first balanced JSON object/array.
    - Parses and re-serializes JSON (compact, UTF-8, key order preserved) when valid.
    """
    if not text:
        return text
    out = text.strip()

    if "```" in out:
        for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)\s*```", out):
            inner = m.group(1).strip()
            if inner.startswith("{") or inner.startswith("["):
                out = inner
                break

    if not (out.startswith("{") or out.startswith("[")):
        extracted = _extract_balanced_json(out)
        if extracted:
            out = extracted

    if out.startswith("{") or out.startswith("["):
        try:
            parsed = json.loads(out)
            return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
        except json.JSONDecodeError:
            pass

    return out
