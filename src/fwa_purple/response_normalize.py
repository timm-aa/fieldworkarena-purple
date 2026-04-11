"""Normalize model text before returning to the benchmark."""

from __future__ import annotations

import json
import re
from typing import Literal

OutputMode = Literal["json", "number", "text"]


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


def _strip_common_prefixes(text: str) -> str:
    out = text.strip()
    patterns = (
        r"^(?:answer|final answer|result|output)\s*:\s*",
        r"^(?:the answer is|it is)\s+",
    )
    changed = True
    while changed:
        changed = False
        for pattern in patterns:
            updated = re.sub(pattern, "", out, flags=re.IGNORECASE)
            if updated != out:
                out = updated.strip()
                changed = True
    return out


def infer_output_mode(task_text: str) -> OutputMode:
    """Infer the most likely benchmark output mode from the task text."""
    lowered = task_text.lower()
    if "json" in lowered:
        return "json"
    if re.search(r"\b(valid )?(json object|json array|object|array)\b", lowered):
        return "json"
    if re.search(r"\breturn only (the )?(number|numeric answer)\b", lowered):
        return "number"
    if re.search(r"\banswer with only (the )?number\b", lowered):
        return "number"
    if re.search(r"\bsingle number\b", lowered):
        return "number"
    if re.search(r"\bnumeric(?:al)? answer\b", lowered):
        return "number"
    if re.search(r"\bhow many\b", lowered) and "json" not in lowered:
        return "number"
    if re.search(r"\bcount\b", lowered) and "json" not in lowered:
        return "number"
    if re.search(r"\btotal number\b", lowered):
        return "number"
    return "text"


def normalize_json_answer(text: str) -> str:
    """Strip markdown fences or preamble; avoid rewriting JSON the model already got right."""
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


def normalize_number_answer(text: str) -> str:
    """Return a single numeric literal when the task expects one."""
    if not text:
        return text
    out = _strip_common_prefixes(text)
    out = out.strip().strip("`").strip()
    out = out.replace(",", "")
    match = re.search(r"[-+]?\d+(?:\.\d+)?", out)
    return match.group(0) if match else out.strip()


def normalize_text_answer(text: str) -> str:
    """Trim short-answer noise for fuzzy-style tasks."""
    if not text:
        return text
    out = _strip_common_prefixes(text)
    out = out.strip()
    if "\n" in out:
        lines = [line.strip() for line in out.splitlines() if line.strip()]
        if lines:
            out = lines[0]
    out = out.strip().strip("`").strip()
    if len(out.split()) <= 5:
        out = out.strip("\"' ")
        out = re.sub(r"[.。]\s*$", "", out)
    return out.strip()


def normalize_for_mode(text: str, output_mode: OutputMode) -> str:
    if output_mode == "json":
        return normalize_json_answer(text)
    if output_mode == "number":
        return normalize_number_answer(text)
    return normalize_text_answer(text)


def needs_repair(text: str, output_mode: OutputMode) -> bool:
    """Return whether a lightweight repair pass is worth attempting."""
    cleaned = text.strip()
    if not cleaned:
        return True
    if output_mode == "json":
        try:
            json.loads(cleaned)
            return False
        except json.JSONDecodeError:
            return True
    if output_mode == "number":
        return re.fullmatch(r"[-+]?\d+(?:\.\d+)?", cleaned) is None
    return False
