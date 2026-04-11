"""Load FieldWorkArena benchmark tasks (GreenAgent JSON + HF dataset files) for local runs."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import tomllib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from a2a.types import FilePart, FileWithBytes, Part, TextPart

logger = logging.getLogger(__name__)

GREEN_AGENT_BENCHMARK_BASE = (
    "https://raw.githubusercontent.com/ast-fri/FieldWorkArena-GreenAgent/main/benchmark"
)
TASK_IDS_TOML_URL = f"{GREEN_AGENT_BENCHMARK_BASE}/all_task_ids.toml"
TASK_JSON_URL = f"{GREEN_AGENT_BENCHMARK_BASE}/tasks/group2/{{name}}.json"

HF_DATASET_REPO = "Fujitsu/FieldWorkArena_Dataset"


@dataclass
class LoadedTask:
    """One benchmark task row plus resolved metadata."""

    full_id: str
    short_id: str
    task_file: str
    row: dict[str, Any]
    question: str
    ground_truth: str


def _http_get_text(url: str, cache_dir: Path | None = None) -> str:
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", url.split("/")[-1])
        cache_path = cache_dir / safe
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8")
    req = urllib.request.Request(url, headers={"User-Agent": "fwa-purple-local-benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        text = resp.read().decode("utf-8")
    if cache_dir:
        cache_path.write_text(text, encoding="utf-8")
    return text


def load_target_task_ids(target: str, cache_dir: Path | None = None) -> list[str]:
    """Return full ids like ``fieldworkarena.1.1.0024`` for ``factory`` / ``warehouse`` / ``retail`` / ``all``."""
    raw = _http_get_text(TASK_IDS_TOML_URL, cache_dir=cache_dir)
    data = tomllib.loads(raw)
    if target == "all":
        out: list[str] = []
        for key in ("factory", "warehouse", "retail", "custom"):
            out.extend(data.get(key, []))
        return sorted(set(out))
    if target not in data:
        raise ValueError(f"Unknown target {target!r}. Expected one of: {sorted(data.keys())}, all")
    return list(data[target])


def _short_id(full_id: str) -> str:
    prefix = "fieldworkarena."
    if not full_id.startswith(prefix):
        raise ValueError(f"Unexpected task id format: {full_id!r}")
    return full_id[len(prefix) :]


def _task_json_filename(short_id: str) -> str:
    """e.g. ``4.2.0001`` -> ``Tasks_4.2``."""
    parts = short_id.split(".")
    if len(parts) != 3:
        raise ValueError(f"Bad short id: {short_id!r}")
    return f"Tasks_{parts[0]}.{parts[1]}"


def _load_tasks_json(name: str, cache_dir: Path | None = None) -> list[dict[str, Any]]:
    url = TASK_JSON_URL.format(name=name)
    text = _http_get_text(url, cache_dir=cache_dir)
    return json.loads(text)


def _find_task_row(tasks: list[dict[str, Any]], short_id: str) -> dict[str, Any]:
    for row in tasks:
        if row.get("id") == short_id:
            return row
    raise KeyError(f"Task id {short_id!r} not found in task file")


def _conversation_q_a(row: dict[str, Any]) -> tuple[str, str]:
    conv = row.get("conversations") or []
    question = ""
    ground = ""
    for turn in conv:
        if turn.get("from") == "human":
            question = str(turn.get("value") or "")
        elif turn.get("from") == "gpt":
            ground = str(turn.get("value") or "")
    return question, ground


def hf_relative_path(filename: str) -> str:
    """Map a dataset filename to path inside the HF dataset repo."""
    lower = filename.lower()
    if lower.endswith(".mp4"):
        return f"data/movie/{filename}"
    if lower.endswith((".jpg", ".jpeg", ".png", ".gif", ".webp")):
        return f"data/image/{filename}"
    if lower.endswith(".pdf"):
        return f"data/document/{filename}"
    if lower.endswith(".txt"):
        return f"data/document/{filename}"
    return f"data/document/{filename}"


def try_read_local_dataset_file(data_root: Path, filename: str) -> bytes | None:
    """If ``data_root`` contains ``data/movie`` / ``data/document`` / ``data/image``, read bytes."""
    rel = hf_relative_path(filename)
    path = data_root / rel
    if path.is_file():
        return path.read_bytes()
    return None


def download_hf_asset(
    filename: str,
    token: str | None = None,
    local_dir: Path | None = None,
    data_root: Path | None = None,
) -> bytes:
    """Download one file from the gated HF dataset repo (or read from a local checkout)."""
    if data_root is not None:
        local = try_read_local_dataset_file(data_root, filename)
        if local is not None:
            return local
    from huggingface_hub import hf_hub_download

    rel = hf_relative_path(filename)
    kwargs: dict[str, Any] = {
        "repo_id": HF_DATASET_REPO,
        "repo_type": "dataset",
        "filename": rel,
        "token": token,
    }
    if local_dir is not None:
        kwargs["local_dir"] = str(local_dir)
    path = hf_hub_download(**kwargs)
    return Path(path).read_bytes()


def load_task(full_id: str, cache_dir: Path | None = None) -> LoadedTask:
    """Load task definition from GreenAgent benchmark JSON."""
    short = _short_id(full_id)
    tname = _task_json_filename(short)
    tasks = _load_tasks_json(tname, cache_dir=cache_dir)
    row = _find_task_row(tasks, short)
    question, ground = _conversation_q_a(row)
    return LoadedTask(
        full_id=full_id,
        short_id=short,
        task_file=f"{tname}.json",
        row=row,
        question=question,
        ground_truth=ground,
    )


def build_message_parts(task: LoadedTask, file_bytes: dict[str, bytes]) -> list[Part]:
    """Build A2A ``Part`` list: text first, then each attachment (green order)."""
    parts: list[Part] = [Part(root=TextPart(text=task.question))]
    for name in task.row.get("input_data") or []:
        data = file_bytes[name]
        mime = _mime_for_filename(name)
        # A2A ``FileWithBytes.bytes`` is a base64-encoded string, not raw bytes.
        b64 = base64.b64encode(data).decode("ascii")
        parts.append(
            Part(
                root=FilePart(
                    file=FileWithBytes(name=name, mime_type=mime, bytes=b64),
                )
            )
        )
    return parts


def _mime_for_filename(name: str) -> str:
    lower = name.lower()
    if lower.endswith(".mp4"):
        return "video/mp4"
    if lower.endswith(".pdf"):
        return "application/pdf"
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lower.endswith(".txt"):
        return "text/plain"
    return "application/octet-stream"


def get_hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
