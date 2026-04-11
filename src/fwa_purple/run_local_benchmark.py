"""Run FieldWorkArena tasks locally: dataset files + same purple pipeline as the A2A server.

Examples::

    uv run fwa-local-benchmark --target factory --limit 1 --dry-run
    uv run fwa-local-benchmark --target factory --output-jsonl /tmp/out.jsonl --approx-score
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import TextPart
from google.adk.agents import Agent
from google.genai import types
from google.genai.types import GenerateContentConfig

from fwa_purple.benchmark_local import (
    build_message_parts,
    download_hf_asset,
    get_hf_token,
    load_target_task_ids,
    load_task,
)
from fwa_purple.executor import PurpleExecutor, convert_a2a_parts_to_agent_input
from fwa_purple.local_eval import approximate_local_metrics
from fwa_purple.utils.helpers import get_litellm_model, load_yaml_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("fwa_local_benchmark")


def _project_root() -> Path:
    p = Path(__file__).resolve()
    for parent in p.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError("Could not locate project root (pyproject.toml)")


CACHE_DIR = _project_root() / ".cache" / "fwa_benchmark"


class _CapturingTaskUpdater(TaskUpdater):
    """Collects final text artifact without requiring a running A2A server."""

    def __init__(self) -> None:
        super().__init__(EventQueue(), task_id="local", context_id="local")
        self.response_text = ""

    async def add_artifact(self, parts, **kwargs):  # noqa: ANN001, ANN003
        for p in parts:
            root = p.root
            if isinstance(root, TextPart) and root.text:
                self.response_text += root.text

    async def complete(self, message=None):  # noqa: ANN001
        return


def _summarize_agent_input(parts: list) -> dict:
    text_chars = 0
    images = 0
    other = 0
    for p in parts:
        if getattr(p, "text", None):
            text_chars += len(p.text or "")
        elif getattr(p, "inline_data", None) and p.inline_data:
            mime = (p.inline_data.mime_type or "").lower()
            if mime.startswith("image/"):
                images += 1
            else:
                other += 1
        else:
            other += 1
    return {
        "parts": len(parts),
        "text_chars": text_chars,
        "inline_images": images,
        "other_parts": other,
    }


async def _run_one(
    executor: PurpleExecutor,
    parts: list,
    dry_run: bool,
) -> str:
    if dry_run:
        agent_parts = convert_a2a_parts_to_agent_input(parts)
        summary = _summarize_agent_input(agent_parts)
        logger.info("Dry-run pipeline summary: %s", summary)
        return ""

    updater = _CapturingTaskUpdater()
    await executor._process_request(  # noqa: SLF001
        types.UserContent(parts=convert_a2a_parts_to_agent_input(parts)),
        session_id="local-session",
        task_updater=updater,
    )
    return updater.response_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Local FieldWorkArena purple benchmark runner.")
    parser.add_argument("--target", choices=("factory", "warehouse", "retail", "all"), default="factory")
    parser.add_argument(
        "--task-id",
        type=str,
        default=None,
        help="Single full id, e.g. fieldworkarena.1.1.0024 (overrides --target)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max tasks to run")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only download data and summarize executor preprocessing; no LLM calls",
    )
    parser.add_argument(
        "--output-jsonl",
        type=str,
        default=None,
        help="Append one JSON line per task",
    )
    parser.add_argument(
        "--approx-score",
        action="store_true",
        help="Add approx_score and approx_token_f1 (offline; not official metrics)",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="Hugging Face token (default: HF_TOKEN or HUGGING_FACE_HUB_TOKEN)",
    )
    parser.add_argument(
        "--hf-data-root",
        type=str,
        default=None,
        help="Local dataset root with data/movie, data/image, data/document",
    )
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    token = args.hf_token or get_hf_token()
    data_root = Path(args.hf_data_root).resolve() if args.hf_data_root else None
    if not token and data_root is None:
        logger.warning("No HF_TOKEN and no --hf-data-root: gated HF downloads may return 401.")

    if args.task_id:
        task_ids = [args.task_id.strip()]
    else:
        task_ids = load_target_task_ids(args.target, cache_dir=CACHE_DIR / "toml")
    if args.limit is not None:
        task_ids = task_ids[: args.limit]

    if not args.dry_run and not os.environ.get("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY is required unless --dry-run.")
        sys.exit(1)

    agent_config = load_yaml_config("test_purple")
    # Default temperature 0 for reproducible numbers/JSON; override with OPENAI_TEMPERATURE.
    _t_raw = os.environ.get("OPENAI_TEMPERATURE")
    _gen_kw: dict = {"max_output_tokens": 8192}
    if _t_raw is not None and _t_raw.strip() != "":
        _gen_kw["temperature"] = float(_t_raw)
    else:
        _gen_kw["temperature"] = 0.0
    root_agent = Agent(
        name=agent_config["name"],
        model=get_litellm_model(),
        description=agent_config["description"],
        instruction=agent_config["instructions"],
        tools=[],
        generate_content_config=GenerateContentConfig(**_gen_kw),
    )
    executor = PurpleExecutor(agent=root_agent)

    results: list[dict] = []
    for i, full_id in enumerate(task_ids, 1):
        logger.info("[%s/%s] Loading %s", i, len(task_ids), full_id)
        try:
            task = load_task(full_id, cache_dir=CACHE_DIR / "json")
        except Exception as e:
            logger.exception("Failed to load task definition: %s", e)
            results.append({"task_id": full_id, "error": str(e)})
            continue

        file_bytes: dict[str, bytes] = {}
        download_failed = False
        for fname in task.row.get("input_data") or []:
            try:
                file_bytes[fname] = download_hf_asset(
                    fname,
                    token=token,
                    data_root=data_root,
                )
            except Exception as e:
                logger.error("HF download failed for %s: %s", fname, e)
                results.append({"task_id": full_id, "error": f"download:{fname}:{e}"})
                download_failed = True
                break
        if download_failed:
            continue

        parts = build_message_parts(task, file_bytes)
        try:
            answer = asyncio.run(_run_one(executor, parts, dry_run=args.dry_run))
        except Exception as e:
            logger.exception("Agent run failed: %s", e)
            results.append({"task_id": full_id, "error": str(e)})
            continue

        row = {
            "task_id": full_id,
            "short_id": task.short_id,
            "eval_func": task.row.get("eval_func"),
            "ground_truth": task.ground_truth,
            "model_answer": answer if not args.dry_run else None,
            "dry_run": args.dry_run,
        }
        if args.approx_score and not args.dry_run and answer is not None:
            row.update(
                approximate_local_metrics(
                    task.row.get("eval_func"),
                    answer,
                    task.ground_truth or "",
                )
            )
        results.append(row)
        if not args.dry_run:
            logger.info(
                "Answer (first 200 chars): %s",
                (answer[:200] + "…") if len(answer) > 200 else answer,
            )

        if args.output_jsonl:
            out_path = Path(args.output_jsonl)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({"total": len(task_ids), "completed": len(results), "results": results}, indent=2))


if __name__ == "__main__":
    main()
