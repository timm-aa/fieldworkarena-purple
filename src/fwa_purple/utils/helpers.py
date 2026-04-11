import os
from pathlib import Path
from typing import Any

from google.adk.models.lite_llm import LiteLlm
import yaml


def get_litellm_model(llm_name: str = "openai", model_name: str | None = None) -> LiteLlm:
    """LiteLLM model for the purple agent.

    Uses ``OPENAI_MODEL`` (default ``gpt-5.4``) when ``model_name`` is omitted.
    Set e.g. ``OPENAI_MODEL=gpt-5.4-mini`` to switch models without code changes.
    """
    try:
        resolved_name = model_name or os.getenv("OPENAI_MODEL", "gpt-5.4")
        api_key = os.getenv("OPENAI_API_KEY", "")
        if llm_name == "openai":
            llm = "openai/" + resolved_name
            return LiteLlm(
                model=llm,
                api_key=api_key,
            )
        raise ValueError(f"Unsupported llm_name: {llm_name}")
    except Exception as e:
        raise RuntimeError(f"Failed to initialize LiteLlm: {e}") from e


_DEFAULT_TEST_PURPLE: dict[str, Any] = {
    "name": "test_purple",
    "description": "FieldWorkArena purple agent: documents, images, and video frames.",
    "instructions": (
        "Analyze text, PDFs, images, and timestamped video frames together with the task. "
        "If the task asks for JSON, reply with only valid JSON (no markdown fences or preamble). "
        "For a single number, output only that number. "
        "For extract/list/describe: match the question type—product lists vs wearing methods vs chart fields; "
        "include the document's lead sentence before checklists when present; summarize programs with named forms and retention when asked; "
        "full coverage in prose or numbered steps; document terms for names and numbers; one fact = minimal answer. "
        "No meta commentary. If data is insufficient, say so in the required format."
    ),
}


def load_yaml_config(config_name: str) -> dict[str, Any]:
    """Load configuration from YAML in package `prompts/` (falls back if file missing in wheel)."""
    config_path = Path(__file__).resolve().parent.parent / "prompts" / f"{config_name}.yaml"
    if config_path.exists():
        with open(config_path, encoding="utf-8") as file:
            config = yaml.safe_load(file)
        if not isinstance(config, dict):
            raise ValueError(f"Config file must contain a dictionary, got {type(config).__name__}")
        return config
    if config_name == "test_purple":
        return dict(_DEFAULT_TEST_PURPLE)
    raise FileNotFoundError(f"Config file not found: {config_path}")
