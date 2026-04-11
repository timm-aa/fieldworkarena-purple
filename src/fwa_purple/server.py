"""FieldWorkArena purple agent: A2A Starlette server."""

from __future__ import annotations

import argparse
import logging
import os
import sys

from dotenv import load_dotenv
import uvicorn

load_dotenv()

from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import AgentCapabilities, AgentCard, AgentSkill
from google.adk.agents import Agent
from google.genai.types import GenerateContentConfig

from fwa_purple.executor import PurpleExecutor
from fwa_purple.utils.helpers import get_litellm_model, load_yaml_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FieldWorkArena purple A2A server.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    default_port = int(os.environ.get("PORT", "9009"))
    parser.add_argument("--port", type=int, default=default_port, help="Bind port (default: $PORT or 9009)")
    parser.add_argument(
        "--card-url",
        type=str,
        default=None,
        help="Public base URL for Agent Card (e.g. https://your-host/)",
    )
    args = parser.parse_args()

    agent_config = load_yaml_config("test_purple")
    model = get_litellm_model()
    logger.info(
        "Using OpenAI model: %s (override with OPENAI_MODEL)",
        os.getenv("OPENAI_MODEL", "gpt-5.4"),
    )

    _gen_kw: dict = {"max_output_tokens": 8192}
    if os.environ.get("OPENAI_TEMPERATURE", "").strip() != "":
        _gen_kw["temperature"] = float(os.environ["OPENAI_TEMPERATURE"])
    root_agent = Agent(
        name=agent_config["name"],
        model=model,
        description=agent_config["description"],
        instruction=agent_config["instructions"],
        tools=[],
        generate_content_config=GenerateContentConfig(**_gen_kw),
    )

    skill = AgentSkill(
        id="field_work_ai_agent",
        name=root_agent.name,
        description=root_agent.description,
        tags=["field_work"],
        examples=[
            "Please check the PPE compliance status from the site images.",
        ],
    )

    base_url = args.card_url or f"http://{args.host}:{args.port}/"
    agent_card = AgentCard(
        name=root_agent.name,
        description=root_agent.description,
        url=base_url,
        version="1.0.0",
        default_input_modes=["text", "text/plain", "application/pdf", "image/jpeg", "video/mp4"],
        default_output_modes=["text", "text/plain"],
        capabilities=AgentCapabilities(streaming=True),
        skills=[skill],
    )
    request_handler = DefaultRequestHandler(
        agent_executor=PurpleExecutor(agent=root_agent),
        task_store=InMemoryTaskStore(),
    )

    server = A2AStarletteApplication(agent_card=agent_card, http_handler=request_handler)

    logger.info("Starting FieldWorkArena purple A2A server on %s:%s", args.host, args.port)
    uvicorn.run(server.build(), host=args.host, port=args.port)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
