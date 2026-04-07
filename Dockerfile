# FieldWorkArena purple agent — A2A server (Python 3.13 + uv)
FROM ghcr.io/astral-sh/uv:python3.13-bookworm

RUN useradd -m -u 1000 agent
USER agent
WORKDIR /home/agent

COPY --chown=agent:agent pyproject.toml README.md ./
COPY --chown=agent:agent src src

RUN uv sync

ENV PATH="/home/agent/.venv/bin:$PATH"

ENTRYPOINT ["uv", "run", "fwa-purple"]
CMD ["--host", "0.0.0.0"]
EXPOSE 9009
