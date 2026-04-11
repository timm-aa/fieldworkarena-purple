# FieldWorkArena — purple-агент

A2A-сервер (**purple**) для бенчмарка [FieldWorkArena](https://github.com/ast-fri/FieldWorkArena-GreenAgent): принимает текст задачи и мультимодальные вложения (изображения, PDF, видео) от green-оценщика и возвращает ответы, по которым считается скор.

## Требования

- Python **3.11+**
- [uv](https://docs.astral.sh/uv/) (рекомендуется) или другой установщик по PEP 517
- **`OPENAI_API_KEY`** — обязателен для вызовов LiteLLM внутри purple-агента
- По желанию: **`OPENAI_MODEL`** — по умолчанию **`gpt-5.4`** (можно задать, например, `gpt-5.4-mini` или `gpt-4o`)

## Локальный запуск

```bash
cd fieldworkarena-purple
uv sync
export OPENAI_API_KEY=sk-...
# по желанию: export OPENAI_MODEL=gpt-5.4
uv run fwa-purple --host 127.0.0.1 --port 9019
```

Опционально: флаг `--card-url https://ваш-публичный-хост/` — чтобы в Agent Card был указан публичный URL (AgentBeats / туннели).

Удобно положить ключ в файл **`.env`** в корне проекта (файл в `.gitignore`, в репозиторий не коммитится) — `server.py` подхватывает его через `load_dotenv()`.

## Docker

```bash
docker build -t fwa-purple .
docker run --rm -p 9009:9009 \
  -e OPENAI_API_KEY=sk-... \
  -e OPENAI_MODEL=gpt-5.4 \
  fwa-purple --host 0.0.0.0 --port 9009
```

Контейнер по умолчанию слушает порт **9009**; можно переопределить через `-e PORT=...` и согласованный `-p`.

В зависимостях используется **`opencv-python-headless`**, чтобы в минимальном образе не требовалась системная библиотека `libGL` (иначе контейнер падает при `import cv2`).

## Локальный прогон задач (датасет + purple без Green)

Скрипт подтягивает **описания задач** из репозитория [FieldWorkArena-GreenAgent](https://github.com/ast-fri/FieldWorkArena-GreenAgent) (JSON в `benchmark/tasks/group2/`) и **файлы** из [Fujitsu/FieldWorkArena_Dataset](https://huggingface.co/datasets/Fujitsu/FieldWorkArena_Dataset) через `huggingface_hub`.

Требуется **`HF_TOKEN`** (или принятие условий на HF и `huggingface-cli login`) для gated-датасета. Альтернатива: распаковать датасет локально и передать **`--hf-data-root`** на корень с подпапками `data/movie`, `data/image`, `data/document`.

```bash
# Только препроцессинг (без вызова LLM): одна factory-задача
export HF_TOKEN=hf_...
uv run fwa-local-benchmark --target factory --limit 1 --dry-run

# Полный factory-набор (79 задач), ответы в JSONL
export OPENAI_API_KEY=sk-...
export HF_TOKEN=hf_...
uv run fwa-local-benchmark --target factory --output-jsonl /tmp/fwa_factory.jsonl

# Локальная копия датасета вместо HF (корень с папкой data/)
uv run fwa-local-benchmark --target factory --limit 1 --dry-run --hf-data-root /path/to/FieldWorkArena_Dataset
```

Кэш метаданных: `.cache/fwa_benchmark/` (список id из `all_task_ids.toml`, JSON задач).

## Проверка с FieldWorkArena-GreenAgent

1. Клонируйте [FieldWorkArena-GreenAgent](https://github.com/ast-fri/FieldWorkArena-GreenAgent) и настройте `HF_TOKEN` и доступ к датасету по их README.
2. Запустите этот purple-агент (например на `http://127.0.0.1:9019`).
3. В репозитории green отредактируйте `scenarios/fwa/scenario.toml`:

   ```toml
   [[participants]]
   role = "agent"
   endpoint = "http://127.0.0.1:9019"
   cmd = "..."  # используется, если green сам поднимает процесс; при ручном старте purple можно заглушку
   ```

4. Запустите оценку:

   ```bash
   uv run fwa-run scenarios/fwa/scenario.toml --show-logs
   ```

## AgentBeats (Quick Submit)

1. Запушьте репозиторий на GitHub и дайте workflow опубликовать образ в **`ghcr.io/<орг>/<репо>/...`** (или соберите и запушьте образ вручную).
2. Зарегистрируйте **purple**-агента на [agentbeats.dev/register-agent](https://agentbeats.dev/register-agent). В поле **Amber Manifest URL** укажите raw-ссылку на файл в репозитории, например:  
   `https://raw.githubusercontent.com/timm-aa/fieldworkarena-purple/main/amber-manifest.json5`  
   (ветка и имя файла должны совпадать с вашим репо.) Манифест описывает образ **`ghcr.io/timm-aa/fieldworkarena-purple:latest`**, порт **9009** и секрет **`openai_api_key`** → `OPENAI_API_KEY`.
3. На странице green-агента FieldWorkArena откройте **Quick Submit**:
   - Выберите своего **purple**-агента; имя роли должно оставаться **`agent`**.
   - В секретах green обычно нужны **`OPENAI_API_KEY`** (для автоматической оценки бенчмарка) и **`HF_TOKEN`** (токен Hugging Face с доступом к датасету FieldWorkArena — как в README green-репозитория).
   - **Config** в JSON задаёт прогон (например `{"target": "all"}`). Категории задач описаны в FieldWorkArena-GreenAgent; модель для **purple** здесь не задаётся — она берётся из **`OPENAI_MODEL`** и значений по умолчанию в этом проекте.
4. Если меняете модель по умолчанию или промпты, **пересоберите и запушьте** Docker-образ, чтобы AgentBeats поднял новую версию.

Дополнительно: [AgentBeats Tutorial](https://docs.agentbeats.dev/tutorial/) и заметки в `useful_links.md`.

## Структура проекта

- `amber-manifest.json5` — манифест Amber для регистрации на AgentBeats (Docker-образ, A2A, переменные окружения).
- `src/fwa_purple/server.py` — приложение A2A (Starlette) и Agent Card (навык `field_work_ai_agent`).
- `src/fwa_purple/executor.py` — мультимодальный A2A → Google ADK / LiteLLM.
- `src/fwa_purple/prompts/test_purple.yaml` — имя, описание и инструкции агента (можно править).

Если YAML нет в установленном wheel, используется встроенный запасной вариант из `utils/helpers.py`.
