.PHONY: sync run run-browser-debug download-models lint test test-browser clean db-up db-down db-migrate example-mlx-gemma-2b example-mlx-gemma-4-26b example-mlx-qwen example-mlx-qwen-coder

BROWSER_HEADLESS ?= 0
BROWSER_SLOW_MO_MS ?= 0
RUN_PLAYWRIGHT_TESTS ?= 0

## Install / update dependencies
sync:
	uv sync

run:
	cd src && BROWSER_HEADLESS=$(BROWSER_HEADLESS) BROWSER_SLOW_MO_MS=$(BROWSER_SLOW_MO_MS) uv run python -m ui.textual_chat_app

run-browser-debug:
	cd src && BROWSER_HEADLESS=0 BROWSER_SLOW_MO_MS=750 uv run python -m ui.textual_chat_app

download-models:
	cd src && uv run python -m utils.download_model

example_gen_ask:
	cd src && uv run python -m app.agent_session "What is the size of mount Everest?"

example_gen_code:
	cd src && uv run python -m app.agent_session "write sort algorithm in python, no example, just the code"

example_gen_say_hello:
	cd src && uv run python -m app.agent_session "Generate audio that says 'Hello, World thanks for coming, this is an example'"

example-mlx-gemma-2b:
	cd src && uv run python -m examples.example_mlx_runner_gemma_2b

example-mlx-gemma-4-26b:
	cd src && uv run python -m examples.example_mlx_runner_gemma_4_26b

example-mlx-qwen:
	cd src && uv run python -m examples.example_mlx_runner_qwen

example-mlx-qwen-coder:
	cd src && uv run python -m examples.example_mlx_runner_qwen_coder

test:
	uv run pytest

test-browser:
	BROWSER_HEADLESS=$(BROWSER_HEADLESS) BROWSER_SLOW_MO_MS=$(BROWSER_SLOW_MO_MS) RUN_PLAYWRIGHT_TESTS=$(RUN_PLAYWRIGHT_TESTS) .venv/bin/pytest tests/test_browser_playwright.py -s

## Syntax-check all source files
lint:
	uv run python -m py_compile src/app/agent_session.py
	uv run python -m py_compile src/app/agent_factory.py
	uv run python -m py_compile src/agents/tools.py
	uv run python -m py_compile src/agents/definitions.py
	uv run python -m py_compile src/agents/prompt_loader.py
	uv run python -m py_compile src/ui/textual_chat_app.py
	uv run python -m py_compile src/ui/output_formatter.py
	uv run python -m py_compile src/utils/huggingface.py
	uv run python -m py_compile src/utils/download_model.py
	uv run python -m py_compile src/services/audio.py
	uv run python -m py_compile src/services/browser.py
	uv run python -m py_compile src/services/rag.py
	uv run python -m py_compile src/services/preferences.py
	uv run python -m py_compile src/models/models_factory.py
	uv run python -m py_compile src/models/port_mlx_chat_models.py

## Remove cached artifacts
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -f generated.wav

## Start Postgres
db-up:
	docker compose up -d

## Stop Postgres
db-down:
	docker compose down
