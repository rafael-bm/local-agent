# Repository Guidelines

## Project Structure & Module Organization
- `main.py`: local entry point that builds a LangChain prompt pipeline and invokes the MLX-backed model.
- `adapter_mlx.py`: custom `MLXLLM` adapter implementation and generation helpers.
- `pyproject.toml`: project metadata and Python dependencies.
- `uv.lock`: locked dependency graph for reproducible installs.
- `__pycache__/` and `.venv/`: local runtime artifacts; do not edit manually.

## Build, Test, and Development Commands
- `uv sync`: create/update the virtual environment from `pyproject.toml` and `uv.lock`.
- `uv run python main.py`: run the local demo pipeline.
- `uv run python -m py_compile main.py adapter_mlx.py`: quick syntax validation.
- `uv lock`: regenerate lockfile after dependency changes.

## Coding Style & Naming Conventions
- Target Python `>=3.13` and keep code compatible with the versions in `pyproject.toml`.
- Follow PEP 8: 4-space indentation, `snake_case` for functions/variables, `PascalCase` for classes.
- Keep adapter logic isolated in `adapter_mlx.py`; keep orchestration and examples in `main.py`.
- Prefer explicit type hints (for example `Optional[List[str]]`, `Dict[str, Any]`) in public methods.

## Testing Guidelines
- A formal test suite is not present yet; add tests under `tests/` using `pytest`.
- Name test files `test_*.py` and test functions `test_<behavior>()`.
- For model-facing code, prioritize deterministic unit tests for helper logic (for example stop-token trimming) and mock external model calls.
- Run tests with `uv run pytest` once tests are added.

## Commit & Pull Request Guidelines
- This repository currently has no commit history; adopt Conventional Commits from the start (for example `feat: add streaming MLX adapter`).
- Keep commits focused and atomic; include code + related docs/tests together.
- PRs should include: purpose summary, key changes, test evidence (commands/output), and any model/runtime caveats.
- Link related issues when available and include sample output when behavior changes are user-visible.

## Security & Configuration Tips
- Treat model names and future API keys as configuration inputs; avoid hardcoding secrets.
- Keep large local model artifacts and virtual environment files out of version control.
