.PHONY: setup test lint results check

# A shell-level VIRTUAL_ENV (e.g. from pyenv) would make uv warn; the project uses .venv.
unexport VIRTUAL_ENV

setup:  ## Install the locked environment (Python 3.11 via uv)
	uv sync --frozen

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

results:  ## Regenerate RESULTS.md from results/*.json
	uv run python scripts/make_results.py

check: setup lint test  ## One command for a fresh clone: install, lint, test, scoreboard current
	uv run python scripts/make_results.py --check
