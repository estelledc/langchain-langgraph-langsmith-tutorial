.PHONY: sync format lint typecheck test eval docs-check verify

sync:
	uv sync --frozen

format:
	uv run ruff format src tests scripts
	uv run ruff check --fix src tests scripts

lint:
	uv run ruff format --check src tests scripts
	uv run ruff check src tests scripts

typecheck:
	uv run mypy src/agent_lab

test:
	uv run pytest --cov=agent_lab --cov-report=term-missing --cov-fail-under=85

eval:
	uv run agent-lab eval --suite fast

docs-check:
	uv run python scripts/check_docs.py

verify:
	uv run agent-lab verify
