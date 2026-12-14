# Single entry point for humans and agents. Every target runs through uv.
.PHONY: sync lint format test check

sync:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

test:
	uv run pytest

check: lint test
