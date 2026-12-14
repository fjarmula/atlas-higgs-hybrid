# Single entry point for humans and agents. Every target runs through uv.
.PHONY: sync lint format test check data eda baseline expert hybrid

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

# Pipeline stages. Each reads configs/default.toml and writes to data/ and results/.
data:
	uv run atlas data

eda:
	uv run atlas eda

baseline:
	uv run atlas baseline

expert:
	uv run atlas expert

hybrid:
	uv run atlas hybrid
