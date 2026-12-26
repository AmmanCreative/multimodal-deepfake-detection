.PHONY: help setup doctor format lint type test check data

help:  ## Show the available commands
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 12

setup:  ## Install everything, including PyTorch, and the Git hook
	uv sync --locked --extra ml --group data
	uv run --no-sync pre-commit install

doctor:  ## Check GPU, RAM, disk and tools
	uv run --no-sync mdd doctor

format:  ## Fix formatting and simple lint problems
	uv run --no-sync ruff check --fix .
	uv run --no-sync ruff format .

lint:  ## Check style without changing files
	uv run --no-sync ruff check .
	uv run --no-sync ruff format --check .

type:  ## Check type hints
	uv run --no-sync mypy

test:  ## Run the tests with coverage
	uv run --no-sync pytest --cov --cov-report=term-missing

check: lint type test  ## Run everything CI runs

data:  ## Run the data pipeline (only stages whose inputs changed)
	uv run --no-sync dvc repro
