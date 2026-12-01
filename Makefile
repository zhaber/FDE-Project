.PHONY: help install install-gcp install-eval lint format typecheck test eval-offline eval-live run-web run-cli tf-validate deploy-cloud-run deploy-agent-engine

help:
	@printf "Voyager Concierge — Available Make Targets:\n"
	@printf "  make install              Install runtime and dev dependencies via uv\n"
	@printf "  make install-gcp          Install runtime, dev, and GCP extras via uv\n"
	@printf "  make install-eval         Install runtime, dev, and ADK eval extras via uv\n"
	@printf "  make lint                 Run Ruff lint and format checks\n"
	@printf "  make format               Auto-format and auto-fix lint issues with Ruff\n"
	@printf "  make typecheck            Run strict Mypy static type checking\n"
	@printf "  make test                 Run the full pytest test suite\n"
	@printf "  make eval-offline         Run offline hermetic ADK evals & hygiene checks\n"
	@printf "  make eval-live            Run live ADK CLI golden and HITL evaluation suites\n"
	@printf "  make run-web              Launch the local ADK Web UI\n"
	@printf "  make run-cli              Launch the interactive ADK CLI\n"
	@printf "  make tf-validate          Check Terraform formatting and validate HCL\n"
	@printf "  make deploy-cloud-run     Deploy to Google Cloud Run via scripts/deploy.sh\n"
	@printf "  make deploy-agent-engine  Deploy to Vertex AI Agent Engine via scripts/deploy.sh\n"

install:
	uv sync --extra dev

install-gcp:
	uv sync --extra dev --extra gcp

install-eval:
	uv sync --extra dev --extra eval

lint:
	uv run ruff check . && uv run ruff format --check .

format:
	uv run ruff format . && uv run ruff check --fix .

typecheck:
	uv run mypy voyager_concierge

test:
	uv run pytest -v

eval-offline:
	uv run pytest -v tests/test_eval_and_hygiene.py

eval-live:
	uv run adk eval voyager_concierge evals/voyager_golden.evalset.json --config_file_path=evals/test_config.json
	uv run adk eval voyager_concierge evals/hitl_trajectory.evalset.json --config_file_path=evals/hitl_test_config.json

run-web:
	uv run adk web .

run-cli:
	uv run adk run voyager_concierge

tf-validate:
	terraform -chdir=infra/terraform fmt -check -recursive && terraform -chdir=infra/terraform init -backend=false && terraform -chdir=infra/terraform validate

deploy-cloud-run:
	./scripts/deploy.sh cloud_run

deploy-agent-engine:
	./scripts/deploy.sh agent_engine
