"""Validation tests for Terraform IaC, Dockerfile, deploy script, and GitHub Actions CI."""

from __future__ import annotations

import os
import re
import stat
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

from voyager_concierge.config import VoyagerSettings

REPO_ROOT = Path(__file__).resolve().parent.parent
TERRAFORM_DIR = REPO_ROOT / "infra" / "terraform"
MAIN_TF = TERRAFORM_DIR / "main.tf"
VARIABLES_TF = TERRAFORM_DIR / "variables.tf"
OUTPUTS_TF = TERRAFORM_DIR / "outputs.tf"
TFVARS_EXAMPLE = TERRAFORM_DIR / "terraform.tfvars.example"
DOCKERFILE = REPO_ROOT / "Dockerfile"
DEPLOY_SCRIPT = REPO_ROOT / "scripts" / "deploy.sh"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
PYPROJECT_TOML = REPO_ROOT / "pyproject.toml"
GITIGNORE = REPO_ROOT / ".gitignore"
UV_LOCK = REPO_ROOT / "uv.lock"
AGENT_REQUIREMENTS_TXT = REPO_ROOT / "voyager_concierge" / "requirements.txt"


def _read_text(path: Path) -> str:
    assert path.is_file(), f"Expected file to exist: {path}"
    return path.read_text(encoding="utf-8")


def _all_tf_text() -> str:
    return "\n".join(_read_text(p) for p in (MAIN_TF, VARIABLES_TF, OUTPUTS_TF))


def _extract_blocks_by_pattern(content: str, pattern: re.Pattern[str]) -> list[str]:
    """Extract HCL blocks matching ``pattern`` using brace depth tracking."""
    blocks: list[str] = []
    for match in pattern.finditer(content):
        start = match.start()
        brace_depth = 0
        in_string = False
        escaped = False
        idx = match.end() - 1
        while idx < len(content):
            char = content[idx]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            else:
                if char == '"':
                    in_string = True
                elif char == "{":
                    brace_depth += 1
                elif char == "}":
                    brace_depth -= 1
                    if brace_depth == 0:
                        blocks.append(content[start : idx + 1])
                        break
            idx += 1
    return blocks


def _extract_nested_hcl_blocks(content: str, block_header_pattern: str) -> list[str]:
    """Extract HCL blocks matching regex ``block_header_pattern`` using brace depth tracking."""
    pattern = re.compile(rf"(?m)^\s*{block_header_pattern}[^{{]*\{{")
    return _extract_blocks_by_pattern(content, pattern)


def _extract_hcl_blocks(content: str, header_prefix: str) -> list[str]:
    """Extract top-level HCL blocks matching ``header_prefix`` using brace depth tracking."""
    pattern = re.compile(rf"(?m)^{re.escape(header_prefix)}(?=\s)[^{{]*\{{")
    return _extract_blocks_by_pattern(content, pattern)


def _known_settings_env_vars() -> set[str]:
    """Return all environment variable names recognized by :class:`VoyagerSettings` and ADK/GCP."""
    env_vars: set[str] = {
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
        "PORT",
    }
    prefix = str(VoyagerSettings.model_config.get("env_prefix", ""))
    for field_name, field_info in VoyagerSettings.model_fields.items():
        env_vars.add(f"{prefix}{field_name}".upper())
        alias = field_info.validation_alias
        if alias is not None and hasattr(alias, "choices"):
            for choice in alias.choices:
                if isinstance(choice, str):
                    env_vars.add(choice)
    return env_vars


def _load_pyproject() -> dict[str, Any]:
    """Load and parse ``pyproject.toml`` as a dictionary."""
    raw = _read_text(PYPROJECT_TOML)
    parsed = tomllib.loads(raw)
    assert isinstance(parsed, dict), "pyproject.toml must parse to a TOML table."
    return parsed


class TestPackagingAndDependencies:
    """Verify lockfile hygiene, optional extras, and ADK agent requirements.txt parity."""

    def test_uv_lock_is_gitignored_and_public_only_if_present(self) -> None:
        gitignore_entries = {
            line.strip()
            for line in _read_text(GITIGNORE).splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        assert "uv.lock" in gitignore_entries, (
            ".gitignore must ignore uv.lock so local mirror/proxy URLs are never committed."
        )

        if UV_LOCK.exists():
            lock_text = UV_LOCK.read_text(encoding="utf-8", errors="ignore")
            urls = re.findall(r'https?://[^\s"\']+', lock_text)
            non_public_urls = [
                url
                for url in urls
                if not url.startswith(
                    (
                        "https://pypi.org/",
                        "https://files.pythonhosted.org/",
                    )
                )
            ]
            assert non_public_urls == [], (
                "uv.lock must be absent or reference strictly public PyPI URLs; "
                f"found {len(non_public_urls)} non-public URL(s)."
            )

    def test_pyproject_declares_eval_extra(self) -> None:
        pyproject = _load_pyproject()
        optional_deps = pyproject.get("project", {}).get("optional-dependencies", {})
        assert isinstance(optional_deps, dict)
        eval_deps = optional_deps.get("eval")
        assert isinstance(eval_deps, list) and eval_deps, (
            "pyproject.toml must declare an [eval] optional dependency extra."
        )
        assert "google-adk[eval]>=1.15.0,<3.0.0" in eval_deps, (
            "pyproject.toml [eval] extra must include google-adk[eval]>=1.15.0,<3.0.0."
        )

    def test_agent_requirements_txt_synced_with_pyproject_runtime_and_gcp_deps(self) -> None:
        pyproject = _load_pyproject()
        project = pyproject.get("project", {})
        runtime_deps = list(project.get("dependencies", []))
        gcp_deps = list(project.get("optional-dependencies", {}).get("gcp", []))
        expected_deps = runtime_deps + gcp_deps
        assert expected_deps, "Expected runtime and [gcp] dependencies in pyproject.toml."

        req_lines = [
            line.strip()
            for line in _read_text(AGENT_REQUIREMENTS_TXT).splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        missing = [dep for dep in expected_deps if dep not in req_lines]
        assert missing == [], (
            f"voyager_concierge/requirements.txt is missing dependencies from pyproject.toml: "
            f"{missing}"
        )


class TestTerraformIaC:
    """Verify Terraform IaC structure, least-privilege IAM, and privacy-safe Cloud Run config."""

    def test_required_terraform_files_exist(self) -> None:
        for path in (MAIN_TF, VARIABLES_TF, OUTPUTS_TF, TFVARS_EXAMPLE):
            assert path.is_file(), f"Missing required Terraform file: {path}"
            assert path.read_text(encoding="utf-8").strip(), f"Terraform file is empty: {path}"

    def test_terraform_version_and_google_provider_constraints(self) -> None:
        tf_text = _all_tf_text()
        assert re.search(r'required_version\s*=\s*">= 1\.5\.0"', tf_text), (
            'Terraform must declare required_version = ">= 1.5.0".'
        )
        assert re.search(r'source\s*=\s*"hashicorp/google"', tf_text), (
            "Terraform must declare the hashicorp/google provider."
        )
        assert re.search(r'version\s*=\s*"(?:>= 5\.0|~> 6\.0)[^"]*"', tf_text), (
            "Terraform google provider must pin >= 5.0 or ~> 6.0."
        )

    def test_required_gcp_apis_and_conditional_dlp_enabled(self) -> None:
        main_tf = _read_text(MAIN_TF)
        required_apis_match = re.search(r"required_apis\s*=\s*toset\(\[([\s\S]*?)\]\)", main_tf)
        assert required_apis_match is not None, (
            "Expected local.required_apis = toset([...]) in main.tf."
        )
        required_apis_block = required_apis_match.group(1)

        required_apis = (
            "aiplatform.googleapis.com",
            "run.googleapis.com",
            "artifactregistry.googleapis.com",
            "secretmanager.googleapis.com",
            "logging.googleapis.com",
            "cloudtrace.googleapis.com",
            "iam.googleapis.com",
            "cloudresourcemanager.googleapis.com",
        )
        for api in required_apis:
            assert f'"{api}"' in required_apis_block, (
                f"Required GCP API missing from local.required_apis in main.tf: {api}"
            )

        service_blocks = _extract_hcl_blocks(main_tf, 'resource "google_project_service"')
        assert service_blocks, "Expected google_project_service resources in main.tf."

        dlp_blocks = [b for b in service_blocks if '"dlp.googleapis.com"' in b]
        assert len(dlp_blocks) == 1, "Expected a dedicated google_project_service for Cloud DLP."
        assert "var.enable_cloud_dlp" in dlp_blocks[0], (
            "Cloud DLP API enablement must be gated on var.enable_cloud_dlp."
        )

    def test_least_privilege_service_account_and_iam_bindings(self) -> None:
        tf_text = _all_tf_text()
        main_tf = _read_text(MAIN_TF)

        # Explicitly forbid over-broad legacy primitive roles everywhere in IaC.
        assert "roles/owner" not in tf_text, "roles/owner is strictly forbidden in IaC."
        assert "roles/editor" not in tf_text, "roles/editor is strictly forbidden in IaC."

        sa_blocks = _extract_hcl_blocks(main_tf, 'resource "google_service_account"')
        assert sa_blocks, "Expected a dedicated least-privilege google_service_account resource."
        assert re.search(
            r"depends_on\s*=\s*\[[^\]]*google_project_service\.required[^\]]*\]",
            sa_blocks[0],
        ), (
            "google_service_account.runtime must declare depends_on = "
            "[google_project_service.required] so IAM API enablement completes first."
        )

        for role in (
            "roles/aiplatform.user",
            "roles/logging.logWriter",
            "roles/cloudtrace.agent",
        ):
            assert f'"{role}"' in main_tf, f"Missing expected narrow IAM role: {role}"

        project_iam_blocks = _extract_hcl_blocks(main_tf, 'resource "google_project_iam_member"')
        project_iam_bindings = _extract_hcl_blocks(main_tf, 'resource "google_project_iam_binding"')
        all_project_iam = "\n".join(project_iam_blocks + project_iam_bindings)
        assert "roles/secretmanager.secretAccessor" not in all_project_iam, (
            "roles/secretmanager.secretAccessor MUST NOT be granted project-wide."
        )

        dlp_iam_blocks = [b for b in project_iam_blocks if '"roles/dlp.user"' in b]
        assert len(dlp_iam_blocks) == 1, "Expected optional roles/dlp.user IAM binding."
        assert "var.enable_cloud_dlp" in dlp_iam_blocks[0], (
            "roles/dlp.user IAM binding must be gated on var.enable_cloud_dlp."
        )

        secret_iam_blocks = _extract_hcl_blocks(
            main_tf, 'resource "google_secret_manager_secret_iam_member"'
        )
        assert secret_iam_blocks, (
            "Expected resource-scoped google_secret_manager_secret_iam_member binding."
        )
        assert any('"roles/secretmanager.secretAccessor"' in b for b in secret_iam_blocks), (
            "google_secret_manager_secret_iam_member must grant roles/secretmanager.secretAccessor."
        )

    def test_artifact_registry_and_hardened_staging_bucket(self) -> None:
        main_tf = _read_text(MAIN_TF)

        ar_blocks = _extract_hcl_blocks(main_tf, 'resource "google_artifact_registry_repository"')
        assert ar_blocks, "Expected google_artifact_registry_repository resource."
        assert re.search(r'format\s*=\s*"DOCKER"', ar_blocks[0]), (
            "Artifact Registry repository must use DOCKER format."
        )

        bucket_blocks = _extract_hcl_blocks(main_tf, 'resource "google_storage_bucket"')
        assert bucket_blocks, "Expected GCS staging bucket for Vertex AI Agent Engine."
        bucket_block = bucket_blocks[0]
        assert re.search(r"uniform_bucket_level_access\s*=\s*true", bucket_block), (
            "Staging bucket must enforce uniform_bucket_level_access = true."
        )
        assert re.search(r'public_access_prevention\s*=\s*"enforced"', bucket_block), (
            'Staging bucket must enforce public_access_prevention = "enforced".'
        )

        lifecycle_blocks = _extract_nested_hcl_blocks(bucket_block, r"lifecycle_rule\b")
        assert len(lifecycle_blocks) >= 2, (
            "Staging bucket with versioning enabled must declare lifecycle rules for both "
            "live objects and archived/noncurrent versions."
        )
        archived_rules = [
            block
            for block in lifecycle_blocks
            if re.search(r"days_since_noncurrent_time\s*=\s*7\b", block)
            and re.search(r'with_state\s*=\s*"ARCHIVED"', block)
            and re.search(r'type\s*=\s*"Delete"', block)
        ]
        assert archived_rules, (
            "Staging bucket must include a lifecycle_rule deleting ARCHIVED noncurrent "
            "versions after days_since_noncurrent_time = 7."
        )

    def test_secret_manager_container_has_zero_hardcoded_secret_data(self) -> None:
        tf_text = _all_tf_text()
        main_tf = _read_text(MAIN_TF)

        secret_blocks = _extract_hcl_blocks(main_tf, 'resource "google_secret_manager_secret"')
        assert secret_blocks, "Expected google_secret_manager_secret container resource."
        assert "google_secret_manager_secret_version" not in tf_text, (
            "Never provision secret payload versions inside Terraform code/state."
        )
        assert "secret_data" not in tf_text, (
            "Terraform files must contain zero hardcoded secret_data attributes."
        )

    def test_cloud_run_v2_service_configuration_and_env_parity(self) -> None:
        main_tf = _read_text(MAIN_TF)

        run_blocks = _extract_hcl_blocks(main_tf, 'resource "google_cloud_run_v2_service"')
        assert run_blocks, "Expected google_cloud_run_v2_service resource."
        run_block = run_blocks[0]

        assert "google_service_account.runtime.email" in run_block, (
            "Cloud Run service must run under the dedicated runtime service account."
        )
        dynamic_env_blocks = _extract_nested_hcl_blocks(run_block, r'dynamic\s+"env"')
        assert dynamic_env_blocks, (
            'Cloud Run service must gate GOOGLE_API_KEY secret_key_ref inside dynamic "env".'
        )
        api_key_dynamic_blocks = [
            block
            for block in dynamic_env_blocks
            if re.search(r"for_each\s*=\s*var\.use_vertex_ai\s*\?\s*\[\]\s*:\s*\[1\]", block)
            and re.search(r'name\s*=\s*"GOOGLE_API_KEY"[\s\S]*?secret_key_ref', block)
        ]
        assert api_key_dynamic_blocks, (
            'GOOGLE_API_KEY secret_key_ref must be gated inside dynamic "env" with '
            "for_each = var.use_vertex_ai ? [] : [1]."
        )
        assert not re.search(
            r'(?m)^\s*env\s*\{\s*name\s*=\s*"GOOGLE_API_KEY"',
            run_block,
        ), "GOOGLE_API_KEY must not be unconditionally mounted as a static env block."

        depends_match = re.search(r"depends_on\s*=\s*\[([\s\S]*?)\]", run_block)
        assert depends_match is not None, "Cloud Run v2 service must declare depends_on."
        depends_block = depends_match.group(1)
        for expected_dep in (
            "google_project_service.required",
            "google_project_iam_member.runtime_roles",
            "google_project_iam_member.runtime_dlp",
            "google_secret_manager_secret_iam_member.runtime_google_api_key_accessor",
        ):
            assert expected_dep in depends_block, (
                f"Cloud Run v2 service depends_on must include {expected_dep}."
            )

        expected_literal_envs = {
            "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS": "false",
            "VOYAGER_USE_SECRET_MANAGER": "true",
            "VOYAGER_OTEL_EXPORTER_MODE": "cloud_trace",
        }
        for env_name, env_value in expected_literal_envs.items():
            pattern = (
                rf'env\s*\{{[^}}]*name\s*=\s*"{re.escape(env_name)}"'
                rf'[^}}]*value\s*=\s*"{re.escape(env_value)}"'
            )
            assert re.search(pattern, run_block, re.DOTALL), (
                f'Cloud Run v2 service must set {env_name} = "{env_value}".'
            )

        for required_env in (
            "VOYAGER_SESSION_BACKEND",
            "VOYAGER_MEMORY_BACKEND",
            "VOYAGER_GCP_PROJECT_ID",
            "VOYAGER_GCP_LOCATION",
            "VOYAGER_GOOGLE_API_KEY_SECRET_NAME",
            "VOYAGER_ENABLE_CLOUD_DLP",
        ):
            assert f'name = "{required_env}"' in run_block or re.search(
                rf'name\s*=\s*"{re.escape(required_env)}"', run_block
            ), f"Cloud Run v2 service must configure env var {required_env}."

        # Ensure every env var name set on Cloud Run matches VoyagerSettings or ADK/GCP vars.
        declared_env_names = re.findall(
            r'(?:env|content)\s*\{\s*name\s*=\s*"([A-Z0-9_]+)"',
            run_block,
        )
        assert "GOOGLE_API_KEY" in declared_env_names
        known_vars = _known_settings_env_vars()
        unknown_vars = [name for name in declared_env_names if name not in known_vars]
        assert not unknown_vars, (
            f"Cloud Run sets env vars not recognized by VoyagerSettings: {unknown_vars}"
        )

    def test_variables_outputs_and_placeholder_tfvars_example(self) -> None:
        variables_tf = _read_text(VARIABLES_TF)
        outputs_tf = _read_text(OUTPUTS_TF)
        tfvars_example = _read_text(TFVARS_EXAMPLE)

        for var_name in (
            "project_id",
            "region",
            "enable_cloud_dlp",
            "session_backend",
            "memory_backend",
            "container_image",
        ):
            assert re.search(rf'variable\s+"{re.escape(var_name)}"', variables_tf), (
                f"Missing Terraform variable: {var_name}"
            )

        for output_name in (
            "cloud_run_service_url",
            "runtime_service_account_email",
            "artifact_registry_repository_url",
            "staging_bucket_uri",
            "google_api_key_secret_name",
        ):
            assert re.search(rf'output\s+"{re.escape(output_name)}"', outputs_tf), (
                f"Missing Terraform output: {output_name}"
            )

        assert "your-gcp-project-id" in tfvars_example, (
            "terraform.tfvars.example must use a clear placeholder project_id."
        )
        for forbidden_pattern in (
            r"AIza[0-9A-Za-z_-]{20,}",
            r"sk-[0-9A-Za-z]{20,}",
            r"ghp_[0-9A-Za-z]{20,}",
            r"AKIA[0-9A-Z]{16}",
            r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY",
        ):
            assert not re.search(forbidden_pattern, tfvars_example), (
                "terraform.tfvars.example must not contain real credentials."
            )


class TestDockerfile:
    """Verify multi-stage non-root Dockerfile hardening and ADK server entrypoint."""

    def test_multistage_python312_slim_and_non_root_user(self) -> None:
        dockerfile = _read_text(DOCKERFILE)
        from_lines = [
            line.strip()
            for line in dockerfile.splitlines()
            if line.strip().upper().startswith("FROM ")
        ]
        assert len(from_lines) >= 2, "Dockerfile must use a multi-stage build."
        assert any(
            re.search(r"python:3\.12-slim\s+AS\s+builder\b", line, re.I) for line in from_lines
        ), "Builder stage must use python:3.12-slim AS builder."
        assert any("python:3.12-slim" in line for line in from_lines[1:]), (
            "Runtime stage must use python:3.12-slim."
        )

        user_lines = [
            line.strip()
            for line in dockerfile.splitlines()
            if line.strip().upper().startswith("USER ")
        ]
        assert user_lines, "Dockerfile must specify a non-root USER."
        final_user = user_lines[-1].split()[1]
        assert final_user not in {"root", "0"}, (
            f"Final Dockerfile USER must be non-root, got {final_user!r}."
        )

    def test_dependency_install_privacy_env_port_and_adk_entrypoint(self) -> None:
        dockerfile = _read_text(DOCKERFILE)
        pyproject = _load_pyproject()
        readme_file = pyproject.get("project", {}).get("readme")
        if isinstance(readme_file, str):
            lines = dockerfile.splitlines()
            copy_readme_indices = [
                idx
                for idx, line in enumerate(lines)
                if re.match(rf"^\s*COPY\b.*\b{re.escape(readme_file)}\b", line)
            ]
            pip_install_indices = [
                idx
                for idx, line in enumerate(lines)
                if re.search(r"(?:pip install --no-cache-dir|\buv\b.*(?:sync|pip install))", line)
            ]
            assert copy_readme_indices, (
                f"pyproject.toml sets readme = {readme_file!r}, so Dockerfile must COPY "
                f"{readme_file} before installing the package."
            )
            assert pip_install_indices, (
                "Dockerfile must install dependencies cleanly via pip --no-cache-dir or uv."
            )
            assert copy_readme_indices[0] < pip_install_indices[0], (
                f"Dockerfile must COPY {readme_file} before running pip install."
            )

        assert re.search(r"(?:pip install --no-cache-dir|\buv\b)", dockerfile), (
            "Dockerfile must install dependencies cleanly via pip --no-cache-dir or uv."
        )
        assert re.search(r'ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS\s*=\s*"?false"?', dockerfile), (
            "Dockerfile must set ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false."
        )
        assert re.search(r"(?m)^EXPOSE\s+8080\b", dockerfile), "Dockerfile must EXPOSE 8080."
        assert "adk api_server" in dockerfile, "Dockerfile must launch adk api_server."
        assert "--host 0.0.0.0" in dockerfile, "adk api_server must bind 0.0.0.0."
        assert "${PORT:-8080}" in dockerfile, "adk api_server must respect ${PORT:-8080}."
        assert "--no-reload" in dockerfile, (
            "adk api_server must pass --no-reload for Cloud Run compatibility."
        )
        assert "--otel_to_cloud" in dockerfile, (
            "adk api_server must pass --otel_to_cloud for Cloud Run telemetry export."
        )


class TestDeployScript:
    """Verify scripts/deploy.sh permissions, bash syntax, targets, and env validation."""

    def test_script_exists_executable_and_strict_bash_header(self) -> None:
        content = _read_text(DEPLOY_SCRIPT)
        mode = stat.S_IMODE(DEPLOY_SCRIPT.stat().st_mode)
        assert mode & stat.S_IXUSR, f"scripts/deploy.sh must be executable (mode={oct(mode)})."
        assert mode & stat.S_IXGRP and mode & stat.S_IXOTH, (
            f"scripts/deploy.sh should have 0o755 executable permissions (mode={oct(mode)})."
        )

        lines = content.splitlines()
        assert lines[0] == "#!/usr/bin/env bash", (
            "scripts/deploy.sh must start with #!/usr/bin/env bash."
        )
        assert any(line.strip() == "set -euo pipefail" for line in lines[:20]), (
            "scripts/deploy.sh must enable set -euo pipefail."
        )

    def test_bash_syntax_check_passes(self) -> None:
        assert DEPLOY_SCRIPT.is_file(), "scripts/deploy.sh does not exist."
        result = subprocess.run(
            ["bash", "-n", str(DEPLOY_SCRIPT)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, f"bash -n failed: {result.stderr}"

    def test_supports_cloud_run_and_agent_engine_with_otel_and_no_deprecated_flags(self) -> None:
        content = _read_text(DEPLOY_SCRIPT)

        assert "cloud_run" in content
        assert "agent_engine" in content
        assert re.search(r"deploy\s+cloud_run", content), (
            "scripts/deploy.sh must invoke adk deploy cloud_run."
        )
        assert re.search(r"deploy\s+agent_engine", content), (
            "scripts/deploy.sh must invoke adk deploy agent_engine."
        )
        assert content.count("--otel_to_cloud") >= 2, (
            "Both cloud_run and agent_engine subcommands must pass --otel_to_cloud."
        )
        assert "--trace_to_cloud" not in content, (
            "scripts/deploy.sh must not pass deprecated --trace_to_cloud."
        )
        assert "--staging_bucket" not in content, (
            "scripts/deploy.sh must not pass deprecated --staging_bucket to agent_engine."
        )
        for required_env in ("GCP_PROJECT_ID", "GCP_REGION"):
            assert required_env in content, (
                f"scripts/deploy.sh must validate required env var {required_env}."
            )
        assert "GOOGLE_GENAI_USE_VERTEXAI" in content, (
            "scripts/deploy.sh must pass GOOGLE_GENAI_USE_VERTEXAI for Cloud Run."
        )
        assert "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS" in content, (
            "scripts/deploy.sh must preserve ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false."
        )

    def test_runtime_env_validation_and_help_behavior(self) -> None:
        assert DEPLOY_SCRIPT.is_file(), "scripts/deploy.sh does not exist."
        clean_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}

        help_result = subprocess.run(
            [str(DEPLOY_SCRIPT), "--help"],
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert help_result.returncode == 0, f"--help failed: {help_result.stderr}"
        assert "cloud_run" in help_result.stdout and "agent_engine" in help_result.stdout

        missing_project = subprocess.run(
            [str(DEPLOY_SCRIPT), "cloud_run"],
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert missing_project.returncode != 0
        assert "GCP_PROJECT_ID" in missing_project.stderr

        unknown_target = subprocess.run(
            [str(DEPLOY_SCRIPT), "invalid_target"],
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert unknown_target.returncode != 0

        non_gs_bucket = subprocess.run(
            [str(DEPLOY_SCRIPT), "agent_engine"],
            env={
                **clean_env,
                "GCP_PROJECT_ID": "demo-project",
                "GCP_REGION": "us-central1",
                "STAGING_BUCKET": "plain-bucket-without-scheme",
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert non_gs_bucket.returncode != 0
        assert "gs://" in non_gs_bucket.stderr

    def test_dry_run_renders_cloud_run_and_agent_engine_commands(self) -> None:
        assert DEPLOY_SCRIPT.is_file(), "scripts/deploy.sh does not exist."
        venv_bin = str(REPO_ROOT / ".venv" / "bin")
        base_env = {
            "PATH": f"{venv_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "GCP_PROJECT_ID": "demo-project",
            "GCP_REGION": "us-central1",
            "DRY_RUN": "true",
        }

        cloud_run_dry = subprocess.run(
            [str(DEPLOY_SCRIPT), "cloud_run"],
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert cloud_run_dry.returncode == 0, f"cloud_run dry run failed: {cloud_run_dry.stderr}"
        assert "deploy cloud_run" in cloud_run_dry.stdout
        assert "--otel_to_cloud" in cloud_run_dry.stdout
        assert "--trace_to_cloud" not in cloud_run_dry.stdout
        assert "--env=GOOGLE_GENAI_USE_VERTEXAI=true" in cloud_run_dry.stdout
        assert "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false" in cloud_run_dry.stdout
        assert "--no-allow-unauthenticated" in cloud_run_dry.stdout

        cloud_run_override = subprocess.run(
            [str(DEPLOY_SCRIPT), "cloud_run"],
            env={**base_env, "GOOGLE_GENAI_USE_VERTEXAI": "false"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert cloud_run_override.returncode == 0, (
            f"cloud_run override dry run failed: {cloud_run_override.stderr}"
        )
        assert "--env=GOOGLE_GENAI_USE_VERTEXAI=false" in cloud_run_override.stdout

        # STAGING_BUCKET is optional for agent_engine and deprecated --staging_bucket is omitted.
        agent_engine_no_bucket = subprocess.run(
            [str(DEPLOY_SCRIPT), "agent_engine"],
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert agent_engine_no_bucket.returncode == 0, (
            f"agent_engine dry run without STAGING_BUCKET failed: {agent_engine_no_bucket.stderr}"
        )
        assert "deploy agent_engine" in agent_engine_no_bucket.stdout
        assert "--otel_to_cloud" in agent_engine_no_bucket.stdout
        assert "--trace_to_cloud" not in agent_engine_no_bucket.stdout
        assert "--staging_bucket" not in agent_engine_no_bucket.stdout

        agent_engine_with_bucket = subprocess.run(
            [str(DEPLOY_SCRIPT), "agent_engine"],
            env={
                **base_env,
                "STAGING_BUCKET": "gs://demo-project-voyager-agent-staging",
            },
            capture_output=True,
            text=True,
            check=False,
        )
        assert agent_engine_with_bucket.returncode == 0, (
            f"agent_engine dry run with STAGING_BUCKET failed: {agent_engine_with_bucket.stderr}"
        )
        assert "deploy agent_engine" in agent_engine_with_bucket.stdout
        assert "--otel_to_cloud" in agent_engine_with_bucket.stdout
        assert "--staging_bucket" not in agent_engine_with_bucket.stdout


class TestGitHubActionsCI:
    """Verify .github/workflows/ci.yml parses cleanly and enforces quality, test, and TF gates."""

    def _load_workflow(self) -> dict[Any, Any]:
        raw = _read_text(CI_WORKFLOW)
        parsed = yaml.safe_load(raw)
        assert isinstance(parsed, dict), "CI workflow YAML must parse to a mapping."
        return parsed

    def test_workflow_yaml_triggers_and_least_privilege_permissions(self) -> None:
        workflow = self._load_workflow()
        # PyYAML 1.1 loads bare `on:` as boolean True unless quoted.
        triggers = workflow.get("on", workflow.get(True))
        assert isinstance(triggers, dict), "CI workflow must define push/pull_request triggers."
        assert "push" in triggers and "pull_request" in triggers

        permissions = workflow.get("permissions")
        assert isinstance(permissions, dict), "CI workflow must declare explicit permissions."
        assert permissions.get("contents") == "read", (
            "CI workflow must follow least privilege (permissions.contents: read)."
        )
        assert all(v == "read" for v in permissions.values()), (
            f"CI workflow should only request read permissions, got {permissions}"
        )

    def test_python_quality_and_test_jobs(self) -> None:
        workflow = self._load_workflow()
        jobs = workflow.get("jobs")
        assert isinstance(jobs, dict) and jobs, "CI workflow must define jobs."

        all_run_commands = "\n".join(
            str(step.get("run", ""))
            for job in jobs.values()
            if isinstance(job, dict)
            for step in job.get("steps", [])
            if isinstance(step, dict)
        )

        for expected_cmd in (
            "ruff check",
            "ruff format --check",
            "mypy voyager_concierge",
            "pytest",
        ):
            assert expected_cmd in all_run_commands, f"CI workflow must run `{expected_cmd}`."

        assert re.search(
            r"\b(?:uv\s+build\s+--wheel|python(?:\d+(?:\.\d+)?)?\s+-m\s+build\s+--wheel)\b",
            all_run_commands,
        ), (
            "CI workflow must run a wheel packaging smoke check (`uv build --wheel` or "
            "`python -m build --wheel`) to catch packaging metadata errors."
        )
        assert "--frozen" not in all_run_commands, (
            "CI workflow must not pass --frozen when uv.lock is gitignored."
        )

        raw = _read_text(CI_WORKFLOW)
        assert "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS" in raw, (
            "CI workflow should set ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false."
        )

    def test_terraform_validation_job(self) -> None:
        workflow = self._load_workflow()
        jobs = workflow.get("jobs")
        assert isinstance(jobs, dict)

        tf_jobs = [
            job
            for name, job in jobs.items()
            if isinstance(job, dict) and "terraform" in name.lower()
        ]
        assert tf_jobs, "CI workflow must include a dedicated Terraform validation job."

        tf_job = tf_jobs[0]
        tf_steps = tf_job.get("steps", [])
        assert isinstance(tf_steps, list)
        uses_list = [str(step.get("uses", "")) for step in tf_steps if isinstance(step, dict)]
        assert any("hashicorp/setup-terraform" in u for u in uses_list), (
            "Terraform job must use hashicorp/setup-terraform."
        )

        tf_runs = "\n".join(str(step.get("run", "")) for step in tf_steps if isinstance(step, dict))
        assert "terraform fmt -check -recursive" in tf_runs, (
            "Terraform job must run `terraform fmt -check -recursive`."
        )
        assert re.search(r"terraform\b[^\n]*\binit\s+-backend=false", tf_runs), (
            "Terraform job must run `terraform init -backend=false`."
        )
        assert re.search(r"terraform\b[^\n]*\bvalidate\b", tf_runs), (
            "Terraform job must run `terraform validate`."
        )


class TestInfraPublicRepoHygiene:
    """Ensure infrastructure, packaging, deployment, and CI files are strictly public-OSS safe."""

    @pytest.mark.parametrize(
        "path",
        [
            MAIN_TF,
            VARIABLES_TF,
            OUTPUTS_TF,
            TFVARS_EXAMPLE,
            DOCKERFILE,
            DEPLOY_SCRIPT,
            CI_WORKFLOW,
            PYPROJECT_TOML,
            AGENT_REQUIREMENTS_TXT,
            GITIGNORE,
        ],
    )
    def test_zero_private_proxies_local_home_paths_or_real_secrets_in_infra_files(
        self, path: Path
    ) -> None:
        text = _read_text(path)

        private_proxy_patterns = (
            (
                "private_proxy_or_mirror_url",
                r"(?i)https?://[^\s\"']*"
                r"(?:corp-proxy|private-mirror|intranet|\.corp\b|\.internal\b|\.local\b)"
                r"[^\s\"']*",
            ),
            (
                "insecure_non_local_registry_url",
                r"http://(?!localhost\b|127\.0\.0\.1\b|0\.0\.0\.0\b|example\.com\b)[^\s\"']+",
            ),
        )
        for rule_name, pattern in private_proxy_patterns:
            assert not re.search(pattern, text), (
                f"Forbidden {rule_name} reference found in {path.name}."
            )

        local_home_patterns = (
            r"/Users/[A-Za-z0-9._-]+",
            r"/home/[A-Za-z0-9._-]+",
        )
        for pattern in local_home_patterns:
            assert not re.search(pattern, text), (
                f"Local workstation home path leaked in {path.name}."
            )

        secret_patterns = (
            r"AIza[0-9A-Za-z_-]{20,}",
            r"sk-[0-9A-Za-z]{20,}",
            r"ghp_[0-9A-Za-z]{20,}",
            r"AKIA[0-9A-Z]{16}",
            r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY",
        )
        for pattern in secret_patterns:
            assert not re.search(pattern, text), f"Possible credential leaked in {path.name}."
