"""Tests for configuration, secret management, model routing, and system constitutions."""

from __future__ import annotations

import ast
import logging
import os
import re
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from pydantic import SecretStr, ValidationError

from voyager_concierge.config import (
    SecretManagerProvider,
    VoyagerSettings,
    apply_runtime_credentials,
    load_settings,
)
from voyager_concierge.model_router import (
    AgentRole,
    ModelRouteDecision,
    ModelRouter,
    ModelTier,
)
from voyager_concierge.prompts import (
    ADVISORY_RESEARCHER_INSTRUCTION,
    AGENT_CONSTITUTIONS,
    BOOKING_EXECUTOR_INSTRUCTION,
    COORDINATOR_INSTRUCTION,
    FLIGHT_RESEARCHER_INSTRUCTION,
    HOTEL_RESEARCHER_INSTRUCTION,
    ITINERARY_PLANNER_INSTRUCTION,
    POLICY_AUDITOR_INSTRUCTION,
)


class _FakeSecretPayload:
    def __init__(self, data: bytes) -> None:
        self.data = data


class _FakeSecretResponse:
    def __init__(self, value: str) -> None:
        self.payload = _FakeSecretPayload(value.encode("utf-8"))


class _FakeSecretManagerClient:
    def __init__(
        self,
        secrets: dict[str, str] | None = None,
        error: Exception | None = None,
    ) -> None:
        self._secrets = secrets or {}
        self._error = error
        self.requested_names: list[str] = []

    def access_secret_version(self, *, request: dict[str, Any]) -> _FakeSecretResponse:
        name = str(request["name"])
        self.requested_names.append(name)
        if self._error is not None:
            raise self._error
        if name not in self._secrets:
            raise KeyError(f"Secret not found: {name}")
        return _FakeSecretResponse(self._secrets[name])


class TestSecretManagerProvider:
    """Verify secret lookup precedence, fallbacks, and zero-leakage guarantees."""

    def test_precedence_gcp_secret_manager_over_env_and_dotenv(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        dotenv_file = tmp_path / ".env"
        dotenv_file.write_text("GOOGLE_API_KEY=dotenv-secret-value\n", encoding="utf-8")
        monkeypatch.setenv("GOOGLE_API_KEY", "env-secret-value")

        secret_resource = "projects/demo-project/secrets/voyager-google-api-key/versions/latest"
        fake_client = _FakeSecretManagerClient(secrets={secret_resource: "gcp-sm-secret-value"})

        provider = SecretManagerProvider(
            gcp_project_id="demo-project",
            use_secret_manager=True,
            dotenv_path=dotenv_file,
            client=fake_client,
        )

        resolved = provider.get_secret(
            env_var="GOOGLE_API_KEY",
            secret_name="voyager-google-api-key",
        )
        assert resolved is not None
        assert isinstance(resolved, SecretStr)
        assert resolved.get_secret_value() == "gcp-sm-secret-value"
        assert fake_client.requested_names == [secret_resource]

    def test_precedence_env_over_dotenv_when_secret_manager_disabled(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        dotenv_file = tmp_path / ".env"
        dotenv_file.write_text("GOOGLE_API_KEY=dotenv-secret-value\n", encoding="utf-8")
        monkeypatch.setenv("GOOGLE_API_KEY", "env-secret-value")

        provider = SecretManagerProvider(
            gcp_project_id=None,
            use_secret_manager=False,
            dotenv_path=dotenv_file,
        )

        resolved = provider.get_secret(
            env_var="GOOGLE_API_KEY",
            secret_name="voyager-google-api-key",
        )
        assert resolved is not None
        assert resolved.get_secret_value() == "env-secret-value"

    def test_falls_back_to_dotenv_when_env_missing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        dotenv_file = tmp_path / ".env"
        dotenv_file.write_text("GOOGLE_API_KEY='dotenv-only-secret'\n", encoding="utf-8")

        provider = SecretManagerProvider(
            gcp_project_id=None,
            use_secret_manager=False,
            dotenv_path=dotenv_file,
        )

        resolved = provider.get_secret(
            env_var="GOOGLE_API_KEY",
            secret_name="voyager-google-api-key",
        )
        assert resolved is not None
        assert resolved.get_secret_value() == "dotenv-only-secret"

    def test_graceful_fallback_when_gcp_sdk_unavailable(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        dotenv_file = tmp_path / ".env"
        dotenv_file.write_text("GOOGLE_API_KEY=fallback-dotenv-secret\n", encoding="utf-8")
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

        def _missing_sdk() -> Any:
            raise ImportError("google-cloud-secret-manager is not installed")

        provider = SecretManagerProvider(
            gcp_project_id="demo-project",
            use_secret_manager=True,
            dotenv_path=dotenv_file,
            client_factory=_missing_sdk,
        )

        with caplog.at_level(logging.DEBUG):
            resolved = provider.get_secret(
                env_var="GOOGLE_API_KEY",
                secret_name="voyager-google-api-key",
            )

        assert resolved is not None
        assert resolved.get_secret_value() == "fallback-dotenv-secret"
        assert "fallback-dotenv-secret" not in caplog.text

    def test_graceful_fallback_when_gcp_client_raises_and_never_leaks_secrets(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        raw_env_secret = "super-sensitive-api-key-987654321"
        monkeypatch.setenv("GOOGLE_API_KEY", raw_env_secret)
        dotenv_file = tmp_path / ".env"
        dotenv_file.write_text("GOOGLE_API_KEY=unused-dotenv-secret\n", encoding="utf-8")

        failing_client = _FakeSecretManagerClient(error=RuntimeError("PERMISSION_DENIED"))
        provider = SecretManagerProvider(
            gcp_project_id="demo-project",
            use_secret_manager=True,
            dotenv_path=dotenv_file,
            client=failing_client,
        )

        with caplog.at_level(logging.DEBUG):
            resolved = provider.get_secret(
                env_var="GOOGLE_API_KEY",
                secret_name="voyager-google-api-key",
            )

        assert resolved is not None
        assert resolved.get_secret_value() == raw_env_secret
        assert raw_env_secret not in caplog.text
        assert raw_env_secret not in repr(provider)

    def test_returns_none_when_secret_absent_everywhere(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        provider = SecretManagerProvider(
            gcp_project_id=None,
            use_secret_manager=False,
            dotenv_path=tmp_path / "missing.env",
        )
        assert provider.get_secret(env_var="GOOGLE_API_KEY") is None


class TestVoyagerSettings:
    """Verify VoyagerSettings defaults, validation, and SecretStr masking."""

    def test_defaults_match_production_hardening_baseline(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for key in (
            "GOOGLE_API_KEY",
            "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS",
            "VOYAGER_CAPTURE_MESSAGE_CONTENT_IN_SPANS",
            "VOYAGER_MAX_TRIP_BUDGET_USD",
            "VOYAGER_HOTEL_CONFIRMATION_THRESHOLD_USD",
            "VOYAGER_MAX_CONTEXT_TOKENS",
            "VOYAGER_SESSION_BACKEND",
            "VOYAGER_MEMORY_BACKEND",
            "VOYAGER_OTEL_EXPORTER_MODE",
            "VOYAGER_ENABLE_CLOUD_DLP",
            "VOYAGER_ENABLE_CONTEXT_CACHE",
            "VOYAGER_USE_SECRET_MANAGER",
            "VOYAGER_GCP_PROJECT_ID",
            "GCP_PROJECT_ID",
            "GOOGLE_CLOUD_PROJECT",
        ):
            monkeypatch.delenv(key, raising=False)

        settings = load_settings(dotenv_path=tmp_path / "nonexistent.env")

        assert settings.capture_message_content_in_spans is False
        assert settings.max_trip_budget_usd == 15000.0
        assert settings.hotel_confirmation_threshold_usd == 250.0
        assert settings.max_context_tokens == 12000
        assert settings.session_backend == "sqlite"
        assert settings.memory_backend == "sqlite"
        assert settings.otel_exporter_mode == "console"
        assert settings.enable_cloud_dlp is False
        assert settings.enable_context_cache is True
        assert settings.google_api_key is None

    def test_secret_str_masks_api_key_in_repr_str_and_model_dump(self) -> None:
        raw_key = "test-placeholder-key-do-not-leak-42"
        settings = VoyagerSettings(google_api_key=SecretStr(raw_key))

        assert settings.google_api_key is not None
        assert settings.google_api_key.get_secret_value() == raw_key
        assert raw_key not in repr(settings)
        assert raw_key not in str(settings)
        assert raw_key not in str(settings.model_dump())
        assert raw_key not in settings.model_dump_json()

    def test_load_settings_resolves_secret_via_provider(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        secret_resource = "projects/voyager-prod/secrets/voyager-google-api-key/versions/latest"
        fake_client = _FakeSecretManagerClient(secrets={secret_resource: "sm-resolved-key-value"})
        provider = SecretManagerProvider(
            gcp_project_id="voyager-prod",
            use_secret_manager=True,
            dotenv_path=tmp_path / ".env",
            client=fake_client,
        )

        settings = load_settings(
            dotenv_path=tmp_path / ".env",
            secret_provider=provider,
        )
        assert settings.google_api_key is not None
        assert settings.google_api_key.get_secret_value() == "sm-resolved-key-value"
        assert "sm-resolved-key-value" not in repr(settings)

    def test_rejects_invalid_budget_and_backend_values(self) -> None:
        with pytest.raises(ValidationError):
            VoyagerSettings(max_trip_budget_usd=-100.0)
        with pytest.raises(ValidationError):
            VoyagerSettings(session_backend="invalid_backend")  # type: ignore[arg-type]

    def test_env_var_overrides_are_loaded(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS", "true")
        monkeypatch.setenv("VOYAGER_MAX_TRIP_BUDGET_USD", "9500.5")
        monkeypatch.setenv("VOYAGER_HOTEL_CONFIRMATION_THRESHOLD_USD", "300.0")
        monkeypatch.setenv("VOYAGER_MAX_CONTEXT_TOKENS", "8000")
        monkeypatch.setenv("VOYAGER_ENABLE_CLOUD_DLP", "true")
        monkeypatch.setenv("VOYAGER_ENABLE_CONTEXT_CACHE", "false")

        settings = load_settings(dotenv_path=tmp_path / "missing.env")
        assert settings.capture_message_content_in_spans is True
        assert settings.max_trip_budget_usd == 9500.5
        assert settings.hotel_confirmation_threshold_usd == 300.0
        assert settings.max_context_tokens == 8000
        assert settings.enable_cloud_dlp is True
        assert settings.enable_context_cache is False

    def test_agent_engine_id_loading_and_blank_normalization(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("VOYAGER_AGENT_ENGINE_ID", raising=False)
        assert VoyagerSettings().agent_engine_id is None
        assert VoyagerSettings(agent_engine_id="").agent_engine_id is None
        assert VoyagerSettings(agent_engine_id="   \t  ").agent_engine_id is None

        engine_id = "projects/demo-proj/locations/us-central1/reasoningEngines/987654321"
        assert VoyagerSettings(agent_engine_id=engine_id).agent_engine_id == engine_id

        monkeypatch.setenv("VOYAGER_AGENT_ENGINE_ID", "   ")
        blank_env_settings = load_settings(dotenv_path=tmp_path / "missing.env")
        assert blank_env_settings.agent_engine_id is None

        monkeypatch.setenv("VOYAGER_AGENT_ENGINE_ID", engine_id)
        loaded_settings = load_settings(dotenv_path=tmp_path / "missing.env")
        assert loaded_settings.agent_engine_id == engine_id

    @pytest.mark.parametrize(
        ("interval", "overlap"),
        [
            (5, 5),
            (3, 4),
            (1, 1),
        ],
    )
    def test_compaction_overlap_gte_interval_raises_validation_error(
        self,
        interval: int,
        overlap: int,
    ) -> None:
        with pytest.raises(ValidationError, match="compaction_overlap_size"):
            VoyagerSettings(
                compaction_interval=interval,
                compaction_overlap_size=overlap,
            )

    def test_compaction_overlap_strictly_less_than_interval_is_valid(self) -> None:
        tight = VoyagerSettings(compaction_interval=1, compaction_overlap_size=0)
        assert tight.compaction_interval == 1
        assert tight.compaction_overlap_size == 0

        adjacent = VoyagerSettings(compaction_interval=5, compaction_overlap_size=4)
        assert adjacent.compaction_interval == 5
        assert adjacent.compaction_overlap_size == 4

    def test_voyager_google_api_key_process_env_precedence_over_dotenv(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("VOYAGER_USE_SECRET_MANAGER", raising=False)
        dotenv_file = tmp_path / ".env"
        dotenv_file.write_text("GOOGLE_API_KEY=dotenv-fallback-key\n", encoding="utf-8")

        monkeypatch.setenv("VOYAGER_GOOGLE_API_KEY", "process-voyager-api-key")
        settings = load_settings(dotenv_path=dotenv_file)
        assert settings.google_api_key is not None
        assert settings.google_api_key.get_secret_value() == "process-voyager-api-key"

        # Primary GOOGLE_API_KEY process env still outranks VOYAGER_GOOGLE_API_KEY.
        monkeypatch.setenv("GOOGLE_API_KEY", "process-primary-api-key")
        settings_primary = load_settings(dotenv_path=dotenv_file)
        assert settings_primary.google_api_key is not None
        assert settings_primary.google_api_key.get_secret_value() == "process-primary-api-key"

        # Removing both process env vars falls back cleanly to .env GOOGLE_API_KEY.
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("VOYAGER_GOOGLE_API_KEY", raising=False)
        settings_dotenv = load_settings(dotenv_path=dotenv_file)
        assert settings_dotenv.google_api_key is not None
        assert settings_dotenv.google_api_key.get_secret_value() == "dotenv-fallback-key"

    def test_apply_runtime_credentials_ai_studio_mode(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        for env_key in (
            "GOOGLE_API_KEY",
            "GOOGLE_GENAI_USE_VERTEXAI",
            "GOOGLE_CLOUD_PROJECT",
            "GOOGLE_CLOUD_LOCATION",
        ):
            monkeypatch.delenv(env_key, raising=False)

        # No key configured -> environment remains untouched.
        apply_runtime_credentials(
            VoyagerSettings(google_genai_use_vertexai=False, google_api_key=None)
        )
        assert "GOOGLE_API_KEY" not in os.environ
        assert "GOOGLE_GENAI_USE_VERTEXAI" not in os.environ

        # Key configured -> exports GOOGLE_API_KEY without setting Vertex AI vars or logging key.
        raw_key = "ai-studio-runtime-secret-xyz"
        with caplog.at_level(logging.DEBUG):
            apply_runtime_credentials(
                VoyagerSettings(
                    google_genai_use_vertexai=False,
                    google_api_key=SecretStr(raw_key),
                    gcp_project_id="ignored-in-ai-studio",
                )
            )
        assert os.environ.get("GOOGLE_API_KEY") == raw_key
        assert "GOOGLE_GENAI_USE_VERTEXAI" not in os.environ
        assert "GOOGLE_CLOUD_PROJECT" not in os.environ
        assert raw_key not in caplog.text

        # Existing process-level GOOGLE_API_KEY is preserved (setdefault semantics).
        apply_runtime_credentials(
            VoyagerSettings(
                google_genai_use_vertexai=False,
                google_api_key=SecretStr("secondary-should-not-overwrite"),
            )
        )
        assert os.environ.get("GOOGLE_API_KEY") == raw_key

    def test_apply_runtime_credentials_vertex_ai_mode(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        for env_key in (
            "GOOGLE_API_KEY",
            "GOOGLE_GENAI_USE_VERTEXAI",
            "GOOGLE_CLOUD_PROJECT",
            "GOOGLE_CLOUD_LOCATION",
        ):
            monkeypatch.delenv(env_key, raising=False)

        apply_runtime_credentials(
            VoyagerSettings(
                google_genai_use_vertexai=True,
                gcp_project_id="voyager-vertex-demo",
                gcp_location="europe-west1",
                google_api_key=SecretStr("unused-in-vertex-mode"),
            )
        )
        assert os.environ.get("GOOGLE_GENAI_USE_VERTEXAI") == "TRUE"
        assert os.environ.get("GOOGLE_CLOUD_PROJECT") == "voyager-vertex-demo"
        assert os.environ.get("GOOGLE_CLOUD_LOCATION") == "europe-west1"
        assert "GOOGLE_API_KEY" not in os.environ

        # Pre-existing process overrides are never clobbered.
        apply_runtime_credentials(
            VoyagerSettings(
                google_genai_use_vertexai=True,
                gcp_project_id="other-project",
                gcp_location="asia-northeast1",
            )
        )
        assert os.environ.get("GOOGLE_CLOUD_PROJECT") == "voyager-vertex-demo"
        assert os.environ.get("GOOGLE_CLOUD_LOCATION") == "europe-west1"


class _StubBaseLlm(BaseLlm):
    """Minimal BaseLlm test double to verify model_override support."""

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        del llm_request, stream
        yield LlmResponse()


class TestModelRouter:
    """Verify strategic tier routing, structured decisions, and test overrides."""

    @pytest.mark.parametrize(
        ("role", "expected_tier", "expected_model"),
        [
            (AgentRole.COORDINATOR, ModelTier.FAST, "gemini-2.5-flash"),
            (AgentRole.FLIGHT_RESEARCH, ModelTier.FAST, "gemini-2.5-flash"),
            (AgentRole.HOTEL_RESEARCH, ModelTier.FAST, "gemini-2.5-flash"),
            (AgentRole.ADVISORY_RESEARCH, ModelTier.FAST, "gemini-2.5-flash"),
            (AgentRole.BOOKING, ModelTier.FAST, "gemini-2.5-flash"),
            (AgentRole.ITINERARY_PLANNER, ModelTier.REASONING, "gemini-2.5-pro"),
            (AgentRole.POLICY_AUDITOR, ModelTier.AUDIT, "gemini-2.5-pro"),
        ],
    )
    def test_routes_each_agent_role_to_expected_tier_and_model(
        self,
        role: AgentRole,
        expected_tier: ModelTier,
        expected_model: str,
    ) -> None:
        router = ModelRouter(settings=VoyagerSettings())
        decision = router.route(role)

        assert isinstance(decision, ModelRouteDecision)
        assert decision.role is role
        assert decision.tier is expected_tier
        assert decision.model_name == expected_model
        assert decision.resolved_model == expected_model
        assert len(decision.rationale.strip()) >= 15
        decision_dict = decision.to_dict()
        assert decision_dict["role"] == role.value
        assert decision_dict["tier"] == expected_tier.value
        assert decision_dict["model_name"] == expected_model
        assert decision_dict["rationale"] == decision.rationale

    def test_supports_base_llm_override_on_router_and_per_call(self) -> None:
        stub_llm = _StubBaseLlm(model="stub-deterministic-llm")
        router = ModelRouter(settings=VoyagerSettings(), model_override=stub_llm)

        decision = router.route(AgentRole.ITINERARY_PLANNER)
        assert decision.tier is ModelTier.REASONING
        assert decision.model_name == "stub-deterministic-llm"
        assert decision.resolved_model is stub_llm
        assert router.model_for(AgentRole.ITINERARY_PLANNER) is stub_llm
        assert "override" in decision.rationale.lower()

        per_call_llm = _StubBaseLlm(model="per-call-stub-llm")
        default_router = ModelRouter(settings=VoyagerSettings())
        override_decision = default_router.route(
            AgentRole.COORDINATOR,
            model_override=per_call_llm,
        )
        assert override_decision.tier is ModelTier.FAST
        assert override_decision.model_name == "per-call-stub-llm"
        assert override_decision.resolved_model is per_call_llm

    def test_supports_string_model_override(self) -> None:
        router = ModelRouter(settings=VoyagerSettings())
        decision = router.route(AgentRole.BOOKING, model_override="gemini-2.5-flash-lite")
        assert decision.tier is ModelTier.FAST
        assert decision.model_name == "gemini-2.5-flash-lite"
        assert decision.resolved_model == "gemini-2.5-flash-lite"
        assert decision.is_override is True

    def test_respects_custom_settings_model_names_and_routing_table(self) -> None:
        settings = VoyagerSettings(
            fast_model="gemini-2.5-flash-custom",
            reasoning_model="gemini-2.5-pro-reasoning",
            audit_model="gemini-2.5-pro-audit",
        )
        router = ModelRouter(settings=settings)

        assert router.route(AgentRole.FLIGHT_RESEARCH).model_name == "gemini-2.5-flash-custom"
        assert router.route(AgentRole.ITINERARY_PLANNER).model_name == "gemini-2.5-pro-reasoning"
        assert router.route(AgentRole.POLICY_AUDITOR).model_name == "gemini-2.5-pro-audit"

        table = router.routing_table()
        assert set(table.keys()) == {role.value for role in AgentRole}


class TestSystemConstitutions:
    """Verify structured XML prompt constitutions and ADK optional state templates."""

    ALL_CONSTITUTIONS: dict[str, str] = {
        "COORDINATOR_INSTRUCTION": COORDINATOR_INSTRUCTION,
        "FLIGHT_RESEARCHER_INSTRUCTION": FLIGHT_RESEARCHER_INSTRUCTION,
        "HOTEL_RESEARCHER_INSTRUCTION": HOTEL_RESEARCHER_INSTRUCTION,
        "ADVISORY_RESEARCHER_INSTRUCTION": ADVISORY_RESEARCHER_INSTRUCTION,
        "ITINERARY_PLANNER_INSTRUCTION": ITINERARY_PLANNER_INSTRUCTION,
        "POLICY_AUDITOR_INSTRUCTION": POLICY_AUDITOR_INSTRUCTION,
        "BOOKING_EXECUTOR_INSTRUCTION": BOOKING_EXECUTOR_INSTRUCTION,
    }

    REQUIRED_XML_SECTIONS: tuple[str, ...] = (
        "role",
        "domain_knowledge",
        "rules",
        "tool_policy",
        "security_boundaries",
        "output_contract",
    )

    @pytest.mark.parametrize("name", list(ALL_CONSTITUTIONS.keys()))
    def test_every_constitution_contains_required_xml_sections(self, name: str) -> None:
        instruction = self.ALL_CONSTITUTIONS[name]
        for tag in self.REQUIRED_XML_SECTIONS:
            open_tag = f"<{tag}>"
            close_tag = f"</{tag}>"
            assert open_tag in instruction, f"{name} missing {open_tag}"
            assert close_tag in instruction, f"{name} missing {close_tag}"
            start = instruction.index(open_tag) + len(open_tag)
            end = instruction.index(close_tag)
            assert instruction[start:end].strip(), f"{name} has empty <{tag}> section"

    @pytest.mark.parametrize(
        "name",
        ["COORDINATOR_INSTRUCTION", "BOOKING_EXECUTOR_INSTRUCTION"],
    )
    def test_hitl_constitutions_contain_hitl_policy_section(self, name: str) -> None:
        instruction = self.ALL_CONSTITUTIONS[name]
        assert "<hitl_policy>" in instruction
        assert "</hitl_policy>" in instruction
        start = instruction.index("<hitl_policy>") + len("<hitl_policy>")
        end = instruction.index("</hitl_policy>")
        assert instruction[start:end].strip()

    def test_state_template_placeholders_are_present_and_optional(self) -> None:
        assert "{flight_research_results?}" in ITINERARY_PLANNER_INSTRUCTION
        assert "{hotel_research_results?}" in ITINERARY_PLANNER_INSTRUCTION
        assert "{advisory_research_results?}" in ITINERARY_PLANNER_INSTRUCTION
        assert "{draft_itinerary?}" in POLICY_AUDITOR_INSTRUCTION

        # Every ADK state interpolation variable across all constitutions MUST end with '?'
        # so missing session state never triggers KeyError at runtime.
        template_var_pattern = re.compile(r"\{([^{}]+)\}")
        for name, instruction in self.ALL_CONSTITUTIONS.items():
            matches = template_var_pattern.findall(instruction)
            for placeholder in matches:
                assert placeholder.endswith("?"), (
                    f"{name} contains non-optional ADK state placeholder '{{{placeholder}}}'"
                )

    def test_agent_constitutions_registry_covers_every_agent_role(self) -> None:
        assert set(AGENT_CONSTITUTIONS.keys()) == set(AgentRole)

    def test_zero_print_calls_in_package_modules(self) -> None:
        package_dir = Path(__file__).resolve().parents[1] / "voyager_concierge"
        for py_file in sorted(package_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "print"
                ):
                    pytest.fail(f"Forbidden print() call found in {py_file}:{node.lineno}")
