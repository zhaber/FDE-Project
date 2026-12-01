"""Configuration and layered secret management for Voyager Concierge.

Secret resolution precedence:
1. Google Cloud Secret Manager (when enabled and ``gcp_project_id`` is configured)
2. Process environment variables
3. Local ``.env`` file (development convenience only)

Raw secret values are wrapped in :class:`pydantic.SecretStr` and are never
emitted in logs, ``repr()``, or serialized settings output.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

SessionBackend = Literal["sqlite", "vertex_ai", "in_memory"]
MemoryBackend = Literal["sqlite", "vertex_ai", "in_memory"]
OtelExporterMode = Literal["in_memory", "console", "otlp", "cloud_trace", "none"]


class SecretManagerClientProtocol(Protocol):
    """Minimal structural protocol matching GCP SecretManagerServiceClient."""

    def access_secret_version(self, *, request: dict[str, Any]) -> Any:
        """Retrieve a secret version payload from Google Cloud Secret Manager."""


def _default_secret_manager_client_factory() -> SecretManagerClientProtocol:
    """Lazily import and construct the optional GCP Secret Manager client."""
    from google.cloud import secretmanager

    client: SecretManagerClientProtocol = secretmanager.SecretManagerServiceClient()
    return client


def _parse_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    """Parse key-value pairs from a local ``.env`` file without mutating ``os.environ``."""
    if not dotenv_path.is_file():
        return {}

    parsed: dict[str, str] = {}
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            parsed[key] = value
    return parsed


class SecretManagerProvider:
    """Layered secret provider supporting GCP Secret Manager, env vars, and ``.env``."""

    def __init__(
        self,
        *,
        gcp_project_id: str | None = None,
        use_secret_manager: bool = False,
        dotenv_path: Path | str | None = None,
        client: SecretManagerClientProtocol | None = None,
        client_factory: Callable[[], SecretManagerClientProtocol] | None = None,
    ) -> None:
        self.gcp_project_id = gcp_project_id.strip() if gcp_project_id else None
        self.use_secret_manager = use_secret_manager
        self.dotenv_path = Path(dotenv_path) if dotenv_path is not None else Path(".env")
        self._client = client
        self._client_factory = client_factory or _default_secret_manager_client_factory

    def __repr__(self) -> str:
        return (
            "SecretManagerProvider("
            f"gcp_project_id={self.gcp_project_id!r}, "
            f"use_secret_manager={self.use_secret_manager!r}, "
            f"dotenv_path={str(self.dotenv_path)!r})"
        )

    def _get_client(self) -> SecretManagerClientProtocol | None:
        if self._client is not None:
            return self._client
        try:
            self._client = self._client_factory()
        except ImportError:
            logger.warning(
                "Optional google-cloud-secret-manager SDK unavailable; "
                "falling back to environment/.env secret lookup."
            )
            return None
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to initialize Secret Manager client (%s); "
                "falling back to environment/.env secret lookup.",
                type(exc).__name__,
            )
            return None
        return self._client

    def _fetch_from_gcp_secret_manager(
        self,
        *,
        secret_name: str,
        version: str = "latest",
    ) -> SecretStr | None:
        if not (self.use_secret_manager and self.gcp_project_id):
            return None

        client = self._get_client()
        if client is None:
            return None

        resource_name = f"projects/{self.gcp_project_id}/secrets/{secret_name}/versions/{version}"
        try:
            response = client.access_secret_version(request={"name": resource_name})
            payload_bytes: bytes = response.payload.data
            value = payload_bytes.decode("utf-8").strip()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Unable to access secret '%s' from Secret Manager (%s); "
                "falling back to environment/.env.",
                secret_name,
                type(exc).__name__,
            )
            return None

        if not value:
            return None

        logger.debug("Resolved secret '%s' from source='gcp_secret_manager'.", secret_name)
        return SecretStr(value)

    def get_secret(
        self,
        *,
        env_var: str,
        fallback_env_vars: Sequence[str] = (),
        secret_name: str | None = None,
        version: str = "latest",
    ) -> SecretStr | None:
        """Resolve a secret using precedence: GCP Secret Manager -> env -> ``.env``."""
        if secret_name:
            sm_secret = self._fetch_from_gcp_secret_manager(
                secret_name=secret_name,
                version=version,
            )
            if sm_secret is not None:
                return sm_secret

        candidate_env_vars = (env_var, *fallback_env_vars)
        for candidate in candidate_env_vars:
            env_value = os.environ.get(candidate, "").strip()
            if env_value:
                logger.debug("Resolved secret for '%s' from source='environment'.", candidate)
                return SecretStr(env_value)

        dotenv_values = _parse_dotenv_file(self.dotenv_path)
        for candidate in candidate_env_vars:
            dotenv_value = dotenv_values.get(candidate, "").strip()
            if dotenv_value:
                logger.debug("Resolved secret for '%s' from source='dotenv'.", candidate)
                return SecretStr(dotenv_value)

        logger.debug("Secret for '%s' was not found in any configured provider.", env_var)
        return None


class VoyagerSettings(BaseSettings):
    """Typed runtime configuration for Voyager Concierge."""

    model_config = SettingsConfigDict(
        env_prefix="VOYAGER_",
        env_file=None,
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = "voyager_concierge"

    # Credentials & GCP integration
    google_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GOOGLE_API_KEY", "VOYAGER_GOOGLE_API_KEY"),
    )
    google_genai_use_vertexai: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "GOOGLE_GENAI_USE_VERTEXAI",
            "VOYAGER_GOOGLE_GENAI_USE_VERTEXAI",
        ),
    )
    gcp_project_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "VOYAGER_GCP_PROJECT_ID",
            "GCP_PROJECT_ID",
            "GOOGLE_CLOUD_PROJECT",
        ),
    )
    gcp_location: str = Field(
        default="us-central1",
        validation_alias=AliasChoices(
            "VOYAGER_GCP_LOCATION",
            "GCP_LOCATION",
            "GOOGLE_CLOUD_LOCATION",
        ),
    )
    agent_engine_id: str | None = None
    use_secret_manager: bool = False
    google_api_key_secret_name: str = "voyager-google-api-key"

    # Observability & privacy defaults (privacy-safe by default)
    capture_message_content_in_spans: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS",
            "VOYAGER_CAPTURE_MESSAGE_CONTENT_IN_SPANS",
        ),
    )
    otel_exporter_mode: OtelExporterMode = "console"
    otlp_endpoint: str | None = None
    enable_cloud_dlp: bool = False
    log_level: str = "INFO"

    # Policy, HITL & context management thresholds
    max_trip_budget_usd: float = Field(default=15000.0, gt=0.0)
    hotel_confirmation_threshold_usd: float = Field(default=250.0, gt=0.0)
    max_context_tokens: int = Field(default=12000, gt=0)
    enable_context_cache: bool = True
    compaction_interval: int = Field(default=5, ge=1)
    compaction_overlap_size: int = Field(default=1, ge=0)
    context_cache_intervals: int = Field(default=10, ge=1)
    context_cache_ttl_seconds: int = Field(default=1800, ge=60)
    context_cache_min_tokens: int = Field(default=2048, ge=0)

    # Session & memory persistence backends
    session_backend: SessionBackend = "sqlite"
    session_db_path: str = "data/sessions.db"
    memory_backend: MemoryBackend = "sqlite"
    memory_db_path: str = "data/memory.db"

    # Strategic model routing tiers
    fast_model: str = "gemini-2.5-flash"
    reasoning_model: str = "gemini-2.5-pro"
    audit_model: str = "gemini-2.5-pro"

    @field_validator("gcp_project_id", "agent_engine_id", "otlp_endpoint", mode="before")
    @classmethod
    def _normalize_empty_optional_str(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("google_api_key", mode="before")
    @classmethod
    def _normalize_empty_secret(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        if isinstance(value, SecretStr) and not value.get_secret_value().strip():
            return None
        return value

    @model_validator(mode="after")
    def _validate_compaction_bounds(self) -> VoyagerSettings:
        if self.compaction_overlap_size >= self.compaction_interval:
            raise ValueError(
                f"compaction_overlap_size ({self.compaction_overlap_size}) must be strictly "
                f"less than compaction_interval ({self.compaction_interval})."
            )
        return self


def apply_runtime_credentials(settings: VoyagerSettings) -> None:
    """Export resolved GenAI or Vertex AI credential settings to ``os.environ`` safely.

    Uses ``os.environ.setdefault`` so explicit process-level overrides are never
    clobbered, and never logs raw secret values.
    """
    if settings.google_genai_use_vertexai:
        os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "TRUE")
        if settings.gcp_project_id:
            os.environ.setdefault("GOOGLE_CLOUD_PROJECT", settings.gcp_project_id)
        if settings.gcp_location:
            os.environ.setdefault("GOOGLE_CLOUD_LOCATION", settings.gcp_location)
        return

    if settings.google_api_key is not None:
        raw_key = settings.google_api_key.get_secret_value().strip()
        if raw_key:
            os.environ.setdefault("GOOGLE_API_KEY", raw_key)


def load_settings(
    *,
    dotenv_path: Path | str | None = None,
    secret_provider: SecretManagerProvider | None = None,
) -> VoyagerSettings:
    """Load :class:`VoyagerSettings` and resolve secrets via :class:`SecretManagerProvider`."""
    resolved_dotenv = Path(dotenv_path) if dotenv_path is not None else Path(".env")
    env_file_arg: Path | None = resolved_dotenv if resolved_dotenv.is_file() else None
    settings = VoyagerSettings(_env_file=env_file_arg)  # type: ignore[call-arg]

    provider = secret_provider or SecretManagerProvider(
        gcp_project_id=settings.gcp_project_id,
        use_secret_manager=settings.use_secret_manager,
        dotenv_path=resolved_dotenv,
    )
    resolved_api_key = provider.get_secret(
        env_var="GOOGLE_API_KEY",
        fallback_env_vars=("VOYAGER_GOOGLE_API_KEY",),
        secret_name=settings.google_api_key_secret_name,
    )
    if resolved_api_key is not None:
        settings = settings.model_copy(update={"google_api_key": resolved_api_key})

    return settings
