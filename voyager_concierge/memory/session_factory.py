"""Persistent ADK session service factory with async SQLite enforcement.

ADK's :class:`~google.adk.sessions.DatabaseSessionService` requires an async
SQLAlchemy driver (``sqlite+aiosqlite:///...``) and fails at runtime when given
a bare synchronous ``sqlite:///...`` URL. This module validates and normalizes
database URLs early, auto-creates parent directories, and dispatches cleanly
across ``sqlite``, ``vertex_ai``, and ``in_memory`` backends.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from google.adk.sessions import (
    BaseSessionService,
    DatabaseSessionService,
    InMemorySessionService,
    VertexAiSessionService,
)
from sqlalchemy.engine.url import make_url
from sqlalchemy.exc import ArgumentError

from voyager_concierge.config import VoyagerSettings
from voyager_concierge.observability.logging import get_logger, log_structured_event

logger = get_logger(__name__)

SUPPORTED_SESSION_BACKENDS: tuple[str, ...] = ("sqlite", "vertex_ai", "in_memory")


def build_async_sqlite_url(
    db_path_or_url: str | Path,
    *,
    ensure_parent_dir: bool = True,
) -> str:
    """Validate and normalize a SQLite path or URL into an async ``sqlite+aiosqlite:///`` URL.

    Args:
        db_path_or_url: Either a filesystem path (e.g. ``"data/sessions.db"``) or
            an explicit async SQLite URL (``"sqlite+aiosqlite:///..."``).
        ensure_parent_dir: When ``True``, automatically creates missing parent
            directories for file-backed SQLite databases.

    Returns:
        A validated ``sqlite+aiosqlite:///...`` SQLAlchemy connection URL.

    Raises:
        ValueError: If the value is empty, uses a synchronous ``sqlite:///`` or
            non-``aiosqlite`` driver, or is malformed.
    """
    raw = str(db_path_or_url).strip()
    if not raw:
        raise ValueError(
            "SQLite session database path/URL must not be empty. "
            "Provide a filesystem path or a 'sqlite+aiosqlite:///...' URL."
        )

    if "://" in raw:
        try:
            parsed = make_url(raw)
        except ArgumentError as exc:
            raise ValueError(
                f"Malformed session database URL '{raw}'. "
                "Use an async SQLite URL starting with 'sqlite+aiosqlite:///'."
            ) from exc

        backend_name = parsed.get_backend_name()
        if backend_name != "sqlite":
            raise ValueError(
                f"Expected a SQLite URL with 'sqlite+aiosqlite:///' for "
                f"session_backend='sqlite', got backend '{backend_name}'."
            )

        driver_name = parsed.get_driver_name()
        if driver_name != "aiosqlite":
            suggested = (
                f"sqlite+aiosqlite:///{parsed.database}"
                if parsed.database
                else "sqlite+aiosqlite:///data/sessions.db"
            )
            raise ValueError(
                f"Synchronous SQLite URL '{raw}' (driver '{driver_name}') is not "
                "supported by ADK DatabaseSessionService. Use an async driver URL "
                f"starting with 'sqlite+aiosqlite:///' (for example, '{suggested}')."
            )

        if ensure_parent_dir and parsed.database and parsed.database != ":memory:":
            Path(parsed.database).expanduser().parent.mkdir(parents=True, exist_ok=True)
        return raw

    if raw == ":memory:":
        return "sqlite+aiosqlite:///:memory:"

    db_path = Path(raw).expanduser()
    if ensure_parent_dir:
        db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite+aiosqlite:///{db_path.as_posix()}"


def create_session_service(
    settings: VoyagerSettings | None = None,
    *,
    db_url: str | Path | None = None,
    agent_engine_id: str | None = None,
) -> BaseSessionService:
    """Instantiate an ADK :class:`BaseSessionService` from :class:`VoyagerSettings`.

    Args:
        settings: Runtime configuration. Defaults to :class:`VoyagerSettings`.
        db_url: Optional explicit override for ``settings.session_db_path`` when
            using the ``sqlite`` backend.
        agent_engine_id: Optional Vertex AI Agent Engine ID override when using
            the ``vertex_ai`` backend. Falls back to ``VOYAGER_AGENT_ENGINE_ID``.

    Returns:
        Configured ADK session service instance.

    Raises:
        ValueError: If the configured backend is unsupported, a synchronous
            SQLite URL is provided, or required Vertex AI settings are missing.
    """
    resolved_settings = settings if settings is not None else VoyagerSettings()
    backend = resolved_settings.session_backend

    if backend == "sqlite":
        target = db_url if db_url is not None else resolved_settings.session_db_path
        resolved_url = build_async_sqlite_url(target, ensure_parent_dir=True)
        log_structured_event(
            logger,
            "SESSION_SERVICE_INITIALIZED",
            "Initialized persistent async SQLite session service.",
            level=logging.INFO,
            metadata={"backend": "sqlite", "driver": "sqlite+aiosqlite"},
        )
        return DatabaseSessionService(db_url=resolved_url)

    if backend == "vertex_ai":
        project_id = resolved_settings.gcp_project_id
        if not project_id:
            raise ValueError(
                "gcp_project_id is required when session_backend='vertex_ai'. "
                "Set VOYAGER_GCP_PROJECT_ID or GOOGLE_CLOUD_PROJECT."
            )
        resolved_engine_id = (
            agent_engine_id
            or getattr(resolved_settings, "agent_engine_id", None)
            or os.environ.get("VOYAGER_AGENT_ENGINE_ID")
            or None
        )
        log_structured_event(
            logger,
            "SESSION_SERVICE_INITIALIZED",
            "Initialized Vertex AI managed session service.",
            level=logging.INFO,
            metadata={
                "backend": "vertex_ai",
                "location": resolved_settings.gcp_location,
            },
        )
        return VertexAiSessionService(
            project=project_id,
            location=resolved_settings.gcp_location,
            agent_engine_id=resolved_engine_id,
        )

    if backend == "in_memory":
        log_structured_event(
            logger,
            "SESSION_SERVICE_INITIALIZED",
            "Initialized ephemeral in-memory session service.",
            level=logging.INFO,
            metadata={"backend": "in_memory"},
        )
        return InMemorySessionService()

    supported = ", ".join(repr(item) for item in SUPPORTED_SESSION_BACKENDS)
    raise ValueError(
        f"Unsupported session_backend '{backend}'. Supported backends are: {supported}."
    )
