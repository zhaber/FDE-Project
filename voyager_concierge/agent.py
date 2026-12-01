"""ADK ``App`` and ``Runner`` assembly entry point for Voyager Concierge.

Exports the module-level ADK discovery objects (:data:`app`, :data:`root_agent`)
and eval state hook (:func:`reset_data`) without requiring ``GOOGLE_API_KEY`` or
creating local SQLite files at import time.

Plugin execution order (invariant):
``[ObservabilityPlugin, SecurityGuardrailPlugin, ContextBudgetPlugin, SelfEvaluationPlugin]``
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps import App, ResumabilityConfig
from google.adk.apps.app import EventsCompactionConfig
from google.adk.memory import BaseMemoryService
from google.adk.models.base_llm import BaseLlm
from google.adk.plugins import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

from voyager_concierge.config import (
    VoyagerSettings,
    apply_runtime_credentials,
    load_settings,
)
from voyager_concierge.memory import (
    AsyncMemoryConsolidator,
    create_memory_service,
    create_session_service,
)
from voyager_concierge.model_router import ModelRouter
from voyager_concierge.observability.logging import (
    CloudJsonFormatter,
    configure_logging,
    get_logger,
    log_structured_event,
)
from voyager_concierge.observability.redaction import (
    TextAndStructureRedactor,
    create_redactor,
)
from voyager_concierge.observability.tracing import TracingSetup, configure_tracing
from voyager_concierge.plugins import (
    ContextBudgetPlugin,
    ObservabilityPlugin,
    SecurityGuardrailPlugin,
    SelfEvaluationPlugin,
)
from voyager_concierge.sub_agents import build_agent_hierarchy
from voyager_concierge.tools import reset_booking_ledger

logger = get_logger(__name__)

_ADK_CAPTURE_ENV_VAR = "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS"
_RUNTIME_BOOTSTRAP_LOCK = threading.RLock()
_runtime_tracing_setup: TracingSetup | None = None
_runtime_tracing_key: tuple[str, str | None, str | None, bool] | None = None


def bootstrap_runtime_observability(
    settings: VoyagerSettings,
    *,
    configure_logging_enabled: bool = True,
    configure_tracing_enabled: bool = True,
    force: bool = False,
) -> TracingSetup | None:
    """Idempotently attach Cloud JSON logging and configure OpenTelemetry tracing.

    Preserves any existing :class:`CloudJsonFormatter` handler (such as test log
    captures) unless ``force=True``, and avoids re-creating tracing providers when
    invoked repeatedly with unchanged exporter settings.
    """
    global _runtime_tracing_setup, _runtime_tracing_key

    with _RUNTIME_BOOTSTRAP_LOCK:
        if configure_logging_enabled:
            pkg_logger = logging.getLogger("voyager_concierge")
            has_cloud_json = any(
                isinstance(getattr(handler, "formatter", None), CloudJsonFormatter)
                for handler in pkg_logger.handlers
            )
            if force or not has_cloud_json:
                configure_logging(settings=settings)

        if not configure_tracing_enabled:
            return _runtime_tracing_setup

        tracing_key = (
            settings.otel_exporter_mode,
            settings.gcp_project_id,
            settings.otlp_endpoint,
            settings.capture_message_content_in_spans,
        )
        if force or _runtime_tracing_setup is None or _runtime_tracing_key != tracing_key:
            _runtime_tracing_setup = configure_tracing(settings=settings)
            _runtime_tracing_key = tracing_key

        return _runtime_tracing_setup


def build_events_compaction_config(
    settings: VoyagerSettings | None = None,
    *,
    summarizer: Any | None = None,
) -> EventsCompactionConfig:
    """Build an ADK 1.x/2.x-safe :class:`EventsCompactionConfig` via field introspection.

    ADK's :class:`EventsCompactionConfig` enforces ``extra="forbid"`` and requires
    paired ``(compaction_interval, overlap_size)`` trigger parameters. Inspecting
    ``model_fields`` ensures compatibility across ADK 1.x and 2.x releases.
    """
    resolved = settings if settings is not None else VoyagerSettings()
    supported_fields = set(EventsCompactionConfig.model_fields.keys())
    kwargs: dict[str, Any] = {}

    if "compaction_interval" in supported_fields:
        kwargs["compaction_interval"] = resolved.compaction_interval
    if "overlap_size" in supported_fields:
        kwargs["overlap_size"] = resolved.compaction_overlap_size
    if summarizer is not None and "summarizer" in supported_fields:
        kwargs["summarizer"] = summarizer

    return EventsCompactionConfig(**kwargs)


def build_context_cache_config(
    settings: VoyagerSettings | None = None,
) -> ContextCacheConfig | None:
    """Build a :class:`ContextCacheConfig` when context caching is enabled, else ``None``."""
    resolved = settings if settings is not None else VoyagerSettings()
    if not resolved.enable_context_cache:
        return None

    supported_fields = set(ContextCacheConfig.model_fields.keys())
    kwargs: dict[str, Any] = {}
    if "cache_intervals" in supported_fields:
        kwargs["cache_intervals"] = resolved.context_cache_intervals
    if "ttl_seconds" in supported_fields:
        kwargs["ttl_seconds"] = resolved.context_cache_ttl_seconds
    if "min_tokens" in supported_fields:
        kwargs["min_tokens"] = resolved.context_cache_min_tokens

    return ContextCacheConfig(**kwargs)


def build_app(
    settings: VoyagerSettings | None = None,
    *,
    model_override: str | BaseLlm | None = None,
    router: ModelRouter | None = None,
    memory_service: BaseMemoryService | None = None,
    consolidator: AsyncMemoryConsolidator | None = None,
    tracer: trace.Tracer | None = None,
    tracer_provider: TracerProvider | None = None,
    redactor: TextAndStructureRedactor | None = None,
    enable_events_compaction: bool = True,
    configure_runtime: bool = True,
) -> App:
    """Assemble the production-hardened ADK :class:`App` with ordered plugins and configs.

    Does not touch SQLite databases or require ``GOOGLE_API_KEY`` unless an explicit
    ``memory_service`` / ``consolidator`` is supplied by the caller.
    """
    resolved_settings = settings if settings is not None else load_settings()
    if not resolved_settings.capture_message_content_in_spans:
        os.environ.setdefault(_ADK_CAPTURE_ENV_VAR, "false")
    if configure_runtime:
        apply_runtime_credentials(resolved_settings)
        bootstrap_runtime_observability(
            resolved_settings,
            configure_tracing_enabled=(tracer is None and tracer_provider is None),
        )

    resolved_redactor: TextAndStructureRedactor = (
        redactor if redactor is not None else create_redactor(resolved_settings)
    )
    resolved_router = (
        router
        if router is not None
        else ModelRouter(resolved_settings, model_override=model_override)
    )

    effective_consolidator = consolidator
    if effective_consolidator is None and memory_service is not None:
        effective_consolidator = AsyncMemoryConsolidator(
            memory_service=memory_service,
            redactor=resolved_redactor,
        )

    hierarchy_root = build_agent_hierarchy(
        resolved_settings,
        resolved_router,
        memory_service=memory_service,
    )

    plugins: list[BasePlugin] = [
        ObservabilityPlugin(
            tracer=tracer,
            tracer_provider=tracer_provider,
            redactor=resolved_redactor,
            settings=resolved_settings,
            consolidator=effective_consolidator,
        ),
        SecurityGuardrailPlugin(
            settings=resolved_settings,
            redactor=resolved_redactor,
        ),
        ContextBudgetPlugin(
            settings=resolved_settings,
        ),
        SelfEvaluationPlugin(
            settings=resolved_settings,
            redactor=resolved_redactor,
        ),
    ]

    events_compaction_config = (
        build_events_compaction_config(resolved_settings) if enable_events_compaction else None
    )
    context_cache_config = build_context_cache_config(resolved_settings)
    resumability_config = ResumabilityConfig(is_resumable=True)

    adk_app = App(
        name=resolved_settings.app_name,
        root_agent=hierarchy_root,
        plugins=plugins,
        events_compaction_config=events_compaction_config,
        context_cache_config=context_cache_config,
        resumability_config=resumability_config,
    )

    log_structured_event(
        logger,
        "APP_ASSEMBLED",
        "Assembled Voyager Concierge ADK App.",
        level=logging.DEBUG,
        agent_name=hierarchy_root.name,
        metadata={
            "app_name": adk_app.name,
            "plugins": [type(plugin).__name__ for plugin in plugins],
            "resumable": resumability_config.is_resumable,
            "events_compaction_enabled": events_compaction_config is not None,
            "context_cache_enabled": context_cache_config is not None,
        },
    )
    return adk_app


def build_runner(
    settings: VoyagerSettings | None = None,
    *,
    app: App | None = None,
    model_override: str | BaseLlm | None = None,
    router: ModelRouter | None = None,
    session_service: BaseSessionService | None = None,
    memory_service: BaseMemoryService | None = None,
    consolidator: AsyncMemoryConsolidator | None = None,
    tracer: trace.Tracer | None = None,
    tracer_provider: TracerProvider | None = None,
    redactor: TextAndStructureRedactor | None = None,
    auto_create_session: bool = False,
    enable_events_compaction: bool = True,
    configure_runtime: bool = True,
) -> Runner:
    """Assemble an ADK :class:`Runner` wired to session, memory, and background consolidation."""
    resolved_settings = settings if settings is not None else load_settings()
    resolved_redactor: TextAndStructureRedactor = (
        redactor if redactor is not None else create_redactor(resolved_settings)
    )

    resolved_session_service = (
        session_service
        if session_service is not None
        else create_session_service(resolved_settings)
    )
    resolved_memory_service = (
        memory_service
        if memory_service is not None
        else create_memory_service(resolved_settings, redactor=resolved_redactor)
    )

    if app is None:
        resolved_consolidator = (
            consolidator
            if consolidator is not None
            else AsyncMemoryConsolidator(
                memory_service=resolved_memory_service,
                redactor=resolved_redactor,
            )
        )
        resolved_app = build_app(
            resolved_settings,
            model_override=model_override,
            router=router,
            memory_service=resolved_memory_service,
            consolidator=resolved_consolidator,
            tracer=tracer,
            tracer_provider=tracer_provider,
            redactor=resolved_redactor,
            enable_events_compaction=enable_events_compaction,
            configure_runtime=configure_runtime,
        )
    else:
        resolved_app = app

    return Runner(
        app=resolved_app,
        session_service=resolved_session_service,
        memory_service=resolved_memory_service,
        auto_create_session=auto_create_session,
    )


def reset_data() -> None:
    """Reset the synthetic booking ledger to an empty state (used by ``adk eval`` and tests)."""
    reset_booking_ledger()
    log_structured_event(
        logger,
        "BOOKING_LEDGER_RESET",
        "Reset synthetic Voyager Concierge booking ledger.",
        level=logging.DEBUG,
    )


app: App = build_app()
if not isinstance(app.root_agent, LlmAgent):
    raise TypeError(f"Expected root_agent to be LlmAgent, got {type(app.root_agent).__name__}")
root_agent: LlmAgent = app.root_agent


__all__ = [
    "app",
    "apply_runtime_credentials",
    "bootstrap_runtime_observability",
    "build_app",
    "build_context_cache_config",
    "build_events_compaction_config",
    "build_runner",
    "reset_data",
    "root_agent",
]
