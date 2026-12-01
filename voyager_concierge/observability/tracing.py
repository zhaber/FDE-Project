"""OpenTelemetry distributed tracing setup and PII-safe span attribute sanitization."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util.types import AttributeValue

from voyager_concierge.observability.logging import get_logger, log_structured_event
from voyager_concierge.observability.redaction import (
    PIIRedactor,
    TextAndStructureRedactor,
)

if TYPE_CHECKING:
    from voyager_concierge.config import OtelExporterMode, VoyagerSettings

logger = get_logger(__name__)

_DEFAULT_TRACER_NAME = "voyager_concierge"
_ADK_CAPTURE_ENV_VAR = "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS"


@dataclass(frozen=True)
class TracingSetup:
    """Container bundling configured OpenTelemetry tracing primitives."""

    provider: TracerProvider
    tracer: trace.Tracer
    exporter: SpanExporter | None
    exporter_mode: str = "none"
    effective_exporter_mode: str = "none"
    degraded: bool = False


_active_tracing_setup: TracingSetup | None = None


def _truncate_text(text: str, max_length: int) -> str:
    if max_length <= 0 or len(text) <= max_length:
        return text
    if max_length <= 3:
        return text[:max_length]
    return f"{text[: max_length - 3]}..."


def _build_otlp_exporter(otlp_endpoint: str | None) -> SpanExporter:
    """Lazily construct an OTLP gRPC or HTTP span exporter if installed."""
    kwargs: dict[str, Any] = {}
    if otlp_endpoint:
        kwargs["endpoint"] = otlp_endpoint

    try:
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter as GrpcOtlpSpanExporter,
        )

        exporter: SpanExporter = GrpcOtlpSpanExporter(**kwargs)
        return exporter
    except ImportError:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter as HttpOtlpSpanExporter,
        )

        http_exporter: SpanExporter = HttpOtlpSpanExporter(**kwargs)
        return http_exporter


def _build_cloud_trace_exporter(gcp_project_id: str | None) -> SpanExporter:
    """Lazily construct a Google Cloud Trace span exporter if installed."""
    from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter

    kwargs: dict[str, Any] = {}
    if gcp_project_id:
        kwargs["project_id"] = gcp_project_id
    exporter: SpanExporter = CloudTraceSpanExporter(**kwargs)
    return exporter


def configure_tracing(
    service_name: str = "voyager-concierge",
    exporter_mode: OtelExporterMode | None = None,
    gcp_project_id: str | None = None,
    otlp_endpoint: str | None = None,
    *,
    capture_message_content: bool | None = None,
    set_global_provider: bool = False,
    settings: VoyagerSettings | None = None,
) -> TracingSetup:
    """Configure an OpenTelemetry :class:`TracerProvider` with privacy-safe defaults.

    Supports ``"in_memory"``, ``"console"``, ``"otlp"``, ``"cloud_trace"``, and
    ``"none"``. When optional OTLP or Google Cloud Trace exporter packages are
    unavailable (or fail to initialize), logs a structured warning and degrades
    gracefully to a no-op exporter without crashing.
    """
    global _active_tracing_setup

    resolved_mode: str = (
        exporter_mode
        if exporter_mode is not None
        else (settings.otel_exporter_mode if settings is not None else "console")
    )
    resolved_project = (
        gcp_project_id
        if gcp_project_id is not None
        else (settings.gcp_project_id if settings is not None else None)
    )
    resolved_endpoint = (
        otlp_endpoint
        if otlp_endpoint is not None
        else (settings.otlp_endpoint if settings is not None else None)
    )
    resolved_capture = (
        capture_message_content
        if capture_message_content is not None
        else (settings.capture_message_content_in_spans if settings is not None else False)
    )

    if not resolved_capture:
        os.environ.setdefault(_ADK_CAPTURE_ENV_VAR, "false")

    resource_attrs: dict[str, str] = {"service.name": service_name}
    if resolved_project:
        resource_attrs["cloud.provider"] = "gcp"
        resource_attrs["cloud.account.id"] = resolved_project
    provider = TracerProvider(resource=Resource.create(resource_attrs))

    exporter: SpanExporter | None = None
    effective_mode = resolved_mode
    degraded = False

    if resolved_mode == "in_memory":
        exporter = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    elif resolved_mode == "console":
        exporter = ConsoleSpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    elif resolved_mode == "none":
        exporter = None
    elif resolved_mode == "otlp":
        try:
            exporter = _build_otlp_exporter(resolved_endpoint)
            provider.add_span_processor(BatchSpanProcessor(exporter))
        except Exception as exc:  # noqa: BLE001
            exporter = None
            effective_mode = "none"
            degraded = True
            log_structured_event(
                logger,
                "TRACING_EXPORTER_FALLBACK",
                "Optional OTLP exporter unavailable; degrading tracing to no-op exporter.",
                level=logging.WARNING,
                metadata={
                    "requested_mode": resolved_mode,
                    "effective_mode": effective_mode,
                    "error_type": type(exc).__name__,
                },
            )
    elif resolved_mode == "cloud_trace":
        try:
            exporter = _build_cloud_trace_exporter(resolved_project)
            provider.add_span_processor(BatchSpanProcessor(exporter))
        except Exception as exc:  # noqa: BLE001
            exporter = None
            effective_mode = "none"
            degraded = True
            log_structured_event(
                logger,
                "TRACING_EXPORTER_FALLBACK",
                "Optional Cloud Trace exporter unavailable; degrading tracing to no-op exporter.",
                level=logging.WARNING,
                metadata={
                    "requested_mode": resolved_mode,
                    "effective_mode": effective_mode,
                    "error_type": type(exc).__name__,
                },
            )
    else:
        raise ValueError(
            f"Unsupported otel_exporter_mode {resolved_mode!r}; "
            "expected one of 'in_memory', 'console', 'otlp', 'cloud_trace', or 'none'."
        )

    if set_global_provider:
        trace.set_tracer_provider(provider)

    tracer = provider.get_tracer(_DEFAULT_TRACER_NAME)
    setup = TracingSetup(
        provider=provider,
        tracer=tracer,
        exporter=exporter,
        exporter_mode=resolved_mode,
        effective_exporter_mode=effective_mode,
        degraded=degraded,
    )
    _active_tracing_setup = setup
    return setup


def get_tracer(
    name: str = _DEFAULT_TRACER_NAME,
    *,
    provider: TracerProvider | None = None,
) -> trace.Tracer:
    """Return an OpenTelemetry tracer backed by the active or global provider."""
    if provider is not None:
        return provider.get_tracer(name)
    if _active_tracing_setup is not None:
        return _active_tracing_setup.provider.get_tracer(name)
    return trace.get_tracer(name)


def _coerce_span_attribute_value(
    value: Any,
    *,
    redactor: TextAndStructureRedactor,
    max_str_length: int,
) -> AttributeValue | None:
    """Convert a scrubbed value into an OTel-compliant attribute value."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        return _truncate_text(redactor.redact_text(value), max_str_length)

    if isinstance(value, (list, tuple)):
        items = list(value)
        if not items:
            return ()
        if all(isinstance(item, bool) for item in items):
            return tuple(bool(item) for item in items)
        if all(isinstance(item, int) and not isinstance(item, bool) for item in items):
            return tuple(int(item) for item in items)
        if all(isinstance(item, float) for item in items):
            return tuple(float(item) for item in items)
        if all(isinstance(item, str) for item in items):
            return tuple(
                _truncate_text(redactor.redact_text(str(item)), max_str_length) for item in items
            )

    serialized = json.dumps(value, default=str, ensure_ascii=False)
    return _truncate_text(redactor.redact_text(serialized), max_str_length)


def sanitize_span_attributes(
    attrs: Mapping[str, Any],
    redactor: TextAndStructureRedactor | None = None,
    *,
    max_str_length: int = 512,
) -> dict[str, AttributeValue]:
    """Scrub PII/secrets and coerce values to valid OpenTelemetry span attributes."""
    active_redactor: TextAndStructureRedactor = redactor or PIIRedactor()
    scrubbed_mapping = active_redactor.redact_structure(dict(attrs))
    if not isinstance(scrubbed_mapping, Mapping):
        return {}

    sanitized: dict[str, AttributeValue] = {}
    for raw_key, raw_value in scrubbed_mapping.items():
        clean_key = active_redactor.redact_text(str(raw_key))
        coerced = _coerce_span_attribute_value(
            raw_value,
            redactor=active_redactor,
            max_str_length=max_str_length,
        )
        if coerced is not None:
            sanitized[clean_key] = coerced
    return sanitized
