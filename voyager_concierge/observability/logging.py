"""Structured Google Cloud Logging JSON formatter and logging helpers.

Every emitted log entry is a single-line JSON document carrying Cloud Logging
trace-correlation fields and passing message text, metadata payloads, and
exception tracebacks through :class:`~voyager_concierge.observability.redaction.PIIRedactor`.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from opentelemetry import trace

from voyager_concierge.observability.redaction import (
    PIIRedactor,
    TextAndStructureRedactor,
    formatting_redaction_scope,
)

if TYPE_CHECKING:
    from voyager_concierge.config import VoyagerSettings

_SEVERITY_BY_LEVELNO: dict[int, str] = {
    logging.DEBUG: "DEBUG",
    logging.INFO: "INFO",
    logging.WARNING: "WARNING",
    logging.ERROR: "ERROR",
    logging.CRITICAL: "CRITICAL",
}

_STANDARD_LOG_RECORD_ATTRS: frozenset[str] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "message",
        "module",
        "msecs",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)

_RESERVED_STRUCTURED_ATTRS: frozenset[str] = frozenset(
    {
        "event_type",
        "call_id",
        "agent_name",
        "session_id",
        "metadata",
        "trace_id",
        "span_id",
        "trace_sampled",
    }
)


def _map_severity(levelno: int) -> str:
    """Map Python logging levels to Google Cloud Logging severity names."""
    if levelno in _SEVERITY_BY_LEVELNO:
        return _SEVERITY_BY_LEVELNO[levelno]
    if levelno >= logging.CRITICAL:
        return "CRITICAL"
    if levelno >= logging.ERROR:
        return "ERROR"
    if levelno >= logging.WARNING:
        return "WARNING"
    if levelno >= logging.INFO:
        return "INFO"
    if levelno >= logging.DEBUG:
        return "DEBUG"
    return "DEFAULT"


def _resolve_log_level(level: str | int) -> int:
    """Resolve a string or integer log level into a Python ``logging`` level."""
    if isinstance(level, int):
        return level
    normalized = level.strip().upper()
    resolved = logging.getLevelName(normalized)
    if isinstance(resolved, int):
        return resolved
    return logging.INFO


class CloudJsonFormatter(logging.Formatter):
    """Formats :class:`logging.LogRecord` objects as single-line Cloud Logging JSON."""

    def __init__(
        self,
        *,
        redactor: TextAndStructureRedactor | None = None,
        gcp_project_id: str | None = None,
        service_name: str = "voyager-concierge",
    ) -> None:
        super().__init__()
        self._redactor: TextAndStructureRedactor = redactor or PIIRedactor()
        self._gcp_project_id = gcp_project_id.strip() if gcp_project_id else None
        self._service_name = service_name

    def _resolve_trace_fields(
        self,
        record: logging.LogRecord,
    ) -> tuple[str | None, str | None, bool]:
        explicit_trace_id = getattr(record, "trace_id", None)
        explicit_span_id = getattr(record, "span_id", None)
        explicit_sampled = getattr(record, "trace_sampled", None)

        trace_id: str | None = str(explicit_trace_id) if explicit_trace_id else None
        span_id: str | None = str(explicit_span_id) if explicit_span_id else None
        trace_sampled: bool | None = (
            bool(explicit_sampled) if explicit_sampled is not None else None
        )

        if trace_id is None or span_id is None or trace_sampled is None:
            current_span = trace.get_current_span()
            span_ctx = current_span.get_span_context()
            if span_ctx.is_valid:
                if trace_id is None:
                    trace_id = trace.format_trace_id(span_ctx.trace_id)
                if span_id is None:
                    span_id = trace.format_span_id(span_ctx.span_id)
                if trace_sampled is None:
                    trace_sampled = bool(span_ctx.trace_flags.sampled)

        formatted_trace: str | None = None
        if trace_id:
            if self._gcp_project_id and not trace_id.startswith("projects/"):
                formatted_trace = f"projects/{self._gcp_project_id}/traces/{trace_id}"
            else:
                formatted_trace = trace_id

        return formatted_trace, span_id, bool(trace_sampled) if trace_sampled is not None else False

    def _extract_metadata(self, record: logging.LogRecord) -> dict[str, Any]:
        combined: dict[str, Any] = {}
        raw_metadata = getattr(record, "metadata", None)
        if isinstance(raw_metadata, Mapping):
            combined.update(raw_metadata)
        elif raw_metadata is not None:
            combined["value"] = raw_metadata

        for key, value in record.__dict__.items():
            if key in _STANDARD_LOG_RECORD_ATTRS or key in _RESERVED_STRUCTURED_ATTRS:
                continue
            if key.startswith("_"):
                continue
            combined[key] = value

        scrubbed = self._redactor.redact_structure(combined)
        return scrubbed if isinstance(scrubbed, dict) else {"value": scrubbed}

    def _json_default(self, value: Any) -> Any:
        if isinstance(value, (set, frozenset)):
            return sorted((self._redactor.redact_structure(item) for item in value), key=str)
        if isinstance(value, Path):
            return self._redactor.redact_text(str(value))
        if isinstance(value, Enum):
            return value.value
        return self._redactor.redact_text(str(value))

    def _redact_optional_field(self, value: Any) -> str | None:
        if value is None:
            return None
        return self._redactor.redact_text(str(value))

    def format(self, record: logging.LogRecord) -> str:
        """Serialize ``record`` as a single redacted Cloud Logging JSON line."""
        with formatting_redaction_scope():
            timestamp = (
                datetime.fromtimestamp(record.created, tz=UTC).isoformat().replace("+00:00", "Z")
            )
            raw_message = record.getMessage()
            redacted_message = self._redactor.redact_text(raw_message)
            trace_field, span_field, trace_sampled = self._resolve_trace_fields(record)

            payload: dict[str, Any] = {
                "severity": _map_severity(record.levelno),
                "timestamp": timestamp,
                "logger": record.name,
                "service": self._service_name,
                "message": redacted_message,
                "logging.googleapis.com/trace": trace_field,
                "logging.googleapis.com/spanId": span_field,
                "logging.googleapis.com/trace_sampled": trace_sampled,
                "event_type": getattr(record, "event_type", None),
                "call_id": self._redact_optional_field(getattr(record, "call_id", None)),
                "agent_name": self._redact_optional_field(getattr(record, "agent_name", None)),
                "session_id": self._redact_optional_field(getattr(record, "session_id", None)),
                "metadata": self._extract_metadata(record),
            }

            if record.exc_info:
                formatted_exc = self.formatException(record.exc_info)
                payload["exception"] = self._redactor.redact_text(formatted_exc)
            if record.stack_info:
                formatted_stack = self.formatStack(record.stack_info)
                payload["stack_info"] = self._redactor.redact_text(formatted_stack)

            return json.dumps(payload, default=self._json_default, ensure_ascii=False)


def configure_logging(
    *,
    level: str | int | None = None,
    gcp_project_id: str | None = None,
    redactor: TextAndStructureRedactor | None = None,
    logger_name: str = "voyager_concierge",
    stream: TextIO | None = None,
    service_name: str = "voyager-concierge",
    settings: VoyagerSettings | None = None,
) -> logging.Logger:
    """Configure structured Cloud JSON logging on ``logger_name`` idempotently."""
    resolved_level_input: str | int
    if level is not None:
        resolved_level_input = level
    elif settings is not None:
        resolved_level_input = settings.log_level
    else:
        resolved_level_input = "INFO"

    resolved_project = (
        gcp_project_id
        if gcp_project_id is not None
        else (settings.gcp_project_id if settings is not None else None)
    )
    # Keep synchronous log formatting fast and non-blocking by defaulting to local PIIRedactor;
    # explicit CloudDlpRedactor instances remain safe via re-entrancy protection.
    resolved_redactor: TextAndStructureRedactor = (
        redactor if redactor is not None else PIIRedactor()
    )

    target_logger = logging.getLogger(logger_name)
    for existing in list(target_logger.handlers):
        target_logger.removeHandler(existing)
        existing.close()

    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(
        CloudJsonFormatter(
            redactor=resolved_redactor,
            gcp_project_id=resolved_project,
            service_name=service_name,
        )
    )
    target_logger.addHandler(handler)
    target_logger.setLevel(_resolve_log_level(resolved_level_input))
    target_logger.propagate = False
    return target_logger


def get_logger(name: str = "voyager_concierge") -> logging.Logger:
    """Return a named logger participating in the structured logging hierarchy."""
    return logging.getLogger(name)


def log_structured_event(
    logger: logging.Logger,
    event_type: str,
    message: str,
    *,
    level: int = logging.INFO,
    call_id: str | None = None,
    agent_name: str | None = None,
    session_id: str | None = None,
    trace_id: str | None = None,
    span_id: str | None = None,
    trace_sampled: bool | None = None,
    metadata: Mapping[str, Any] | None = None,
    exc_info: Any = None,
) -> None:
    """Emit a structured, PII-scrubbed event record via ``logger``."""
    extra: dict[str, Any] = {
        "event_type": event_type,
        "call_id": call_id,
        "agent_name": agent_name,
        "session_id": session_id,
        "metadata": dict(metadata) if metadata is not None else {},
    }
    if trace_id is not None:
        extra["trace_id"] = trace_id
    if span_id is not None:
        extra["span_id"] = span_id
    if trace_sampled is not None:
        extra["trace_sampled"] = trace_sampled

    logger.log(level, message, extra=extra, exc_info=exc_info)
