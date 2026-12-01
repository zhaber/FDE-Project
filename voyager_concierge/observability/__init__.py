"""Observability core package for Voyager Concierge.

Exports:
- Dual-mode PII redaction (:class:`PIIRedactor`, :class:`CloudDlpRedactor`,
  :func:`create_redactor`)
- Structured Google Cloud JSON logging (:class:`CloudJsonFormatter`,
  :func:`configure_logging`, :func:`get_logger`, :func:`log_structured_event`)
- OpenTelemetry distributed tracing (:class:`TracingSetup`,
  :func:`configure_tracing`, :func:`get_tracer`, :func:`sanitize_span_attributes`)
"""

from __future__ import annotations

from voyager_concierge.observability.logging import (
    CloudJsonFormatter,
    configure_logging,
    get_logger,
    log_structured_event,
)
from voyager_concierge.observability.redaction import (
    CloudDlpRedactor,
    PIIRedactor,
    create_redactor,
)
from voyager_concierge.observability.tracing import (
    TracingSetup,
    configure_tracing,
    get_tracer,
    sanitize_span_attributes,
)

__all__ = [
    "CloudDlpRedactor",
    "CloudJsonFormatter",
    "PIIRedactor",
    "TracingSetup",
    "configure_logging",
    "configure_tracing",
    "create_redactor",
    "get_logger",
    "get_tracer",
    "log_structured_event",
    "sanitize_span_attributes",
]
