"""Unified ADK observability plugin: correlated logging, nested OTel spans, and async memory hook.

:class:`ObservabilityPlugin` is registered first in the ADK plugin chain
(``[ObservabilityPlugin, SecurityGuardrailPlugin, ContextBudgetPlugin, SelfEvaluationPlugin]``)
and strictly returns ``None`` from every callback so downstream guardrails,
compaction, and self-evaluation plugins are never short-circuited.

Core guarantees:
1. **Correlated ``AGENT_INTENT`` / ``AGENT_OUTCOME`` Cloud JSON logging** across
   all five execution paths (``SUCCESS``, ``GUIDED_ERROR``, ``EXCEPTION``,
   ``AWAITING_CONFIRMATION``, ``POLICY_BLOCKED``), sharing identical ``call_id``,
   ``trace_id``, and ``span_id`` with non-negative ``latency_ms`` and full PII
   redaction on args, results, messages, and exceptions.
2. **Orphan-free nested OpenTelemetry spans** (``voyager.invocation`` ->
   ``voyager.agent.<name>`` -> ``voyager.model.<model>`` and
   ``voyager.tool.<name>``) constructed exclusively via explicit
   ``tracer.start_span(..., context=...)`` and ``span.end()`` (never
   ``start_as_current_span()`` across async callbacks) for zero ``ContextVar``
   cross-task token errors under concurrent ``asyncio.gather`` runs and
   ``ParallelAgent`` branches.
3. **Pop-once tool call tracking and defensive span draining** in
   ``after_run_callback``, ``on_agent_error_callback``, ``on_run_error_callback``,
   and ``close()`` so exceptions, HITL pauses, and guardrail short-circuits
   (where ADK skips ``after_agent_callback``) never leak unended spans or emit
   duplicate outcome records.
4. **Non-blocking background memory consolidation** via
   :meth:`AsyncMemoryConsolidator.enqueue_turn` in ``after_run_callback`` and
   clean drain/shutdown in :meth:`close`.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import Status, StatusCode

from voyager_concierge.observability.logging import get_logger, log_structured_event
from voyager_concierge.observability.redaction import (
    PIIRedactor,
    TextAndStructureRedactor,
    create_redactor,
)
from voyager_concierge.observability.tracing import get_tracer, sanitize_span_attributes

if TYPE_CHECKING:
    from voyager_concierge.config import VoyagerSettings
    from voyager_concierge.memory.async_worker import AsyncMemoryConsolidator

logger = get_logger(__name__)

_MAX_STATUS_DESCRIPTION_CHARS = 240
_ADK_REQUEST_CONFIRMATION_TOOL = "adk_request_confirmation"

_ACTIVE_PLUGINS_LOCK = threading.RLock()
_ACTIVE_PLUGIN_BY_INVOCATION: dict[str, ObservabilityPlugin] = {}


@dataclass
class _InvocationSpanState:
    """Active span and turn metadata for a single ADK runner invocation."""

    invocation_id: str
    span: trace.Span
    app_name: str
    user_id: str
    session_id: str | None
    root_agent_name: str | None
    started_monotonic: float
    trace_id: str | None
    span_id: str | None
    trace_sampled: bool
    user_text: str = ""
    assistant_texts: list[str] = field(default_factory=list)
    saw_hitl_pause: bool = False
    blocked_by_guardrail: bool = False


@dataclass
class _AgentSpanState:
    """Active span metadata for a single agent execution (branch-isolated)."""

    invocation_id: str
    branch: str | None
    agent_name: str
    call_id: str
    span: trace.Span
    session_id: str | None
    started_monotonic: float
    started_seq: int
    trace_id: str | None
    span_id: str | None
    trace_sampled: bool
    agent_invocation_ctx: Any = None
    saw_model_call: bool = False
    saw_tool_call: bool = False
    saw_hitl_pause: bool = False
    saw_pre_llm_response: bool = False


@dataclass
class _ModelSpanState:
    """Active span metadata for a single LLM invocation."""

    invocation_id: str
    branch: str | None
    agent_name: str
    model_name: str
    span: trace.Span
    session_id: str | None
    started_monotonic: float
    started_seq: int
    trace_id: str | None
    span_id: str | None
    trace_sampled: bool


@dataclass
class _ToolCallState:
    """Pop-once active span and correlation metadata for a single tool invocation."""

    invocation_id: str
    branch: str | None
    agent_name: str | None
    tool_name: str
    call_id: str
    call_key: str
    span: trace.Span
    session_id: str | None
    started_monotonic: float
    started_seq: int
    trace_id: str | None
    span_id: str | None
    trace_sampled: bool


def _format_span_context(span: trace.Span) -> tuple[str | None, str | None, bool]:
    """Return ``(trace_id_hex, span_id_hex, trace_sampled)`` for ``span``."""
    span_ctx = span.get_span_context()
    if span_ctx.is_valid:
        return (
            f"{span_ctx.trace_id:032x}",
            f"{span_ctx.span_id:016x}",
            bool(span_ctx.trace_flags.sampled),
        )
    return None, None, False


def _elapsed_ms(started_monotonic: float) -> float:
    """Return non-negative elapsed wall-clock latency in milliseconds."""
    return max(0.0, round((time.perf_counter() - started_monotonic) * 1000.0, 3))


def _extract_visible_text(content: types.Content | None) -> str:
    """Extract non-thought text chunks from a :class:`types.Content` message."""
    if content is None or not content.parts:
        return ""
    chunks = [
        part.text for part in content.parts if part.text and not getattr(part, "thought", False)
    ]
    return "\n".join(chunks).strip()


def _extract_session_fields(
    context: InvocationContext | CallbackContext | ToolContext,
) -> tuple[str, str, str | None]:
    """Safely extract ``(app_name, user_id, session_id)`` from an ADK context."""
    session = getattr(context, "session", None)
    if session is None:
        return "voyager_concierge", "anonymous", None
    app_name = str(getattr(session, "app_name", None) or "voyager_concierge")
    user_id = str(getattr(session, "user_id", None) or "anonymous")
    raw_session_id = getattr(session, "id", None)
    session_id = str(raw_session_id) if raw_session_id else None
    return app_name, user_id, session_id


def _extract_session_id(context: InvocationContext | CallbackContext | ToolContext) -> str | None:
    """Safely extract the current ADK session identifier if available."""
    _, _, session_id = _extract_session_fields(context)
    return session_id


def _set_span_attributes(
    span: trace.Span,
    attributes: Mapping[str, Any],
    redactor: TextAndStructureRedactor,
) -> None:
    """Apply PII-sanitized attributes to ``span``."""
    sanitized = sanitize_span_attributes(attributes, redactor)
    for key, value in sanitized.items():
        span.set_attribute(key, value)


def _record_scrubbed_exception(
    span: trace.Span,
    error: BaseException,
    redactor: TextAndStructureRedactor,
) -> tuple[str, str]:
    """Record ``error`` on ``span`` with PII-scrubbed message and stacktrace."""
    module = type(error).__module__
    qualname = type(error).__qualname__
    otel_exc_type = f"{module}.{qualname}" if module and module != "builtins" else qualname
    scrubbed_message = redactor.redact_text(str(error))
    raw_stack = "".join(traceback.format_exception(error))
    scrubbed_stack = redactor.redact_text(raw_stack)

    span.record_exception(
        error,
        attributes={
            "exception.type": otel_exc_type,
            "exception.message": scrubbed_message,
            "exception.stacktrace": scrubbed_stack,
            "exception.escaped": "False",
        },
    )
    return type(error).__name__, scrubbed_message


def _classify_tool_outcome(
    tool_name: str,
    result: Any,
    tool_context: ToolContext,
) -> tuple[str, str | None, int]:
    """Classify a completed tool result into ``(outcome_status, error_code, log_level)``."""
    actions = getattr(tool_context, "actions", None)
    requested_confirmations = getattr(actions, "requested_tool_confirmations", None)
    if requested_confirmations:
        return "AWAITING_CONFIRMATION", None, logging.INFO

    if tool_name == _ADK_REQUEST_CONFIRMATION_TOOL:
        return "AWAITING_CONFIRMATION", None, logging.INFO

    error_code_str: str | None = None
    raw_status = ""
    if isinstance(result, Mapping):
        raw_status = str(result.get("status") or "").strip()
        raw_error_code = result.get("error_code")
        error_code_str = str(raw_error_code).strip() if raw_error_code else None
        if error_code_str and error_code_str.upper() == "POLICY_VIOLATION":
            return "POLICY_BLOCKED", "POLICY_VIOLATION", logging.WARNING

    tool_confirmation = getattr(tool_context, "tool_confirmation", None)
    if tool_confirmation is not None and not getattr(tool_confirmation, "confirmed", True):
        return "CANCELLED_BY_USER", None, logging.INFO

    if isinstance(result, Mapping):
        if raw_status.upper() == "PENDING_CONFIRMATION":
            return "AWAITING_CONFIRMATION", None, logging.INFO
        if raw_status.upper() == "CANCELLED_BY_USER":
            return "CANCELLED_BY_USER", None, logging.INFO

        if raw_status.lower() == "error" or error_code_str or bool(result.get("error")):
            return "GUIDED_ERROR", error_code_str or "TOOL_ERROR", logging.WARNING

    return "SUCCESS", None, logging.INFO


def _event_requests_confirmation(event: Event) -> bool:
    """Return ``True`` when ``event`` carries an ADK HITL confirmation request."""
    actions = getattr(event, "actions", None)
    if getattr(actions, "requested_tool_confirmations", None):
        return True
    content = getattr(event, "content", None)
    parts = getattr(content, "parts", None) or []
    for part in parts:
        fc = getattr(part, "function_call", None)
        if fc is not None and fc.name == _ADK_REQUEST_CONFIRMATION_TOOL:
            return True
    return False


class ObservabilityPlugin(BasePlugin):
    """ADK plugin providing correlated JSON telemetry, nested OTel tracing, and memory hooks."""

    def __init__(
        self,
        *,
        name: str = "voyager_observability",
        tracer: trace.Tracer | None = None,
        tracer_provider: TracerProvider | None = None,
        redactor: TextAndStructureRedactor | None = None,
        settings: VoyagerSettings | None = None,
        consolidator: AsyncMemoryConsolidator | None = None,
        capture_message_content: bool | None = None,
    ) -> None:
        super().__init__(name=name)
        if tracer is not None:
            self._explicit_tracer: trace.Tracer | None = tracer
        elif tracer_provider is not None:
            self._explicit_tracer = get_tracer(provider=tracer_provider)
        else:
            self._explicit_tracer = None

        self._redactor: TextAndStructureRedactor = (
            redactor
            if redactor is not None
            else (create_redactor(settings) if settings is not None else PIIRedactor())
        )
        self._consolidator = consolidator
        self._capture_message_content: bool = (
            bool(capture_message_content)
            if capture_message_content is not None
            else (settings.capture_message_content_in_spans if settings is not None else False)
        )

        self._lock = threading.RLock()
        self._seq_counter = 0
        self._pending_user_texts: dict[str, str] = {}
        self._invocations: dict[str, _InvocationSpanState] = {}
        self._agent_spans: dict[tuple[str, str | None, str], list[_AgentSpanState]] = {}
        self._model_spans: dict[tuple[str, str | None, str], list[_ModelSpanState]] = {}
        self._tool_calls: dict[tuple[str, str], _ToolCallState] = {}
        self._fallback_tool_keys: dict[tuple[str, str | None, str, str], deque[str]] = {}

    def _get_tracer(self) -> trace.Tracer:
        """Return the configured tracer or fall back to the active tracing provider."""
        if self._explicit_tracer is not None:
            return self._explicit_tracer
        return get_tracer()

    def _next_seq(self) -> int:
        """Allocate a monotonically increasing sequence number under ``_lock``."""
        with self._lock:
            self._seq_counter += 1
            return self._seq_counter

    @property
    def active_span_count(self) -> int:
        """Total number of currently open (unended) spans tracked by this plugin."""
        with self._lock:
            agent_total = sum(len(stack) for stack in self._agent_spans.values())
            model_total = sum(len(stack) for stack in self._model_spans.values())
            return len(self._invocations) + agent_total + model_total + len(self._tool_calls)

    def _register_invocation(self, invocation_id: str) -> None:
        """Register this plugin instance as the active trace provider for ``invocation_id``."""
        with _ACTIVE_PLUGINS_LOCK:
            _ACTIVE_PLUGIN_BY_INVOCATION[invocation_id] = self

    def _unregister_invocation(self, invocation_id: str) -> None:
        """Remove this plugin's active trace registration for ``invocation_id``."""
        with _ACTIVE_PLUGINS_LOCK:
            if _ACTIVE_PLUGIN_BY_INVOCATION.get(invocation_id) is self:
                _ACTIVE_PLUGIN_BY_INVOCATION.pop(invocation_id, None)

    def _resolve_active_trace_context(
        self,
        *,
        invocation_id: str,
        branch: str | None = None,
        agent_name: str | None = None,
        call_id: str | None = None,
    ) -> tuple[str | None, str | None, bool | None]:
        """Resolve the most specific active ``(trace_id, span_id, trace_sampled)``."""
        with self._lock:
            if call_id:
                tool_state = self._tool_calls.get((invocation_id, str(call_id)))
                if tool_state is not None and tool_state.trace_id is not None:
                    return tool_state.trace_id, tool_state.span_id, tool_state.trace_sampled

            candidates: list[tuple[int, str | None, str | None, bool]] = []
            for tool_state in self._tool_calls.values():
                if (
                    tool_state.invocation_id == invocation_id
                    and tool_state.branch == branch
                    and (agent_name is None or tool_state.agent_name == agent_name)
                    and tool_state.trace_id is not None
                ):
                    candidates.append(
                        (
                            tool_state.started_seq,
                            tool_state.trace_id,
                            tool_state.span_id,
                            tool_state.trace_sampled,
                        )
                    )

            if agent_name:
                model_stack = self._model_spans.get((invocation_id, branch, agent_name))
                if model_stack and model_stack[-1].trace_id is not None:
                    m_state = model_stack[-1]
                    candidates.append(
                        (
                            m_state.started_seq,
                            m_state.trace_id,
                            m_state.span_id,
                            m_state.trace_sampled,
                        )
                    )

            agent_state = self._resolve_agent_state_locked(
                invocation_id=invocation_id,
                branch=branch,
                agent_name=agent_name,
            )
            if agent_state is not None and agent_state.trace_id is not None:
                candidates.append(
                    (
                        agent_state.started_seq,
                        agent_state.trace_id,
                        agent_state.span_id,
                        agent_state.trace_sampled,
                    )
                )

            if candidates:
                _, best_trace_id, best_span_id, best_sampled = max(candidates, key=lambda c: c[0])
                return best_trace_id, best_span_id, best_sampled

            inv_state = self._invocations.get(invocation_id)
            if inv_state is not None and inv_state.trace_id is not None:
                return inv_state.trace_id, inv_state.span_id, inv_state.trace_sampled

        return None, None, None

    @classmethod
    def get_active_trace_context(
        cls,
        invocation_id: str | None,
        *,
        branch: str | None = None,
        agent_name: str | None = None,
        call_id: str | None = None,
    ) -> tuple[str | None, str | None, bool | None]:
        """Look up active ``(trace_id, span_id, trace_sampled)`` for companion plugins."""
        if not invocation_id:
            return None, None, None
        with _ACTIVE_PLUGINS_LOCK:
            plugin = _ACTIVE_PLUGIN_BY_INVOCATION.get(invocation_id)
        if plugin is None:
            return None, None, None
        return plugin._resolve_active_trace_context(
            invocation_id=invocation_id,
            branch=branch,
            agent_name=agent_name,
            call_id=call_id,
        )

    # ------------------------------------------------------------------
    # Internal parent resolution & span lifecycle helpers
    # ------------------------------------------------------------------

    def _resolve_parent_for_agent_locked(
        self,
        *,
        invocation_id: str,
        branch: str | None,
        agent: BaseAgent,
    ) -> trace.Span | None:
        """Find the nearest active parent span for a starting agent (caller holds ``_lock``)."""
        parent_agent = getattr(agent, "parent_agent", None)
        parent_name = getattr(parent_agent, "name", None) if parent_agent is not None else None

        if parent_name:
            best_match: _AgentSpanState | None = None
            best_score = -1
            for (inv_id, active_branch, active_name), stack in self._agent_spans.items():
                if inv_id != invocation_id or active_name != parent_name or not stack:
                    continue
                if active_branch == branch:
                    score = 10_000
                elif active_branch is None:
                    score = 0
                elif branch is not None and branch.startswith(f"{active_branch}."):
                    score = len(active_branch)
                else:
                    continue
                candidate = stack[-1]
                if score > best_score or (
                    score == best_score
                    and best_match is not None
                    and candidate.started_seq > best_match.started_seq
                ):
                    best_score = score
                    best_match = candidate
            if best_match is not None:
                return best_match.span

        # Fallback: most recent active agent span on the exact same (invocation_id, branch).
        same_branch_candidates = [
            stack[-1]
            for (inv_id, active_branch, _), stack in self._agent_spans.items()
            if inv_id == invocation_id and active_branch == branch and stack
        ]
        if same_branch_candidates:
            return max(same_branch_candidates, key=lambda item: item.started_seq).span

        inv_state = self._invocations.get(invocation_id)
        return inv_state.span if inv_state is not None else None

    def _resolve_agent_state_locked(
        self,
        *,
        invocation_id: str,
        branch: str | None,
        agent_name: str | None,
    ) -> _AgentSpanState | None:
        """Locate the active agent span state for ``(invocation_id, branch, agent_name)``."""
        if agent_name:
            stack = self._agent_spans.get((invocation_id, branch, agent_name))
            if stack:
                return stack[-1]

        same_branch = [
            stack[-1]
            for (inv_id, active_branch, _), stack in self._agent_spans.items()
            if inv_id == invocation_id and active_branch == branch and stack
        ]
        if same_branch:
            return max(same_branch, key=lambda item: item.started_seq)
        return None

    def _resolve_parent_for_child_locked(
        self,
        *,
        invocation_id: str,
        branch: str | None,
        agent_name: str | None,
    ) -> trace.Span | None:
        """Resolve parent span for a model or tool span (agent span -> invocation span -> None)."""
        agent_state = self._resolve_agent_state_locked(
            invocation_id=invocation_id,
            branch=branch,
            agent_name=agent_name,
        )
        if agent_state is not None:
            return agent_state.span
        inv_state = self._invocations.get(invocation_id)
        return inv_state.span if inv_state is not None else None

    def _pop_tool_state(
        self,
        *,
        invocation_id: str,
        branch: str | None,
        agent_name: str | None,
        tool_name: str,
        function_call_id: str | None,
    ) -> _ToolCallState | None:
        """Pop an active tool call state strictly once."""
        with self._lock:
            if function_call_id:
                return self._tool_calls.pop((invocation_id, str(function_call_id)), None)

            fallback_bucket = (invocation_id, branch, agent_name or "", tool_name)
            queue = self._fallback_tool_keys.get(fallback_bucket)
            if not queue:
                return None
            call_key = queue.popleft()
            if not queue:
                self._fallback_tool_keys.pop(fallback_bucket, None)
            return self._tool_calls.pop((invocation_id, call_key), None)

    def _close_tool_state_with_exception(
        self,
        state: _ToolCallState,
        error: BaseException,
    ) -> None:
        """Record a scrubbed exception on ``state.span``, end it once, and emit AGENT_OUTCOME."""
        latency_ms = _elapsed_ms(state.started_monotonic)
        error_type, scrubbed_msg = _record_scrubbed_exception(state.span, error, self._redactor)
        status_desc = f"{error_type}: {scrubbed_msg}"[:_MAX_STATUS_DESCRIPTION_CHARS]

        _set_span_attributes(
            state.span,
            {
                "voyager.outcome_status": "EXCEPTION",
                "voyager.error_type": error_type,
                "voyager.latency_ms": latency_ms,
            },
            self._redactor,
        )
        state.span.set_status(Status(StatusCode.ERROR, status_desc))
        state.span.end()

        log_structured_event(
            logger,
            "AGENT_OUTCOME",
            f"Tool '{state.tool_name}' raised unhandled {error_type}: {scrubbed_msg}",
            level=logging.ERROR,
            call_id=state.call_id,
            agent_name=state.agent_name,
            session_id=state.session_id,
            trace_id=state.trace_id,
            span_id=state.span_id,
            trace_sampled=state.trace_sampled,
            metadata={
                "invocation_id": state.invocation_id,
                "branch": state.branch,
                "tool_name": state.tool_name,
                "outcome_status": "EXCEPTION",
                "error_type": error_type,
                "error_message": scrubbed_msg,
                "latency_ms": latency_ms,
            },
        )

    def _close_model_state_with_exception(
        self,
        state: _ModelSpanState,
        error: BaseException,
    ) -> None:
        """Record a scrubbed exception on a model span and end it once."""
        latency_ms = _elapsed_ms(state.started_monotonic)
        error_type, scrubbed_msg = _record_scrubbed_exception(state.span, error, self._redactor)
        status_desc = f"{error_type}: {scrubbed_msg}"[:_MAX_STATUS_DESCRIPTION_CHARS]

        _set_span_attributes(
            state.span,
            {
                "voyager.outcome_status": "EXCEPTION",
                "voyager.error_type": error_type,
                "voyager.latency_ms": latency_ms,
            },
            self._redactor,
        )
        state.span.set_status(Status(StatusCode.ERROR, status_desc))
        state.span.end()

    def _close_drained_tool_state(
        self,
        state: _ToolCallState,
        outcome_status: str,
    ) -> None:
        """Close an unended tool span during defensive draining and emit ``AGENT_OUTCOME``."""
        latency_ms = _elapsed_ms(state.started_monotonic)
        _set_span_attributes(
            state.span,
            {
                "voyager.outcome_status": outcome_status,
                "voyager.latency_ms": latency_ms,
                "voyager.span_drained": True,
            },
            self._redactor,
        )
        state.span.set_status(
            Status(StatusCode.ERROR, outcome_status)
            if outcome_status in ("POLICY_BLOCKED", "EXCEPTION")
            else Status(StatusCode.OK)
        )
        state.span.end()

        log_structured_event(
            logger,
            "AGENT_OUTCOME",
            f"Drained unended tool '{state.tool_name}' with outcome '{outcome_status}'.",
            level=(
                logging.WARNING
                if outcome_status in ("POLICY_BLOCKED", "EXCEPTION")
                else logging.INFO
            ),
            call_id=state.call_id,
            agent_name=state.agent_name,
            session_id=state.session_id,
            trace_id=state.trace_id,
            span_id=state.span_id,
            trace_sampled=state.trace_sampled,
            metadata={
                "invocation_id": state.invocation_id,
                "branch": state.branch,
                "tool_name": state.tool_name,
                "outcome_status": outcome_status,
                "latency_ms": latency_ms,
                "span_drained": True,
            },
        )

    def _close_drained_model_state(
        self,
        state: _ModelSpanState,
        outcome_status: str,
    ) -> None:
        """Close an unended model span during defensive draining."""
        latency_ms = _elapsed_ms(state.started_monotonic)
        _set_span_attributes(
            state.span,
            {
                "voyager.outcome_status": outcome_status,
                "voyager.latency_ms": latency_ms,
                "voyager.span_drained": True,
            },
            self._redactor,
        )
        state.span.set_status(Status(StatusCode.OK))
        state.span.end()

    def _drain_agent_children(
        self,
        *,
        invocation_id: str,
        branch: str | None,
        agent_name: str,
        outcome_status: str,
        error: BaseException | None = None,
    ) -> None:
        """Close any unended tool and model spans scoped to a specific agent execution."""
        with self._lock:
            dangling_tools: list[_ToolCallState] = []
            for key in list(self._tool_calls.keys()):
                item = self._tool_calls[key]
                if (
                    item.invocation_id == invocation_id
                    and item.branch == branch
                    and item.agent_name == agent_name
                ):
                    dangling_tools.append(self._tool_calls.pop(key))
            dangling_tools.sort(key=lambda item: item.started_seq, reverse=True)

            for bucket in list(self._fallback_tool_keys.keys()):
                if bucket[0] == invocation_id and bucket[1] == branch and bucket[2] == agent_name:
                    self._fallback_tool_keys.pop(bucket, None)

            dangling_models = list(
                reversed(self._model_spans.pop((invocation_id, branch, agent_name), []))
            )

        for tool_state in dangling_tools:
            if error is not None:
                self._close_tool_state_with_exception(tool_state, error)
            else:
                self._close_drained_tool_state(tool_state, outcome_status)

        for model_state in dangling_models:
            if error is not None:
                self._close_model_state_with_exception(model_state, error)
            else:
                self._close_drained_model_state(model_state, outcome_status)

    def _drain_invocation_children(
        self,
        *,
        invocation_id: str,
        inv_state: _InvocationSpanState | None,
        end_invocation: bool,
        error: BaseException | None = None,
    ) -> bool:
        """Drain remaining tool -> model -> agent spans for ``invocation_id`` in child-first order.

        Returns ``True`` when at least one unended agent span was drained due to
        a ``before_agent_callback`` guardrail short-circuit (``POLICY_BLOCKED``).
        """
        with self._lock:
            dangling_tools: list[_ToolCallState] = []
            for key in list(self._tool_calls.keys()):
                if key[0] == invocation_id:
                    dangling_tools.append(self._tool_calls.pop(key))
            dangling_tools.sort(key=lambda item: item.started_seq, reverse=True)

            for bucket in list(self._fallback_tool_keys.keys()):
                if bucket[0] == invocation_id:
                    self._fallback_tool_keys.pop(bucket, None)

            dangling_models: list[_ModelSpanState] = []
            for mkey in list(self._model_spans.keys()):
                if mkey[0] == invocation_id:
                    dangling_models.extend(self._model_spans.pop(mkey))
            dangling_models.sort(key=lambda item: item.started_seq, reverse=True)

            dangling_agents: list[_AgentSpanState] = []
            for akey in list(self._agent_spans.keys()):
                if akey[0] == invocation_id:
                    dangling_agents.extend(self._agent_spans.pop(akey))
            dangling_agents.sort(key=lambda item: item.started_seq, reverse=True)

        saw_hitl_pause = inv_state.saw_hitl_pause if inv_state is not None else False
        policy_blocked_agent = False

        # 1. Close remaining tool spans first.
        for tool_state in dangling_tools:
            if error is not None:
                self._close_tool_state_with_exception(tool_state, error)
            else:
                tool_outcome = (
                    "AWAITING_CONFIRMATION"
                    if saw_hitl_pause
                    else ("POLICY_BLOCKED" if end_invocation else "SUCCESS")
                )
                self._close_drained_tool_state(tool_state, tool_outcome)

        # 2. Close remaining model spans next.
        for model_state in dangling_models:
            if error is not None:
                self._close_model_state_with_exception(model_state, error)
            else:
                model_outcome = "AWAITING_CONFIRMATION" if saw_hitl_pause else "SUCCESS"
                self._close_drained_model_state(model_state, model_outcome)

        # 3. Close remaining agent spans in reverse start order (children before parents).
        for agent_state in dangling_agents:
            latency_ms = _elapsed_ms(agent_state.started_monotonic)
            if error is not None:
                error_type, scrubbed_msg = _record_scrubbed_exception(
                    agent_state.span, error, self._redactor
                )
                status_desc = f"{error_type}: {scrubbed_msg}"[:_MAX_STATUS_DESCRIPTION_CHARS]
                _set_span_attributes(
                    agent_state.span,
                    {
                        "voyager.outcome_status": "EXCEPTION",
                        "voyager.error_type": error_type,
                        "voyager.latency_ms": latency_ms,
                        "voyager.span_drained": True,
                    },
                    self._redactor,
                )
                agent_state.span.set_status(Status(StatusCode.ERROR, status_desc))
                agent_state.span.end()
                continue

            if saw_hitl_pause or agent_state.saw_hitl_pause:
                _set_span_attributes(
                    agent_state.span,
                    {
                        "voyager.outcome_status": "AWAITING_CONFIRMATION",
                        "voyager.latency_ms": latency_ms,
                        "voyager.span_drained": True,
                    },
                    self._redactor,
                )
                agent_state.span.set_status(Status(StatusCode.OK))
                agent_state.span.end()
                continue

            agent_end_invocation = (
                end_invocation
                or bool(getattr(agent_state.agent_invocation_ctx, "end_invocation", False))
                or agent_state.saw_pre_llm_response
            )
            if (
                agent_end_invocation
                and not agent_state.saw_model_call
                and not agent_state.saw_tool_call
            ):
                policy_blocked_agent = True
                _set_span_attributes(
                    agent_state.span,
                    {
                        "voyager.outcome_status": "POLICY_BLOCKED",
                        "voyager.latency_ms": latency_ms,
                        "voyager.span_drained": True,
                    },
                    self._redactor,
                )
                agent_state.span.set_status(Status(StatusCode.ERROR, "POLICY_BLOCKED"))
                agent_state.span.end()

                log_structured_event(
                    logger,
                    "AGENT_OUTCOME",
                    (
                        f"Agent '{agent_state.agent_name}' short-circuited before LLM "
                        "invocation with outcome 'POLICY_BLOCKED'."
                    ),
                    level=logging.WARNING,
                    call_id=agent_state.call_id,
                    agent_name=agent_state.agent_name,
                    session_id=agent_state.session_id,
                    trace_id=agent_state.trace_id,
                    span_id=agent_state.span_id,
                    trace_sampled=agent_state.trace_sampled,
                    metadata={
                        "invocation_id": invocation_id,
                        "branch": agent_state.branch,
                        "outcome_status": "POLICY_BLOCKED",
                        "latency_ms": latency_ms,
                        "reason": "before_agent_callback_short_circuit",
                    },
                )
                continue

            _set_span_attributes(
                agent_state.span,
                {
                    "voyager.outcome_status": "SUCCESS",
                    "voyager.latency_ms": latency_ms,
                    "voyager.span_drained": True,
                },
                self._redactor,
            )
            agent_state.span.set_status(Status(StatusCode.OK))
            agent_state.span.end()

        return policy_blocked_agent

    # ------------------------------------------------------------------
    # ADK BasePlugin Callbacks (keyword-only args; ALWAYS return None)
    # ------------------------------------------------------------------

    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> types.Content | None:
        """Capture scrubbed inbound user text for non-blocking memory consolidation."""
        raw_text = _extract_visible_text(user_message)
        if raw_text:
            scrubbed = self._redactor.redact_text(raw_text)
            inv_id = invocation_context.invocation_id
            with self._lock:
                inv_state = self._invocations.get(inv_id)
                if inv_state is not None:
                    inv_state.user_text = scrubbed
                else:
                    self._pending_user_texts[inv_id] = scrubbed
        return None

    async def before_run_callback(
        self,
        *,
        invocation_context: InvocationContext,
    ) -> types.Content | None:
        """Start root ``voyager.invocation`` span with an isolated OTel Context."""
        invocation_id = invocation_context.invocation_id
        app_name, user_id, session_id = _extract_session_fields(invocation_context)
        root_agent = getattr(invocation_context, "agent", None)
        root_agent_name = getattr(root_agent, "name", None) if root_agent is not None else None

        attrs: dict[str, Any] = {
            "voyager.component": "invocation",
            "voyager.invocation_id": invocation_id,
            "voyager.app_name": app_name,
            "voyager.session_id": session_id,
            "voyager.root_agent": root_agent_name,
        }
        span = self._get_tracer().start_span(
            "voyager.invocation",
            context=Context(),
            attributes=sanitize_span_attributes(attrs, self._redactor),
        )
        trace_id, span_id, trace_sampled = _format_span_context(span)

        with self._lock:
            user_text = self._pending_user_texts.pop(invocation_id, "")
            if not user_text:
                raw_user = _extract_visible_text(getattr(invocation_context, "user_content", None))
                if raw_user:
                    user_text = self._redactor.redact_text(raw_user)

            self._invocations[invocation_id] = _InvocationSpanState(
                invocation_id=invocation_id,
                span=span,
                app_name=app_name,
                user_id=user_id,
                session_id=session_id,
                root_agent_name=root_agent_name,
                started_monotonic=time.perf_counter(),
                trace_id=trace_id,
                span_id=span_id,
                trace_sampled=trace_sampled,
                user_text=user_text,
            )
        self._register_invocation(invocation_id)
        return None

    async def on_event_callback(
        self,
        *,
        invocation_context: InvocationContext,
        event: Event,
    ) -> Event | None:
        """Track HITL pause events and collect scrubbed assistant text for memory consolidation."""
        invocation_id = invocation_context.invocation_id
        is_hitl_event = _event_requests_confirmation(event)
        visible_text = (
            _extract_visible_text(event.content)
            if event.author != "user" and not getattr(event, "partial", False)
            else ""
        )
        scrubbed_text = self._redactor.redact_text(visible_text) if visible_text else ""

        with self._lock:
            inv_state = self._invocations.get(invocation_id)
            if inv_state is not None:
                agent_state = self._resolve_agent_state_locked(
                    invocation_id=invocation_id,
                    branch=getattr(event, "branch", None),
                    agent_name=getattr(event, "author", None),
                )
                if is_hitl_event:
                    inv_state.saw_hitl_pause = True
                    if agent_state is not None:
                        agent_state.saw_hitl_pause = True
                if scrubbed_text:
                    inv_state.assistant_texts.append(scrubbed_text)
                    if (
                        agent_state is not None
                        and not is_hitl_event
                        and not agent_state.saw_model_call
                        and not agent_state.saw_tool_call
                    ):
                        agent_state.saw_pre_llm_response = True
        return None

    async def before_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        """Start branch-isolated ``voyager.agent.<name>`` span linked to its parent span."""
        invocation_id = callback_context.invocation_id
        branch = callback_context.branch
        agent_name = getattr(agent, "name", None) or callback_context.agent_name
        session_id = _extract_session_id(callback_context)

        with self._lock:
            parent_span = self._resolve_parent_for_agent_locked(
                invocation_id=invocation_id,
                branch=branch,
                agent=agent,
            )
            inv_state = self._invocations.get(invocation_id)
            if inv_state is not None and not inv_state.user_text:
                raw_user = _extract_visible_text(callback_context.user_content)
                if raw_user:
                    inv_state.user_text = self._redactor.redact_text(raw_user)

        parent_ctx = trace.set_span_in_context(parent_span) if parent_span is not None else None
        span = self._get_tracer().start_span(
            f"voyager.agent.{agent_name}",
            context=parent_ctx,
            attributes=sanitize_span_attributes(
                {
                    "voyager.component": "agent",
                    "voyager.agent.name": agent_name,
                    "voyager.agent.type": type(agent).__name__,
                    "voyager.invocation_id": invocation_id,
                    "voyager.session_id": session_id,
                    "voyager.branch": branch,
                },
                self._redactor,
            ),
        )
        trace_id, span_id, trace_sampled = _format_span_context(span)
        seq = self._next_seq()
        state = _AgentSpanState(
            invocation_id=invocation_id,
            branch=branch,
            agent_name=agent_name,
            call_id=f"agent-{invocation_id}-{seq}",
            span=span,
            session_id=session_id,
            started_monotonic=time.perf_counter(),
            started_seq=seq,
            trace_id=trace_id,
            span_id=span_id,
            trace_sampled=trace_sampled,
            agent_invocation_ctx=getattr(callback_context, "_invocation_context", None),
        )
        with self._lock:
            self._agent_spans.setdefault((invocation_id, branch, agent_name), []).append(state)
        self._register_invocation(invocation_id)
        return None

    async def after_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        """Close the active ``voyager.agent.<name>`` span and drain any lingering children."""
        invocation_id = callback_context.invocation_id
        branch = callback_context.branch
        agent_name = getattr(agent, "name", None) or callback_context.agent_name

        with self._lock:
            key = (invocation_id, branch, agent_name)
            stack = self._agent_spans.get(key)
            state = stack.pop() if stack else None
            if stack is not None and not stack:
                self._agent_spans.pop(key, None)
            inv_state = self._invocations.get(invocation_id)
            saw_hitl_pause = bool(
                (state is not None and state.saw_hitl_pause)
                or (inv_state is not None and inv_state.saw_hitl_pause)
            )

        if state is None:
            return None

        outcome_status = "AWAITING_CONFIRMATION" if saw_hitl_pause else "SUCCESS"
        self._drain_agent_children(
            invocation_id=invocation_id,
            branch=branch,
            agent_name=agent_name,
            outcome_status=outcome_status,
        )
        latency_ms = _elapsed_ms(state.started_monotonic)
        _set_span_attributes(
            state.span,
            {
                "voyager.outcome_status": outcome_status,
                "voyager.latency_ms": latency_ms,
            },
            self._redactor,
        )
        state.span.set_status(Status(StatusCode.OK))
        state.span.end()
        return None

    async def on_agent_error_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
        error: Exception,
    ) -> None:
        """Drain child spans, record scrubbed exception on agent span, and close it once."""
        invocation_id = callback_context.invocation_id
        branch = callback_context.branch
        agent_name = getattr(agent, "name", None) or callback_context.agent_name

        self._drain_agent_children(
            invocation_id=invocation_id,
            branch=branch,
            agent_name=agent_name,
            outcome_status="EXCEPTION",
            error=error,
        )

        with self._lock:
            key = (invocation_id, branch, agent_name)
            stack = self._agent_spans.get(key)
            state = stack.pop() if stack else None
            if stack is not None and not stack:
                self._agent_spans.pop(key, None)

        if state is None:
            return None

        latency_ms = _elapsed_ms(state.started_monotonic)
        error_type, scrubbed_msg = _record_scrubbed_exception(state.span, error, self._redactor)
        status_desc = f"{error_type}: {scrubbed_msg}"[:_MAX_STATUS_DESCRIPTION_CHARS]
        _set_span_attributes(
            state.span,
            {
                "voyager.outcome_status": "EXCEPTION",
                "voyager.error_type": error_type,
                "voyager.latency_ms": latency_ms,
            },
            self._redactor,
        )
        state.span.set_status(Status(StatusCode.ERROR, status_desc))
        state.span.end()
        return None

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Start ``voyager.model.<model>`` span parented to the branch's active agent span."""
        invocation_id = callback_context.invocation_id
        branch = callback_context.branch
        agent_name = callback_context.agent_name
        session_id = _extract_session_id(callback_context)
        model_name = (llm_request.model or "unknown").strip() or "unknown"

        with self._lock:
            agent_state = self._resolve_agent_state_locked(
                invocation_id=invocation_id,
                branch=branch,
                agent_name=agent_name,
            )
            if agent_state is not None:
                agent_state.saw_model_call = True
            parent_span = self._resolve_parent_for_child_locked(
                invocation_id=invocation_id,
                branch=branch,
                agent_name=agent_name,
            )

        parent_ctx = trace.set_span_in_context(parent_span) if parent_span is not None else None
        span = self._get_tracer().start_span(
            f"voyager.model.{model_name}",
            context=parent_ctx,
            attributes=sanitize_span_attributes(
                {
                    "voyager.component": "model",
                    "voyager.model.name": model_name,
                    "voyager.agent.name": agent_name,
                    "voyager.invocation_id": invocation_id,
                    "voyager.session_id": session_id,
                    "voyager.branch": branch,
                    "voyager.model.contents_count": len(llm_request.contents or []),
                },
                self._redactor,
            ),
        )
        trace_id, span_id, trace_sampled = _format_span_context(span)
        seq = self._next_seq()
        state = _ModelSpanState(
            invocation_id=invocation_id,
            branch=branch,
            agent_name=agent_name,
            model_name=model_name,
            span=span,
            session_id=session_id,
            started_monotonic=time.perf_counter(),
            started_seq=seq,
            trace_id=trace_id,
            span_id=span_id,
            trace_sampled=trace_sampled,
        )
        with self._lock:
            self._model_spans.setdefault((invocation_id, branch, agent_name), []).append(state)
        self._register_invocation(invocation_id)
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Close the active ``voyager.model.<model>`` span on non-partial responses."""
        if getattr(llm_response, "partial", False):
            return None

        invocation_id = callback_context.invocation_id
        branch = callback_context.branch
        agent_name = callback_context.agent_name

        with self._lock:
            key = (invocation_id, branch, agent_name)
            stack = self._model_spans.get(key)
            state = stack.pop() if stack else None
            if stack is not None and not stack:
                self._model_spans.pop(key, None)

        if state is None:
            return None

        latency_ms = _elapsed_ms(state.started_monotonic)
        attrs: dict[str, Any] = {
            "voyager.latency_ms": latency_ms,
        }
        usage = getattr(llm_response, "usage_metadata", None)
        if usage is not None:
            if getattr(usage, "prompt_token_count", None) is not None:
                attrs["voyager.model.prompt_tokens"] = int(usage.prompt_token_count)
            if getattr(usage, "candidates_token_count", None) is not None:
                attrs["voyager.model.candidates_tokens"] = int(usage.candidates_token_count)
            if getattr(usage, "total_token_count", None) is not None:
                attrs["voyager.model.total_tokens"] = int(usage.total_token_count)

        error_code = getattr(llm_response, "error_code", None)
        if error_code:
            attrs["voyager.outcome_status"] = "GUIDED_ERROR"
            attrs["voyager.error_code"] = str(error_code)
            _set_span_attributes(state.span, attrs, self._redactor)
            state.span.set_status(Status(StatusCode.ERROR, str(error_code)))
        else:
            attrs["voyager.outcome_status"] = "SUCCESS"
            _set_span_attributes(state.span, attrs, self._redactor)
            state.span.set_status(Status(StatusCode.OK))

        state.span.end()
        return None

    async def on_model_error_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
        error: Exception,
    ) -> LlmResponse | None:
        """Record scrubbed exception on the active model span and end it once."""
        del llm_request
        invocation_id = callback_context.invocation_id
        branch = callback_context.branch
        agent_name = callback_context.agent_name

        with self._lock:
            key = (invocation_id, branch, agent_name)
            stack = self._model_spans.get(key)
            state = stack.pop() if stack else None
            if stack is not None and not stack:
                self._model_spans.pop(key, None)

        if state is not None:
            self._close_model_state_with_exception(state, error)
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Start ``voyager.tool.<name>`` span and emit PII-redacted ``AGENT_INTENT`` log."""
        invocation_id = tool_context.invocation_id
        branch = tool_context.branch
        agent_name = tool_context.agent_name
        session_id = _extract_session_id(tool_context)
        tool_name = getattr(tool, "name", type(tool).__name__)
        raw_call_id = getattr(tool_context, "function_call_id", None)
        seq = self._next_seq()

        if raw_call_id:
            call_id = str(raw_call_id)
            call_key = call_id
            uses_fallback = False
        else:
            call_key = f"seq-{invocation_id}-{seq}"
            call_id = call_key
            uses_fallback = True

        scrubbed_args = self._redactor.redact_structure(dict(tool_args))

        with self._lock:
            agent_state = self._resolve_agent_state_locked(
                invocation_id=invocation_id,
                branch=branch,
                agent_name=agent_name,
            )
            if agent_state is not None:
                agent_state.saw_tool_call = True
            parent_span = self._resolve_parent_for_child_locked(
                invocation_id=invocation_id,
                branch=branch,
                agent_name=agent_name,
            )

        span_attrs: dict[str, Any] = {
            "voyager.component": "tool",
            "voyager.tool.name": tool_name,
            "voyager.call_id": call_id,
            "voyager.agent.name": agent_name,
            "voyager.invocation_id": invocation_id,
            "voyager.session_id": session_id,
            "voyager.branch": branch,
            "voyager.tool.arg_keys": sorted(str(k) for k in tool_args.keys()),
        }
        if self._capture_message_content:
            span_attrs["voyager.tool.args"] = scrubbed_args

        parent_ctx = trace.set_span_in_context(parent_span) if parent_span is not None else None
        span = self._get_tracer().start_span(
            f"voyager.tool.{tool_name}",
            context=parent_ctx,
            attributes=sanitize_span_attributes(span_attrs, self._redactor),
        )
        trace_id, span_id, trace_sampled = _format_span_context(span)

        state = _ToolCallState(
            invocation_id=invocation_id,
            branch=branch,
            agent_name=agent_name,
            tool_name=tool_name,
            call_id=call_id,
            call_key=call_key,
            span=span,
            session_id=session_id,
            started_monotonic=time.perf_counter(),
            started_seq=seq,
            trace_id=trace_id,
            span_id=span_id,
            trace_sampled=trace_sampled,
        )
        with self._lock:
            self._tool_calls[(invocation_id, call_key)] = state
            if uses_fallback:
                bucket = (invocation_id, branch, agent_name or "", tool_name)
                self._fallback_tool_keys.setdefault(bucket, deque()).append(call_key)
        self._register_invocation(invocation_id)

        log_structured_event(
            logger,
            "AGENT_INTENT",
            f"Invoking tool '{tool_name}'.",
            level=logging.INFO,
            call_id=call_id,
            agent_name=agent_name,
            session_id=session_id,
            trace_id=trace_id,
            span_id=span_id,
            trace_sampled=trace_sampled,
            metadata={
                "invocation_id": invocation_id,
                "branch": branch,
                "tool_name": tool_name,
                "tool_args": scrubbed_args,
            },
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Pop-once close ``voyager.tool.<name>`` span and emit correlated ``AGENT_OUTCOME``."""
        del tool_args
        invocation_id = tool_context.invocation_id
        branch = tool_context.branch
        agent_name = tool_context.agent_name
        tool_name = getattr(tool, "name", type(tool).__name__)
        raw_call_id = getattr(tool_context, "function_call_id", None)

        state = self._pop_tool_state(
            invocation_id=invocation_id,
            branch=branch,
            agent_name=agent_name,
            tool_name=tool_name,
            function_call_id=str(raw_call_id) if raw_call_id else None,
        )
        if state is None:
            # Already popped and closed by on_tool_error_callback; prevent duplicates.
            return None

        latency_ms = _elapsed_ms(state.started_monotonic)
        outcome_status, error_code, log_level = _classify_tool_outcome(
            state.tool_name,
            result,
            tool_context,
        )
        if outcome_status == "AWAITING_CONFIRMATION":
            with self._lock:
                inv_state = self._invocations.get(invocation_id)
                if inv_state is not None:
                    inv_state.saw_hitl_pause = True
                agent_state = self._resolve_agent_state_locked(
                    invocation_id=invocation_id,
                    branch=branch,
                    agent_name=agent_name,
                )
                if agent_state is not None:
                    agent_state.saw_hitl_pause = True
        elif outcome_status == "POLICY_BLOCKED":
            with self._lock:
                inv_state = self._invocations.get(invocation_id)
                if inv_state is not None:
                    inv_state.blocked_by_guardrail = True

        scrubbed_result = self._redactor.redact_structure(result)
        span_attrs: dict[str, Any] = {
            "voyager.outcome_status": outcome_status,
            "voyager.latency_ms": latency_ms,
        }
        if error_code is not None:
            span_attrs["voyager.error_code"] = error_code
        if isinstance(result, Mapping) and result.get("status") is not None:
            span_attrs["voyager.tool.status"] = str(result.get("status"))

        _set_span_attributes(state.span, span_attrs, self._redactor)
        if outcome_status in ("GUIDED_ERROR", "POLICY_BLOCKED"):
            state.span.set_status(Status(StatusCode.ERROR, error_code or outcome_status))
        else:
            state.span.set_status(Status(StatusCode.OK))
        state.span.end()

        log_metadata: dict[str, Any] = {
            "invocation_id": state.invocation_id,
            "branch": state.branch,
            "tool_name": state.tool_name,
            "outcome_status": outcome_status,
            "latency_ms": latency_ms,
            "tool_result": scrubbed_result,
        }
        if error_code is not None:
            log_metadata["error_code"] = error_code

        log_structured_event(
            logger,
            "AGENT_OUTCOME",
            f"Tool '{state.tool_name}' completed with outcome '{outcome_status}'.",
            level=log_level,
            call_id=state.call_id,
            agent_name=state.agent_name,
            session_id=state.session_id,
            trace_id=state.trace_id,
            span_id=state.span_id,
            trace_sampled=state.trace_sampled,
            metadata=log_metadata,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Pop-once record scrubbed tool exception, end span once, and emit ``AGENT_OUTCOME``."""
        del tool_args
        invocation_id = tool_context.invocation_id
        branch = tool_context.branch
        agent_name = tool_context.agent_name
        tool_name = getattr(tool, "name", type(tool).__name__)
        raw_call_id = getattr(tool_context, "function_call_id", None)

        state = self._pop_tool_state(
            invocation_id=invocation_id,
            branch=branch,
            agent_name=agent_name,
            tool_name=tool_name,
            function_call_id=str(raw_call_id) if raw_call_id else None,
        )
        if state is None:
            return None

        self._close_tool_state_with_exception(state, error)
        return None

    def _get_or_init_consolidator(
        self,
        invocation_context: InvocationContext,
    ) -> AsyncMemoryConsolidator | None:
        """Return the configured consolidator or lazily bind one from ``invocation_context``."""
        if self._consolidator is not None:
            return self._consolidator
        memory_service = getattr(invocation_context, "memory_service", None)
        if memory_service is None:
            return None
        with self._lock:
            if self._consolidator is None:
                from voyager_concierge.memory.async_worker import AsyncMemoryConsolidator

                self._consolidator = AsyncMemoryConsolidator(
                    memory_service=memory_service,
                    redactor=self._redactor,
                )
            return self._consolidator

    async def after_run_callback(
        self,
        *,
        invocation_context: InvocationContext,
    ) -> None:
        """Drain remaining unended spans, close ``voyager.invocation``, and enqueue memory turn."""
        invocation_id = invocation_context.invocation_id
        end_invocation = bool(getattr(invocation_context, "end_invocation", False))

        with self._lock:
            inv_state = self._invocations.pop(invocation_id, None)
            self._pending_user_texts.pop(invocation_id, None)
        self._unregister_invocation(invocation_id)

        policy_blocked_agent = self._drain_invocation_children(
            invocation_id=invocation_id,
            inv_state=inv_state,
            end_invocation=end_invocation,
        )

        if inv_state is None:
            return None

        if inv_state.saw_hitl_pause:
            run_outcome = "AWAITING_CONFIRMATION"
        elif policy_blocked_agent or inv_state.blocked_by_guardrail:
            run_outcome = "POLICY_BLOCKED"
        else:
            run_outcome = "SUCCESS"

        latency_ms = _elapsed_ms(inv_state.started_monotonic)
        _set_span_attributes(
            inv_state.span,
            {
                "voyager.outcome_status": run_outcome,
                "voyager.latency_ms": latency_ms,
            },
            self._redactor,
        )
        inv_state.span.set_status(
            Status(StatusCode.ERROR, "POLICY_BLOCKED")
            if run_outcome == "POLICY_BLOCKED"
            else Status(StatusCode.OK)
        )
        inv_state.span.end()

        if run_outcome != "POLICY_BLOCKED":
            consolidator = self._get_or_init_consolidator(invocation_context)
            if consolidator is not None:
                scrubbed_user_text = self._redactor.redact_text(inv_state.user_text)
                scrubbed_assistant_text = self._redactor.redact_text(
                    "\n".join(inv_state.assistant_texts).strip()
                )
                if scrubbed_user_text or scrubbed_assistant_text:
                    consolidator.enqueue_turn(
                        app_name=inv_state.app_name,
                        user_id=inv_state.user_id,
                        session_id=inv_state.session_id,
                        user_text=scrubbed_user_text,
                        assistant_text=scrubbed_assistant_text,
                        custom_metadata={
                            "invocation_id": invocation_id,
                            "trace_id": inv_state.trace_id,
                            "outcome_status": run_outcome,
                        },
                    )
        return None

    async def on_run_error_callback(
        self,
        *,
        invocation_context: InvocationContext,
        error: Exception,
    ) -> None:
        """Drain remaining child spans and close ``voyager.invocation`` on unhandled run errors."""
        invocation_id = invocation_context.invocation_id

        with self._lock:
            inv_state = self._invocations.pop(invocation_id, None)
            self._pending_user_texts.pop(invocation_id, None)
        self._unregister_invocation(invocation_id)

        self._drain_invocation_children(
            invocation_id=invocation_id,
            inv_state=inv_state,
            end_invocation=True,
            error=error,
        )

        if inv_state is None:
            return None

        latency_ms = _elapsed_ms(inv_state.started_monotonic)
        error_type, scrubbed_msg = _record_scrubbed_exception(inv_state.span, error, self._redactor)
        status_desc = f"{error_type}: {scrubbed_msg}"[:_MAX_STATUS_DESCRIPTION_CHARS]
        _set_span_attributes(
            inv_state.span,
            {
                "voyager.outcome_status": "EXCEPTION",
                "voyager.error_type": error_type,
                "voyager.latency_ms": latency_ms,
            },
            self._redactor,
        )
        inv_state.span.set_status(Status(StatusCode.ERROR, status_desc))
        inv_state.span.end()
        return None

    async def close(self) -> None:
        """Drain any orphaned spans defensively and shut down ``AsyncMemoryConsolidator``."""
        with self._lock:
            remaining_inv_ids = list(self._invocations.keys())
            extra_inv_ids: set[str] = set()
            for tkey in self._tool_calls:
                extra_inv_ids.add(tkey[0])
            for mkey in self._model_spans:
                extra_inv_ids.add(mkey[0])
            for akey in self._agent_spans:
                extra_inv_ids.add(akey[0])
            self._pending_user_texts.clear()

        for inv_id in remaining_inv_ids:
            with self._lock:
                inv_state = self._invocations.pop(inv_id, None)
            self._drain_invocation_children(
                invocation_id=inv_id,
                inv_state=inv_state,
                end_invocation=False,
            )
            if inv_state is not None:
                _set_span_attributes(
                    inv_state.span,
                    {
                        "voyager.outcome_status": "SUCCESS",
                        "voyager.latency_ms": _elapsed_ms(inv_state.started_monotonic),
                        "voyager.span_drained": True,
                    },
                    self._redactor,
                )
                inv_state.span.set_status(Status(StatusCode.OK))
                inv_state.span.end()

        for orphan_inv_id in extra_inv_ids - set(remaining_inv_ids):
            self._drain_invocation_children(
                invocation_id=orphan_inv_id,
                inv_state=None,
                end_invocation=False,
            )

        with _ACTIVE_PLUGINS_LOCK:
            stale_inv_ids = [
                inv_id for inv_id, plugin in _ACTIVE_PLUGIN_BY_INVOCATION.items() if plugin is self
            ]
            for stale_id in stale_inv_ids:
                _ACTIVE_PLUGIN_BY_INVOCATION.pop(stale_id, None)

        if self._consolidator is not None:
            await self._consolidator.shutdown()
        return None


def get_active_trace_context_for_callback(
    context: CallbackContext | ToolContext,
    *,
    agent_name: str | None = None,
    call_id: str | None = None,
) -> tuple[str | None, str | None, bool | None]:
    """Resolve active ``(trace_id, span_id, trace_sampled)`` from a callback/tool context."""
    invocation_id = getattr(context, "invocation_id", None)
    branch = getattr(context, "branch", None)
    resolved_agent = agent_name or getattr(context, "agent_name", None)
    resolved_call_id = call_id
    if resolved_call_id is None:
        raw_fc_id = getattr(context, "function_call_id", None)
        if raw_fc_id:
            resolved_call_id = str(raw_fc_id)
    return ObservabilityPlugin.get_active_trace_context(
        str(invocation_id) if invocation_id else None,
        branch=branch,
        agent_name=resolved_agent,
        call_id=resolved_call_id,
    )
