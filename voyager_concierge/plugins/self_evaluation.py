"""Output self-evaluation ADK plugin for grounding checks and PII defense-in-depth.

:class:`SelfEvaluationPlugin` performs two post-generation quality and safety checks:
1. Tracks grounded domain identifiers (``FL-*``, ``HT-*``, ``BK-*``) emitted by
   non-error tool calls inside ``after_tool_callback``, scoped per session (or
   invocation when no session is attached) so concurrent sessions never bleed.
2. Inspects model text responses inside ``after_model_callback``:
   - Scrubs any accidentally leaked PII via :class:`PIIRedactor` (or Cloud DLP
     adapter), logs a structured ``SELF_EVAL_PII_REDACTED`` warning, and returns
     the redacted :class:`LlmResponse`.
   - Checks all referenced ``FL-*``, ``HT-*``, and ``BK-*`` identifiers against
     observed tool outputs for the current session; when ungrounded/fabricated
     IDs appear, appends a concise grounding verification notice and logs
     ``SELF_EVAL_RESULT`` with ``grounded=False`` and ``ungrounded_ids``.
   - Leaves clean, grounded responses untouched by returning ``None`` while
     logging ``SELF_EVAL_RESULT`` with ``grounded=True`` and ``pii_detected=False``.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import OrderedDict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from voyager_concierge.observability.logging import get_logger, log_structured_event
from voyager_concierge.observability.redaction import (
    PIIRedactor,
    TextAndStructureRedactor,
    create_redactor,
)
from voyager_concierge.plugins.observability import get_active_trace_context_for_callback

if TYPE_CHECKING:
    from voyager_concierge.config import VoyagerSettings

logger = get_logger(__name__)

_DEFAULT_MAX_TRACKED_SCOPES: int = 1024
_MAX_EXTRACT_DEPTH: int = 16

_DOMAIN_ID_PATTERN = re.compile(
    r"(?<![A-Za-z0-9-])(?:FL|HT|BK)-[A-Z0-9]+(?:-[A-Z0-9]+)*(?![A-Za-z0-9-])"
)


def _extract_session_id(context: CallbackContext | ToolContext) -> str | None:
    """Safely extract the current ADK session identifier if present."""
    session = getattr(context, "session", None)
    session_id = getattr(session, "id", None) if session is not None else None
    return str(session_id) if session_id else None


def _has_structured_output_schema(context: CallbackContext) -> bool:
    """Return ``True`` when the active agent declares an ADK ``output_schema``."""
    inv_ctx = getattr(context, "_invocation_context", None)
    if inv_ctx is None:
        getter = getattr(context, "get_invocation_context", None)
        if callable(getter):
            inv_ctx = getter()
    agent = (
        getattr(inv_ctx, "agent", None) if inv_ctx is not None else getattr(context, "agent", None)
    )
    return getattr(agent, "output_schema", None) is not None


def _resolve_scope_key(context: CallbackContext | ToolContext) -> str:
    """Build an isolation key scoped to the active session (or invocation fallback)."""
    session = getattr(context, "session", None)
    session_id = getattr(session, "id", None) if session is not None else None
    if session_id:
        app_name = getattr(session, "app_name", "") or ""
        user_id = getattr(session, "user_id", "") or ""
        return f"session:{app_name}:{user_id}:{session_id}"
    invocation_id = getattr(context, "invocation_id", None)
    if invocation_id:
        return f"invocation:{invocation_id}"
    return "default"


def extract_domain_ids_from_text(text: str) -> list[str]:
    """Return deduplicated ``FL-*``, ``HT-*``, and ``BK-*`` IDs in first-seen order."""
    if not text:
        return []
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _DOMAIN_ID_PATTERN.finditer(text):
        token = match.group(0)
        if token not in seen:
            seen.add(token)
            ordered.append(token)
    return ordered


def _extract_domain_ids_recursive(
    value: Any,
    *,
    sink: set[str],
    depth: int,
    max_depth: int,
    active_ids: set[int],
) -> None:
    """Recursively collect grounded domain IDs from nested tool output structures."""
    if isinstance(value, str):
        sink.update(extract_domain_ids_from_text(value))
        return
    if value is None or isinstance(value, (bool, int, float, bytes, bytearray)):
        return
    if not isinstance(value, (Mapping, list, tuple, set, frozenset)):
        return
    if depth >= max_depth:
        return

    obj_id = id(value)
    if obj_id in active_ids:
        return
    active_ids.add(obj_id)
    try:
        if isinstance(value, Mapping):
            # Never harvest fabricated IDs from structured ToolErrorResponse payloads.
            if value.get("status") == "error":
                return
            for item in value.values():
                _extract_domain_ids_recursive(
                    item,
                    sink=sink,
                    depth=depth + 1,
                    max_depth=max_depth,
                    active_ids=active_ids,
                )
        else:
            for item in value:
                _extract_domain_ids_recursive(
                    item,
                    sink=sink,
                    depth=depth + 1,
                    max_depth=max_depth,
                    active_ids=active_ids,
                )
    finally:
        active_ids.discard(obj_id)


def extract_domain_ids_from_tool_result(result: Any) -> set[str]:
    """Extract all grounded ``FL-*``, ``HT-*``, and ``BK-*`` IDs from a non-error tool result."""
    ids: set[str] = set()
    _extract_domain_ids_recursive(
        result,
        sink=ids,
        depth=0,
        max_depth=_MAX_EXTRACT_DEPTH,
        active_ids=set(),
    )
    return ids


def _extract_session_history_tool_ids(context: CallbackContext) -> set[str]:
    """Extract observed tool-response IDs already persisted on ``context.session.events``."""
    session = getattr(context, "session", None)
    events = getattr(session, "events", None) if session is not None else None
    if not events:
        return set()

    found: set[str] = set()
    for event in events:
        content = getattr(event, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            fr = getattr(part, "function_response", None)
            if fr is not None and fr.response is not None:
                found.update(extract_domain_ids_from_tool_result(fr.response))
    return found


class SelfEvaluationPlugin(BasePlugin):
    """ADK plugin enforcing post-generation PII scrubbing and domain-ID grounding checks."""

    def __init__(
        self,
        *,
        name: str = "self_evaluation",
        settings: VoyagerSettings | None = None,
        redactor: TextAndStructureRedactor | None = None,
        max_tracked_scopes: int = _DEFAULT_MAX_TRACKED_SCOPES,
    ) -> None:
        super().__init__(name=name)
        if max_tracked_scopes < 1:
            raise ValueError(f"max_tracked_scopes must be >= 1, got {max_tracked_scopes!r}.")
        self._redactor: TextAndStructureRedactor = (
            redactor
            if redactor is not None
            else (create_redactor(settings) if settings is not None else PIIRedactor())
        )
        self._max_tracked_scopes = max_tracked_scopes
        self._lock = threading.RLock()
        self._observed_ids_by_scope: OrderedDict[str, set[str]] = OrderedDict()

    def _record_observed_ids(self, scope_key: str, ids: set[str]) -> None:
        if not ids:
            return
        with self._lock:
            existing = self._observed_ids_by_scope.get(scope_key)
            if existing is None:
                existing = set()
                self._observed_ids_by_scope[scope_key] = existing
            else:
                self._observed_ids_by_scope.move_to_end(scope_key)
            existing.update(ids)
            while len(self._observed_ids_by_scope) > self._max_tracked_scopes:
                self._observed_ids_by_scope.popitem(last=False)

    def _get_observed_ids(self, scope_key: str) -> set[str]:
        with self._lock:
            existing = self._observed_ids_by_scope.get(scope_key)
            if existing is None:
                return set()
            self._observed_ids_by_scope.move_to_end(scope_key)
            return set(existing)

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Record grounded ``FL-*``, ``HT-*``, and ``BK-*`` identifiers from tool results."""
        del tool, tool_args
        extracted = extract_domain_ids_from_tool_result(result)
        if extracted:
            scope_key = _resolve_scope_key(tool_context)
            self._record_observed_ids(scope_key, extracted)
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Scrub leaked PII and verify referenced domain IDs against observed tool outputs."""
        if getattr(llm_response, "partial", False):
            return None

        content = llm_response.content
        if content is None or not content.parts:
            return None

        visible_text_indices = [
            idx
            for idx, part in enumerate(content.parts)
            if part.text and not getattr(part, "thought", False)
        ]
        if not visible_text_indices:
            return None

        agent_name = getattr(callback_context, "agent_name", None)
        session_id = _extract_session_id(callback_context)
        scope_key = _resolve_scope_key(callback_context)
        trace_id, span_id, trace_sampled = get_active_trace_context_for_callback(
            callback_context,
            agent_name=agent_name,
        )

        # 1. Scrub any accidental raw PII across visible text parts.
        updated_parts: list[types.Part] = list(content.parts)
        redacted_parts_count = 0
        scrubbed_texts: list[str] = []
        for idx in visible_text_indices:
            original_text = content.parts[idx].text or ""
            scrubbed_text = self._redactor.redact_text(original_text)
            scrubbed_texts.append(scrubbed_text)
            if scrubbed_text != original_text:
                redacted_parts_count += 1
                updated_parts[idx] = content.parts[idx].model_copy(update={"text": scrubbed_text})

        pii_detected = redacted_parts_count > 0
        if pii_detected:
            log_structured_event(
                logger,
                "SELF_EVAL_PII_REDACTED",
                "Redacted accidental raw PII from model output before returning to caller.",
                level=logging.WARNING,
                agent_name=agent_name,
                session_id=session_id,
                trace_id=trace_id,
                span_id=span_id,
                trace_sampled=trace_sampled,
                metadata={
                    "pii_detected": True,
                    "parts_redacted": redacted_parts_count,
                },
            )

        # 2. Verify all referenced FL-*/HT-*/BK-* domain IDs against observed tool outputs.
        combined_text = "\n".join(scrubbed_texts)
        referenced_ids = extract_domain_ids_from_text(combined_text)
        observed_ids = self._get_observed_ids(scope_key)
        observed_ids.update(_extract_session_history_tool_ids(callback_context))

        ungrounded_ids = [item_id for item_id in referenced_ids if item_id not in observed_ids]
        grounded = not ungrounded_ids
        has_output_schema = _has_structured_output_schema(callback_context)
        notice_appended = False

        if not grounded and not has_output_schema:
            notice = (
                "\n\n[Grounding Verification Notice: The following reference ID(s) were not "
                f"observed in tool results for this session: {', '.join(ungrounded_ids)}. "
                "Please verify these details via search or booking tools before relying on them.]"
            )
            last_idx = visible_text_indices[-1]
            last_part = updated_parts[last_idx]
            updated_parts[last_idx] = last_part.model_copy(
                update={"text": f"{last_part.text or ''}{notice}"}
            )
            notice_appended = True

        log_structured_event(
            logger,
            "SELF_EVAL_RESULT",
            (
                "Self-evaluation passed: output grounded and PII-free."
                if (grounded and not pii_detected)
                else (
                    f"Self-evaluation flagged output (grounded={grounded}, "
                    f"pii_detected={pii_detected}, ungrounded_count={len(ungrounded_ids)})."
                )
            ),
            level=logging.INFO if (grounded and not pii_detected) else logging.WARNING,
            agent_name=agent_name,
            session_id=session_id,
            trace_id=trace_id,
            span_id=span_id,
            trace_sampled=trace_sampled,
            metadata={
                "grounded": grounded,
                "pii_detected": pii_detected,
                "referenced_ids": referenced_ids,
                "ungrounded_ids": ungrounded_ids,
                "observed_ids_count": len(observed_ids),
                "structured_output_schema": has_output_schema,
                "notice_appended": notice_appended,
            },
        )

        if not pii_detected and not notice_appended:
            return None

        updated_content = content.model_copy(update={"parts": updated_parts})
        return llm_response.model_copy(update={"content": updated_content})
