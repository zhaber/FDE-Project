"""Human-in-the-loop (HITL) pause/resume helpers for ADK confirmation workflows.

Parses ``adk_request_confirmation`` events emitted by ADK's programmatic
(``tool_context.request_confirmation``) and declarative
(``FunctionTool(..., require_confirmation=...)``) confirmation flows, formats
PII-scrubbed approval prompts, and builds strictly schema-compliant
:class:`google.adk.tools.tool_confirmation.ToolConfirmation` resume payloads
with zero extra keys and zero mixed text parts.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, TextIO

from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.genai import types

from voyager_concierge.observability.logging import get_logger, log_structured_event
from voyager_concierge.observability.redaction import PIIRedactor

logger = get_logger(__name__)

ADK_REQUEST_CONFIRMATION_TOOL = "adk_request_confirmation"
_PII_REDACTOR = PIIRedactor()
_APPROVAL_TOKENS: frozenset[str] = frozenset({"y", "yes"})


@dataclass(frozen=True)
class ConfirmationRequest:
    """Structured representation of a pending ADK HITL confirmation request."""

    request_id: str
    tool_name: str
    hint: str = ""
    payload: Any = None
    original_args: dict[str, Any] = field(default_factory=dict)
    original_call_id: str | None = None
    invocation_id: str | None = None
    author: str | None = None


def extract_confirmation_requests(events: Iterable[Event]) -> list[ConfirmationRequest]:
    """Extract pending ``adk_request_confirmation`` requests from ADK events.

    Args:
        events: Iterable of ADK :class:`~google.adk.events.Event` objects
            yielded by :meth:`~google.adk.runners.Runner.run_async`.

    Returns:
        Ordered, deduplicated list of :class:`ConfirmationRequest` instances
        carrying the confirmation ``request_id`` (needed for the resume
        ``FunctionResponse``), original tool name and args, hint, and payload.
    """
    requests: list[ConfirmationRequest] = []
    seen_request_ids: set[str] = set()

    for event in events:
        content = getattr(event, "content", None)
        parts = getattr(content, "parts", None) or []
        event_invocation_id = getattr(event, "invocation_id", None)
        event_author = getattr(event, "author", None)

        for part in parts:
            fc = getattr(part, "function_call", None)
            if fc is None or fc.name != ADK_REQUEST_CONFIRMATION_TOOL:
                continue

            request_id = (fc.id or "").strip()
            if not request_id:
                log_structured_event(
                    logger,
                    "HITL_MALFORMED_CONFIRMATION_CALL",
                    "Skipped adk_request_confirmation function call missing request_id.",
                    level=logging.WARNING,
                    agent_name=event_author,
                    metadata={"invocation_id": event_invocation_id},
                )
                continue

            if request_id in seen_request_ids:
                continue
            seen_request_ids.add(request_id)

            raw_args = fc.args if isinstance(fc.args, Mapping) else {}
            original_fc_raw = raw_args.get("originalFunctionCall") or raw_args.get(
                "original_function_call"
            )
            if isinstance(original_fc_raw, Mapping):
                tool_name = str(original_fc_raw.get("name") or "")
                raw_orig_args = original_fc_raw.get("args")
                original_args = dict(raw_orig_args) if isinstance(raw_orig_args, Mapping) else {}
                raw_orig_id = original_fc_raw.get("id")
                original_call_id = str(raw_orig_id) if raw_orig_id is not None else None
            else:
                tool_name = ""
                original_args = {}
                original_call_id = None

            tool_conf_raw = raw_args.get("toolConfirmation") or raw_args.get("tool_confirmation")
            if isinstance(tool_conf_raw, Mapping):
                hint = str(tool_conf_raw.get("hint") or "")
                payload = tool_conf_raw.get("payload")
            else:
                hint = str(raw_args.get("hint") or "")
                payload = raw_args.get("payload")

            requests.append(
                ConfirmationRequest(
                    request_id=request_id,
                    tool_name=tool_name,
                    hint=hint,
                    payload=payload,
                    original_args=original_args,
                    original_call_id=original_call_id,
                    invocation_id=str(event_invocation_id) if event_invocation_id else None,
                    author=str(event_author) if event_author else None,
                )
            )

    return requests


def _build_confirmation_part(
    request_id: str,
    *,
    confirmed: bool,
    payload: Any = None,
    hint: str | None = None,
) -> types.Part:
    """Build a single validated ``adk_request_confirmation`` FunctionResponse part."""
    cleaned_id = request_id.strip() if isinstance(request_id, str) else ""
    if not cleaned_id:
        raise ValueError("request_id must be a non-empty confirmation function call ID.")

    response_dict: dict[str, Any] = {"confirmed": bool(confirmed)}
    if payload is not None:
        response_dict["payload"] = payload
    if hint is not None:
        response_dict["hint"] = str(hint)

    # Validate against ADK's strict extra="forbid" ToolConfirmation model.
    ToolConfirmation.model_validate(response_dict)

    return types.Part(
        function_response=types.FunctionResponse(
            id=cleaned_id,
            name=ADK_REQUEST_CONFIRMATION_TOOL,
            response=response_dict,
        )
    )


def build_confirmation_response(
    request_id: str,
    *,
    confirmed: bool,
    payload: Any = None,
    hint: str | None = None,
) -> types.Content:
    """Build a strictly schema-compliant ADK confirmation resume message.

    The returned :class:`google.genai.types.Content` contains a single
    ``function_response`` part targeting ``"adk_request_confirmation"`` with
    ONLY valid :class:`~google.adk.tools.tool_confirmation.ToolConfirmation`
    fields (``confirmed``, plus optional ``payload`` and ``hint`` when not
    ``None``), ZERO extra keys, and ZERO text parts.

    Args:
        request_id: Exact ``FunctionCall.id`` from the pending
            ``adk_request_confirmation`` event.
        confirmed: ``True`` to approve execution, ``False`` to reject cleanly.
        payload: Optional JSON-serializable confirmation override payload.
        hint: Optional human-readable confirmation note.

    Returns:
        User-role :class:`types.Content` ready to pass as ``new_message`` to
        :meth:`~google.adk.runners.Runner.run_async`.

    Raises:
        ValueError: If ``request_id`` is empty or whitespace-only.
    """
    return types.Content(
        role="user",
        parts=[
            _build_confirmation_part(
                request_id,
                confirmed=confirmed,
                payload=payload,
                hint=hint,
            )
        ],
    )


def build_confirmation_responses(
    decisions: Iterable[tuple[str, bool]],
) -> types.Content:
    """Build a single user-role :class:`types.Content` answering multiple HITL requests."""
    parts = [
        _build_confirmation_part(request_id, confirmed=confirmed)
        for request_id, confirmed in decisions
    ]
    if not parts:
        raise ValueError("At least one confirmation decision is required.")
    return types.Content(role="user", parts=parts)


def _format_display_value(key: str, value: Any) -> str:
    """Format a single scrubbed metadata field for human-readable confirmation display."""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int, float)) and key.endswith("_usd"):
        return f"${float(value):,.2f} USD"
    return _PII_REDACTOR.redact_text(str(value))


def format_confirmation_prompt(request: ConfirmationRequest) -> str:
    """Render a PII-scrubbed, human-readable approval prompt for ``request``."""
    tool_label = _PII_REDACTOR.redact_text(request.tool_name or "requested_action")
    lines: list[str] = [
        f"Approval Required: {tool_label}",
        f"Request ID: {request.request_id}",
    ]

    if request.hint:
        lines.append(f"Details: {_PII_REDACTOR.redact_text(request.hint)}")

    if isinstance(request.payload, Mapping) and request.payload:
        scrubbed_payload = _PII_REDACTOR.redact_structure(dict(request.payload))
        if isinstance(scrubbed_payload, Mapping):
            lines.append("Summary:")
            for key, value in scrubbed_payload.items():
                if key == "action" or value is None:
                    continue
                label = str(key).replace("_", " ").title()
                lines.append(f"  - {label}: {_format_display_value(str(key), value)}")
    elif request.payload is not None:
        lines.append(f"Summary: {_PII_REDACTOR.redact_text(str(request.payload))}")

    if request.original_args:
        scrubbed_args = _PII_REDACTOR.redact_structure(dict(request.original_args))
        if isinstance(scrubbed_args, Mapping):
            lines.append("Parameters:")
            for key, value in scrubbed_args.items():
                label = str(key).replace("_", " ").title()
                lines.append(f"  - {label}: {_format_display_value(str(key), value)}")

    lines.append("Approve this action? [y/N]: ")
    return "\n".join(lines)


def prompt_user_for_confirmation(
    request: ConfirmationRequest,
    *,
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
) -> bool:
    """Display ``request`` via ``output_stream.write`` and return fail-closed approval."""
    out = output_stream if output_stream is not None else sys.stdout
    inp = input_stream if input_stream is not None else sys.stdin

    prompt_text = format_confirmation_prompt(request)
    out.write(prompt_text)
    out.flush()

    raw_answer = inp.readline()
    if not raw_answer:
        return False
    return raw_answer.strip().lower() in _APPROVAL_TOKENS


def _extract_event_text(event: Event) -> str:
    """Return visible non-thought text from ``event``."""
    content = getattr(event, "content", None)
    parts = getattr(content, "parts", None) or []
    chunks = [part.text for part in parts if part.text and not getattr(part, "thought", False)]
    return "\n".join(chunks).strip()


async def run_interactive_cli(
    runner: Runner,
    *,
    user_id: str = "cli_traveler",
    session_id: str = "cli_session",
    input_stream: TextIO | None = None,
    output_stream: TextIO | None = None,
) -> None:
    """Run an interactive terminal loop supporting HITL pause/resume without ``print()``."""
    out = output_stream if output_stream is not None else sys.stdout
    inp = input_stream if input_stream is not None else sys.stdin

    session_service = getattr(runner, "session_service", None)
    app_name = getattr(runner, "app_name", None)
    if session_service is not None and app_name:
        existing_session = await session_service.get_session(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
        )
        if existing_session is None:
            await session_service.create_session(
                app_name=app_name,
                user_id=user_id,
                session_id=session_id,
            )

    out.write("Voyager Concierge CLI ready. Type 'exit' or 'quit' to finish.\n")
    out.flush()

    while True:
        out.write("You> ")
        out.flush()
        raw_line = await asyncio.to_thread(inp.readline)
        if not raw_line:
            break
        user_text = raw_line.strip()
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            break

        next_message: types.Content | None = types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_text)],
        )
        resume_invocation_id: str | None = None

        while next_message is not None:
            turn_events: list[Event] = []
            async for event in runner.run_async(
                user_id=user_id,
                session_id=session_id,
                invocation_id=resume_invocation_id,
                new_message=next_message,
            ):
                turn_events.append(event)
                if getattr(event, "partial", False):
                    continue
                text = _extract_event_text(event)
                if text and event.author != "user":
                    out.write(f"Voyager ({event.author})> {text}\n")
                    out.flush()

            pending = extract_confirmation_requests(turn_events)
            if not pending:
                next_message = None
                break

            decisions: list[tuple[str, bool]] = []
            for req in pending:
                approved = await asyncio.to_thread(
                    prompt_user_for_confirmation,
                    req,
                    input_stream=inp,
                    output_stream=out,
                )
                decisions.append((req.request_id, approved))

            if len(decisions) == 1:
                req_id, approved = decisions[0]
                next_message = build_confirmation_response(req_id, confirmed=approved)
            else:
                next_message = build_confirmation_responses(decisions)
            resume_invocation_id = next(
                (req.invocation_id for req in pending if req.invocation_id),
                None,
            )


__all__ = [
    "ADK_REQUEST_CONFIRMATION_TOOL",
    "ConfirmationRequest",
    "build_confirmation_response",
    "build_confirmation_responses",
    "extract_confirmation_requests",
    "format_confirmation_prompt",
    "prompt_user_for_confirmation",
    "run_interactive_cli",
]
