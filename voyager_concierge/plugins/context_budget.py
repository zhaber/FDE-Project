"""Token-aware context window budgeting plugin with strict tool-pair integrity.

:class:`ContextBudgetPlugin` inspects ``llm_request.contents`` inside ADK's
``before_model_callback`` and trims the oldest conversational turns whenever the
estimated token footprint exceeds ``max_context_tokens``.

Hardening guarantees:
- Mutates ``llm_request.contents`` in place and returns ``None`` so downstream
  plugins and the model invocation proceed uninterrupted.
- Always preserves the latest human ``user`` turn.
- Never orphans a ``function_response`` without its matching ``function_call``
  across ``id``-matched pairs, ``id=None`` adjacent pairs, parallel multi-call
  batches (combined or split ``Content`` items), and chained tool turns.
- Emits a structured ``CONTEXT_COMPACTED`` JSON log record whenever compaction
  occurs.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins import BasePlugin
from google.genai import types

from voyager_concierge.observability.logging import get_logger, log_structured_event
from voyager_concierge.plugins.observability import get_active_trace_context_for_callback

if TYPE_CHECKING:
    from voyager_concierge.config import VoyagerSettings

logger = get_logger(__name__)

DEFAULT_MAX_CONTEXT_TOKENS: int = 12000
_PER_MESSAGE_TOKEN_OVERHEAD: int = 4


def _extract_session_id(context: CallbackContext) -> str | None:
    """Safely extract the active ADK session identifier if present."""
    session = getattr(context, "session", None)
    session_id = getattr(session, "id", None) if session is not None else None
    return str(session_id) if session_id else None


def _function_calls(content: types.Content) -> list[types.FunctionCall]:
    """Return all ``function_call`` parts present in ``content``."""
    return [part.function_call for part in (content.parts or []) if part.function_call is not None]


def _function_responses(content: types.Content) -> list[types.FunctionResponse]:
    """Return all ``function_response`` parts present in ``content``."""
    return [
        part.function_response
        for part in (content.parts or [])
        if part.function_response is not None
    ]


def _is_human_user_turn(content: types.Content) -> bool:
    """Return ``True`` when ``content`` is a human user message (not a tool response)."""
    return content.role == "user" and not _function_responses(content)


def estimate_content_tokens(content: types.Content) -> int:
    """Deterministically estimate token count for a single :class:`types.Content`."""
    total_chars = 0
    for part in content.parts or []:
        if part.text:
            total_chars += len(part.text)
        if part.function_call is not None:
            fc = part.function_call
            total_chars += len(fc.name or "") + len(fc.id or "")
            if fc.args:
                total_chars += len(json.dumps(fc.args, sort_keys=True, default=str))
        if part.function_response is not None:
            fr = part.function_response
            total_chars += len(fr.name or "") + len(fr.id or "")
            if fr.response:
                total_chars += len(json.dumps(fr.response, sort_keys=True, default=str))
        if part.inline_data is not None and part.inline_data.data:
            total_chars += len(part.inline_data.data)
        if part.file_data is not None and part.file_data.file_uri:
            total_chars += len(part.file_data.file_uri)
        if part.executable_code is not None and part.executable_code.code:
            total_chars += len(part.executable_code.code)
        if part.code_execution_result is not None and part.code_execution_result.output:
            total_chars += len(part.code_execution_result.output)

    return _PER_MESSAGE_TOKEN_OVERHEAD + ((total_chars + 3) // 4)


def estimate_contents_tokens(contents: Sequence[types.Content]) -> int:
    """Estimate total token footprint across a sequence of :class:`types.Content` items."""
    return sum(estimate_content_tokens(content) for content in contents)


def _compute_atomic_tool_intervals(contents: Sequence[types.Content]) -> list[tuple[int, int]]:
    """Compute merged inclusive ``(start_idx, end_idx)`` intervals pairing FCs with FRs.

    Handles:
    - ``id``-matched ``function_call`` -> ``function_response`` links.
    - ``id=None`` adjacent / positional links matched by tool name (most recent
      unmatched call first) with fallback to the most recent preceding FC message.
    - Parallel multi-call batches spanning one or multiple consecutive FR messages
      (overlapping intervals merge into a single indivisible block).
    - Chained tool turns (disjoint sequential intervals stay independently droppable
      as complete atomic pairs when compacting a single long turn).
    """
    call_id_to_index: dict[str, int] = {}
    unmatched_none_calls: list[tuple[int, str]] = []
    last_fc_index: int | None = None
    raw_intervals: list[tuple[int, int]] = []

    for idx, content in enumerate(contents):
        frs = _function_responses(content)
        for fr in frs:
            owner_idx: int | None = None
            if fr.id is not None and fr.id in call_id_to_index:
                owner_idx = call_id_to_index[fr.id]
            else:
                # Match the most recent unmatched id=None call with the same tool name.
                fr_name = fr.name or ""
                for pos in range(len(unmatched_none_calls) - 1, -1, -1):
                    call_idx, call_name = unmatched_none_calls[pos]
                    if call_name == fr_name:
                        owner_idx = call_idx
                        unmatched_none_calls.pop(pos)
                        break
                if owner_idx is None and unmatched_none_calls:
                    owner_idx, _ = unmatched_none_calls.pop()
                if owner_idx is None:
                    owner_idx = last_fc_index

            if owner_idx is not None and owner_idx < idx:
                raw_intervals.append((owner_idx, idx))

        fcs = _function_calls(content)
        if fcs:
            last_fc_index = idx
            for fc in fcs:
                if fc.id is not None:
                    call_id_to_index[fc.id] = idx
                else:
                    unmatched_none_calls.append((idx, fc.name or ""))

    if not raw_intervals:
        return []

    raw_intervals.sort()
    merged: list[tuple[int, int]] = [raw_intervals[0]]
    for start, end in raw_intervals[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _is_inside_interval_tail(idx: int, intervals: Sequence[tuple[int, int]]) -> bool:
    """Return ``True`` if ``idx`` falls strictly after the start of an atomic tool block."""
    return any(start < idx <= end for start, end in intervals)


def _group_into_turns(
    contents: Sequence[types.Content],
    intervals: Sequence[tuple[int, int]],
) -> list[list[int]]:
    """Partition ``contents`` into user-initiated turns without splitting any tool block."""
    turns: list[list[int]] = []
    for idx, content in enumerate(contents):
        starts_new_turn = not turns or (
            _is_human_user_turn(content) and not _is_inside_interval_tail(idx, intervals)
        )
        if starts_new_turn:
            turns.append([idx])
        else:
            turns[-1].append(idx)
    return turns


def _decompose_turn_into_atomic_units(
    turn_indices: Sequence[int],
    intervals: Sequence[tuple[int, int]],
) -> list[list[int]]:
    """Split a single turn into indivisible units (standalone messages or merged FC..FR blocks)."""
    interval_by_start = {start: end for start, end in intervals}
    turn_index_set = set(turn_indices)
    units: list[list[int]] = []
    cursor = 0
    while cursor < len(turn_indices):
        idx = turn_indices[cursor]
        if idx in interval_by_start:
            end_idx = interval_by_start[idx]
            unit: list[int] = []
            while cursor < len(turn_indices) and turn_indices[cursor] <= end_idx:
                unit.append(turn_indices[cursor])
                cursor += 1
            units.append(unit)
        else:
            if idx in turn_index_set:
                units.append([idx])
            cursor += 1
    return units


class ContextBudgetPlugin(BasePlugin):
    """ADK plugin enforcing a strict ``max_context_tokens`` budget on model requests."""

    def __init__(
        self,
        *,
        name: str = "context_budget",
        max_context_tokens: int | None = None,
        settings: VoyagerSettings | None = None,
    ) -> None:
        super().__init__(name=name)
        if max_context_tokens is not None:
            resolved_limit = int(max_context_tokens)
        elif settings is not None:
            resolved_limit = int(settings.max_context_tokens)
        else:
            resolved_limit = DEFAULT_MAX_CONTEXT_TOKENS

        if resolved_limit <= 0:
            raise ValueError(
                f"max_context_tokens must be strictly positive, got {resolved_limit!r}."
            )

        self.max_context_tokens = resolved_limit

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Trim oldest turns in place when estimated token count exceeds ``max_context_tokens``."""
        contents = llm_request.contents
        if not contents or len(contents) <= 1:
            return None

        per_item_tokens = [estimate_content_tokens(item) for item in contents]
        tokens_before = sum(per_item_tokens)
        if tokens_before <= self.max_context_tokens:
            return None

        intervals = _compute_atomic_tool_intervals(contents)
        turns = _group_into_turns(contents, intervals)

        dropped_turns = 0
        retained_turns = list(turns)
        current_tokens = tokens_before

        # Phase 1: Drop oldest complete conversational turns while keeping the latest turn intact.
        while len(retained_turns) > 1 and current_tokens > self.max_context_tokens:
            oldest_turn = retained_turns.pop(0)
            current_tokens -= sum(per_item_tokens[i] for i in oldest_turn)
            dropped_turns += 1

        # Phase 2: If a single long chained-tool turn still exceeds budget, drop oldest
        # completed atomic tool-call blocks inside that turn while preserving the human user
        # prompt and any active trailing tool response.
        if len(retained_turns) == 1 and current_tokens > self.max_context_tokens:
            only_turn = retained_turns[0]
            units = _decompose_turn_into_atomic_units(only_turn, intervals)
            if len(units) > 1:
                has_leading_user = _is_human_user_turn(contents[units[0][0]])
                start_droppable = 1 if has_leading_user else 0
                # Never drop a trailing active function_response block or the sole remaining unit.
                last_unit_ends_with_fr = bool(_function_responses(contents[units[-1][-1]]))
                end_droppable = len(units) - 1 if last_unit_ends_with_fr else len(units)

                droppable_units = list(units[start_droppable:end_droppable])
                kept_prefix = units[:start_droppable]
                kept_suffix = units[end_droppable:]

                while droppable_units and current_tokens > self.max_context_tokens:
                    # Ensure at least one unit remains in the conversation.
                    if not kept_prefix and not kept_suffix and len(droppable_units) == 1:
                        break
                    dropped_unit = droppable_units.pop(0)
                    current_tokens -= sum(per_item_tokens[i] for i in dropped_unit)
                    dropped_turns += 1

                rebuilt_indices = [
                    idx for unit in (*kept_prefix, *droppable_units, *kept_suffix) for idx in unit
                ]
                retained_turns = [rebuilt_indices]

        kept_indices = [idx for turn in retained_turns for idx in turn]
        if len(kept_indices) == len(contents):
            return None

        dropped_messages = len(contents) - len(kept_indices)
        kept_contents = [contents[idx] for idx in kept_indices]
        contents[:] = kept_contents
        tokens_after = estimate_contents_tokens(contents)

        agent_name = getattr(callback_context, "agent_name", None)
        trace_id, span_id, trace_sampled = get_active_trace_context_for_callback(
            callback_context,
            agent_name=agent_name,
        )
        log_structured_event(
            logger,
            "CONTEXT_COMPACTED",
            (
                f"Compacted model request history from {tokens_before} to {tokens_after} "
                f"estimated tokens (dropped {dropped_turns} turn(s), "
                f"{dropped_messages} message(s))."
            ),
            level=logging.INFO,
            agent_name=agent_name,
            session_id=_extract_session_id(callback_context),
            trace_id=trace_id,
            span_id=span_id,
            trace_sampled=trace_sampled,
            metadata={
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
                "max_context_tokens": self.max_context_tokens,
                "dropped_turns": dropped_turns,
                "dropped_messages": dropped_messages,
                "retained_messages": len(contents),
            },
        )
        return None
