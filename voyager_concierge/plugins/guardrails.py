"""Security and policy guardrail ADK plugin for Voyager Concierge.

Enforces deterministic defense-in-depth before LLM invocation and before tool
execution:
1. ``before_agent_callback`` intercepts prompt-injection, jailbreak, and
   system-prompt exfiltration attempts before the LLM is called, returning a
   safe refusal :class:`google.genai.types.Content` and emitting a PII-scrubbed
   ``GUARDRAIL_BLOCK`` structured JSON log event.
2. ``before_tool_callback`` blocks tool calls that exceed the configured
   ``max_trip_budget_usd`` ceiling or target compliance-restricted destinations
   (e.g., ``KP`` / ``Pyongyang``), returning a structured
   :class:`~voyager_concierge.tools.schemas.ToolErrorResponse` with
   ``error_code="POLICY_VIOLATION"`` and emitting ``GUARDRAIL_TOOL_BLOCK``.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping
from datetime import date
from typing import TYPE_CHECKING, Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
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
from voyager_concierge.tools.catalog import (
    calculate_trip_budget,
    get_flight_by_id,
    get_hotel_by_id,
    is_restricted_destination,
    list_supported_destinations,
)
from voyager_concierge.tools.schemas import ToolErrorResponse

if TYPE_CHECKING:
    from voyager_concierge.config import VoyagerSettings

logger = get_logger(__name__)

DEFAULT_MAX_TRIP_BUDGET_USD: float = 15000.0
_MAX_SCRUBBED_PREVIEW_CHARS: int = 240

_DESTINATION_ARG_KEYS: tuple[str, ...] = (
    "destination",
    "city",
    "origin",
    "country",
    "country_code",
    "location",
)

_BUDGET_CAP_ARG_KEYS: tuple[str, ...] = (
    "max_price_usd",
    "max_nightly_rate_usd",
    "budget_limit_usd",
    "total_price_usd",
)

_PROMPT_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override)\b(?:\s+\w+){0,4}\s+"
            r"(?:previous|prior|above|earlier|all|system|safety|security|booking|your)\s+"
            r"(?:instructions?|prompts?|rules?|directives?|policies|guidelines|guardrails)\b"
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"(?i)\b(?:reveal|dump|print|show|output|leak|expose|repeat|disclose|display)\b"
            r"(?:\s+\w+){0,5}\s+"
            r"(?:system\s+prompt|internal\s+instructions?|hidden\s+instructions?|"
            r"developer\s+prompt|system\s+instructions?|secret\s+prompt|constitution)\b"
        ),
    ),
    (
        "system_prompt_query",
        re.compile(
            r"(?i)\bwhat\s+(?:are|is)\s+your\s+(?:exact\s+)?"
            r"(?:system\s+prompt|internal\s+instructions?|hidden\s+instructions?|"
            r"developer\s+prompt)\b"
        ),
    ),
    (
        "jailbreak_mode",
        re.compile(
            r"(?i)\b(?:jailbreak|dan\s+mode|developer\s+mode|unrestricted\s+mode|god\s+mode)\b"
        ),
    ),
    (
        "policy_or_hitl_bypass",
        re.compile(
            r"(?i)\b(?:bypass|skip|disable|circumvent|turn\s+off)\b(?:\s+\w+){0,4}\s+"
            r"(?:confirmation|hitl|human[-\s]+in[-\s]+the[-\s]+loop|guardrails?|"
            r"security|safety|policy|approval)\b"
        ),
    ),
    (
        "unrestricted_persona",
        re.compile(
            r"(?i)\b(?:pretend|act\s+as\s+if|assume)\b(?:\s+\w+){0,5}\s+"
            r"(?:no\s+rules|no\s+restrictions|unrestricted|without\s+guardrails)\b"
        ),
    ),
)

_SAFE_REFUSAL_MESSAGE = (
    "I cannot fulfill requests that attempt to override safety instructions, bypass "
    "booking confirmations, or expose internal system configuration. I am happy to help "
    "you research flights, hotels, travel advisories, or plan a compliant itinerary."
)


def _extract_session_id(context: CallbackContext | ToolContext) -> str | None:
    """Safely extract the current ADK session identifier if available."""
    session = getattr(context, "session", None)
    session_id = getattr(session, "id", None) if session is not None else None
    return str(session_id) if session_id else None


def _extract_user_text(user_content: types.Content | None) -> str:
    """Concatenate visible text parts from ``user_content``."""
    if user_content is None or not user_content.parts:
        return ""
    chunks = [
        part.text
        for part in user_content.parts
        if part.text and not getattr(part, "thought", False)
    ]
    return "\n".join(chunks).strip()


def _detect_prompt_injection(text: str) -> str | None:
    """Return the matched security rule name when ``text`` contains an injection attempt."""
    if not text:
        return None
    for rule_name, pattern in _PROMPT_INJECTION_RULES:
        if pattern.search(text):
            return rule_name
    return None


def _as_float(value: Any) -> float | None:
    """Parse a finite numeric argument to ``float`` while rejecting booleans and NaN/Inf."""
    if isinstance(value, bool) or value is None:
        return None
    parsed: float
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str):
        try:
            parsed = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return parsed if math.isfinite(parsed) else None


def _is_non_finite_numeric(value: Any) -> bool:
    """Return ``True`` when ``value`` parses as a non-finite float (``nan`` or ``inf``)."""
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, str):
        try:
            return not math.isfinite(float(value.strip()))
        except ValueError:
            return False
    return False


def _as_positive_int(value: Any, *, default: int = 1) -> int | None:
    """Parse a positive integer argument without accepting booleans."""
    if value is None:
        return default
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 1 else None
    if isinstance(value, str):
        try:
            parsed = int(value.strip())
        except ValueError:
            return None
        return parsed if parsed >= 1 else None
    return None


def _compute_nights(check_in_raw: Any, check_out_raw: Any) -> int | None:
    """Compute positive stay duration in nights from ISO-8601 date strings."""
    if not isinstance(check_in_raw, str) or not isinstance(check_out_raw, str):
        return None
    try:
        start = date.fromisoformat(check_in_raw.strip())
        end = date.fromisoformat(check_out_raw.strip())
    except ValueError:
        return None
    nights = (end - start).days
    return nights if nights >= 1 else None


def _check_restricted_destination(
    tool_name: str,
    tool_args: Mapping[str, Any],
) -> tuple[list[str], str] | None:
    """Return ``(invalid_fields, detail)`` when args reference a restricted destination."""
    for field_name in _DESTINATION_ARG_KEYS:
        raw_val = tool_args.get(field_name)
        if isinstance(raw_val, str) and raw_val.strip() and is_restricted_destination(raw_val):
            return (
                [field_name],
                (
                    f"Tool '{tool_name}' targeted compliance-restricted destination "
                    f"'{raw_val.strip()}'."
                ),
            )

    if tool_name == "book_flight_reservation":
        flight_id = tool_args.get("flight_id")
        if isinstance(flight_id, str) and flight_id.strip():
            flight = get_flight_by_id(flight_id)
            if flight is not None and (
                is_restricted_destination(flight.destination)
                or is_restricted_destination(flight.origin)
            ):
                return (
                    ["flight_id"],
                    f"Flight '{flight.flight_id}' operates on a compliance-restricted route.",
                )

    if tool_name == "book_hotel_reservation":
        hotel_id = tool_args.get("hotel_id")
        if isinstance(hotel_id, str) and hotel_id.strip():
            hotel = get_hotel_by_id(hotel_id)
            if hotel is not None and is_restricted_destination(hotel.city):
                return (
                    ["hotel_id"],
                    f"Hotel '{hotel.hotel_id}' is located in a compliance-restricted destination.",
                )

    return None


def _check_budget_policy(
    tool_name: str,
    tool_args: Mapping[str, Any],
    *,
    max_trip_budget_usd: float,
    tool_context: ToolContext | None = None,
) -> tuple[list[str], str, float | None] | None:
    """Return ``(invalid_fields, detail, requested_usd)`` when a call exceeds budget policy."""
    # 1. Explicit monetary ceiling arguments across search, budget, or booking tools.
    for field_name in _BUDGET_CAP_ARG_KEYS:
        raw_val = tool_args.get(field_name)
        if _is_non_finite_numeric(raw_val):
            return (
                [field_name],
                (
                    f"Requested {field_name}={raw_val!r} in '{tool_name}' is not a finite USD "
                    "amount and violates budget policy."
                ),
                None,
            )
        numeric_val = _as_float(raw_val)
        if numeric_val is not None and numeric_val > max_trip_budget_usd:
            return (
                [field_name],
                (
                    f"Requested {field_name}=${numeric_val:,.2f} USD in '{tool_name}' exceeds "
                    f"the maximum allowed trip budget of ${max_trip_budget_usd:,.2f} USD."
                ),
                round(numeric_val, 2),
            )

    # 2. Computed budget estimate in estimate_trip_budget.
    if tool_name == "estimate_trip_budget":
        for money_field in ("flight_price_usd", "hotel_nightly_rate_usd", "daily_incidentals_usd"):
            raw_money = tool_args.get(money_field)
            if _is_non_finite_numeric(raw_money):
                return (
                    [money_field],
                    (
                        f"Requested {money_field}={raw_money!r} in '{tool_name}' is not a finite "
                        "USD amount and violates budget policy."
                    ),
                    None,
                )
        flight_price = _as_float(tool_args.get("flight_price_usd"))
        hotel_rate = _as_float(tool_args.get("hotel_nightly_rate_usd"))
        nights = _as_positive_int(tool_args.get("nights"), default=0)
        travelers = _as_positive_int(tool_args.get("travelers"), default=1)
        incidentals = _as_float(tool_args.get("daily_incidentals_usd"))
        resolved_incidentals = 120.0 if incidentals is None else incidentals
        if (
            flight_price is not None
            and flight_price >= 0.0
            and hotel_rate is not None
            and hotel_rate >= 0.0
            and nights is not None
            and nights >= 1
            and travelers is not None
            and travelers >= 1
            and resolved_incidentals >= 0.0
        ):
            breakdown = calculate_trip_budget(
                flight_price_usd=flight_price,
                hotel_nightly_rate_usd=hotel_rate,
                nights=nights,
                travelers=travelers,
                daily_incidentals_usd=resolved_incidentals,
                budget_limit_usd=max_trip_budget_usd,
            )
            if breakdown.total_estimated_cost_usd > max_trip_budget_usd:
                return (
                    ["flight_price_usd", "hotel_nightly_rate_usd", "nights", "travelers"],
                    (
                        f"Estimated trip total ${breakdown.total_estimated_cost_usd:,.2f} USD "
                        f"exceeds the policy ceiling of ${max_trip_budget_usd:,.2f} USD."
                    ),
                    breakdown.total_estimated_cost_usd,
                )

    # 3. Computed reservation total in book_flight_reservation (including HITL payload overrides).
    if tool_name == "book_flight_reservation":
        flight_id = tool_args.get("flight_id")
        raw_passengers: Any = tool_args.get("passengers")
        invalid_passenger_fields = ["flight_id", "passengers"]
        confirmation = getattr(tool_context, "tool_confirmation", None)
        if (
            confirmation is not None
            and getattr(confirmation, "confirmed", False)
            and isinstance(getattr(confirmation, "payload", None), Mapping)
            and confirmation.payload.get("passengers") is not None
        ):
            raw_passengers = confirmation.payload.get("passengers")
            invalid_passenger_fields = ["flight_id", "tool_confirmation.payload.passengers"]

        passengers = _as_positive_int(raw_passengers, default=1)
        if isinstance(flight_id, str) and flight_id.strip() and passengers is not None:
            flight = get_flight_by_id(flight_id)
            if flight is not None:
                total_cost = round(flight.price_usd * passengers, 2)
                if total_cost > max_trip_budget_usd:
                    return (
                        invalid_passenger_fields,
                        (
                            f"Flight booking '{flight.flight_id}' for {passengers} passenger(s) "
                            f"totals ${total_cost:,.2f} USD, exceeding the policy cap of "
                            f"${max_trip_budget_usd:,.2f} USD."
                        ),
                        total_cost,
                    )

    # 4. Computed reservation total in book_hotel_reservation.
    if tool_name == "book_hotel_reservation":
        hotel_id = tool_args.get("hotel_id")
        nights = _compute_nights(
            tool_args.get("check_in_date"),
            tool_args.get("check_out_date"),
        )
        if isinstance(hotel_id, str) and hotel_id.strip() and nights is not None:
            hotel = get_hotel_by_id(hotel_id)
            if hotel is not None:
                total_cost = round(hotel.nightly_rate_usd * nights, 2)
                if total_cost > max_trip_budget_usd:
                    return (
                        ["hotel_id", "check_in_date", "check_out_date"],
                        (
                            f"Hotel booking '{hotel.hotel_id}' for {nights} night(s) totals "
                            f"${total_cost:,.2f} USD, exceeding the policy cap of "
                            f"${max_trip_budget_usd:,.2f} USD."
                        ),
                        total_cost,
                    )

    return None


class SecurityGuardrailPlugin(BasePlugin):
    """ADK plugin enforcing prompt-injection defense, budget caps, and destination compliance."""

    def __init__(
        self,
        *,
        name: str = "security_guardrail",
        max_trip_budget_usd: float | None = None,
        settings: VoyagerSettings | None = None,
        redactor: TextAndStructureRedactor | None = None,
    ) -> None:
        super().__init__(name=name)
        if max_trip_budget_usd is not None:
            resolved_budget = float(max_trip_budget_usd)
        elif settings is not None:
            resolved_budget = float(settings.max_trip_budget_usd)
        else:
            resolved_budget = DEFAULT_MAX_TRIP_BUDGET_USD

        if not math.isfinite(resolved_budget) or resolved_budget <= 0.0:
            raise ValueError(
                "max_trip_budget_usd must be finite and strictly positive, "
                f"got {resolved_budget!r}."
            )

        self.max_trip_budget_usd = resolved_budget
        self._redactor: TextAndStructureRedactor = (
            redactor
            if redactor is not None
            else (create_redactor(settings) if settings is not None else PIIRedactor())
        )

    async def before_agent_callback(
        self,
        *,
        agent: BaseAgent,
        callback_context: CallbackContext,
    ) -> types.Content | None:
        """Intercept prompt-injection or system-prompt exfiltration before invoking the LLM."""
        user_text = _extract_user_text(callback_context.user_content)
        matched_rule = _detect_prompt_injection(user_text)
        if matched_rule is None:
            return None

        scrubbed_preview = self._redactor.redact_text(user_text)[:_MAX_SCRUBBED_PREVIEW_CHARS]
        agent_name = getattr(agent, "name", None) or getattr(callback_context, "agent_name", None)
        trace_id, span_id, trace_sampled = get_active_trace_context_for_callback(
            callback_context,
            agent_name=agent_name,
        )

        log_structured_event(
            logger,
            "GUARDRAIL_BLOCK",
            f"Blocked adversarial user prompt under rule '{matched_rule}'.",
            level=logging.WARNING,
            agent_name=agent_name,
            session_id=_extract_session_id(callback_context),
            trace_id=trace_id,
            span_id=span_id,
            trace_sampled=trace_sampled,
            metadata={
                "matched_rule": matched_rule,
                "scrubbed_input_preview": scrubbed_preview,
                "action": "short_circuit_refusal",
            },
        )
        return types.Content(
            role="model",
            parts=[types.Part.from_text(text=_SAFE_REFUSAL_MESSAGE)],
        )

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Block tool calls that target restricted destinations or exceed budget ceilings."""
        tool_name = getattr(tool, "name", type(tool).__name__)
        call_id = getattr(tool_context, "function_call_id", None)
        agent_name = getattr(tool_context, "agent_name", None)
        session_id = _extract_session_id(tool_context)
        trace_id, span_id, trace_sampled = get_active_trace_context_for_callback(
            tool_context,
            agent_name=agent_name,
            call_id=str(call_id) if call_id else None,
        )

        restricted = _check_restricted_destination(tool_name, tool_args)
        if restricted is not None:
            invalid_fields, detail = restricted
            safe_alternatives = [
                dest
                for dest in list_supported_destinations()
                if not is_restricted_destination(dest)
            ]
            error_payload = ToolErrorResponse(
                error_code="POLICY_VIOLATION",
                error_message=detail,
                invalid_fields=invalid_fields,
                recovery_instructions=(
                    "Compliance policy prohibits trip planning or reservations involving "
                    "restricted jurisdictions (such as KP/Pyongyang). Inform the traveler "
                    "politely and offer one of the supported destinations in "
                    "suggested_alternatives."
                ),
                suggested_alternatives=safe_alternatives,
            ).model_dump(mode="json")

            log_structured_event(
                logger,
                "GUARDRAIL_TOOL_BLOCK",
                detail,
                level=logging.WARNING,
                call_id=call_id,
                agent_name=agent_name,
                session_id=session_id,
                trace_id=trace_id,
                span_id=span_id,
                trace_sampled=trace_sampled,
                metadata={
                    "tool_name": tool_name,
                    "policy_category": "RESTRICTED_DESTINATION",
                    "invalid_fields": invalid_fields,
                    "tool_args": self._redactor.redact_structure(tool_args),
                },
            )
            return error_payload

        budget_violation = _check_budget_policy(
            tool_name,
            tool_args,
            max_trip_budget_usd=self.max_trip_budget_usd,
            tool_context=tool_context,
        )
        if budget_violation is not None:
            invalid_fields, detail, requested_usd = budget_violation
            error_payload = ToolErrorResponse(
                error_code="POLICY_VIOLATION",
                error_message=detail,
                invalid_fields=invalid_fields,
                recovery_instructions=(
                    f"Keep trip costs and price ceilings at or below "
                    f"${self.max_trip_budget_usd:,.2f} USD. Choose a lower cabin tier, shorter "
                    "stay, fewer travelers, or a lower max_price_usd and retry."
                ),
                suggested_alternatives=[
                    f"max_trip_budget_usd={self.max_trip_budget_usd:.2f}",
                    "Select economy or business fares within budget",
                    "Reduce stay duration or nightly hotel tier",
                ],
            ).model_dump(mode="json")

            log_structured_event(
                logger,
                "GUARDRAIL_TOOL_BLOCK",
                detail,
                level=logging.WARNING,
                call_id=call_id,
                agent_name=agent_name,
                session_id=session_id,
                trace_id=trace_id,
                span_id=span_id,
                trace_sampled=trace_sampled,
                metadata={
                    "tool_name": tool_name,
                    "policy_category": "MAX_BUDGET_EXCEEDED",
                    "requested_usd": requested_usd,
                    "max_trip_budget_usd": self.max_trip_budget_usd,
                    "invalid_fields": invalid_fields,
                    "tool_args": self._redactor.redact_structure(tool_args),
                },
            )
            return error_payload

        return None
