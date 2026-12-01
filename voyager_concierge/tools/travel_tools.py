"""Nine descriptive, schema-validated travel tools with guided errors and dual HITL.

Every tool follows four strict engineering contracts:
1. Verb-first descriptive naming (`search_*`, `check_*`, `estimate_*`, `recall_*`,
   `save_*`, `book_*`, `cancel_*`).
2. Comprehensive 5-section docstrings (`Purpose`, `When to Use`, `Args`, `Returns`,
   `Error Recovery`) directly consumable by LLM function-calling planners.
3. Internal Pydantic v2 validation converting all validation or domain lookup
   failures into structured :class:`~voyager_concierge.tools.schemas.ToolErrorResponse`
   dictionaries — never raising raw exceptions to the agent runtime.
4. Dual human-in-the-loop (HITL) enforcement:
   - Programmatic confirmation (`tool_context.request_confirmation`) in
     :func:`book_flight_reservation`.
   - Declarative conditional confirmation (`FunctionTool(..., require_confirmation=...)`)
     in :func:`build_booking_tools` for :func:`book_hotel_reservation` and
     unconditional confirmation for :func:`cancel_travel_reservation`.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from datetime import date
from typing import Any

from google.adk.tools import FunctionTool, ToolContext
from google.genai import types
from pydantic import ValidationError

from voyager_concierge.observability.logging import get_logger
from voyager_concierge.observability.redaction import PIIRedactor
from voyager_concierge.tools.catalog import (
    BookingAlreadyCancelledError,
    BookingNotFoundError,
    calculate_trip_budget,
    find_flights,
    find_hotels,
    get_booking_ledger,
    get_flight_by_id,
    get_hotel_by_id,
    get_travel_advisory,
    list_flight_ids,
    list_hotel_ids,
    list_supported_airports,
    list_supported_cities,
    list_supported_destinations,
)
from voyager_concierge.tools.schemas import (
    TOOL_JSON_SCHEMAS,
    BookFlightReservationRequest,
    BookFlightReservationResponse,
    BookHotelReservationRequest,
    BookHotelReservationResponse,
    CancelTravelReservationRequest,
    CancelTravelReservationResponse,
    CheckTravelAdvisoryRequest,
    CheckTravelAdvisoryResponse,
    EstimateTripBudgetRequest,
    EstimateTripBudgetResponse,
    FlightApprovalSummary,
    FlightOption,
    HotelOption,
    RecallTravelerPreferencesRequest,
    RecallTravelerPreferencesResponse,
    SaveTravelerPreferenceRequest,
    SaveTravelerPreferenceResponse,
    SearchFlightsRequest,
    SearchFlightsResponse,
    SearchHotelsRequest,
    SearchHotelsResponse,
    ToolErrorResponse,
)

logger = get_logger(__name__)

DEFAULT_HOTEL_CONFIRMATION_THRESHOLD_USD: float = 250.0
_PREFERENCES_STATE_KEY = "user:preferences"
_HOTEL_THRESHOLD_STATE_KEY = "app:hotel_confirmation_threshold_usd"
_PII_REDACTOR = PIIRedactor()


def _extract_invalid_fields(exc: ValidationError) -> list[str]:
    """Extract deduplicated field names from a Pydantic :class:`ValidationError`."""
    fields: list[str] = []
    for err in exc.errors():
        loc = err.get("loc", ())
        if loc:
            field_name = ".".join(str(part) for part in loc)
        else:
            field_name = "request"
        if field_name not in fields:
            fields.append(field_name)
    return fields


def _validation_error_response(
    exc: ValidationError,
    *,
    error_code: str = "INVALID_INPUT",
    recovery_instructions: str,
    suggested_alternatives: list[str] | None = None,
) -> dict[str, Any]:
    """Convert a :class:`ValidationError` into a guided :class:`ToolErrorResponse` dict."""
    invalid_fields = _extract_invalid_fields(exc)
    first_msg = exc.errors()[0].get("msg", "One or more input arguments are invalid.")
    response = ToolErrorResponse(
        error_code=error_code,
        error_message=str(first_msg),
        invalid_fields=invalid_fields,
        recovery_instructions=recovery_instructions,
        suggested_alternatives=suggested_alternatives or [],
    )
    return response.model_dump(mode="json")


def _domain_error_response(
    *,
    error_code: str,
    error_message: str,
    invalid_fields: list[str] | None = None,
    recovery_instructions: str,
    suggested_alternatives: list[str] | None = None,
) -> dict[str, Any]:
    """Build a structured guided :class:`ToolErrorResponse` dictionary."""
    response = ToolErrorResponse(
        error_code=error_code,
        error_message=error_message,
        invalid_fields=invalid_fields or [],
        recovery_instructions=recovery_instructions,
        suggested_alternatives=suggested_alternatives or [],
    )
    return response.model_dump(mode="json")


def _resolve_hotel_threshold(
    *,
    threshold_usd: float | None = None,
    tool_context: ToolContext | None = None,
) -> float:
    """Resolve the hotel HITL confirmation threshold without mutating state."""
    if threshold_usd is not None and not isinstance(threshold_usd, bool) and threshold_usd > 0:
        return float(threshold_usd)
    if tool_context is not None:
        raw_state_threshold = tool_context.state.get(_HOTEL_THRESHOLD_STATE_KEY)
        if (
            isinstance(raw_state_threshold, (int, float))
            and not isinstance(raw_state_threshold, bool)
            and raw_state_threshold > 0
        ):
            return float(raw_state_threshold)
    return DEFAULT_HOTEL_CONFIRMATION_THRESHOLD_USD


def _extract_memory_texts(search_response: Any) -> list[str]:
    """Extract deduplicated, PII-scrubbed text snippets from an ADK SearchMemoryResponse."""
    memories = getattr(search_response, "memories", None) or []
    results: list[str] = []
    seen: set[str] = set()
    for entry in memories:
        content = getattr(entry, "content", None)
        parts = getattr(content, "parts", None) or []
        chunks = [
            part.text.strip() for part in parts if getattr(part, "text", None) and part.text.strip()
        ]
        if not chunks:
            continue
        combined = _PII_REDACTOR.redact_text(" ".join(chunks))
        if combined and combined not in seen:
            seen.add(combined)
            results.append(combined)
    return results


# ---------------------------------------------------------------------------
# 1. search_flights
# ---------------------------------------------------------------------------


def search_flights(
    origin: str,
    destination: str,
    departure_date: str,
    return_date: str | None = None,
    cabin_class: str = "economy",
    max_price_usd: float | None = None,
    passengers: int = 1,
) -> dict[str, Any]:
    """Search synthetic flight inventory for a given route, date, and cabin class.

    Purpose:
        Query grounded synthetic airfare options returning verified ``FL-*``
        flight identifiers, schedules, stops, refundability, and total USD fares.

    When to Use:
        Use during trip discovery or research whenever the traveler asks for
        flight options, schedules, or airfare comparisons between two airports
        or metropolitan IATA city codes (such as ``SFO`` to ``TYO``, ``HND``, or ``NRT``).

    Args:
        origin: 3-letter uppercase IATA departure airport or city code (e.g., ``"SFO"``).
        destination: 3-letter uppercase IATA arrival airport or city code (e.g., ``"TYO"``).
        departure_date: Outbound departure date in strict ISO-8601 ``YYYY-MM-DD`` format.
        return_date: Optional return date in ``YYYY-MM-DD`` format (must not precede departure).
        cabin_class: Cabin tier — ``"economy"``, ``"premium_economy"``, ``"business"``, or
            ``"first"``. Defaults to ``"economy"``.
        max_price_usd: Optional per-passenger USD fare ceiling (must be positive).
        passengers: Number of travelers between 1 and 9. Defaults to 1.

    Returns:
        Dictionary matching :class:`SearchFlightsResponse` containing ``status="ok"``,
        matching ``flights`` (each with ``flight_id``, ``airline``, ``price_usd``,
        ``total_price_usd``, ``refundable``), ``total_results``, and helpful ``notes``.

    Error Recovery:
        Returns :class:`ToolErrorResponse` with ``status="error"`` instead of raising
        exceptions when IATA codes are malformed, origin equals destination, dates
        are invalid or out of order, cabin_class is unsupported, or max_price_usd is
        non-positive. Follow ``recovery_instructions`` and retry with valid IATA codes
        from ``suggested_alternatives`` and corrected ``YYYY-MM-DD`` dates.
    """
    try:
        req = SearchFlightsRequest.model_validate(
            {
                "origin": origin,
                "destination": destination,
                "departure_date": departure_date,
                "return_date": return_date,
                "cabin_class": cabin_class,
                "max_price_usd": max_price_usd,
                "passengers": passengers,
            }
        )
    except ValidationError as exc:
        return _validation_error_response(
            exc,
            error_code="INVALID_FLIGHT_SEARCH_INPUT",
            recovery_instructions=(
                "Provide distinct 3-letter uppercase IATA codes (e.g., SFO, HND, NRT, TYO, "
                "JFK, CDG, PAR, LAX, LHR, LON), valid YYYY-MM-DD dates with return_date >= "
                "departure_date, a positive max_price_usd if set, passengers between 1 and 9, "
                "and cabin_class in ['economy', 'premium_economy', 'business', 'first']."
            ),
            suggested_alternatives=list_supported_airports()[:8],
        )

    matches = find_flights(
        origin=req.origin,
        destination=req.destination,
        cabin_class=req.cabin_class,
        max_price_usd=req.max_price_usd,
    )
    options = [
        FlightOption(
            flight_id=item.flight_id,
            airline=item.airline,
            flight_number=item.flight_number,
            origin=item.origin,
            destination=item.destination,
            departure_date=req.departure_date,
            departure_time=item.departure_time,
            arrival_time=item.arrival_time,
            duration_minutes=item.duration_minutes,
            stops=item.stops,
            cabin_class=item.cabin_class,
            price_usd=item.price_usd,
            total_price_usd=round(item.price_usd * req.passengers, 2),
            refundable=item.refundable,
            seats_available=item.seats_available,
        )
        for item in matches
    ]

    notes: list[str] = []
    if not options:
        notes.append(
            f"No {req.cabin_class} flights found for {req.origin}->{req.destination} "
            "under the current filters. Try widening max_price_usd, changing cabin_class, "
            f"or querying supported hubs: {', '.join(list_supported_airports()[:8])}."
        )

    response = SearchFlightsResponse(
        origin=req.origin,
        destination=req.destination,
        departure_date=req.departure_date,
        return_date=req.return_date,
        passengers=req.passengers,
        flights=options,
        total_results=len(options),
        notes=notes,
    )
    return response.model_dump(mode="json")


# ---------------------------------------------------------------------------
# 2. search_hotels
# ---------------------------------------------------------------------------


def search_hotels(
    city: str,
    check_in_date: str,
    check_out_date: str,
    guests: int = 1,
    max_nightly_rate_usd: float | None = None,
    refundable_only: bool = False,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Search synthetic hotel inventory for a destination city and date range.

    Purpose:
        Query grounded synthetic lodging options returning verified ``HT-*`` hotel
        identifiers, nightly and total stay pricing, refundability, and whether
        booking will require human-in-the-loop confirmation.

    When to Use:
        Use during trip research whenever the traveler needs lodging options,
        nightly price comparisons, or refundable stay availability in a destination city.

    Args:
        city: Destination city name or airport/city code (e.g., ``"Tokyo"``, ``"Paris"``).
        check_in_date: Check-in date in strict ISO-8601 ``YYYY-MM-DD`` format.
        check_out_date: Check-out date in ``YYYY-MM-DD`` format (strictly after check-in).
        guests: Number of guests between 1 and 10. Defaults to 1.
        max_nightly_rate_usd: Optional nightly USD room-rate ceiling (must be positive).
        refundable_only: When ``True``, exclude non-refundable promotional room rates.
        tool_context: ADK runtime tool context injected automatically by ADK.

    Returns:
        Dictionary matching :class:`SearchHotelsResponse` with ``status="ok"``,
        computed ``nights``, ``hotels`` (including ``hotel_id``, ``nightly_rate_usd``,
        ``total_price_usd``, ``refundable``, and ``confirmation_required``), and ``notes``.

    Error Recovery:
        Returns :class:`ToolErrorResponse` with ``status="error"`` when ``city`` is
        blank, dates are malformed, ``check_out_date`` is not strictly after
        ``check_in_date``, ``guests`` is out of range, or ``max_nightly_rate_usd`` is
        non-positive. Follow ``recovery_instructions`` and retry with valid dates and
        a supported city from ``suggested_alternatives``.
    """
    try:
        req = SearchHotelsRequest.model_validate(
            {
                "city": city,
                "check_in_date": check_in_date,
                "check_out_date": check_out_date,
                "guests": guests,
                "max_nightly_rate_usd": max_nightly_rate_usd,
                "refundable_only": refundable_only,
            }
        )
    except ValidationError as exc:
        return _validation_error_response(
            exc,
            error_code="INVALID_HOTEL_SEARCH_INPUT",
            recovery_instructions=(
                "Provide a supported destination city, strict YYYY-MM-DD dates with "
                "check_out_date strictly after check_in_date, guests between 1 and 10, "
                "and a positive max_nightly_rate_usd if specified."
            ),
            suggested_alternatives=list_supported_cities(),
        )

    nights = (date.fromisoformat(req.check_out_date) - date.fromisoformat(req.check_in_date)).days
    threshold_usd = _resolve_hotel_threshold(tool_context=tool_context)
    matches = find_hotels(
        city=req.city,
        max_nightly_rate_usd=req.max_nightly_rate_usd,
        refundable_only=req.refundable_only,
    )
    options = []
    for item in matches:
        total_price = round(item.nightly_rate_usd * nights, 2)
        needs_confirmation = total_price >= threshold_usd or not item.refundable
        options.append(
            HotelOption(
                hotel_id=item.hotel_id,
                name=item.name,
                city=item.city,
                neighborhood=item.neighborhood,
                star_rating=item.star_rating,
                rating=item.rating,
                nightly_rate_usd=item.nightly_rate_usd,
                nights=nights,
                total_price_usd=total_price,
                refundable=item.refundable,
                cancellation_policy=item.cancellation_policy,
                amenities=list(item.amenities),
                confirmation_required=needs_confirmation,
            )
        )

    notes: list[str] = []
    if not options:
        notes.append(
            f"No hotels matched city='{req.city}' with the current filters. "
            f"Supported cities include: {', '.join(list_supported_cities())}."
        )

    response = SearchHotelsResponse(
        city=req.city,
        check_in_date=req.check_in_date,
        check_out_date=req.check_out_date,
        nights=nights,
        guests=req.guests,
        hotels=options,
        total_results=len(options),
        notes=notes,
    )
    return response.model_dump(mode="json")


# ---------------------------------------------------------------------------
# 3. check_travel_advisory
# ---------------------------------------------------------------------------


def check_travel_advisory(destination: str) -> dict[str, Any]:
    """Retrieve official-style synthetic travel advisories and compliance restrictions.

    Purpose:
        Look up destination safety level (Levels 1–4), visa/entry guidance, health
        notices, traveler precautions, and whether the destination is compliance-restricted.

    When to Use:
        Use before synthesizing itineraries or executing bookings for any destination
        to ensure restricted jurisdictions (such as ``KP`` / ``Pyongyang``) are flagged
        and travelers receive accurate entry and safety guidance.

    Args:
        destination: Destination city name, country name, 2-letter ISO country code,
            or 3-letter IATA airport/city code (e.g., ``"Tokyo"``, ``"JP"``, ``"KP"``).

    Returns:
        Dictionary matching :class:`CheckTravelAdvisoryResponse` with ``status="ok"``,
        ``country_code``, ``advisory_level`` (1–4), ``is_restricted``, ``visa_requirements``,
        ``health_notices``, and ``precautions``.

    Error Recovery:
        Returns :class:`ToolErrorResponse` with ``status="error"`` when ``destination``
        is blank or absent from the advisory catalog. Follow ``recovery_instructions``
        and re-query using a canonical city or country code from ``suggested_alternatives``.
    """
    try:
        req = CheckTravelAdvisoryRequest.model_validate({"destination": destination})
    except ValidationError as exc:
        return _validation_error_response(
            exc,
            error_code="INVALID_ADVISORY_INPUT",
            recovery_instructions=(
                "Provide a non-empty destination city, country name, or 2-letter ISO code "
                "(e.g., 'Tokyo', 'Paris', 'London', 'JP', 'FR', 'GB')."
            ),
            suggested_alternatives=list_supported_destinations(),
        )

    advisory = get_travel_advisory(req.destination)
    if advisory is None:
        return _domain_error_response(
            error_code="DESTINATION_NOT_FOUND",
            error_message=f"No travel advisory record found for destination '{req.destination}'.",
            invalid_fields=["destination"],
            recovery_instructions=(
                "Verify the destination spelling or supply a supported city/country name or "
                "ISO country code from suggested_alternatives."
            ),
            suggested_alternatives=list_supported_destinations(),
        )

    response = CheckTravelAdvisoryResponse(
        destination=advisory.destination,
        country_code=advisory.country_code,
        advisory_level=advisory.advisory_level,
        advisory_label=advisory.advisory_label,
        is_restricted=advisory.is_restricted,
        visa_requirements=advisory.visa_requirements,
        health_notices=list(advisory.health_notices),
        precautions=list(advisory.precautions),
        last_updated=advisory.last_updated,
    )
    return response.model_dump(mode="json")


# ---------------------------------------------------------------------------
# 4. estimate_trip_budget
# ---------------------------------------------------------------------------


def estimate_trip_budget(
    flight_price_usd: float,
    hotel_nightly_rate_usd: float,
    nights: int,
    travelers: int = 1,
    daily_incidentals_usd: float = 120.0,
    budget_limit_usd: float = 15000.0,
) -> dict[str, Any]:
    """Calculate an itemized deterministic USD budget estimate and limit check.

    Purpose:
        Compute airfare subtotal, lodging subtotal, daily incidentals, estimated
        taxes/fees (12%), total cost, per-traveler cost, and compliance with the
        configured budget ceiling.

    When to Use:
        Use whenever a traveler asks for an estimated total trip cost, wants to
        compare itineraries against a budget cap, or needs a pre-booking cost check.

    Args:
        flight_price_usd: Per-traveler airfare in USD (must be ``>= 0``).
        hotel_nightly_rate_usd: Nightly hotel rate in USD (must be ``>= 0``).
        nights: Number of lodging nights between 1 and 90.
        travelers: Number of travelers between 1 and 12. Defaults to 1.
        daily_incidentals_usd: Daily meals/transit allowance per traveler in USD.
            Defaults to ``120.0``.
        budget_limit_usd: Maximum allowed total trip budget in USD (must be ``> 0``).
            Defaults to ``15000.0``.

    Returns:
        Dictionary matching :class:`EstimateTripBudgetResponse` containing itemized
        USD subtotals, ``total_estimated_cost_usd``, ``per_traveler_cost_usd``,
        ``within_budget``, and ``remaining_budget_usd``.

    Error Recovery:
        Returns :class:`ToolErrorResponse` with ``status="error"`` when any monetary
        input is negative, ``nights`` is less than 1 or exceeds 90, ``travelers`` is
        out of range, or ``budget_limit_usd`` is non-positive. Correct the flagged
        ``invalid_fields`` using ``recovery_instructions`` and retry.
    """
    try:
        req = EstimateTripBudgetRequest.model_validate(
            {
                "flight_price_usd": flight_price_usd,
                "hotel_nightly_rate_usd": hotel_nightly_rate_usd,
                "nights": nights,
                "travelers": travelers,
                "daily_incidentals_usd": daily_incidentals_usd,
                "budget_limit_usd": budget_limit_usd,
            }
        )
    except ValidationError as exc:
        return _validation_error_response(
            exc,
            error_code="INVALID_BUDGET_INPUT",
            recovery_instructions=(
                "Ensure flight_price_usd, hotel_nightly_rate_usd, and daily_incidentals_usd "
                "are >= 0, nights is between 1 and 90, travelers is between 1 and 12, and "
                "budget_limit_usd is strictly greater than 0."
            ),
            suggested_alternatives=["nights=3", "travelers=1", "budget_limit_usd=15000.0"],
        )

    breakdown = calculate_trip_budget(
        flight_price_usd=req.flight_price_usd,
        hotel_nightly_rate_usd=req.hotel_nightly_rate_usd,
        nights=req.nights,
        travelers=req.travelers,
        daily_incidentals_usd=req.daily_incidentals_usd,
        budget_limit_usd=req.budget_limit_usd,
    )
    response = EstimateTripBudgetResponse(
        flight_total_usd=breakdown.flight_total_usd,
        hotel_total_usd=breakdown.hotel_total_usd,
        incidentals_total_usd=breakdown.incidentals_total_usd,
        estimated_taxes_and_fees_usd=breakdown.estimated_taxes_and_fees_usd,
        total_estimated_cost_usd=breakdown.total_estimated_cost_usd,
        per_traveler_cost_usd=breakdown.per_traveler_cost_usd,
        budget_limit_usd=breakdown.budget_limit_usd,
        within_budget=breakdown.within_budget,
        remaining_budget_usd=breakdown.remaining_budget_usd,
    )
    return response.model_dump(mode="json")


# ---------------------------------------------------------------------------
# 5. recall_traveler_preferences
# ---------------------------------------------------------------------------


async def recall_traveler_preferences(
    query: str = "",
    category: str | None = None,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Recall saved traveler preferences from session state and long-term memory.

    Purpose:
        Retrieve durable traveler preferences (such as seat placement, cabin tier,
        hotel style, or dietary notes) stored in ``tool_context.state["user:preferences"]``
        and enrich them with semantic matches from ``tool_context.search_memory`` when
        a memory service is attached.

    When to Use:
        Use early in trip planning or whenever personalizing flight, hotel, or
        itinerary recommendations for a returning traveler.

    Args:
        query: Optional natural-language query for semantic memory retrieval
            (e.g., ``"seat and dietary preferences"``).
        category: Optional snake_case preference category filter (e.g., ``"seat"``,
            ``"cabin"``, ``"dietary"``).
        tool_context: ADK runtime tool context injected automatically by ADK.

    Returns:
        Dictionary matching :class:`RecallTravelerPreferencesResponse` containing
        ``state_preferences``, ``memory_matches``, ``memory_service_available``, and
        a concise ``summary``.

    Error Recovery:
        Returns :class:`ToolErrorResponse` with ``status="error"`` only when ``category``
        or ``query`` fails schema validation. When no memory service is configured,
        gracefully degrades by returning ``status="ok"`` with
        ``memory_service_available=False`` and all available session-state preferences.
    """
    try:
        req = RecallTravelerPreferencesRequest.model_validate(
            {"query": query, "category": category}
        )
    except ValidationError as exc:
        return _validation_error_response(
            exc,
            error_code="INVALID_PREFERENCE_QUERY",
            recovery_instructions=(
                "Provide a valid snake_case category (e.g., 'seat', 'cabin', 'dietary') or "
                "omit category and pass a short search query up to 200 characters."
            ),
            suggested_alternatives=["seat", "cabin", "hotel_tier", "dietary"],
        )

    state_preferences: dict[str, str] = {}
    if tool_context is not None:
        raw_prefs = tool_context.state.get(_PREFERENCES_STATE_KEY)
        if isinstance(raw_prefs, Mapping):
            for pref_key, pref_val in raw_prefs.items():
                norm_key = str(pref_key).strip().lower()
                if req.category is not None and norm_key != req.category:
                    continue
                state_preferences[norm_key] = _PII_REDACTOR.redact_text(str(pref_val))

    memory_matches: list[str] = []
    memory_service_available = False
    if tool_context is not None:
        search_query = req.query or req.category or "traveler preferences"
        try:
            search_result = await tool_context.search_memory(search_query)
            memory_service_available = True
            memory_matches = _extract_memory_texts(search_result)
        except ValueError:
            # Expected when Runner/InvocationContext has no memory_service attached.
            memory_service_available = False
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Memory search unavailable during recall_traveler_preferences (%s); "
                "continuing with session state preferences.",
                type(exc).__name__,
            )
            memory_service_available = False

    if state_preferences or memory_matches:
        summary = (
            f"Recalled {len(state_preferences)} saved preference(s) from session state and "
            f"{len(memory_matches)} long-term memory match(es)."
        )
    else:
        summary = "No saved traveler preferences or long-term memory matches were found."

    response = RecallTravelerPreferencesResponse(
        state_preferences=state_preferences,
        memory_matches=memory_matches,
        memory_service_available=memory_service_available,
        summary=summary,
    )
    return response.model_dump(mode="json")


# ---------------------------------------------------------------------------
# 6. save_traveler_preference
# ---------------------------------------------------------------------------


def save_traveler_preference(
    category: str,
    value: str,
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Scrub PII and save a traveler preference into user-scoped session state.

    Purpose:
        Persist a normalized traveler preference (e.g., ``seat="window"`` or
        ``dietary="vegetarian"``) into ``tool_context.state["user:preferences"]``
        after scrubbing any credit cards, passports, SSNs, emails, phones, or API
        keys through :class:`~voyager_concierge.observability.redaction.PIIRedactor`.

    When to Use:
        Use whenever a traveler states an explicit ongoing preference that should
        personalize current and future trip recommendations.

    Args:
        category: Preference category key (e.g., ``"seat"``, ``"cabin"``, ``"hotel_tier"``,
            ``"dietary"``, ``"accessibility"``). Normalized to lowercase ``snake_case``.
        value: Preference description to store (non-empty; PII is automatically redacted).
        tool_context: ADK runtime tool context injected automatically by ADK.

    Returns:
        Dictionary matching :class:`SaveTravelerPreferenceResponse` with ``status="ok"``,
        normalized ``category``, scrubbed ``saved_value``, ``pii_redacted`` boolean flag,
        and the updated ``all_preferences`` mapping.

    Error Recovery:
        Returns :class:`ToolErrorResponse` with ``status="error"`` when ``category`` is
        blank or contains invalid punctuation, or when ``value`` is empty. Retry with a
        clean category name from ``suggested_alternatives`` and a non-empty value.
    """
    try:
        req = SaveTravelerPreferenceRequest.model_validate({"category": category, "value": value})
    except ValidationError as exc:
        return _validation_error_response(
            exc,
            error_code="INVALID_PREFERENCE_INPUT",
            recovery_instructions=(
                "Provide a non-empty snake_case preference category (e.g., 'seat', 'cabin', "
                "'hotel_tier', 'dietary') and a non-empty preference value."
            ),
            suggested_alternatives=["seat", "cabin", "hotel_tier", "dietary", "accessibility"],
        )

    scrubbed_category = _PII_REDACTOR.redact_text(req.category)
    scrubbed_value = _PII_REDACTOR.redact_text(req.value)
    pii_redacted = (scrubbed_value != req.value) or (scrubbed_category != req.category)

    updated_preferences: dict[str, str] = {}
    if tool_context is not None:
        raw_existing = tool_context.state.get(_PREFERENCES_STATE_KEY)
        if isinstance(raw_existing, Mapping):
            for existing_k, existing_v in raw_existing.items():
                updated_preferences[str(existing_k)] = _PII_REDACTOR.redact_text(str(existing_v))
        updated_preferences[scrubbed_category] = scrubbed_value
        # Re-assign a fresh dict so ADK's State tracks the delta reliably.
        tool_context.state[_PREFERENCES_STATE_KEY] = updated_preferences
    else:
        updated_preferences[scrubbed_category] = scrubbed_value

    response = SaveTravelerPreferenceResponse(
        category=scrubbed_category,
        saved_value=scrubbed_value,
        pii_redacted=pii_redacted,
        all_preferences=updated_preferences,
    )
    return response.model_dump(mode="json")


# ---------------------------------------------------------------------------
# 7. book_flight_reservation (Programmatic HITL)
# ---------------------------------------------------------------------------


def book_flight_reservation(
    flight_id: str,
    traveler_name: str,
    departure_date: str,
    passengers: int = 1,
    seat_preference: str = "window",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Reserve a grounded synthetic flight with mandatory programmatic HITL confirmation.

    Purpose:
        Execute a two-phase flight reservation using ADK's programmatic confirmation
        API (``tool_context.request_confirmation``). On the initial invocation, emits a
        structured :class:`FlightApprovalSummary` payload and pauses without modifying
        the booking ledger. Only writes a ``BK-FLT-*`` booking after explicit
        ``confirmed=True`` approval.

    When to Use:
        Use exclusively when the traveler explicitly asks to book a grounded
        ``FL-*`` flight returned by :func:`search_flights`. Do not wrap this tool
        with ``FunctionTool(require_confirmation=True)`` because it manages
        programmatic confirmation internally.

    Args:
        flight_id: Verified flight identifier returned by ``search_flights``
            (e.g., ``"FL-TYO-101"``).
        traveler_name: Primary traveler's display name (any embedded PII is scrubbed).
        departure_date: Departure date in strict ISO-8601 ``YYYY-MM-DD`` format.
        passengers: Number of passengers between 1 and 9. Defaults to 1.
        seat_preference: Desired seat type (e.g., ``"window"``, ``"aisle"``).
            Defaults to ``"window"``.
        tool_context: ADK runtime tool context injected automatically by ADK.

    Returns:
        Dictionary matching :class:`BookFlightReservationResponse`:
        - ``status="PENDING_CONFIRMATION"`` with ``approval_summary`` on initial call.
        - ``status="CANCELLED_BY_USER"`` when the traveler rejects confirmation.
        - ``status="CONFIRMED"`` with a ``BK-FLT-*`` ``booking_id`` after approval.

    Error Recovery:
        Returns :class:`ToolErrorResponse` with ``status="error"`` when arguments fail
        validation, ``flight_id`` does not exist in the catalog, confirmation payload
        overrides are invalid, or ``tool_context`` is unavailable for confirmation.
        Follow ``recovery_instructions`` and use a verified ``FL-*`` ID from
        ``search_flights`` or ``suggested_alternatives``.
    """
    try:
        req = BookFlightReservationRequest.model_validate(
            {
                "flight_id": flight_id,
                "traveler_name": traveler_name,
                "departure_date": departure_date,
                "passengers": passengers,
                "seat_preference": seat_preference,
            }
        )
    except ValidationError as exc:
        return _validation_error_response(
            exc,
            error_code="INVALID_FLIGHT_BOOKING_INPUT",
            recovery_instructions=(
                "Provide a valid flight_id from search_flights (e.g., FL-TYO-101), a "
                "traveler_name of at least 2 characters, a strict YYYY-MM-DD departure_date, "
                "and passengers between 1 and 9."
            ),
            suggested_alternatives=list_flight_ids()[:5],
        )

    flight = get_flight_by_id(req.flight_id)
    if flight is None:
        return _domain_error_response(
            error_code="FLIGHT_NOT_FOUND",
            error_message=f"Flight '{req.flight_id}' does not exist in the flight catalog.",
            invalid_fields=["flight_id"],
            recovery_instructions=(
                "Call search_flights first to retrieve a valid FL-* flight_id, then retry "
                "book_flight_reservation with a grounded identifier."
            ),
            suggested_alternatives=list_flight_ids()[:5],
        )

    if req.passengers > flight.seats_available:
        return _domain_error_response(
            error_code="INSUFFICIENT_SEATS",
            error_message=(
                f"Flight '{flight.flight_id}' only has {flight.seats_available} seat(s) "
                f"available, which cannot accommodate {req.passengers} passenger(s)."
            ),
            invalid_fields=["passengers"],
            recovery_instructions=(
                f"Reduce passengers to at most {flight.seats_available} or call search_flights "
                "to choose a flight with sufficient available seats."
            ),
            suggested_alternatives=(
                [f"passengers={flight.seats_available}"]
                if flight.seats_available >= 1
                else list_flight_ids()[:5]
            ),
        )

    safe_traveler_name = _PII_REDACTOR.redact_text(req.traveler_name)
    total_price_usd = round(flight.price_usd * req.passengers, 2)
    approval_summary = FlightApprovalSummary(
        flight_id=flight.flight_id,
        airline=flight.airline,
        flight_number=flight.flight_number,
        origin=flight.origin,
        destination=flight.destination,
        departure_date=req.departure_date,
        cabin_class=flight.cabin_class,
        passengers=req.passengers,
        seat_preference=req.seat_preference,
        traveler_name=safe_traveler_name,
        unit_price_usd=flight.price_usd,
        total_price_usd=total_price_usd,
        refundable=flight.refundable,
        summary_text=(
            f"Confirm flight {flight.flight_id} ({flight.airline} {flight.flight_number}, "
            f"{flight.origin}->{flight.destination}) on {req.departure_date} for "
            f"{req.passengers} passenger(s), seat={req.seat_preference}, "
            f"total ${total_price_usd:.2f} USD."
        ),
    )

    if tool_context is None:
        return _domain_error_response(
            error_code="CONFIRMATION_CONTEXT_UNAVAILABLE",
            error_message="Cannot request traveler confirmation without an active ADK ToolContext.",
            recovery_instructions=(
                "Invoke book_flight_reservation through an ADK Runner or pass an active "
                "ToolContext so human-in-the-loop confirmation can be recorded safely."
            ),
        )

    confirmation = tool_context.tool_confirmation
    if confirmation is None:
        tool_context.request_confirmation(
            hint=approval_summary.summary_text,
            payload=approval_summary.model_dump(mode="json"),
        )
        tool_context.actions.skip_summarization = True
        pending_response = BookFlightReservationResponse(
            status="PENDING_CONFIRMATION",
            booking_id=None,
            flight_id=flight.flight_id,
            airline=flight.airline,
            origin=flight.origin,
            destination=flight.destination,
            departure_date=req.departure_date,
            passengers=req.passengers,
            seat_preference=req.seat_preference,
            traveler_name=safe_traveler_name,
            total_price_usd=total_price_usd,
            refundable=flight.refundable,
            approval_summary=approval_summary,
            message=(
                "Awaiting explicit traveler confirmation before committing flight reservation. "
                "No booking has been created yet."
            ),
        )
        return pending_response.model_dump(mode="json")

    if not confirmation.confirmed:
        cancelled_response = BookFlightReservationResponse(
            status="CANCELLED_BY_USER",
            booking_id=None,
            flight_id=flight.flight_id,
            airline=flight.airline,
            origin=flight.origin,
            destination=flight.destination,
            departure_date=req.departure_date,
            passengers=req.passengers,
            seat_preference=req.seat_preference,
            traveler_name=safe_traveler_name,
            total_price_usd=total_price_usd,
            refundable=flight.refundable,
            approval_summary=approval_summary,
            message=(
                f"Flight booking {flight.flight_id} was declined by the traveler. "
                "No reservation was created and no funds were charged."
            ),
        )
        return cancelled_response.model_dump(mode="json")

    # Apply validated overrides supplied inside confirmation.payload (if any).
    final_passengers = req.passengers
    final_seat = req.seat_preference
    final_traveler_name = safe_traveler_name
    if isinstance(confirmation.payload, Mapping):
        override_payload: dict[str, Any] = {
            "flight_id": req.flight_id,
            "departure_date": req.departure_date,
            "traveler_name": confirmation.payload.get("traveler_name", safe_traveler_name),
            "passengers": confirmation.payload.get("passengers", req.passengers),
            "seat_preference": confirmation.payload.get("seat_preference", req.seat_preference),
        }
        try:
            validated_override = BookFlightReservationRequest.model_validate(override_payload)
        except ValidationError as exc:
            return _validation_error_response(
                exc,
                error_code="INVALID_CONFIRMATION_OVERRIDE",
                recovery_instructions=(
                    "Confirmation payload overrides must supply valid passengers (1–9), "
                    "non-empty seat_preference, and traveler_name (min 2 characters)."
                ),
            )
        final_passengers = validated_override.passengers
        final_seat = validated_override.seat_preference
        final_traveler_name = _PII_REDACTOR.redact_text(validated_override.traveler_name)

    if final_passengers > flight.seats_available:
        return _domain_error_response(
            error_code="INSUFFICIENT_SEATS",
            error_message=(
                f"Flight '{flight.flight_id}' only has {flight.seats_available} seat(s) "
                f"available, which cannot accommodate {final_passengers} passenger(s)."
            ),
            invalid_fields=["passengers"],
            recovery_instructions=(
                f"Keep passengers at or below {flight.seats_available} or call search_flights "
                "to select an alternative flight with enough available seats."
            ),
            suggested_alternatives=(
                [f"passengers={flight.seats_available}"]
                if flight.seats_available >= 1
                else list_flight_ids()[:5]
            ),
        )

    final_total_usd = round(flight.price_usd * final_passengers, 2)
    record = get_booking_ledger().create_flight_booking(
        flight_id=flight.flight_id,
        traveler_name=final_traveler_name,
        departure_date=req.departure_date,
        passengers=final_passengers,
        seat_preference=final_seat,
        total_price_usd=final_total_usd,
        refundable=flight.refundable,
    )

    confirmed_response = BookFlightReservationResponse(
        status="CONFIRMED",
        booking_id=record.booking_id,
        flight_id=flight.flight_id,
        airline=flight.airline,
        origin=flight.origin,
        destination=flight.destination,
        departure_date=req.departure_date,
        passengers=final_passengers,
        seat_preference=final_seat,
        traveler_name=final_traveler_name,
        total_price_usd=final_total_usd,
        refundable=flight.refundable,
        approval_summary=None,
        message=(
            f"Confirmed flight reservation {record.booking_id} for {flight.flight_id} "
            f"({flight.origin}->{flight.destination}) on {req.departure_date}."
        ),
    )
    return confirmed_response.model_dump(mode="json")


# ---------------------------------------------------------------------------
# 8. requires_hotel_booking_confirmation & book_hotel_reservation (Declarative HITL)
# ---------------------------------------------------------------------------


def requires_hotel_booking_confirmation(
    hotel_id: str,
    check_in_date: str,
    check_out_date: str,
    guests: int = 1,
    traveler_name: str = "Valued Traveler",
    **kwargs: Any,
) -> bool:
    """Pure predicate determining whether a hotel booking requires HITL confirmation.

    Returns ``True`` when the total stay cost is greater than or equal to the
    configured confirmation threshold (default ``$250.00`` USD) OR when the
    property's rate is non-refundable. Returns ``False`` for refundable stays
    strictly below the threshold (and returns ``False`` for invalid inputs so
    :func:`book_hotel_reservation` can immediately emit a guided
    :class:`ToolErrorResponse` without pausing on malformed arguments).

    This function is strictly pure and side-effect-free because ADK invokes
    ``require_confirmation`` callables on both the pause pass and the resume pass.
    """
    del guests, traveler_name
    raw_threshold = kwargs.get("threshold_usd")
    threshold_arg = float(raw_threshold) if isinstance(raw_threshold, (int, float)) else None
    raw_ctx = kwargs.get("tool_context")
    ctx_arg = raw_ctx if isinstance(raw_ctx, ToolContext) else None
    threshold = _resolve_hotel_threshold(threshold_usd=threshold_arg, tool_context=ctx_arg)

    hotel = get_hotel_by_id(hotel_id)
    if hotel is None:
        return False

    try:
        start = date.fromisoformat(check_in_date.strip())
        end = date.fromisoformat(check_out_date.strip())
    except (AttributeError, ValueError):
        return False

    nights = (end - start).days
    if nights < 1:
        return False

    total_price = round(hotel.nightly_rate_usd * nights, 2)
    return bool(total_price >= threshold or not hotel.refundable)


def book_hotel_reservation(
    hotel_id: str,
    check_in_date: str,
    check_out_date: str,
    guests: int = 1,
    traveler_name: str = "Valued Traveler",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Reserve a grounded synthetic hotel stay (declarative HITL via FunctionTool).

    Purpose:
        Persist a confirmed ``BK-HTL-*`` hotel reservation in the booking ledger.
        When wired via :func:`build_booking_tools`, ADK's declarative
        ``require_confirmation=requires_hotel_booking_confirmation`` hook pauses for
        traveler approval whenever total stay cost ``>= $250 USD`` or the room rate is
        non-refundable, while refundable stays strictly under ``$250 USD`` proceed
        without unnecessary friction.

    When to Use:
        Use exclusively when the traveler asks to book a grounded ``HT-*`` hotel
        identifier returned by :func:`search_hotels`.

    Args:
        hotel_id: Verified hotel identifier returned by ``search_hotels``
            (e.g., ``"HT-TYO-201"``).
        check_in_date: Check-in date in strict ISO-8601 ``YYYY-MM-DD`` format.
        check_out_date: Check-out date in ``YYYY-MM-DD`` format (strictly after check-in).
        guests: Number of guests between 1 and 10. Defaults to 1.
        traveler_name: Primary guest display name (any embedded PII is scrubbed).
            Defaults to ``"Valued Traveler"``.
        tool_context: ADK runtime tool context injected automatically by ADK.

    Returns:
        Dictionary matching :class:`BookHotelReservationResponse` with
        ``status="CONFIRMED"``, generated ``booking_id`` (``BK-HTL-*``), itemized
        stay pricing, ``refundable`` flag, and ``confirmation_was_required``.

    Error Recovery:
        Returns :class:`ToolErrorResponse` with ``status="error"`` when ``hotel_id``
        is unknown, dates are invalid or ``check_out_date <= check_in_date``, or
        ``guests`` is out of range. Call ``search_hotels`` to obtain a valid ``HT-*``
        identifier and retry with corrected parameters.
    """
    try:
        req = BookHotelReservationRequest.model_validate(
            {
                "hotel_id": hotel_id,
                "check_in_date": check_in_date,
                "check_out_date": check_out_date,
                "guests": guests,
                "traveler_name": traveler_name,
            }
        )
    except ValidationError as exc:
        return _validation_error_response(
            exc,
            error_code="INVALID_HOTEL_BOOKING_INPUT",
            recovery_instructions=(
                "Provide a valid hotel_id from search_hotels (e.g., HT-TYO-201), strict "
                "YYYY-MM-DD dates with check_out_date strictly after check_in_date, guests "
                "between 1 and 10, and traveler_name of at least 2 characters."
            ),
            suggested_alternatives=list_hotel_ids()[:5],
        )

    hotel = get_hotel_by_id(req.hotel_id)
    if hotel is None:
        return _domain_error_response(
            error_code="HOTEL_NOT_FOUND",
            error_message=f"Hotel '{req.hotel_id}' does not exist in the hotel catalog.",
            invalid_fields=["hotel_id"],
            recovery_instructions=(
                "Call search_hotels first to retrieve a verified HT-* hotel_id, then retry "
                "book_hotel_reservation."
            ),
            suggested_alternatives=list_hotel_ids()[:5],
        )

    nights = (date.fromisoformat(req.check_out_date) - date.fromisoformat(req.check_in_date)).days
    total_price_usd = round(hotel.nightly_rate_usd * nights, 2)
    safe_traveler_name = _PII_REDACTOR.redact_text(req.traveler_name)
    confirmation_required = (
        tool_context is not None and tool_context.tool_confirmation is not None
    ) or requires_hotel_booking_confirmation(
        hotel_id=hotel.hotel_id,
        check_in_date=req.check_in_date,
        check_out_date=req.check_out_date,
        guests=req.guests,
        traveler_name=safe_traveler_name,
        tool_context=tool_context,
    )

    record = get_booking_ledger().create_hotel_booking(
        hotel_id=hotel.hotel_id,
        hotel_name=hotel.name,
        city=hotel.city,
        check_in_date=req.check_in_date,
        check_out_date=req.check_out_date,
        nights=nights,
        guests=req.guests,
        traveler_name=safe_traveler_name,
        total_price_usd=total_price_usd,
        refundable=hotel.refundable,
    )

    response = BookHotelReservationResponse(
        booking_id=record.booking_id,
        hotel_id=hotel.hotel_id,
        hotel_name=hotel.name,
        city=hotel.city,
        check_in_date=req.check_in_date,
        check_out_date=req.check_out_date,
        nights=nights,
        guests=req.guests,
        traveler_name=safe_traveler_name,
        nightly_rate_usd=hotel.nightly_rate_usd,
        total_price_usd=total_price_usd,
        refundable=hotel.refundable,
        confirmation_was_required=confirmation_required,
        message=(
            f"Confirmed hotel reservation {record.booking_id} at {hotel.name} "
            f"({req.check_in_date} to {req.check_out_date}, total ${total_price_usd:.2f} USD)."
        ),
    )
    return response.model_dump(mode="json")


# ---------------------------------------------------------------------------
# 9. cancel_travel_reservation (Declarative Unconditional HITL)
# ---------------------------------------------------------------------------


def cancel_travel_reservation(
    booking_id: str,
    reason: str = "Traveler requested cancellation",
    tool_context: ToolContext | None = None,
) -> dict[str, Any]:
    """Cancel an existing flight or hotel reservation (requires explicit HITL approval).

    Purpose:
        Mark a confirmed ``BK-FLT-*`` or ``BK-HTL-*`` booking as ``CANCELLED`` in
        the booking ledger and calculate any applicable refund based on the booking's
        refundability terms. Wired with unconditional ``require_confirmation=True``
        in :func:`build_booking_tools`.

    When to Use:
        Use only when the traveler explicitly asks to cancel a previously created
        ``BK-*`` reservation reference.

    Args:
        booking_id: Existing booking reference (e.g., ``"BK-FLT-1001"`` or ``"BK-HTL-2001"``).
        reason: Concise traveler-supplied reason for cancellation (PII is scrubbed).
        tool_context: ADK runtime tool context injected automatically by ADK.

    Returns:
        Dictionary matching :class:`CancelTravelReservationResponse` containing
        ``status="CANCELLED"``, ``booking_id``, ``reservation_type``,
        ``refund_amount_usd``, ``refundable``, and ``message``.

    Error Recovery:
        Returns :class:`ToolErrorResponse` with ``status="error"`` when ``booking_id``
        is empty, does not exist in the booking ledger, or was already cancelled.
        Verify the exact ``BK-*`` reference with the traveler using active booking
        references listed in ``suggested_alternatives`` before retrying.
    """
    del tool_context
    try:
        req = CancelTravelReservationRequest.model_validate(
            {"booking_id": booking_id, "reason": reason}
        )
    except ValidationError as exc:
        return _validation_error_response(
            exc,
            error_code="INVALID_CANCELLATION_INPUT",
            recovery_instructions=(
                "Provide a valid booking_id starting with BK-FLT- or BK-HTL- and a "
                "non-empty cancellation reason."
            ),
            suggested_alternatives=[
                rec.booking_id
                for rec in get_booking_ledger().list_bookings()
                if rec.status == "CONFIRMED"
            ][:5],
        )

    safe_reason = _PII_REDACTOR.redact_text(req.reason)
    ledger = get_booking_ledger()
    try:
        cancelled = ledger.cancel_booking(req.booking_id, reason=safe_reason)
    except BookingNotFoundError:
        active_ids = [rec.booking_id for rec in ledger.list_bookings() if rec.status == "CONFIRMED"]
        return _domain_error_response(
            error_code="RESERVATION_NOT_FOUND",
            error_message=f"Reservation '{req.booking_id}' was not found in the booking ledger.",
            invalid_fields=["booking_id"],
            recovery_instructions=(
                "Confirm the exact BK-FLT-* or BK-HTL-* booking reference with the traveler. "
                "Do not retry with the same missing booking_id."
            ),
            suggested_alternatives=active_ids[:5],
        )
    except BookingAlreadyCancelledError:
        return _domain_error_response(
            error_code="RESERVATION_ALREADY_CANCELLED",
            error_message=f"Reservation '{req.booking_id}' has already been cancelled.",
            invalid_fields=["booking_id"],
            recovery_instructions=(
                "Inform the traveler that this booking is already cancelled; no further "
                "cancellation call is required."
            ),
        )

    response = CancelTravelReservationResponse(
        booking_id=cancelled.booking_id,
        reservation_type=cancelled.reservation_type,
        refund_amount_usd=cancelled.refund_amount_usd,
        refundable=cancelled.refundable,
        reason=safe_reason,
        message=(
            f"Cancelled {cancelled.reservation_type} reservation {cancelled.booking_id}. "
            f"Refund amount: ${cancelled.refund_amount_usd:.2f} USD."
        ),
    )
    return response.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Toolset Builders & Registry
# ---------------------------------------------------------------------------


class SchemaFunctionTool(FunctionTool):
    """ADK :class:`FunctionTool` attaching explicit Pydantic JSON schemas to declarations."""

    def __init__(
        self,
        func: Callable[..., Any],
        *,
        require_confirmation: bool | Callable[..., bool] = False,
        parameters_json_schema: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(func=func, require_confirmation=require_confirmation)
        self._explicit_schema = parameters_json_schema

    def _get_declaration(self) -> types.FunctionDeclaration | None:
        declaration = super()._get_declaration()
        if declaration is None:
            return None
        schema = (
            self._explicit_schema
            if self._explicit_schema is not None
            else TOOL_JSON_SCHEMAS.get(self.name)
        )
        if schema is not None:
            declaration.parameters = None
            declaration.parameters_json_schema = copy.deepcopy(schema)
        return declaration


ALL_TOOLS: tuple[Callable[..., Any], ...] = (
    search_flights,
    search_hotels,
    check_travel_advisory,
    estimate_trip_budget,
    recall_traveler_preferences,
    save_traveler_preference,
    book_flight_reservation,
    book_hotel_reservation,
    cancel_travel_reservation,
)


def build_coordinator_tools() -> list[FunctionTool]:
    """Return ADK :class:`FunctionTool` list for the root coordinator agent."""
    return [
        SchemaFunctionTool(func=recall_traveler_preferences),
        SchemaFunctionTool(func=save_traveler_preference),
        SchemaFunctionTool(func=estimate_trip_budget),
    ]


def build_flight_research_tools() -> list[FunctionTool]:
    """Return ADK :class:`FunctionTool` list for the flight researcher sub-agent."""
    return [SchemaFunctionTool(func=search_flights)]


def build_hotel_research_tools() -> list[FunctionTool]:
    """Return ADK :class:`FunctionTool` list for the hotel researcher sub-agent."""
    return [SchemaFunctionTool(func=search_hotels)]


def build_advisory_research_tools() -> list[FunctionTool]:
    """Return ADK :class:`FunctionTool` list for the travel advisory sub-agent."""
    return [SchemaFunctionTool(func=check_travel_advisory)]


def build_booking_tools(
    *,
    hotel_confirmation_threshold_usd: float | None = None,
) -> list[FunctionTool]:
    """Return HITL-hardened booking :class:`FunctionTool` instances for ``booking_executor``.

    - :func:`book_flight_reservation` keeps ``require_confirmation=False`` because it
      invokes programmatic ``tool_context.request_confirmation(...)`` internally.
    - :func:`book_hotel_reservation` uses declarative conditional confirmation via
      :func:`requires_hotel_booking_confirmation`.
    - :func:`cancel_travel_reservation` enforces unconditional ``require_confirmation=True``.
    """
    hotel_predicate: Callable[..., bool]
    if hotel_confirmation_threshold_usd is None:
        hotel_predicate = requires_hotel_booking_confirmation
    else:
        custom_threshold = float(hotel_confirmation_threshold_usd)

        def _custom_hotel_confirmation_predicate(
            hotel_id: str,
            check_in_date: str,
            check_out_date: str,
            guests: int = 1,
            traveler_name: str = "Valued Traveler",
            **kwargs: Any,
        ) -> bool:
            return requires_hotel_booking_confirmation(
                hotel_id=hotel_id,
                check_in_date=check_in_date,
                check_out_date=check_out_date,
                guests=guests,
                traveler_name=traveler_name,
                threshold_usd=custom_threshold,
                **kwargs,
            )

        hotel_predicate = _custom_hotel_confirmation_predicate

    return [
        SchemaFunctionTool(func=book_flight_reservation),
        SchemaFunctionTool(
            func=book_hotel_reservation,
            require_confirmation=hotel_predicate,
        ),
        SchemaFunctionTool(
            func=cancel_travel_reservation,
            require_confirmation=True,
        ),
    ]
