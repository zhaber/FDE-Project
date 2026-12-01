"""Explicit Pydantic v2 request, response, error, and structured output schemas.

All nine travel tools validate incoming arguments against these strict schemas
and export explicit JSON Schema definitions via :data:`TOOL_JSON_SCHEMAS`.
Structured synthesis and audit sub-agents use :class:`TravelItinerary` and
:class:`PolicyAuditReport` as ADK ``output_schema`` contracts.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CabinClass = Literal["economy", "premium_economy", "business", "first"]

_IATA_PATTERN = re.compile(r"^[A-Z]{3}$")
_ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CATEGORY_PATTERN = re.compile(r"^[a-z0-9_]+$")


def _validate_iata_code(value: str) -> str:
    """Validate and normalize a 3-letter uppercase IATA airport or city code."""
    normalized = value.strip().upper()
    if not _IATA_PATTERN.match(normalized):
        raise ValueError(
            f"Expected a 3-letter uppercase IATA code (e.g., SFO, HND, CDG), got {value!r}."
        )
    return normalized


def _validate_iso_date(value: str) -> str:
    """Validate a strict ISO-8601 calendar date string (``YYYY-MM-DD``)."""
    cleaned = value.strip()
    if not _ISO_DATE_PATTERN.match(cleaned):
        raise ValueError(f"Expected ISO-8601 date in YYYY-MM-DD format, got {value!r}.")
    try:
        parsed = date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid calendar date {value!r}: {exc}") from exc
    return parsed.isoformat()


def _validate_non_empty_text(value: str) -> str:
    """Strip surrounding whitespace and reject blank strings."""
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Value must not be empty or whitespace-only.")
    return cleaned


def _normalize_identifier(value: str) -> str:
    """Strip and uppercase catalog or booking identifiers (FL-*, HT-*, BK-*)."""
    cleaned = value.strip().upper()
    if not cleaned:
        raise ValueError("Identifier must not be empty.")
    return cleaned


def _normalize_category(value: str) -> str:
    """Normalize a traveler preference category key to snake_case."""
    normalized = value.strip().lower().replace("-", "_").replace(" ", "_")
    if not normalized or not _CATEGORY_PATTERN.match(normalized):
        raise ValueError(
            "Preference category must contain only letters, digits, or underscores "
            f"(e.g., 'seat', 'cabin', 'dietary'), got {value!r}."
        )
    return normalized


class ToolErrorResponse(BaseModel):
    """Standardized guided-error response returned by every tool on invalid input or failure."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = "error"
    error_code: str = Field(
        min_length=1,
        description="Machine-readable error code categorizing the failure.",
    )
    error_message: str = Field(
        min_length=1,
        description="Clear, traveler-safe explanation of why the tool call could not succeed.",
    )
    invalid_fields: list[str] = Field(
        default_factory=list,
        description="Names of request parameters that failed validation or lookup.",
    )
    recovery_instructions: str = Field(
        min_length=1,
        description="Actionable instructions explaining how the agent or caller can recover.",
    )
    suggested_alternatives: list[str] = Field(
        default_factory=list,
        description="Valid sample values, catalog IDs, or fallback options to try next.",
    )


# ---------------------------------------------------------------------------
# 1. search_flights
# ---------------------------------------------------------------------------


class SearchFlightsRequest(BaseModel):
    """Input schema for ``search_flights``."""

    model_config = ConfigDict(extra="forbid")

    origin: str = Field(
        description="3-letter uppercase IATA departure airport or city code (e.g., 'SFO').",
    )
    destination: str = Field(
        description="3-letter uppercase IATA arrival airport or city code (e.g., 'HND', 'TYO').",
    )
    departure_date: str = Field(
        description="Outbound departure date in strict ISO-8601 YYYY-MM-DD format.",
    )
    return_date: str | None = Field(
        default=None,
        description="Optional return date in ISO-8601 YYYY-MM-DD format (must be >= departure).",
    )
    cabin_class: CabinClass = Field(
        default="economy",
        description="Preferred cabin class: economy, premium_economy, business, or first.",
    )
    max_price_usd: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional maximum per-passenger fare ceiling in USD.",
    )
    passengers: int = Field(
        default=1,
        ge=1,
        le=9,
        description="Number of travelers (1 to 9).",
    )

    @field_validator("origin", "destination")
    @classmethod
    def _check_iata(cls, value: str) -> str:
        return _validate_iata_code(value)

    @field_validator("departure_date")
    @classmethod
    def _check_departure_date(cls, value: str) -> str:
        return _validate_iso_date(value)

    @field_validator("return_date")
    @classmethod
    def _check_return_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_iso_date(value)

    @model_validator(mode="after")
    def _check_route_and_dates(self) -> SearchFlightsRequest:
        if self.origin == self.destination:
            raise ValueError("Origin and destination IATA codes must differ.")
        if self.return_date is not None and date.fromisoformat(
            self.return_date
        ) < date.fromisoformat(self.departure_date):
            raise ValueError(
                f"return_date ({self.return_date}) cannot be earlier than "
                f"departure_date ({self.departure_date})."
            )
        return self


class FlightOption(BaseModel):
    """A single grounded synthetic flight returned by ``search_flights``."""

    model_config = ConfigDict(extra="forbid")

    flight_id: str = Field(pattern=r"^FL-[A-Z]{3}-\d{3,4}$")
    airline: str = Field(min_length=1)
    flight_number: str = Field(min_length=2)
    origin: str = Field(pattern=r"^[A-Z]{3}$")
    destination: str = Field(pattern=r"^[A-Z]{3}$")
    departure_date: str
    departure_time: str
    arrival_time: str
    duration_minutes: int = Field(gt=0)
    stops: int = Field(ge=0)
    cabin_class: CabinClass
    price_usd: float = Field(gt=0.0)
    total_price_usd: float = Field(gt=0.0)
    refundable: bool
    seats_available: int = Field(ge=0)


class SearchFlightsResponse(BaseModel):
    """Structured output returned by ``search_flights``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    origin: str
    destination: str
    departure_date: str
    return_date: str | None = None
    passengers: int = Field(ge=1)
    flights: list[FlightOption] = Field(default_factory=list)
    total_results: int = Field(ge=0)
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 2. search_hotels
# ---------------------------------------------------------------------------


class SearchHotelsRequest(BaseModel):
    """Input schema for ``search_hotels``."""

    model_config = ConfigDict(extra="forbid")

    city: str = Field(
        min_length=2,
        max_length=100,
        description=(
            "Destination city name or airport/city code (e.g., 'Tokyo', 'Paris', 'London')."
        ),
    )
    check_in_date: str = Field(
        description="Hotel check-in date in strict ISO-8601 YYYY-MM-DD format.",
    )
    check_out_date: str = Field(
        description="Hotel check-out date in ISO-8601 YYYY-MM-DD format (strictly after check-in).",
    )
    guests: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Number of hotel guests (1 to 10).",
    )
    max_nightly_rate_usd: float | None = Field(
        default=None,
        gt=0.0,
        description="Optional maximum nightly room rate in USD.",
    )
    refundable_only: bool = Field(
        default=False,
        description="When true, return only hotels offering free cancellation / refundable rates.",
    )

    @field_validator("city")
    @classmethod
    def _check_city(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    @field_validator("check_in_date", "check_out_date")
    @classmethod
    def _check_dates(cls, value: str) -> str:
        return _validate_iso_date(value)

    @model_validator(mode="after")
    def _check_stay_length(self) -> SearchHotelsRequest:
        if date.fromisoformat(self.check_out_date) <= date.fromisoformat(self.check_in_date):
            raise ValueError(
                f"check_out_date ({self.check_out_date}) must be strictly after "
                f"check_in_date ({self.check_in_date})."
            )
        return self


class HotelOption(BaseModel):
    """A single grounded synthetic hotel returned by ``search_hotels``."""

    model_config = ConfigDict(extra="forbid")

    hotel_id: str = Field(pattern=r"^HT-[A-Z]{3}-\d{3,4}$")
    name: str = Field(min_length=1)
    city: str = Field(min_length=1)
    neighborhood: str = Field(min_length=1)
    star_rating: int = Field(ge=1, le=5)
    rating: float = Field(ge=0.0, le=5.0)
    nightly_rate_usd: float = Field(gt=0.0)
    nights: int = Field(ge=1)
    total_price_usd: float = Field(gt=0.0)
    refundable: bool
    cancellation_policy: str
    amenities: list[str] = Field(default_factory=list)
    confirmation_required: bool


class SearchHotelsResponse(BaseModel):
    """Structured output returned by ``search_hotels``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    city: str
    check_in_date: str
    check_out_date: str
    nights: int = Field(ge=1)
    guests: int = Field(ge=1)
    hotels: list[HotelOption] = Field(default_factory=list)
    total_results: int = Field(ge=0)
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 3. check_travel_advisory
# ---------------------------------------------------------------------------


class CheckTravelAdvisoryRequest(BaseModel):
    """Input schema for ``check_travel_advisory``."""

    model_config = ConfigDict(extra="forbid")

    destination: str = Field(
        min_length=2,
        max_length=100,
        description="Destination city, country name, ISO country code, or IATA code.",
    )

    @field_validator("destination")
    @classmethod
    def _check_destination(cls, value: str) -> str:
        return _validate_non_empty_text(value)


class CheckTravelAdvisoryResponse(BaseModel):
    """Structured output returned by ``check_travel_advisory``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    destination: str
    country_code: str = Field(pattern=r"^[A-Z]{2}$")
    advisory_level: int = Field(ge=1, le=4)
    advisory_label: str = Field(min_length=1)
    is_restricted: bool
    visa_requirements: str
    health_notices: list[str] = Field(default_factory=list)
    precautions: list[str] = Field(default_factory=list)
    last_updated: str


# ---------------------------------------------------------------------------
# 4. estimate_trip_budget
# ---------------------------------------------------------------------------


class EstimateTripBudgetRequest(BaseModel):
    """Input schema for ``estimate_trip_budget``."""

    model_config = ConfigDict(extra="forbid")

    flight_price_usd: float = Field(
        ge=0.0,
        description="Per-traveler airfare in USD.",
    )
    hotel_nightly_rate_usd: float = Field(
        ge=0.0,
        description="Nightly lodging rate in USD.",
    )
    nights: int = Field(
        ge=1,
        le=90,
        description="Total number of hotel nights (1 to 90).",
    )
    travelers: int = Field(
        default=1,
        ge=1,
        le=12,
        description="Number of travelers (1 to 12).",
    )
    daily_incidentals_usd: float = Field(
        default=120.0,
        ge=0.0,
        description="Estimated daily meals and local transport per traveler in USD.",
    )
    budget_limit_usd: float = Field(
        default=15000.0,
        gt=0.0,
        description="Trip budget ceiling in USD used to check compliance.",
    )


class EstimateTripBudgetResponse(BaseModel):
    """Structured output returned by ``estimate_trip_budget``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    flight_total_usd: float = Field(ge=0.0)
    hotel_total_usd: float = Field(ge=0.0)
    incidentals_total_usd: float = Field(ge=0.0)
    estimated_taxes_and_fees_usd: float = Field(ge=0.0)
    total_estimated_cost_usd: float = Field(ge=0.0)
    per_traveler_cost_usd: float = Field(ge=0.0)
    budget_limit_usd: float = Field(gt=0.0)
    within_budget: bool
    remaining_budget_usd: float
    currency: Literal["USD"] = "USD"


# ---------------------------------------------------------------------------
# 5. recall_traveler_preferences
# ---------------------------------------------------------------------------


class RecallTravelerPreferencesRequest(BaseModel):
    """Input schema for ``recall_traveler_preferences``."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        default="",
        max_length=200,
        description="Optional natural-language search query for long-term traveler memory.",
    )
    category: str | None = Field(
        default=None,
        max_length=64,
        description="Optional preference category filter (e.g., 'seat', 'cabin', 'dietary').",
    )

    @field_validator("query")
    @classmethod
    def _clean_query(cls, value: str) -> str:
        return value.strip()

    @field_validator("category")
    @classmethod
    def _clean_category(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _normalize_category(value)


class RecallTravelerPreferencesResponse(BaseModel):
    """Structured output returned by ``recall_traveler_preferences``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    state_preferences: dict[str, str] = Field(default_factory=dict)
    memory_matches: list[str] = Field(default_factory=list)
    memory_service_available: bool
    summary: str


# ---------------------------------------------------------------------------
# 6. save_traveler_preference
# ---------------------------------------------------------------------------


class SaveTravelerPreferenceRequest(BaseModel):
    """Input schema for ``save_traveler_preference``."""

    model_config = ConfigDict(extra="forbid")

    category: str = Field(
        min_length=1,
        max_length=64,
        description="Preference category key (e.g., 'seat', 'cabin', 'hotel_tier', 'dietary').",
    )
    value: str = Field(
        min_length=1,
        max_length=500,
        description="Preference value to persist (PII is automatically scrubbed before saving).",
    )

    @field_validator("category")
    @classmethod
    def _check_category(cls, value: str) -> str:
        return _normalize_category(value)

    @field_validator("value")
    @classmethod
    def _check_value(cls, value: str) -> str:
        return _validate_non_empty_text(value)


class SaveTravelerPreferenceResponse(BaseModel):
    """Structured output returned by ``save_traveler_preference``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    category: str
    saved_value: str
    pii_redacted: bool
    all_preferences: dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# 7. book_flight_reservation & FlightApprovalSummary
# ---------------------------------------------------------------------------


class BookFlightReservationRequest(BaseModel):
    """Input schema for ``book_flight_reservation``."""

    model_config = ConfigDict(extra="forbid")

    flight_id: str = Field(
        min_length=3,
        max_length=32,
        description="Grounded flight identifier returned by search_flights (e.g., 'FL-TYO-101').",
    )
    traveler_name: str = Field(
        min_length=2,
        max_length=120,
        description="Primary traveler's display name for the reservation.",
    )
    departure_date: str = Field(
        description="Departure date in strict ISO-8601 YYYY-MM-DD format.",
    )
    passengers: int = Field(
        default=1,
        ge=1,
        le=9,
        description="Number of seats to reserve (1 to 9).",
    )
    seat_preference: str = Field(
        default="window",
        min_length=1,
        max_length=32,
        description="Preferred seat placement (e.g., 'window', 'aisle', 'extra_legroom').",
    )

    @field_validator("flight_id")
    @classmethod
    def _check_flight_id(cls, value: str) -> str:
        return _normalize_identifier(value)

    @field_validator("traveler_name", "seat_preference")
    @classmethod
    def _check_text(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    @field_validator("departure_date")
    @classmethod
    def _check_departure_date(cls, value: str) -> str:
        return _validate_iso_date(value)


class FlightApprovalSummary(BaseModel):
    """Structured confirmation payload passed to ``tool_context.request_confirmation``."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["book_flight_reservation"] = "book_flight_reservation"
    flight_id: str = Field(min_length=3)
    airline: str = Field(min_length=1)
    flight_number: str = Field(min_length=2)
    origin: str
    destination: str
    departure_date: str
    cabin_class: CabinClass
    passengers: int = Field(ge=1, le=9)
    seat_preference: str = Field(min_length=1)
    traveler_name: str = Field(min_length=2)
    unit_price_usd: float = Field(gt=0.0)
    total_price_usd: float = Field(gt=0.0)
    refundable: bool
    summary_text: str = Field(min_length=1)

    @field_validator("origin", "destination")
    @classmethod
    def _check_iata(cls, value: str) -> str:
        return _validate_iata_code(value)

    @field_validator("departure_date")
    @classmethod
    def _check_departure_date(cls, value: str) -> str:
        return _validate_iso_date(value)


class BookFlightReservationResponse(BaseModel):
    """Structured output returned by ``book_flight_reservation``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["CONFIRMED", "PENDING_CONFIRMATION", "CANCELLED_BY_USER"]
    booking_id: str | None = None
    flight_id: str
    airline: str
    origin: str
    destination: str
    departure_date: str
    passengers: int = Field(ge=1)
    seat_preference: str
    traveler_name: str
    total_price_usd: float = Field(gt=0.0)
    refundable: bool
    approval_summary: FlightApprovalSummary | None = None
    message: str


# ---------------------------------------------------------------------------
# 8. book_hotel_reservation
# ---------------------------------------------------------------------------


class BookHotelReservationRequest(BaseModel):
    """Input schema for ``book_hotel_reservation``."""

    model_config = ConfigDict(extra="forbid")

    hotel_id: str = Field(
        min_length=3,
        max_length=32,
        description="Grounded hotel identifier returned by search_hotels (e.g., 'HT-TYO-201').",
    )
    check_in_date: str = Field(
        description="Check-in date in strict ISO-8601 YYYY-MM-DD format.",
    )
    check_out_date: str = Field(
        description="Check-out date in ISO-8601 YYYY-MM-DD format (strictly after check-in).",
    )
    guests: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Number of guests (1 to 10).",
    )
    traveler_name: str = Field(
        default="Valued Traveler",
        min_length=2,
        max_length=120,
        description="Primary guest name for the hotel reservation.",
    )

    @field_validator("hotel_id")
    @classmethod
    def _check_hotel_id(cls, value: str) -> str:
        return _normalize_identifier(value)

    @field_validator("traveler_name")
    @classmethod
    def _check_traveler_name(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    @field_validator("check_in_date", "check_out_date")
    @classmethod
    def _check_dates(cls, value: str) -> str:
        return _validate_iso_date(value)

    @model_validator(mode="after")
    def _check_stay_length(self) -> BookHotelReservationRequest:
        if date.fromisoformat(self.check_out_date) <= date.fromisoformat(self.check_in_date):
            raise ValueError(
                f"check_out_date ({self.check_out_date}) must be strictly after "
                f"check_in_date ({self.check_in_date})."
            )
        return self


class BookHotelReservationResponse(BaseModel):
    """Structured output returned by ``book_hotel_reservation``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["CONFIRMED"] = "CONFIRMED"
    booking_id: str
    hotel_id: str
    hotel_name: str
    city: str
    check_in_date: str
    check_out_date: str
    nights: int = Field(ge=1)
    guests: int = Field(ge=1)
    traveler_name: str
    nightly_rate_usd: float = Field(gt=0.0)
    total_price_usd: float = Field(gt=0.0)
    refundable: bool
    confirmation_was_required: bool
    message: str


# ---------------------------------------------------------------------------
# 9. cancel_travel_reservation
# ---------------------------------------------------------------------------


class CancelTravelReservationRequest(BaseModel):
    """Input schema for ``cancel_travel_reservation``."""

    model_config = ConfigDict(extra="forbid")

    booking_id: str = Field(
        min_length=3,
        max_length=32,
        description="Existing booking reference to cancel (e.g., 'BK-FLT-1001' or 'BK-HTL-2001').",
    )
    reason: str = Field(
        default="Traveler requested cancellation",
        min_length=1,
        max_length=300,
        description="Short traveler-provided cancellation reason.",
    )

    @field_validator("booking_id")
    @classmethod
    def _check_booking_id(cls, value: str) -> str:
        return _normalize_identifier(value)

    @field_validator("reason")
    @classmethod
    def _check_reason(cls, value: str) -> str:
        return _validate_non_empty_text(value)


class CancelTravelReservationResponse(BaseModel):
    """Structured output returned by ``cancel_travel_reservation``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["CANCELLED"] = "CANCELLED"
    booking_id: str
    reservation_type: Literal["flight", "hotel"]
    refund_amount_usd: float = Field(ge=0.0)
    refundable: bool
    reason: str
    message: str


# ---------------------------------------------------------------------------
# Structured Output Schemas for Pure Synthesis & Audit LlmAgents
# ---------------------------------------------------------------------------


class ItineraryDay(BaseModel):
    """Single day entry inside a synthesized :class:`TravelItinerary`."""

    model_config = ConfigDict(extra="forbid")

    day_number: int = Field(ge=1)
    date: str
    title: str = Field(min_length=1)
    activities: list[str] = Field(min_length=1)
    estimated_daily_cost_usd: float = Field(ge=0.0)

    @field_validator("date")
    @classmethod
    def _check_date(cls, value: str) -> str:
        return _validate_iso_date(value)


class CostBreakdown(BaseModel):
    """Itemized USD cost breakdown for a :class:`TravelItinerary`."""

    model_config = ConfigDict(extra="forbid")

    flight_usd: float = Field(ge=0.0)
    hotel_usd: float = Field(ge=0.0)
    incidentals_usd: float = Field(ge=0.0)
    taxes_and_fees_usd: float = Field(default=0.0, ge=0.0)


class TravelItinerary(BaseModel):
    """Structured output schema for the ``itinerary_planner`` sub-agent."""

    model_config = ConfigDict(extra="forbid")

    trip_title: str = Field(min_length=1)
    origin: str
    destination: str = Field(min_length=2)
    departure_date: str
    return_date: str
    selected_flight_id: str | None = None
    selected_hotel_id: str | None = None
    days: list[ItineraryDay] = Field(default_factory=list)
    cost_breakdown: CostBreakdown
    total_estimated_cost_usd: float = Field(ge=0.0)
    advisory_notes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    @field_validator("origin")
    @classmethod
    def _check_origin(cls, value: str) -> str:
        return _validate_iata_code(value)

    @field_validator("departure_date", "return_date")
    @classmethod
    def _check_dates(cls, value: str) -> str:
        return _validate_iso_date(value)

    @model_validator(mode="after")
    def _check_date_order(self) -> TravelItinerary:
        if date.fromisoformat(self.return_date) < date.fromisoformat(self.departure_date):
            raise ValueError(
                f"return_date ({self.return_date}) cannot precede "
                f"departure_date ({self.departure_date})."
            )
        return self


class PolicyAuditReport(BaseModel):
    """Structured output schema for the ``policy_budget_auditor`` sub-agent."""

    model_config = ConfigDict(extra="forbid")

    compliant: bool
    budget_within_limit: bool
    restricted_destination_detected: bool
    total_audited_cost_usd: float = Field(ge=0.0)
    # Use ge=0.0 instead of gt=0.0 so Vertex AI OpenAPI 3.0 response_schema
    # serialization does not emit unsupported `exclusiveMinimum`; positivity is
    # strictly enforced at runtime by `_check_budget_limit_positive`.
    budget_limit_usd: float = Field(default=15000.0, ge=0.0)
    policy_violations: list[str] = Field(default_factory=list)
    required_confirmations: list[str] = Field(default_factory=list)
    remediation_steps: list[str] = Field(default_factory=list)
    audit_summary: str = Field(min_length=1)

    @field_validator("budget_limit_usd")
    @classmethod
    def _check_budget_limit_positive(cls, value: float) -> float:
        if value <= 0.0:
            raise ValueError(f"budget_limit_usd must be strictly positive, got {value}.")
        return value

    @model_validator(mode="after")
    def _check_compliance_consistency(self) -> PolicyAuditReport:
        if self.compliant and (
            not self.budget_within_limit
            or self.restricted_destination_detected
            or len(self.policy_violations) > 0
        ):
            raise ValueError(
                "PolicyAuditReport cannot have compliant=True when budget_within_limit is False, "
                "restricted_destination_detected is True, or policy_violations is non-empty."
            )
        return self


def _export_tool_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Generate a JSON Schema dict guaranteed to carry ``properties`` and ``required``."""
    schema = model_cls.model_json_schema()
    schema.setdefault("required", [])
    return schema


TOOL_JSON_SCHEMAS: dict[str, dict[str, Any]] = {
    "search_flights": _export_tool_schema(SearchFlightsRequest),
    "search_hotels": _export_tool_schema(SearchHotelsRequest),
    "check_travel_advisory": _export_tool_schema(CheckTravelAdvisoryRequest),
    "estimate_trip_budget": _export_tool_schema(EstimateTripBudgetRequest),
    "recall_traveler_preferences": _export_tool_schema(RecallTravelerPreferencesRequest),
    "save_traveler_preference": _export_tool_schema(SaveTravelerPreferenceRequest),
    "book_flight_reservation": _export_tool_schema(BookFlightReservationRequest),
    "book_hotel_reservation": _export_tool_schema(BookHotelReservationRequest),
    "cancel_travel_reservation": _export_tool_schema(CancelTravelReservationRequest),
}
