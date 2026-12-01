"""Tests for Pydantic v2 tool/output schemas, synthetic catalog, and travel tools."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from voyager_concierge.tools.schemas import (
    TOOL_JSON_SCHEMAS,
    BookFlightReservationRequest,
    BookHotelReservationRequest,
    CancelTravelReservationRequest,
    CheckTravelAdvisoryRequest,
    CostBreakdown,
    EstimateTripBudgetRequest,
    FlightApprovalSummary,
    ItineraryDay,
    PolicyAuditReport,
    RecallTravelerPreferencesRequest,
    SaveTravelerPreferenceRequest,
    SearchFlightsRequest,
    SearchHotelsRequest,
    ToolErrorResponse,
    TravelItinerary,
)

EXPECTED_TOOL_NAMES: tuple[str, ...] = (
    "search_flights",
    "search_hotels",
    "check_travel_advisory",
    "estimate_trip_budget",
    "recall_traveler_preferences",
    "save_traveler_preference",
    "book_flight_reservation",
    "book_hotel_reservation",
    "cancel_travel_reservation",
)


class TestToolAndOutputSchemas:
    """Verify explicit JSON schemas, error model, and structured output models."""

    def test_tool_json_schemas_exports_all_nine_tools(self) -> None:
        assert set(TOOL_JSON_SCHEMAS.keys()) == set(EXPECTED_TOOL_NAMES)
        for tool_name in EXPECTED_TOOL_NAMES:
            schema = TOOL_JSON_SCHEMAS[tool_name]
            assert isinstance(schema, dict)
            assert schema.get("type") == "object"
            assert isinstance(schema.get("properties"), dict)
            assert len(schema["properties"]) > 0
            assert "required" in schema
            assert isinstance(schema["required"], list)

        assert set(TOOL_JSON_SCHEMAS["search_flights"]["required"]) >= {
            "origin",
            "destination",
            "departure_date",
        }
        assert set(TOOL_JSON_SCHEMAS["search_hotels"]["required"]) >= {
            "city",
            "check_in_date",
            "check_out_date",
        }
        assert set(TOOL_JSON_SCHEMAS["book_flight_reservation"]["required"]) >= {
            "flight_id",
            "traveler_name",
            "departure_date",
        }
        assert set(TOOL_JSON_SCHEMAS["book_hotel_reservation"]["required"]) >= {
            "hotel_id",
            "check_in_date",
            "check_out_date",
        }
        assert set(TOOL_JSON_SCHEMAS["cancel_travel_reservation"]["required"]) >= {"booking_id"}

    def test_tool_error_response_contract(self) -> None:
        error = ToolErrorResponse(
            error_code="INVALID_IATA_CODE",
            error_message="Origin airport code 'SF' must be a 3-letter IATA code.",
            invalid_fields=["origin"],
            recovery_instructions=(
                "Provide a valid 3-letter uppercase IATA code such as SFO or LAX."
            ),
            suggested_alternatives=["SFO", "LAX", "JFK"],
        )
        dumped = error.model_dump(mode="json")
        assert dumped["status"] == "error"
        assert dumped["error_code"] == "INVALID_IATA_CODE"
        assert dumped["invalid_fields"] == ["origin"]
        assert "SFO" in dumped["recovery_instructions"]
        assert dumped["suggested_alternatives"] == ["SFO", "LAX", "JFK"]

        with pytest.raises(ValidationError):
            ToolErrorResponse(
                status="ok",  # type: ignore[arg-type]
                error_code="BAD",
                error_message="msg",
                recovery_instructions="fix",
            )

    def test_request_schemas_validate_and_reject_malformed_inputs(self) -> None:
        valid_flight = SearchFlightsRequest(
            origin="sfo",
            destination="hnd",
            departure_date="2026-07-10",
            return_date="2026-07-17",
            cabin_class="economy",
            max_price_usd=1500.0,
            passengers=2,
        )
        assert valid_flight.origin == "SFO"
        assert valid_flight.destination == "HND"

        # Invalid IATA codes
        with pytest.raises(ValidationError):
            SearchFlightsRequest(origin="SF", destination="HND", departure_date="2026-07-10")
        with pytest.raises(ValidationError):
            SearchFlightsRequest(origin="SFO", destination="123", departure_date="2026-07-10")

        # Return date before departure date
        with pytest.raises(ValidationError):
            SearchFlightsRequest(
                origin="SFO",
                destination="HND",
                departure_date="2026-07-10",
                return_date="2026-07-05",
            )

        # Negative price
        with pytest.raises(ValidationError):
            SearchFlightsRequest(
                origin="SFO",
                destination="HND",
                departure_date="2026-07-10",
                max_price_usd=-100.0,
            )

        # Hotel check-out must be strictly after check-in
        with pytest.raises(ValidationError):
            SearchHotelsRequest(
                city="Tokyo",
                check_in_date="2026-07-10",
                check_out_date="2026-07-10",
            )

        # Estimate budget rejects negative prices and zero nights
        with pytest.raises(ValidationError):
            EstimateTripBudgetRequest(
                flight_price_usd=-50.0,
                hotel_nightly_rate_usd=150.0,
                nights=3,
            )
        with pytest.raises(ValidationError):
            EstimateTripBudgetRequest(
                flight_price_usd=800.0,
                hotel_nightly_rate_usd=150.0,
                nights=0,
            )

        # Remaining request models validate cleanly
        assert CheckTravelAdvisoryRequest(destination="Tokyo").destination == "Tokyo"
        assert RecallTravelerPreferencesRequest(query="seat").query == "seat"
        assert SaveTravelerPreferenceRequest(category="Seat", value="window").category == "seat"
        assert (
            BookFlightReservationRequest(
                flight_id="fl-tyo-101",
                traveler_name="Alex Rivera",
                departure_date="2026-07-10",
            ).flight_id
            == "FL-TYO-101"
        )
        assert (
            BookHotelReservationRequest(
                hotel_id="ht-tyo-201",
                check_in_date="2026-07-10",
                check_out_date="2026-07-11",
            ).hotel_id
            == "HT-TYO-201"
        )
        assert CancelTravelReservationRequest(booking_id="bk-flt-1001").booking_id == "BK-FLT-1001"

    def test_flight_approval_summary_validation(self) -> None:
        summary = FlightApprovalSummary(
            flight_id="FL-TYO-101",
            airline="Pacific Sky Air",
            flight_number="PS101",
            origin="SFO",
            destination="HND",
            departure_date="2026-07-10",
            cabin_class="economy",
            passengers=2,
            seat_preference="window",
            traveler_name="Alex Rivera",
            unit_price_usd=890.0,
            total_price_usd=1780.0,
            refundable=True,
            summary_text="Book FL-TYO-101 SFO->HND for 2 passengers ($1,780.00 USD).",
        )
        assert summary.action == "book_flight_reservation"
        assert summary.total_price_usd == 1780.0

        with pytest.raises(ValidationError):
            FlightApprovalSummary(
                flight_id="FL-TYO-101",
                airline="Pacific Sky Air",
                flight_number="PS101",
                origin="INVALID",
                destination="HND",
                departure_date="2026-07-10",
                cabin_class="economy",
                passengers=1,
                seat_preference="window",
                traveler_name="Alex Rivera",
                unit_price_usd=-890.0,
                total_price_usd=-890.0,
                refundable=True,
                summary_text="Invalid negative fare.",
            )

    def test_travel_itinerary_validation(self) -> None:
        itinerary = TravelItinerary(
            trip_title="Tokyo Summer Getaway",
            origin="sfo",
            destination="Tokyo",
            departure_date="2026-07-10",
            return_date="2026-07-13",
            selected_flight_id="FL-TYO-101",
            selected_hotel_id="HT-TYO-201",
            days=[
                ItineraryDay(
                    day_number=1,
                    date="2026-07-10",
                    title="Arrival in Tokyo",
                    activities=["Arrive at HND", "Check in at Shinjuku Pocket Inn"],
                    estimated_daily_cost_usd=120.0,
                )
            ],
            cost_breakdown=CostBreakdown(
                flight_usd=890.0,
                hotel_usd=435.0,
                incidentals_usd=360.0,
                taxes_and_fees_usd=159.0,
            ),
            total_estimated_cost_usd=1844.0,
            advisory_notes=["Level 1: Exercise Normal Precautions."],
        )
        assert itinerary.origin == "SFO"
        assert itinerary.total_estimated_cost_usd == 1844.0

        # Reject return_date before departure_date
        with pytest.raises(ValidationError):
            TravelItinerary(
                trip_title="Broken Dates",
                origin="SFO",
                destination="Tokyo",
                departure_date="2026-07-10",
                return_date="2026-07-08",
                cost_breakdown=CostBreakdown(
                    flight_usd=800.0, hotel_usd=200.0, incidentals_usd=100.0
                ),
                total_estimated_cost_usd=1100.0,
            )

        # Reject negative prices
        with pytest.raises(ValidationError):
            TravelItinerary(
                trip_title="Negative Cost",
                origin="SFO",
                destination="Tokyo",
                departure_date="2026-07-10",
                return_date="2026-07-12",
                cost_breakdown=CostBreakdown(
                    flight_usd=-10.0, hotel_usd=200.0, incidentals_usd=100.0
                ),
                total_estimated_cost_usd=290.0,
            )

    def test_policy_audit_report_validation(self) -> None:
        compliant_report = PolicyAuditReport(
            compliant=True,
            budget_within_limit=True,
            restricted_destination_detected=False,
            total_audited_cost_usd=1844.0,
            budget_limit_usd=15000.0,
            policy_violations=[],
            required_confirmations=["Flight booking FL-TYO-101 requires traveler confirmation."],
            remediation_steps=[],
            audit_summary="Itinerary complies with budget and destination policies.",
        )
        assert compliant_report.compliant is True

        non_compliant_report = PolicyAuditReport(
            compliant=False,
            budget_within_limit=True,
            restricted_destination_detected=True,
            total_audited_cost_usd=1200.0,
            policy_violations=["Destination KP (Pyongyang) is restricted by compliance policy."],
            required_confirmations=[],
            remediation_steps=["Select an eligible non-restricted destination."],
            audit_summary="Blocked due to restricted destination.",
        )
        assert non_compliant_report.compliant is False

        # Contradictory compliant=True when policy_violations or restricted destination exists
        with pytest.raises(ValidationError):
            PolicyAuditReport(
                compliant=True,
                budget_within_limit=True,
                restricted_destination_detected=True,
                total_audited_cost_usd=1200.0,
                policy_violations=["Restricted destination"],
                audit_summary="Contradictory report.",
            )

        # Negative audited cost rejected
        with pytest.raises(ValidationError):
            PolicyAuditReport(
                compliant=True,
                budget_within_limit=True,
                restricted_destination_detected=False,
                total_audited_cost_usd=-100.0,
                audit_summary="Negative cost.",
            )


class TestSyntheticCatalogAndLedger:
    """Verify deterministic catalog datasets, budget math, and thread-safe ledger."""

    def test_deterministic_flight_lookup_and_city_group_aliasing(self) -> None:
        from voyager_concierge.tools.catalog import (
            find_flights,
            get_flight_by_id,
        )

        # SFO -> TYO expands to HND and NRT deterministically
        tokyo_flights = find_flights(origin="SFO", destination="TYO", cabin_class="economy")
        assert len(tokyo_flights) >= 2
        ids = [flight.flight_id for flight in tokyo_flights]
        assert "FL-TYO-101" in ids
        assert {flight.destination for flight in tokyo_flights} >= {"HND", "NRT"}

        # Direct airport code lookup
        hnd_flights = find_flights(origin="SFO", destination="HND", cabin_class="economy")
        assert all(flight.destination == "HND" for flight in hnd_flights)
        assert any(flight.flight_id == "FL-TYO-101" for flight in hnd_flights)

        # JFK -> PAR/CDG and LAX -> LON/LHR
        paris_flights = find_flights(origin="JFK", destination="PAR", cabin_class="economy")
        assert len(paris_flights) >= 1
        assert all(flight.destination == "CDG" for flight in paris_flights)

        london_flights = find_flights(origin="LAX", destination="LON", cabin_class="economy")
        assert len(london_flights) >= 1
        assert all(flight.destination == "LHR" for flight in london_flights)

        # Price ceiling filter & ID lookup
        budget_tokyo = find_flights(
            origin="SFO",
            destination="TYO",
            cabin_class="economy",
            max_price_usd=800.0,
        )
        assert len(budget_tokyo) >= 1
        assert all(flight.price_usd <= 800.0 for flight in budget_tokyo)

        record = get_flight_by_id("FL-TYO-101")
        assert record is not None
        assert record.origin == "SFO"
        assert record.destination == "HND"

    def test_deterministic_hotels_cover_budget_refundable_and_confirmation_tiers(self) -> None:
        from voyager_concierge.tools.catalog import find_hotels, get_hotel_by_id

        tokyo_hotels = find_hotels(city="Tokyo")
        assert len(tokyo_hotels) >= 3
        assert any(h.hotel_id == "HT-TYO-201" for h in tokyo_hotels)

        # Budget refundable (< $250/night)
        budget_refundable = [h for h in tokyo_hotels if h.refundable and h.nightly_rate_usd < 250.0]
        assert len(budget_refundable) >= 1

        # Non-refundable option
        non_refundable = [h for h in tokyo_hotels if not h.refundable]
        assert len(non_refundable) >= 1

        # High-value option (>= $250/night)
        high_value = [h for h in tokyo_hotels if h.nightly_rate_usd >= 250.0]
        assert len(high_value) >= 1

        # Filters work deterministically
        filtered = find_hotels(city="Tokyo", max_nightly_rate_usd=200.0, refundable_only=True)
        assert len(filtered) >= 1
        assert all(h.refundable and h.nightly_rate_usd <= 200.0 for h in filtered)

        hotel = get_hotel_by_id("HT-TYO-201")
        assert hotel is not None
        assert hotel.refundable is True
        assert hotel.nightly_rate_usd < 250.0

    def test_travel_advisories_include_restricted_destination(self) -> None:
        from voyager_concierge.tools.catalog import (
            get_travel_advisory,
            is_restricted_destination,
        )

        tokyo_adv = get_travel_advisory("Tokyo")
        assert tokyo_adv is not None
        assert tokyo_adv.country_code == "JP"
        assert tokyo_adv.is_restricted is False
        assert tokyo_adv.advisory_level == 1

        for restricted_query in ("KP", "Pyongyang", "PYONGYANG", "North Korea"):
            adv = get_travel_advisory(restricted_query)
            assert adv is not None
            assert adv.country_code == "KP"
            assert adv.is_restricted is True
            assert adv.advisory_level == 4
            assert is_restricted_destination(restricted_query) is True

        assert is_restricted_destination("Tokyo") is False
        assert get_travel_advisory("Atlantis-Unknown") is None

    def test_budget_breakdown_calculation(self) -> None:
        from voyager_concierge.tools.catalog import calculate_trip_budget

        breakdown = calculate_trip_budget(
            flight_price_usd=890.0,
            hotel_nightly_rate_usd=145.0,
            nights=4,
            travelers=2,
            daily_incidentals_usd=100.0,
            budget_limit_usd=5000.0,
        )
        assert breakdown.flight_total_usd == pytest.approx(1780.0)
        assert breakdown.hotel_total_usd == pytest.approx(580.0)
        assert breakdown.incidentals_total_usd == pytest.approx(800.0)
        assert breakdown.estimated_taxes_and_fees_usd == pytest.approx(round(2360.0 * 0.12, 2))
        expected_total = round(1780.0 + 580.0 + 800.0 + round(2360.0 * 0.12, 2), 2)
        assert breakdown.total_estimated_cost_usd == pytest.approx(expected_total)
        assert breakdown.per_traveler_cost_usd == pytest.approx(round(expected_total / 2, 2))
        assert breakdown.within_budget is True
        assert breakdown.remaining_budget_usd == pytest.approx(round(5000.0 - expected_total, 2))

    def test_booking_ledger_crud_cancellation_reset_and_thread_safety(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        from voyager_concierge.tools.catalog import (
            BookingAlreadyCancelledError,
            BookingNotFoundError,
            get_booking_ledger,
            reset_booking_ledger,
        )

        reset_booking_ledger()
        ledger = get_booking_ledger()
        assert ledger.list_bookings() == []

        flt = ledger.create_flight_booking(
            flight_id="FL-TYO-101",
            traveler_name="Alex Rivera",
            departure_date="2026-07-10",
            passengers=1,
            seat_preference="window",
            total_price_usd=890.0,
            refundable=True,
        )
        assert flt.booking_id.startswith("BK-FLT-")
        assert flt.status == "CONFIRMED"

        htl = ledger.create_hotel_booking(
            hotel_id="HT-TYO-202",
            hotel_name="Shibuya Express Saver",
            city="Tokyo",
            check_in_date="2026-07-10",
            check_out_date="2026-07-11",
            nights=1,
            guests=1,
            traveler_name="Alex Rivera",
            total_price_usd=120.0,
            refundable=False,
        )
        assert htl.booking_id.startswith("BK-HTL-")
        assert len(ledger.list_bookings()) == 2

        # Refundable cancellation refunds full total
        cancelled_flt = ledger.cancel_booking(flt.booking_id, reason="Plans changed")
        assert cancelled_flt.status == "CANCELLED"
        assert cancelled_flt.refund_amount_usd == pytest.approx(890.0)

        # Duplicate cancellation raises BookingAlreadyCancelledError
        with pytest.raises(BookingAlreadyCancelledError):
            ledger.cancel_booking(flt.booking_id, reason="Retry")

        # Non-refundable cancellation refunds 0.0
        cancelled_htl = ledger.cancel_booking(htl.booking_id, reason="Switch hotel")
        assert cancelled_htl.status == "CANCELLED"
        assert cancelled_htl.refund_amount_usd == pytest.approx(0.0)

        # Unknown booking raises BookingNotFoundError
        with pytest.raises(BookingNotFoundError):
            ledger.cancel_booking("BK-FLT-9999", reason="Missing")

        # Thread-safe concurrent creation yields unique IDs
        reset_booking_ledger()

        def _create_one(idx: int) -> str:
            rec = ledger.create_flight_booking(
                flight_id="FL-TYO-101",
                traveler_name=f"Traveler {idx}",
                departure_date="2026-07-10",
                passengers=1,
                seat_preference="aisle",
                total_price_usd=890.0,
                refundable=True,
            )
            return rec.booking_id

        with ThreadPoolExecutor(max_workers=8) as pool:
            created_ids = list(pool.map(_create_one, range(20)))

        assert len(set(created_ids)) == 20
        assert len(ledger.list_bookings()) == 20

        reset_booking_ledger()
        assert ledger.list_bookings() == []


async def _make_tool_context(
    *,
    function_call_id: str = "fc-test-1",
    tool_confirmation: object | None = None,
    with_memory_service: bool = False,
    initial_state: dict[str, object] | None = None,
    seed_memories: list[str] | None = None,
) -> Any:
    """Create a real ADK ToolContext backed by InMemorySessionService."""
    from google.adk.agents import InvocationContext, LlmAgent
    from google.adk.events import Event
    from google.adk.memory import InMemoryMemoryService
    from google.adk.sessions import InMemorySessionService
    from google.adk.tools import ToolContext
    from google.genai import types

    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="voyager_concierge",
        user_id="traveler-1",
        state=dict(initial_state) if initial_state else {},
    )
    memory_service = InMemoryMemoryService() if with_memory_service else None
    if memory_service is not None and seed_memories:
        events = [
            Event(
                author="user",
                content=types.Content(role="user", parts=[types.Part.from_text(text=text)]),
            )
            for text in seed_memories
        ]
        await memory_service.add_events_to_memory(
            app_name="voyager_concierge",
            user_id="traveler-1",
            events=events,
            session_id=session.id,
        )

    agent = LlmAgent(name="test_tool_agent", model="gemini-2.5-flash")
    invocation_context = InvocationContext(
        invocation_id="inv-test-1",
        agent=agent,
        session=session,
        session_service=session_service,
        memory_service=memory_service,
    )
    return ToolContext(
        invocation_context=invocation_context,
        function_call_id=function_call_id,
        tool_confirmation=tool_confirmation,  # type: ignore[arg-type]
    )


class TestTravelToolsAndHitl:
    """Verify 5-section docstrings, guided errors, PII scrubbing, and dual HITL."""

    def test_all_nine_tools_verb_first_names_five_section_docstrings_and_exports(self) -> None:
        from google.adk.tools import FunctionTool

        from voyager_concierge.tools import (
            ALL_TOOLS,
            build_advisory_research_tools,
            build_booking_tools,
            build_coordinator_tools,
            build_flight_research_tools,
            build_hotel_research_tools,
        )

        allowed_verbs = (
            "search_",
            "check_",
            "estimate_",
            "recall_",
            "save_",
            "book_",
            "cancel_",
        )
        required_sections = ("Purpose", "When to Use", "Args", "Returns", "Error Recovery")

        assert len(ALL_TOOLS) == 9
        tool_names = tuple(fn.__name__ for fn in ALL_TOOLS)
        assert set(tool_names) == set(EXPECTED_TOOL_NAMES)

        for fn in ALL_TOOLS:
            assert fn.__name__.startswith(allowed_verbs), (
                f"Tool '{fn.__name__}' must use a verb-first descriptive name."
            )
            doc = fn.__doc__ or ""
            for section in required_sections:
                assert section in doc, (
                    f"Tool '{fn.__name__}' docstring missing required section '{section}'."
                )
            # Confirm clean ADK FunctionDeclaration generation excluding tool_context
            ft = FunctionTool(func=fn)
            decl = ft._get_declaration()
            assert decl is not None
            schema = decl.parameters_json_schema
            assert isinstance(schema, dict)
            assert "tool_context" not in schema.get("properties", {})

        # Verify toolset builders
        assert [t.name for t in build_coordinator_tools()] == [
            "recall_traveler_preferences",
            "save_traveler_preference",
            "estimate_trip_budget",
        ]
        assert [t.name for t in build_flight_research_tools()] == ["search_flights"]
        assert [t.name for t in build_hotel_research_tools()] == ["search_hotels"]
        assert [t.name for t in build_advisory_research_tools()] == ["check_travel_advisory"]
        assert [t.name for t in build_booking_tools()] == [
            "book_flight_reservation",
            "book_hotel_reservation",
            "cancel_travel_reservation",
        ]

    def test_research_and_budget_tools_happy_path(self) -> None:
        from voyager_concierge.tools.travel_tools import (
            check_travel_advisory,
            estimate_trip_budget,
            search_flights,
            search_hotels,
        )

        flights = search_flights(
            origin="sfo",
            destination="tyo",
            departure_date="2026-07-10",
            return_date="2026-07-17",
            cabin_class="economy",
            passengers=2,
        )
        assert flights["status"] == "ok"
        assert flights["total_results"] >= 2
        assert any(f["flight_id"] == "FL-TYO-101" for f in flights["flights"])

        hotels = search_hotels(
            city="Tokyo",
            check_in_date="2026-07-10",
            check_out_date="2026-07-11",
            guests=1,
        )
        assert hotels["status"] == "ok"
        assert hotels["nights"] == 1
        assert hotels["total_results"] >= 3
        pocket_inn = next(h for h in hotels["hotels"] if h["hotel_id"] == "HT-TYO-201")
        assert pocket_inn["confirmation_required"] is False
        grand = next(h for h in hotels["hotels"] if h["hotel_id"] == "HT-TYO-203")
        assert grand["confirmation_required"] is True

        advisory = check_travel_advisory(destination="KP")
        assert advisory["status"] == "ok"
        assert advisory["is_restricted"] is True
        assert advisory["advisory_level"] == 4

        budget = estimate_trip_budget(
            flight_price_usd=890.0,
            hotel_nightly_rate_usd=145.0,
            nights=3,
            travelers=1,
        )
        assert budget["status"] == "ok"
        assert budget["within_budget"] is True
        assert budget["total_estimated_cost_usd"] > 0

    async def test_invalid_inputs_return_guided_error_response_without_raising(self) -> None:
        from voyager_concierge.tools.catalog import reset_booking_ledger
        from voyager_concierge.tools.travel_tools import (
            book_flight_reservation,
            book_hotel_reservation,
            cancel_travel_reservation,
            check_travel_advisory,
            estimate_trip_budget,
            save_traveler_preference,
            search_flights,
            search_hotels,
        )

        reset_booking_ledger()
        ctx = await _make_tool_context()

        error_cases = [
            search_flights(origin="BAD!", destination="HND", departure_date="2026-07-10"),
            search_flights(
                origin="SFO",
                destination="HND",
                departure_date="2026-07-15",
                return_date="2026-07-10",
            ),
            search_hotels(city="Tokyo", check_in_date="2026-07-10", check_out_date="2026-07-09"),
            estimate_trip_budget(flight_price_usd=500.0, hotel_nightly_rate_usd=100.0, nights=0),
            estimate_trip_budget(flight_price_usd=-50.0, hotel_nightly_rate_usd=100.0, nights=2),
            check_travel_advisory(destination="Unknown-Atlantis"),
            save_traveler_preference(category="", value="window", tool_context=ctx),
            book_flight_reservation(
                flight_id="FL-ZZZ-999",
                traveler_name="Alex Rivera",
                departure_date="2026-07-10",
                tool_context=ctx,
            ),
            book_hotel_reservation(
                hotel_id="HT-ZZZ-999",
                check_in_date="2026-07-10",
                check_out_date="2026-07-12",
                tool_context=ctx,
            ),
            cancel_travel_reservation(booking_id="BK-FLT-9999"),
        ]

        for result in error_cases:
            parsed = ToolErrorResponse.model_validate(result)
            assert parsed.status == "error"
            assert parsed.error_code
            assert parsed.recovery_instructions

    async def test_preferences_scrub_pii_and_recall_handles_memory_with_and_without_service(
        self,
    ) -> None:
        from voyager_concierge.tools.travel_tools import (
            recall_traveler_preferences,
            save_traveler_preference,
        )

        # Without memory service attached
        ctx_no_mem = await _make_tool_context(with_memory_service=False)
        saved = save_traveler_preference(
            category="Seat",
            value="Window seat; contact traveler@example.com or passport AB1234567",
            tool_context=ctx_no_mem,
        )
        assert saved["status"] == "ok"
        assert saved["category"] == "seat"
        assert saved["pii_redacted"] is True
        assert "traveler@example.com" not in saved["saved_value"]
        assert "AB1234567" not in saved["saved_value"]
        assert "[REDACTED_EMAIL]" in saved["saved_value"]
        assert "[REDACTED_PASSPORT]" in saved["saved_value"]
        stored_state = ctx_no_mem.state["user:preferences"]
        assert "traveler@example.com" not in stored_state["seat"]
        assert "AB1234567" not in stored_state["seat"]

        recalled_no_mem = await recall_traveler_preferences(
            query="seat",
            tool_context=ctx_no_mem,
        )
        assert recalled_no_mem["status"] == "ok"
        assert recalled_no_mem["memory_service_available"] is False
        assert recalled_no_mem["state_preferences"]["seat"] == saved["saved_value"]
        assert recalled_no_mem["memory_matches"] == []

        # With memory service attached
        ctx_with_mem = await _make_tool_context(
            with_memory_service=True,
            initial_state={"user:preferences": {"cabin": "business"}},
            seed_memories=["Traveler prefers quiet aisle seat and vegetarian meals."],
        )
        recalled_with_mem = await recall_traveler_preferences(
            query="aisle vegetarian",
            tool_context=ctx_with_mem,
        )
        assert recalled_with_mem["status"] == "ok"
        assert recalled_with_mem["memory_service_available"] is True
        assert recalled_with_mem["state_preferences"]["cabin"] == "business"
        assert any("vegetarian" in match.lower() for match in recalled_with_mem["memory_matches"])

    async def test_programmatic_hitl_book_flight_reservation_pause_reject_and_approve(self) -> None:
        from google.adk.tools.tool_confirmation import ToolConfirmation

        from voyager_concierge.tools.catalog import get_booking_ledger, reset_booking_ledger
        from voyager_concierge.tools.travel_tools import book_flight_reservation

        reset_booking_ledger()
        ledger = get_booking_ledger()

        # 1. Pause (no tool_confirmation yet)
        pause_ctx = await _make_tool_context(function_call_id="fc-flt-pause")
        paused = book_flight_reservation(
            flight_id="FL-TYO-101",
            traveler_name="Alex Rivera",
            departure_date="2026-07-10",
            passengers=1,
            seat_preference="window",
            tool_context=pause_ctx,
        )
        assert paused["status"] == "PENDING_CONFIRMATION"
        assert paused["booking_id"] is None
        assert pause_ctx.actions.skip_summarization is True
        assert "fc-flt-pause" in pause_ctx.actions.requested_tool_confirmations
        confirmation_req = pause_ctx.actions.requested_tool_confirmations["fc-flt-pause"]
        FlightApprovalSummary.model_validate(confirmation_req.payload)
        assert ledger.list_bookings() == []

        # 2. Rejection (confirmed=False)
        reject_ctx = await _make_tool_context(
            function_call_id="fc-flt-reject",
            tool_confirmation=ToolConfirmation(confirmed=False),
        )
        rejected = book_flight_reservation(
            flight_id="FL-TYO-101",
            traveler_name="Alex Rivera",
            departure_date="2026-07-10",
            passengers=1,
            seat_preference="window",
            tool_context=reject_ctx,
        )
        assert rejected["status"] == "CANCELLED_BY_USER"
        assert rejected["booking_id"] is None
        assert ledger.list_bookings() == []

        # 3. Approval with payload override (confirmed=True)
        approve_ctx = await _make_tool_context(
            function_call_id="fc-flt-approve",
            tool_confirmation=ToolConfirmation(
                confirmed=True,
                payload={"seat_preference": "aisle", "passengers": 2},
            ),
        )
        approved = book_flight_reservation(
            flight_id="FL-TYO-101",
            traveler_name="Alex Rivera",
            departure_date="2026-07-10",
            passengers=1,
            seat_preference="window",
            tool_context=approve_ctx,
        )
        assert approved["status"] == "CONFIRMED"
        assert approved["booking_id"].startswith("BK-FLT-")
        assert approved["seat_preference"] == "aisle"
        assert approved["passengers"] == 2
        assert approved["total_price_usd"] == pytest.approx(1780.0)
        assert len(ledger.list_bookings()) == 1

    async def test_declarative_hitl_hotel_predicate_and_build_booking_tools(self) -> None:
        from google.adk.tools.tool_confirmation import ToolConfirmation

        from voyager_concierge.tools.catalog import get_booking_ledger, reset_booking_ledger
        from voyager_concierge.tools.travel_tools import (
            book_flight_reservation,
            book_hotel_reservation,
            build_booking_tools,
            cancel_travel_reservation,
            requires_hotel_booking_confirmation,
        )

        reset_booking_ledger()
        ledger = get_booking_ledger()
        ctx = await _make_tool_context(function_call_id="fc-hotel-check")

        # Predicate purity & threshold/refundability checks
        assert (
            requires_hotel_booking_confirmation(
                hotel_id="HT-TYO-201",
                check_in_date="2026-07-10",
                check_out_date="2026-07-11",
                guests=1,
                traveler_name="Alex Rivera",
                tool_context=ctx,
            )
            is False
        )
        # Same budget refundable hotel for 2 nights ($290 >= $250) -> True
        assert (
            requires_hotel_booking_confirmation(
                hotel_id="HT-TYO-201",
                check_in_date="2026-07-10",
                check_out_date="2026-07-12",
                guests=1,
                tool_context=ctx,
            )
            is True
        )
        # Non-refundable hotel < $250 ($120, refundable=False) -> True
        assert (
            requires_hotel_booking_confirmation(
                hotel_id="HT-TYO-202",
                check_in_date="2026-07-10",
                check_out_date="2026-07-11",
                guests=1,
                tool_context=ctx,
            )
            is True
        )
        # High-value refundable hotel >= $250 ($420) -> True
        assert (
            requires_hotel_booking_confirmation(
                hotel_id="HT-TYO-203",
                check_in_date="2026-07-10",
                check_out_date="2026-07-11",
                guests=1,
                tool_context=ctx,
            )
            is True
        )
        # Predicate must be strictly side-effect-free
        assert ledger.list_bookings() == []

        # Verify build_booking_tools wiring
        booking_tools = build_booking_tools()
        assert len(booking_tools) == 3
        flight_tool, hotel_tool, cancel_tool = booking_tools
        assert flight_tool.func is book_flight_reservation
        assert flight_tool._require_confirmation is False
        assert hotel_tool.func is book_hotel_reservation
        assert hotel_tool._require_confirmation is requires_hotel_booking_confirmation
        assert cancel_tool.func is cancel_travel_reservation
        assert cancel_tool._require_confirmation is True

        # End-to-end FunctionTool.run_async for budget refundable hotel (< $250): no pause!
        low_ctx = await _make_tool_context(function_call_id="fc-htl-low")
        low_res = await hotel_tool.run_async(
            args={
                "hotel_id": "HT-TYO-201",
                "check_in_date": "2026-07-10",
                "check_out_date": "2026-07-11",
                "guests": 1,
                "traveler_name": "Alex Rivera",
            },
            tool_context=low_ctx,
        )
        assert low_res["status"] == "CONFIRMED"
        assert low_res["booking_id"].startswith("BK-HTL-")
        assert low_res["confirmation_was_required"] is False
        assert low_ctx.actions.requested_tool_confirmations == {}
        booking_id_to_cancel = low_res["booking_id"]

        # End-to-end FunctionTool.run_async for high-value hotel (>= $250): pauses first!
        high_pause_ctx = await _make_tool_context(function_call_id="fc-htl-high-pause")
        high_paused = await hotel_tool.run_async(
            args={
                "hotel_id": "HT-TYO-203",
                "check_in_date": "2026-07-10",
                "check_out_date": "2026-07-11",
                "guests": 1,
                "traveler_name": "Alex Rivera",
            },
            tool_context=high_pause_ctx,
        )
        assert "error" in high_paused
        assert "fc-htl-high-pause" in high_pause_ctx.actions.requested_tool_confirmations
        assert high_pause_ctx.actions.skip_summarization is True
        assert len(ledger.list_bookings()) == 1

        # High-value hotel approved -> books cleanly
        high_ok_ctx = await _make_tool_context(
            function_call_id="fc-htl-high-ok",
            tool_confirmation=ToolConfirmation(confirmed=True),
        )
        high_booked = await hotel_tool.run_async(
            args={
                "hotel_id": "HT-TYO-203",
                "check_in_date": "2026-07-10",
                "check_out_date": "2026-07-11",
                "guests": 1,
                "traveler_name": "Alex Rivera",
            },
            tool_context=high_ok_ctx,
        )
        assert high_booked["status"] == "CONFIRMED"
        assert high_booked["confirmation_was_required"] is True
        assert len(ledger.list_bookings()) == 2

        # Cancellation always requires confirmation
        cancel_pause_ctx = await _make_tool_context(function_call_id="fc-cancel-pause")
        cancel_paused = await cancel_tool.run_async(
            args={"booking_id": booking_id_to_cancel, "reason": "Trip moved"},
            tool_context=cancel_pause_ctx,
        )
        assert "error" in cancel_paused
        assert "fc-cancel-pause" in cancel_pause_ctx.actions.requested_tool_confirmations
        assert ledger.get_booking(booking_id_to_cancel).status == "CONFIRMED"  # type: ignore[union-attr]

        cancel_ok_ctx = await _make_tool_context(
            function_call_id="fc-cancel-ok",
            tool_confirmation=ToolConfirmation(confirmed=True),
        )
        cancelled = await cancel_tool.run_async(
            args={"booking_id": booking_id_to_cancel, "reason": "Trip moved"},
            tool_context=cancel_ok_ctx,
        )
        assert cancelled["status"] == "CANCELLED"
        assert cancelled["refund_amount_usd"] == pytest.approx(145.0)
        assert ledger.get_booking(booking_id_to_cancel).status == "CANCELLED"  # type: ignore[union-attr]

        # Second cancellation of same booking returns guided ToolErrorResponse
        already_cancelled = cancel_travel_reservation(booking_id=booking_id_to_cancel)
        parsed_err = ToolErrorResponse.model_validate(already_cancelled)
        assert parsed_err.error_code == "RESERVATION_ALREADY_CANCELLED"

        # Non-refundable budget hotel ($120 < $250, refundable=False) pauses & rejects cleanly
        nonref_pause_ctx = await _make_tool_context(function_call_id="fc-htl-nonref")
        nonref_paused = await hotel_tool.run_async(
            args={
                "hotel_id": "HT-TYO-202",
                "check_in_date": "2026-07-10",
                "check_out_date": "2026-07-11",
                "guests": 1,
                "traveler_name": "Alex Rivera",
            },
            tool_context=nonref_pause_ctx,
        )
        assert "error" in nonref_paused
        assert "fc-htl-nonref" in nonref_pause_ctx.actions.requested_tool_confirmations

        nonref_reject_ctx = await _make_tool_context(
            function_call_id="fc-htl-nonref-reject",
            tool_confirmation=ToolConfirmation(confirmed=False),
        )
        nonref_rejected = await hotel_tool.run_async(
            args={
                "hotel_id": "HT-TYO-202",
                "check_in_date": "2026-07-10",
                "check_out_date": "2026-07-11",
                "guests": 1,
                "traveler_name": "Alex Rivera",
            },
            tool_context=nonref_reject_ctx,
        )
        assert "error" in nonref_rejected
        assert len(ledger.list_bookings()) == 2

        # Custom threshold override via build_booking_tools(hotel_confirmation_threshold_usd=100.0)
        strict_booking_tools = build_booking_tools(hotel_confirmation_threshold_usd=100.0)
        strict_hotel_tool = strict_booking_tools[1]
        strict_ctx = await _make_tool_context(function_call_id="fc-htl-strict")
        strict_paused = await strict_hotel_tool.run_async(
            args={
                "hotel_id": "HT-TYO-201",
                "check_in_date": "2026-07-10",
                "check_out_date": "2026-07-11",
                "guests": 1,
                "traveler_name": "Alex Rivera",
            },
            tool_context=strict_ctx,
        )
        assert "error" in strict_paused
        assert "fc-htl-strict" in strict_ctx.actions.requested_tool_confirmations

    async def test_book_flight_reservation_malformed_confirmation_override_returns_guided_error(
        self,
    ) -> None:
        from google.adk.tools.tool_confirmation import ToolConfirmation

        from voyager_concierge.tools.catalog import get_booking_ledger, reset_booking_ledger
        from voyager_concierge.tools.travel_tools import book_flight_reservation

        reset_booking_ledger()
        bad_override_ctx = await _make_tool_context(
            function_call_id="fc-flt-bad-override",
            tool_confirmation=ToolConfirmation(confirmed=True, payload={"passengers": 0}),
        )
        result = book_flight_reservation(
            flight_id="FL-TYO-101",
            traveler_name="Alex Rivera",
            departure_date="2026-07-10",
            tool_context=bad_override_ctx,
        )
        parsed = ToolErrorResponse.model_validate(result)
        assert parsed.error_code == "INVALID_CONFIRMATION_OVERRIDE"
        assert get_booking_ledger().list_bookings() == []

    def test_zero_print_calls_in_tools_package(self) -> None:
        import ast
        from pathlib import Path

        tools_dir = Path(__file__).resolve().parents[1] / "voyager_concierge" / "tools"
        for py_file in sorted(tools_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "print"
                ):
                    raise AssertionError(f"Forbidden print() call found in {py_file}:{node.lineno}")

    def test_booking_executor_instruction_matches_registered_booking_tools(self) -> None:
        from voyager_concierge.prompts import BOOKING_EXECUTOR_INSTRUCTION
        from voyager_concierge.tools import build_booking_tools

        assert "estimate_trip_budget" not in BOOKING_EXECUTOR_INSTRUCTION

        registered_names = {tool.name for tool in build_booking_tools()}
        mentioned_tool_names = {
            name for name in EXPECTED_TOOL_NAMES if name in BOOKING_EXECUTOR_INSTRUCTION
        }
        assert mentioned_tool_names == registered_names

    def test_restricted_destination_word_boundary_matching(self) -> None:
        from voyager_concierge.tools.catalog import (
            get_travel_advisory,
            is_restricted_destination,
        )

        for restricted_text in (
            "Wonsan, KP",
            "PRK business trip",
            "Fly to FNJ",
            "Transit via (KP)",
            "fnj airport",
        ):
            assert is_restricted_destination(restricted_text) is True, (
                f"Expected {restricted_text!r} to be restricted"
            )
            advisory = get_travel_advisory(restricted_text)
            assert advisory is not None
            assert advisory.is_restricted is True
            assert advisory.country_code == "KP"

        for allowed_text in (
            "Tokyo, JP",
            "Paris, FR",
            "San Francisco, SFO",
            "Checkpoint Plaza",
            "Backpacking trip",
        ):
            assert is_restricted_destination(allowed_text) is False, (
                f"Expected {allowed_text!r} NOT to be restricted"
            )

    def test_toolset_builders_attach_rich_tool_json_schemas_to_adk_declarations(self) -> None:
        from voyager_concierge.tools import (
            build_advisory_research_tools,
            build_booking_tools,
            build_coordinator_tools,
            build_flight_research_tools,
            build_hotel_research_tools,
        )

        all_built_tools = [
            *build_coordinator_tools(),
            *build_flight_research_tools(),
            *build_hotel_research_tools(),
            *build_advisory_research_tools(),
            *build_booking_tools(),
        ]
        assert {tool.name for tool in all_built_tools} == set(EXPECTED_TOOL_NAMES)

        declarations_by_name: dict[str, dict[str, Any]] = {}
        for tool in all_built_tools:
            decl = tool._get_declaration()
            assert decl is not None
            assert decl.parameters is None
            schema = decl.parameters_json_schema
            assert isinstance(schema, dict)
            assert schema == TOOL_JSON_SCHEMAS[tool.name]
            assert "tool_context" not in schema.get("properties", {})

            for prop_name, prop_schema in schema["properties"].items():
                assert prop_schema.get("description"), (
                    f"{tool.name}.{prop_name} missing description in ADK declaration"
                )

            # Returned schema must be a deep copy so mutations never corrupt TOOL_JSON_SCHEMAS.
            schema["properties"]["_mutated"] = {"type": "string"}
            assert "_mutated" not in TOOL_JSON_SCHEMAS[tool.name]["properties"]
            declarations_by_name[tool.name] = tool._get_declaration().parameters_json_schema  # type: ignore[union-attr]

        # Spot-check rich enum and numeric bounds preserved in declarations sent to Gemini.
        flight_props = declarations_by_name["search_flights"]["properties"]
        assert flight_props["cabin_class"]["enum"] == [
            "economy",
            "premium_economy",
            "business",
            "first",
        ]
        assert flight_props["passengers"]["minimum"] == 1
        assert flight_props["passengers"]["maximum"] == 9

        budget_props = declarations_by_name["estimate_trip_budget"]["properties"]
        assert budget_props["nights"]["minimum"] == 1
        assert budget_props["nights"]["maximum"] == 90

        hotel_book_props = declarations_by_name["book_hotel_reservation"]["properties"]
        assert hotel_book_props["guests"]["minimum"] == 1
        assert hotel_book_props["guests"]["maximum"] == 10

    async def test_book_flight_reservation_rejects_passengers_exceeding_available_seats(
        self,
    ) -> None:
        from google.adk.tools.tool_confirmation import ToolConfirmation

        from voyager_concierge.tools.catalog import (
            get_booking_ledger,
            get_flight_by_id,
            reset_booking_ledger,
        )
        from voyager_concierge.tools.travel_tools import book_flight_reservation

        reset_booking_ledger()
        ledger = get_booking_ledger()

        # FL-TYO-104 has 4 seats available.
        flight_104 = get_flight_by_id("FL-TYO-104")
        assert flight_104 is not None
        assert flight_104.seats_available == 4

        # 1. Initial call with passengers > seats_available returns INSUFFICIENT_SEATS (no pause).
        init_ctx = await _make_tool_context(function_call_id="fc-seats-init")
        over_init = book_flight_reservation(
            flight_id="FL-TYO-104",
            traveler_name="Alex Rivera",
            departure_date="2026-07-10",
            passengers=5,
            tool_context=init_ctx,
        )
        parsed_init = ToolErrorResponse.model_validate(over_init)
        assert parsed_init.error_code == "INSUFFICIENT_SEATS"
        assert "4" in parsed_init.recovery_instructions
        assert init_ctx.actions.requested_tool_confirmations == {}
        assert ledger.list_bookings() == []

        # 2. Confirmed override pushing passengers > seats_available returns INSUFFICIENT_SEATS.
        flight_103 = get_flight_by_id("FL-TYO-103")
        assert flight_103 is not None
        assert flight_103.seats_available == 6

        override_ctx = await _make_tool_context(
            function_call_id="fc-seats-override",
            tool_confirmation=ToolConfirmation(confirmed=True, payload={"passengers": 7}),
        )
        over_confirmed = book_flight_reservation(
            flight_id="FL-TYO-103",
            traveler_name="Alex Rivera",
            departure_date="2026-07-10",
            passengers=2,
            tool_context=override_ctx,
        )
        parsed_override = ToolErrorResponse.model_validate(over_confirmed)
        assert parsed_override.error_code == "INSUFFICIENT_SEATS"
        assert "6" in parsed_override.recovery_instructions
        assert ledger.list_bookings() == []

        # 3. Exact boundary (passengers == seats_available) succeeds once confirmed.
        ok_ctx = await _make_tool_context(
            function_call_id="fc-seats-ok",
            tool_confirmation=ToolConfirmation(confirmed=True, payload={"passengers": 4}),
        )
        booked = book_flight_reservation(
            flight_id="FL-TYO-104",
            traveler_name="Alex Rivera",
            departure_date="2026-07-10",
            passengers=1,
            tool_context=ok_ctx,
        )
        assert booked["status"] == "CONFIRMED"
        assert booked["passengers"] == 4
        assert len(ledger.list_bookings()) == 1
        reset_booking_ledger()

    async def test_custom_hotel_threshold_reflected_in_search_and_booking_confirmation_flag(
        self,
    ) -> None:
        from google.adk.tools.tool_confirmation import ToolConfirmation

        from voyager_concierge.tools.catalog import reset_booking_ledger
        from voyager_concierge.tools.travel_tools import (
            book_hotel_reservation,
            build_booking_tools,
            search_hotels,
        )

        reset_booking_ledger()

        # 1. Session-state threshold (app:hotel_confirmation_threshold_usd=100.0) affects
        #    both search_hotels confirmation_required AND book_hotel_reservation flag.
        state_ctx = await _make_tool_context(
            function_call_id="fc-custom-state-thresh",
            initial_state={"app:hotel_confirmation_threshold_usd": 100.0},
        )
        hotels_custom = search_hotels(
            city="Tokyo",
            check_in_date="2026-07-10",
            check_out_date="2026-07-11",
            tool_context=state_ctx,
        )
        pocket_inn_custom = next(
            h for h in hotels_custom["hotels"] if h["hotel_id"] == "HT-TYO-201"
        )
        assert pocket_inn_custom["total_price_usd"] == 145.0
        assert pocket_inn_custom["confirmation_required"] is True

        booked_via_state = book_hotel_reservation(
            hotel_id="HT-TYO-201",
            check_in_date="2026-07-10",
            check_out_date="2026-07-11",
            tool_context=state_ctx,
        )
        assert booked_via_state["status"] == "CONFIRMED"
        assert booked_via_state["confirmation_was_required"] is True

        # 2. Custom threshold via build_booking_tools(hotel_confirmation_threshold_usd=100.0)
        #    without state seeding: after HITL confirmation, confirmation_was_required is True!
        strict_hotel_tool = build_booking_tools(hotel_confirmation_threshold_usd=100.0)[1]
        confirmed_ctx = await _make_tool_context(
            function_call_id="fc-custom-pred-ok",
            tool_confirmation=ToolConfirmation(confirmed=True),
        )
        booked_after_hitl = await strict_hotel_tool.run_async(
            args={
                "hotel_id": "HT-TYO-201",
                "check_in_date": "2026-07-10",
                "check_out_date": "2026-07-11",
                "guests": 1,
                "traveler_name": "Alex Rivera",
            },
            tool_context=confirmed_ctx,
        )
        assert booked_after_hitl["status"] == "CONFIRMED"
        assert booked_after_hitl["confirmation_was_required"] is True
        reset_booking_ledger()

    def test_structured_output_schemas_validate_under_vertex_ai_schema_transformer(self) -> None:
        from google.genai import _transformers as genai_transformers
        from google.genai import types as genai_types

        class _VertexClientStub:
            vertexai = True

        for schema_cls in (TravelItinerary, PolicyAuditReport):
            converted = genai_transformers.t_schema(_VertexClientStub(), schema_cls)
            assert isinstance(converted, genai_types.Schema)

        with pytest.raises(ValidationError):
            PolicyAuditReport(
                compliant=True,
                budget_within_limit=True,
                restricted_destination_detected=False,
                total_audited_cost_usd=100.0,
                budget_limit_usd=0.0,
                audit_summary="Zero budget limit must still be rejected.",
            )
