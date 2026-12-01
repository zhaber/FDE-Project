"""Multi-agent orchestration hierarchy for Voyager Concierge.

Constructs the specialist ADK agent topology combining strategic model routing
(:class:`~voyager_concierge.model_router.ModelRouter`), structured system
constitutions (:mod:`voyager_concierge.prompts`), parallel research fan-out,
schema-validated synthesis/audit stages, and HITL-hardened booking execution:

- ``voyager_concierge`` (root :class:`~google.adk.agents.LlmAgent`, FAST tier)
  - ``trip_discovery_and_planning_pipeline`` (:class:`~google.adk.agents.SequentialAgent`)
    - ``travel_research_squad`` (:class:`~google.adk.agents.ParallelAgent`)
      - ``flight_researcher`` (FAST, ``output_key="flight_research_results"``)
      - ``hotel_researcher`` (FAST, ``output_key="hotel_research_results"``)
      - ``advisory_researcher`` (FAST, ``output_key="advisory_research_results"``)
    - ``itinerary_planner`` (REASONING, ``output_schema=TravelItinerary``,
      ``output_key="draft_itinerary"``, zero tools, zero sub-agents)
    - ``policy_budget_auditor`` (AUDIT, ``output_schema=PolicyAuditReport``,
      ``output_key="audit_report"``, zero tools, zero sub-agents)
  - ``booking_executor`` (:class:`~google.adk.agents.LlmAgent`, BOOKING/FAST tier)
"""

from __future__ import annotations

import logging
from typing import Any

from google.adk.agents import LlmAgent, ParallelAgent, SequentialAgent
from google.adk.memory import BaseMemoryService
from google.adk.models.base_llm import BaseLlm
from google.adk.tools import preload_memory

from voyager_concierge.config import VoyagerSettings
from voyager_concierge.model_router import AgentRole, ModelRouter
from voyager_concierge.observability.logging import get_logger, log_structured_event
from voyager_concierge.prompts import (
    ADVISORY_RESEARCHER_INSTRUCTION,
    BOOKING_EXECUTOR_INSTRUCTION,
    COORDINATOR_INSTRUCTION,
    FLIGHT_RESEARCHER_INSTRUCTION,
    HOTEL_RESEARCHER_INSTRUCTION,
    ITINERARY_PLANNER_INSTRUCTION,
    POLICY_AUDITOR_INSTRUCTION,
)
from voyager_concierge.tools import (
    DEFAULT_HOTEL_CONFIRMATION_THRESHOLD_USD,
    PolicyAuditReport,
    TravelItinerary,
    build_advisory_research_tools,
    build_booking_tools,
    build_coordinator_tools,
    build_flight_research_tools,
    build_hotel_research_tools,
)

logger = get_logger(__name__)


def build_travel_research_squad(router: ModelRouter) -> ParallelAgent:
    """Build the parallel research fan-out squad writing to disjoint state keys."""
    flight_researcher = LlmAgent(
        name="flight_researcher",
        model=router.model_for(AgentRole.FLIGHT_RESEARCH),
        description=(
            "Searches grounded synthetic flight inventory by IATA codes, ISO dates, "
            "and cabin class."
        ),
        instruction=FLIGHT_RESEARCHER_INSTRUCTION,
        tools=list(build_flight_research_tools()),
        output_key="flight_research_results",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )

    hotel_researcher = LlmAgent(
        name="hotel_researcher",
        model=router.model_for(AgentRole.HOTEL_RESEARCH),
        description=(
            "Searches grounded synthetic hotel inventory with nightly pricing, "
            "refundability, and confirmation-threshold metadata."
        ),
        instruction=HOTEL_RESEARCHER_INSTRUCTION,
        tools=list(build_hotel_research_tools()),
        output_key="hotel_research_results",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )

    advisory_researcher = LlmAgent(
        name="advisory_researcher",
        model=router.model_for(AgentRole.ADVISORY_RESEARCH),
        description=(
            "Retrieves destination safety advisories, visa requirements, health notices, "
            "and compliance restrictions."
        ),
        instruction=ADVISORY_RESEARCHER_INSTRUCTION,
        tools=list(build_advisory_research_tools()),
        output_key="advisory_research_results",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )

    return ParallelAgent(
        name="travel_research_squad",
        description=(
            "Executes flight, hotel, and travel advisory researchers concurrently "
            "into disjoint session state keys."
        ),
        sub_agents=[flight_researcher, hotel_researcher, advisory_researcher],
    )


def build_trip_planning_pipeline(router: ModelRouter) -> SequentialAgent:
    """Build the sequential research -> itinerary synthesis -> policy audit pipeline."""
    research_squad = build_travel_research_squad(router)

    itinerary_planner = LlmAgent(
        name="itinerary_planner",
        model=router.model_for(AgentRole.ITINERARY_PLANNER),
        description=(
            "Synthesizes upstream parallel flight, hotel, and advisory research into "
            "a strictly validated TravelItinerary."
        ),
        instruction=ITINERARY_PLANNER_INSTRUCTION,
        output_schema=TravelItinerary,
        output_key="draft_itinerary",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )

    policy_budget_auditor = LlmAgent(
        name="policy_budget_auditor",
        model=router.model_for(AgentRole.POLICY_AUDITOR),
        description=(
            "Audits the drafted itinerary against budget ceilings, restricted-destination "
            "rules, ID grounding, and HITL confirmation requirements."
        ),
        instruction=POLICY_AUDITOR_INSTRUCTION,
        output_schema=PolicyAuditReport,
        output_key="audit_report",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )

    return SequentialAgent(
        name="trip_discovery_and_planning_pipeline",
        description=(
            "Runs parallel travel research followed by structured itinerary synthesis "
            "and independent policy/budget compliance auditing."
        ),
        sub_agents=[research_squad, itinerary_planner, policy_budget_auditor],
    )


def build_booking_executor(
    settings: VoyagerSettings,
    router: ModelRouter,
) -> LlmAgent:
    """Build the HITL-hardened booking execution specialist agent."""
    custom_threshold: float | None = (
        None
        if settings.hotel_confirmation_threshold_usd == DEFAULT_HOTEL_CONFIRMATION_THRESHOLD_USD
        else settings.hotel_confirmation_threshold_usd
    )
    return LlmAgent(
        name="booking_executor",
        model=router.model_for(AgentRole.BOOKING),
        description=(
            "Executes grounded flight reservations, hotel reservations, and booking "
            "cancellations with programmatic and declarative HITL confirmations."
        ),
        instruction=BOOKING_EXECUTOR_INSTRUCTION,
        tools=list(build_booking_tools(hotel_confirmation_threshold_usd=custom_threshold)),
    )


def build_agent_hierarchy(
    settings: VoyagerSettings | None = None,
    router: ModelRouter | None = None,
    memory_service: BaseMemoryService | None = None,
    *,
    model_override: str | BaseLlm | None = None,
) -> LlmAgent:
    """Assemble the complete Voyager Concierge multi-agent hierarchy.

    Args:
        settings: Optional runtime configuration. Defaults to :class:`VoyagerSettings`.
        router: Optional :class:`ModelRouter`. Constructed from ``settings`` and
            ``model_override`` when omitted.
        memory_service: Optional ADK memory service attached to the hosting runner
            (``preload_memory`` queries ``tool_context.search_memory`` automatically
            when a memory service is bound on the ``Runner``).
        model_override: Optional model name or :class:`BaseLlm` override applied
            when constructing a default :class:`ModelRouter`.

    Returns:
        Root ``voyager_concierge`` :class:`LlmAgent` with all specialist sub-agents.
    """
    resolved_settings = settings if settings is not None else VoyagerSettings()
    resolved_router = (
        router
        if router is not None
        else ModelRouter(resolved_settings, model_override=model_override)
    )

    planning_pipeline = build_trip_planning_pipeline(resolved_router)
    booking_executor = build_booking_executor(resolved_settings, resolved_router)

    coordinator_tools: list[Any] = [*build_coordinator_tools(), preload_memory]

    root_agent = LlmAgent(
        name="voyager_concierge",
        model=resolved_router.model_for(AgentRole.COORDINATOR),
        description=(
            "Primary Voyager Concierge travel orchestrator coordinating preference memory, "
            "multi-agent trip planning, policy auditing, and HITL reservation booking."
        ),
        instruction=COORDINATOR_INSTRUCTION,
        tools=coordinator_tools,
        sub_agents=[planning_pipeline, booking_executor],
    )

    log_structured_event(
        logger,
        "AGENT_HIERARCHY_BUILT",
        "Constructed Voyager Concierge multi-agent hierarchy.",
        level=logging.DEBUG,
        agent_name=root_agent.name,
        metadata={
            "sub_agents": [sub.name for sub in root_agent.sub_agents],
            "memory_service_attached": memory_service is not None,
            "routing_table": resolved_router.routing_table(),
        },
    )
    return root_agent


__all__ = [
    "build_agent_hierarchy",
    "build_booking_executor",
    "build_travel_research_squad",
    "build_trip_planning_pipeline",
]
