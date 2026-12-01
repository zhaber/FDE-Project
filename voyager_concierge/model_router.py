"""Strategic model routing for Voyager Concierge specialist agents.

Routes latency-sensitive orchestration, parallel research, and booking handoff
roles to a fast tier (``gemini-2.5-flash``), while reserving reasoning and
compliance-auditing roles for a high-capability tier (``gemini-2.5-pro``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from google.adk.models.base_llm import BaseLlm

from voyager_concierge.config import VoyagerSettings

logger = logging.getLogger(__name__)


class ModelTier(StrEnum):
    """Logical model capability tiers for cost/latency/quality optimization."""

    FAST = "fast"
    REASONING = "reasoning"
    AUDIT = "audit"


class AgentRole(StrEnum):
    """Distinct specialist roles within the Voyager Concierge hierarchy."""

    COORDINATOR = "coordinator"
    FLIGHT_RESEARCH = "flight_research"
    HOTEL_RESEARCH = "hotel_research"
    ADVISORY_RESEARCH = "advisory_research"
    ITINERARY_PLANNER = "itinerary_planner"
    POLICY_AUDITOR = "policy_auditor"
    BOOKING = "booking"


_ROLE_ROUTING_POLICY: dict[AgentRole, tuple[ModelTier, str]] = {
    AgentRole.COORDINATOR: (
        ModelTier.FAST,
        "Low-latency traveler intent triage, preference recall, and sub-agent delegation "
        "prioritize fast turnaround.",
    ),
    AgentRole.FLIGHT_RESEARCH: (
        ModelTier.FAST,
        "Parallel flight catalog search and filter normalization are bounded tool calls "
        "best served by the fast tier.",
    ),
    AgentRole.HOTEL_RESEARCH: (
        ModelTier.FAST,
        "Parallel hotel catalog search and confirmation-threshold tagging prioritize "
        "low latency across concurrent branches.",
    ),
    AgentRole.ADVISORY_RESEARCH: (
        ModelTier.FAST,
        "Destination safety advisory lookup and restricted-region checks are concise "
        "structured tool invocations.",
    ),
    AgentRole.ITINERARY_PLANNER: (
        ModelTier.REASONING,
        "Multi-constraint itinerary synthesis across flights, lodging, advisories, and "
        "trip budgets requires deep reasoning.",
    ),
    AgentRole.POLICY_AUDITOR: (
        ModelTier.AUDIT,
        "High-stakes budget ceiling enforcement, restricted-destination compliance, and "
        "grounding verification require an audit-grade reasoning model.",
    ),
    AgentRole.BOOKING: (
        ModelTier.FAST,
        "Deterministic booking tool execution and HITL confirmation handoff optimize for "
        "responsiveness and strict schema adherence.",
    ),
}


@dataclass(frozen=True)
class ModelRouteDecision:
    """Structured record of a model routing decision for a specialist role."""

    role: AgentRole
    tier: ModelTier
    model_name: str
    rationale: str
    model_override: str | BaseLlm | None = None

    @property
    def resolved_model(self) -> str | BaseLlm:
        """Return the concrete model string or :class:`BaseLlm` instance for ADK agents."""
        if self.model_override is not None:
            return self.model_override
        return self.model_name

    @property
    def is_override(self) -> bool:
        """Indicate whether an explicit override superseded the tier default."""
        return self.model_override is not None

    def to_dict(self) -> dict[str, Any]:
        """Serialize routing metadata to a JSON-safe dictionary."""
        return {
            "role": self.role.value,
            "tier": self.tier.value,
            "model_name": self.model_name,
            "rationale": self.rationale,
            "is_override": self.is_override,
        }


class ModelRouter:
    """Maps :class:`AgentRole` values to configured model tiers and optional overrides."""

    def __init__(
        self,
        settings: VoyagerSettings | None = None,
        *,
        model_override: str | BaseLlm | None = None,
    ) -> None:
        self._settings = settings or VoyagerSettings()
        self._model_override = model_override

    def _model_for_tier(self, tier: ModelTier) -> str:
        if tier is ModelTier.FAST:
            return self._settings.fast_model
        if tier is ModelTier.REASONING:
            return self._settings.reasoning_model
        if tier is ModelTier.AUDIT:
            return self._settings.audit_model
        raise ValueError(f"Unsupported model tier: {tier!r}")

    def route(
        self,
        role: AgentRole,
        *,
        model_override: str | BaseLlm | None = None,
    ) -> ModelRouteDecision:
        """Compute a :class:`ModelRouteDecision` for ``role``."""
        if role not in _ROLE_ROUTING_POLICY:
            raise ValueError(f"Unsupported agent role: {role!r}")

        tier, base_rationale = _ROLE_ROUTING_POLICY[role]
        active_override = model_override if model_override is not None else self._model_override

        if active_override is not None:
            if isinstance(active_override, BaseLlm):
                override_name = active_override.model
            else:
                override_name = str(active_override)
            decision = ModelRouteDecision(
                role=role,
                tier=tier,
                model_name=override_name,
                rationale=f"{base_rationale} (Active model override: {override_name})",
                model_override=active_override,
            )
        else:
            decision = ModelRouteDecision(
                role=role,
                tier=tier,
                model_name=self._model_for_tier(tier),
                rationale=base_rationale,
            )

        logger.debug(
            "Routed role=%s tier=%s model=%s override=%s",
            decision.role.value,
            decision.tier.value,
            decision.model_name,
            decision.is_override,
        )
        return decision

    def model_for(
        self,
        role: AgentRole,
        *,
        model_override: str | BaseLlm | None = None,
    ) -> str | BaseLlm:
        """Return the resolved model string or :class:`BaseLlm` instance for ``role``."""
        return self.route(role, model_override=model_override).resolved_model

    def routing_table(self) -> dict[str, dict[str, Any]]:
        """Return serialized routing decisions across all specialist roles."""
        return {role.value: self.route(role).to_dict() for role in AgentRole}
