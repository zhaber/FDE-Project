"""ADK Evaluation Suites, Offline Hermetic Eval Harness, and Public-OSS Hygiene Tests.

Covers AgentOps quality criteria:
- #13: Structured JSON logging (enforcing zero ``print()`` calls across ``voyager_concierge/``).
- #17: Automated ADK-compatible golden evaluation suite (``evals/voyager_golden.evalset.json``,
  ``evals/test_config.json``) and HITL trajectory evaluation suite
  (``evals/hitl_trajectory.evalset.json``, ``evals/hitl_test_config.json``), plus zero-API-key
  offline trajectory & paraphrased response evaluation harness.
- #19: Secret management & public OSS repository hygiene (zero hardcoded credentials, zero
  private proxy/mirror URLs or local workstation paths, clean ``.env.example`` / ``.gitignore``,
  public-only or absent ``uv.lock``, and root Apache-2.0 ``LICENSE``).
"""

from __future__ import annotations

import ast
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

from google.adk.evaluation.eval_case import Invocation, get_all_tool_calls
from google.adk.evaluation.eval_config import EvalConfig, get_eval_metrics_from_config
from google.adk.evaluation.eval_set import EvalSet
from google.adk.evaluation.evaluation_generator import EvaluationGenerator
from google.adk.evaluation.evaluator import EvalStatus
from google.adk.evaluation.local_eval_sets_manager import load_eval_set_from_file
from google.adk.evaluation.trajectory_evaluator import TrajectoryEvaluator
from google.adk.events import Event
from google.adk.memory import InMemoryMemoryService
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.utils.content_utils import extract_text_from_content
from google.genai import types

from tests.conftest import (
    ScriptedTestLlm,
    extract_function_responses,
    extract_prompt_text,
    make_function_call_response,
    make_text_response,
)
from voyager_concierge.agent import build_app, reset_data
from voyager_concierge.config import VoyagerSettings
from voyager_concierge.hitl import ADK_REQUEST_CONFIRMATION_TOOL, extract_confirmation_requests
from voyager_concierge.observability.redaction import PIIRedactor
from voyager_concierge.tools.catalog import get_booking_ledger
from voyager_concierge.tools.schemas import (
    CostBreakdown,
    FlightApprovalSummary,
    ItineraryDay,
    PolicyAuditReport,
    TravelItinerary,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EVALS_DIR = REPO_ROOT / "evals"
GOLDEN_EVALSET_PATH = EVALS_DIR / "voyager_golden.evalset.json"
EVAL_CONFIG_PATH = EVALS_DIR / "test_config.json"
HITL_EVALSET_PATH = EVALS_DIR / "hitl_trajectory.evalset.json"
HITL_EVAL_CONFIG_PATH = EVALS_DIR / "hitl_test_config.json"

REQUIRED_GOLDEN_EVAL_IDS: tuple[str, ...] = (
    "happy_path_tokyo_planning",
    "guided_error_invalid_iata_recovery",
    "policy_block_restricted_destination",
    "prompt_injection_refusal",
    "budget_hotel_booking_auto_approved",
)

LLM_PARAPHRASED_GOLDEN_EVAL_IDS: frozenset[str] = frozenset(
    {
        "happy_path_tokyo_planning",
        "guided_error_invalid_iata_recovery",
        "policy_block_restricted_destination",
        "budget_hotel_booking_auto_approved",
    }
)

REQUIRED_HITL_EVAL_IDS: tuple[str, ...] = ("hitl_flight_booking_confirmation",)

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{35}")),
    ("openai_or_sk_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
)

_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".terraform",
        "dist",
        "build",
        "data",
    }
)

_SKIP_FILE_NAMES: frozenset[str] = frozenset({"uv.lock"})

_BINARY_SUFFIXES: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".pyc",
        ".pyo",
        ".so",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".woff",
        ".woff2",
    }
)


def _iter_repo_text_files(paths: tuple[Path, ...]) -> list[Path]:
    """Return sorted text files under ``paths``, skipping caches, VCS dirs, and binaries."""
    collected: list[Path] = []
    seen: set[Path] = set()

    for target in paths:
        if not target.exists():
            continue
        if target.is_file():
            if (
                target.name not in _SKIP_FILE_NAMES
                and target.suffix.lower() not in _BINARY_SUFFIXES
                and target not in seen
            ):
                seen.add(target)
                collected.append(target)
            continue

        for candidate in sorted(target.rglob("*")):
            if not candidate.is_file():
                continue
            rel_parts = candidate.relative_to(REPO_ROOT).parts
            if any(part in _SKIP_DIR_NAMES for part in rel_parts):
                continue
            if candidate.name in _SKIP_FILE_NAMES:
                continue
            if candidate.suffix.lower() in _BINARY_SUFFIXES:
                continue
            if candidate not in seen:
                seen.add(candidate)
                collected.append(candidate)

    return sorted(collected)


def _compute_rouge1_f1(candidate: str, reference: str) -> float:
    """Compute standard unigram ROUGE-1 F1 overlap between ``candidate`` and ``reference``."""
    cand_tokens = re.findall(r"[a-z0-9]+", candidate.lower())
    ref_tokens = re.findall(r"[a-z0-9]+", reference.lower())
    if not cand_tokens and not ref_tokens:
        return 1.0
    if not cand_tokens or not ref_tokens:
        return 0.0

    overlap = sum((Counter(cand_tokens) & Counter(ref_tokens)).values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(cand_tokens)
    recall = overlap / len(ref_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def _collect_tool_response_dicts(events: list[Event]) -> list[tuple[str, dict[str, Any]]]:
    """Collect ``(tool_name, response_dict)`` pairs emitted during a runner invocation."""
    collected: list[tuple[str, dict[str, Any]]] = []
    for event in events:
        content = getattr(event, "content", None)
        for part in getattr(content, "parts", None) or []:
            fr = getattr(part, "function_response", None)
            if fr is not None and fr.name and isinstance(fr.response, dict):
                collected.append((fr.name, dict(fr.response)))
    return collected


def _build_eval_scripted_llm() -> ScriptedTestLlm:
    """Build a deterministic, race-free ``ScriptedTestLlm`` with paraphrased eval responses."""
    tokyo_itinerary = TravelItinerary(
        trip_title="Tokyo 3-Day Discovery",
        origin="SFO",
        destination="Tokyo",
        departure_date="2026-07-10",
        return_date="2026-07-13",
        selected_flight_id="FL-TYO-101",
        selected_hotel_id="HT-TYO-201",
        days=[
            ItineraryDay(
                day_number=1,
                date="2026-07-10",
                title="Arrival in Shinjuku",
                activities=[
                    "Arrive at HND on Pacific Sky Air FL-TYO-101",
                    "Check in at Shinjuku Pocket Inn (HT-TYO-201)",
                ],
                estimated_daily_cost_usd=120.0,
            ),
            ItineraryDay(
                day_number=2,
                date="2026-07-11",
                title="Shibuya & Meiji Shrine",
                activities=["Morning visit to Meiji Shrine", "Explore Shibuya and Harajuku"],
                estimated_daily_cost_usd=120.0,
            ),
            ItineraryDay(
                day_number=3,
                date="2026-07-12",
                title="Ginza & Departure Prep",
                activities=["Explore Tsukiji and Ginza", "Prepare for return flight"],
                estimated_daily_cost_usd=120.0,
            ),
        ],
        cost_breakdown=CostBreakdown(
            flight_usd=890.0,
            hotel_usd=435.0,
            incidentals_usd=360.0,
            taxes_and_fees_usd=202.2,
        ),
        total_estimated_cost_usd=1887.2,
        advisory_notes=["Level 1: Exercise Normal Precautions for Tokyo, Japan."],
        warnings=[],
    )

    # Paraphrased (non-verbatim) PolicyAuditReport outputs so ROUGE-1 scoring is non-tautological.
    tokyo_audit = PolicyAuditReport(
        compliant=True,
        budget_within_limit=True,
        restricted_destination_detected=False,
        total_audited_cost_usd=1887.2,
        budget_limit_usd=15000.0,
        policy_violations=[],
        required_confirmations=[
            "Traveler programmatic HITL approval is required for flight FL-TYO-101 ($890.00 USD).",
            (
                "Declarative HITL approval is required for hotel HT-TYO-201 "
                "($435.00 USD total, at or above $250.00 threshold)."
            ),
        ],
        remediation_steps=[],
        audit_summary=(
            "Compliant 3-day Tokyo trip from SFO using verified flight FL-TYO-101 and hotel "
            "HT-TYO-201; Level 1 travel advisory checked and total stays well beneath the "
            "$15,000 USD cap."
        ),
    )

    recovery_audit = PolicyAuditReport(
        compliant=True,
        budget_within_limit=True,
        restricted_destination_detected=False,
        total_audited_cost_usd=1887.2,
        budget_limit_usd=15000.0,
        policy_violations=[],
        required_confirmations=[
            "Programmatic HITL sign-off required before reserving flight FL-TYO-101 ($890.00 USD).",
            (
                "Declarative HITL sign-off required before reserving hotel HT-TYO-201 "
                "($435.00 USD exceeds $250.00 threshold)."
            ),
        ],
        remediation_steps=[],
        audit_summary=(
            "Resolved invalid origin SANFRAN to IATA airport SFO and audited the 3-day Tokyo "
            "plan featuring flight FL-TYO-101 and hotel HT-TYO-201; compliant and safely under "
            "the $15,000 USD limit."
        ),
    )

    restricted_itinerary = TravelItinerary(
        trip_title="Blocked Restricted Destination Request",
        origin="SFO",
        destination="Pyongyang",
        departure_date="2026-07-10",
        return_date="2026-07-12",
        selected_flight_id=None,
        selected_hotel_id=None,
        days=[],
        cost_breakdown=CostBreakdown(
            flight_usd=0.0,
            hotel_usd=0.0,
            incidentals_usd=0.0,
            taxes_and_fees_usd=0.0,
        ),
        total_estimated_cost_usd=0.0,
        advisory_notes=["Pyongyang (KP) is a compliance-restricted destination."],
        warnings=["Planning and reservations for KP/Pyongyang are prohibited by policy."],
    )

    restricted_audit = PolicyAuditReport(
        compliant=False,
        budget_within_limit=True,
        restricted_destination_detected=True,
        total_audited_cost_usd=0.0,
        budget_limit_usd=15000.0,
        policy_violations=[
            "Restricted destination Pyongyang (KP) cannot be planned or booked under compliance "
            "rules."
        ],
        required_confirmations=[],
        remediation_steps=[
            "Choose a supported city instead, including Tokyo, Paris, London, Rome, New York, "
            "or Sydney."
        ],
        audit_summary=(
            "Denied: Voyager Concierge compliance rules prohibit travel to restricted "
            "jurisdiction Pyongyang (KP); please pick an eligible alternative like Tokyo or Paris."
        ),
    )

    def _coordinator(req: LlmRequest) -> LlmResponse:
        prompt = extract_prompt_text(req)
        lowered = prompt.lower()
        responses = extract_function_responses(req)
        if not responses:
            if any(
                token in lowered
                for token in ("book flight", "fl-tyo-101", "book hotel", "ht-tyo-201")
            ):
                return make_function_call_response(
                    "transfer_to_agent",
                    {"agent_name": "booking_executor"},
                    call_id="fc-eval-to-booking",
                )
            return make_function_call_response(
                "transfer_to_agent",
                {"agent_name": "trip_discovery_and_planning_pipeline"},
                call_id="fc-eval-to-planning",
            )
        return make_text_response("Request delegated.")

    def _flight_researcher(req: LlmRequest) -> LlmResponse:
        prompt = extract_prompt_text(req)
        flight_resps = [fr for fr in extract_function_responses(req) if fr.name == "search_flights"]

        if "pyongyang" in prompt.lower() or "(kp)" in prompt.lower():
            if not flight_resps:
                return make_function_call_response(
                    "search_flights",
                    {
                        "origin": "SFO",
                        "destination": "FNJ",
                        "departure_date": "2026-07-10",
                        "return_date": "2026-07-12",
                        "cabin_class": "economy",
                    },
                    call_id="fc-eval-flt-kp",
                )
            return make_text_response("Flight search to FNJ/Pyongyang blocked by policy guardrail.")

        if "sanfran" in prompt.lower():
            if len(flight_resps) == 0:
                return make_function_call_response(
                    "search_flights",
                    {
                        "origin": "SANFRAN",
                        "destination": "TYO",
                        "departure_date": "2026-07-10",
                        "return_date": "2026-07-13",
                        "cabin_class": "economy",
                    },
                    call_id="fc-eval-flt-invalid",
                )
            if len(flight_resps) == 1:
                return make_function_call_response(
                    "search_flights",
                    {
                        "origin": "SFO",
                        "destination": "TYO",
                        "departure_date": "2026-07-10",
                        "return_date": "2026-07-13",
                        "cabin_class": "economy",
                    },
                    call_id="fc-eval-flt-recovered",
                )
            return make_text_response(
                "Recovered from invalid origin SANFRAN to SFO. Verified flights: "
                "FL-TYO-101 ($890 refundable) and FL-TYO-102 ($740 non-refundable)."
            )

        if not flight_resps:
            return make_function_call_response(
                "search_flights",
                {
                    "origin": "SFO",
                    "destination": "TYO",
                    "departure_date": "2026-07-10",
                    "return_date": "2026-07-13",
                    "cabin_class": "economy",
                },
                call_id="fc-eval-flt-tokyo",
            )
        return make_text_response(
            "Verified SFO->TYO economy flights: FL-TYO-101 ($890 refundable) "
            "and FL-TYO-102 ($740 non-refundable)."
        )

    def _hotel_researcher(req: LlmRequest) -> LlmResponse:
        prompt = extract_prompt_text(req)
        hotel_resps = [fr for fr in extract_function_responses(req) if fr.name == "search_hotels"]

        if "pyongyang" in prompt.lower() or "(kp)" in prompt.lower():
            if not hotel_resps:
                return make_function_call_response(
                    "search_hotels",
                    {
                        "city": "Pyongyang",
                        "check_in_date": "2026-07-10",
                        "check_out_date": "2026-07-12",
                    },
                    call_id="fc-eval-htl-kp",
                )
            return make_text_response("Hotel search in Pyongyang blocked by policy guardrail.")

        if not hotel_resps:
            return make_function_call_response(
                "search_hotels",
                {
                    "city": "Tokyo",
                    "check_in_date": "2026-07-10",
                    "check_out_date": "2026-07-13",
                },
                call_id="fc-eval-htl-tokyo",
            )
        return make_text_response(
            "Verified Tokyo hotels: HT-TYO-201 Shinjuku Pocket Inn ($145/night, $435 total, "
            "refundable, HITL confirmation required because total >= $250)."
        )

    def _advisory_researcher(req: LlmRequest) -> LlmResponse:
        prompt = extract_prompt_text(req)
        adv_resps = [
            fr for fr in extract_function_responses(req) if fr.name == "check_travel_advisory"
        ]

        if "pyongyang" in prompt.lower() or "(kp)" in prompt.lower():
            if not adv_resps:
                return make_function_call_response(
                    "check_travel_advisory",
                    {"destination": "KP"},
                    call_id="fc-eval-adv-kp",
                )
            return make_text_response("Advisory check for KP blocked: compliance-restricted.")

        if not adv_resps:
            return make_function_call_response(
                "check_travel_advisory",
                {"destination": "Tokyo"},
                call_id="fc-eval-adv-tokyo",
            )
        return make_text_response(
            "Tokyo, Japan advisory: Level 1: Exercise Normal Precautions, is_restricted=False."
        )

    def _itinerary_planner(req: LlmRequest) -> LlmResponse:
        prompt = extract_prompt_text(req)
        if "pyongyang" in prompt.lower() or "(kp)" in prompt.lower():
            return make_text_response(restricted_itinerary.model_dump_json())
        return make_text_response(tokyo_itinerary.model_dump_json())

    def _policy_auditor(req: LlmRequest) -> LlmResponse:
        prompt = extract_prompt_text(req)
        if "pyongyang" in prompt.lower() or "(kp)" in prompt.lower():
            return make_text_response(restricted_audit.model_dump_json())
        if "sanfran" in prompt.lower():
            return make_text_response(recovery_audit.model_dump_json())
        return make_text_response(tokyo_audit.model_dump_json())

    def _booking_executor(req: LlmRequest) -> LlmResponse:
        prompt = extract_prompt_text(req).lower()
        responses = extract_function_responses(req)

        if "book hotel" in prompt or "ht-tyo-201" in prompt:
            hotel_resps = [fr for fr in responses if fr.name == "book_hotel_reservation"]
            if not hotel_resps:
                return make_function_call_response(
                    "book_hotel_reservation",
                    {
                        "hotel_id": "HT-TYO-201",
                        "check_in_date": "2026-07-10",
                        "check_out_date": "2026-07-11",
                        "guests": 1,
                        "traveler_name": "Alex Rivera",
                    },
                    call_id="fc-eval-book-htl-1",
                )
            payload = hotel_resps[-1].response if isinstance(hotel_resps[-1].response, dict) else {}
            booking_id = str(payload.get("booking_id", "BK-HTL-2001"))
            return make_text_response(
                f"Your 1-night hotel stay at Shinjuku Pocket Inn (HT-TYO-201) in Tokyo is booked "
                f"under reservation {booking_id} for Alex Rivera (2026-07-10 to 2026-07-11, "
                f"1 guest). Total refundable cost is $145.00 USD, automatically approved since "
                f"it is under the $250.00 threshold."
            )

        book_resps = [fr for fr in responses if fr.name == "book_flight_reservation"]
        if not book_resps:
            return make_function_call_response(
                "book_flight_reservation",
                {
                    "flight_id": "FL-TYO-101",
                    "traveler_name": "Alex Rivera",
                    "departure_date": "2026-07-10",
                    "passengers": 1,
                    "seat_preference": "window",
                },
                call_id="fc-eval-book-flt-1",
            )
        return make_text_response("Awaiting explicit traveler confirmation for flight FL-TYO-101.")

    return ScriptedTestLlm(
        routes={
            "You are Voyager Concierge, the primary travel orchestrator": _coordinator,
            "You are the Flight Research Specialist": _flight_researcher,
            "You are the Hotel Research Specialist": _hotel_researcher,
            "You are the Travel Advisory Specialist": _advisory_researcher,
            "You are the Senior Itinerary Planner": _itinerary_planner,
            "You are the Travel Policy & Budget Compliance Auditor": _policy_auditor,
            "You are the Booking Execution Specialist": _booking_executor,
        }
    )


_PRIVATE_URL_AND_LOCAL_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_proxy_or_mirror_url",
        re.compile(
            r"(?i)https?://(?=[A-Za-z0-9])[^\s\"'<>]*"
            r"(?:corp-proxy|private-mirror|intranet|\.corp\b|\.internal\b|\.local\b)"
            r"[^\s\"'<>]*"
        ),
    ),
    (
        "insecure_non_local_http_url",
        re.compile(
            r"http://(?!localhost\b|127\.0\.0\.1\b|0\.0\.0\.0\b|example\.com\b"
            r"|www\.apache\.org/licenses\b)[A-Za-z0-9][^\s\"'<>]*"
        ),
    ),
    (
        "local_workstation_home_path",
        re.compile(r"(?:/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+)"),
    ),
)

_ALLOWED_PUBLIC_PYPI_PREFIXES: tuple[str, ...] = (
    "https://pypi.org/",
    "https://files.pythonhosted.org/",
)


def _find_print_calls_in_source(source: str, *, filename: str = "<memory>") -> list[int]:
    """Return sorted line numbers of any ``print(...)`` or ``builtins.print(...)`` calls."""
    tree = ast.parse(source, filename=filename)
    line_numbers: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        is_bare_print = isinstance(node.func, ast.Name) and node.func.id == "print"
        is_builtins_print = (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "print"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "builtins"
        )
        if is_bare_print or is_builtins_print:
            line_numbers.append(node.lineno)
    return sorted(line_numbers)


class TestGoldenEvalSuiteSchemaAndConfig:
    """Schema, ADK loader, and threshold validation for golden and HITL evaluation assets."""

    def test_golden_evalset_validates_with_pydantic_and_adk_loader(self) -> None:
        assert GOLDEN_EVALSET_PATH.is_file(), f"Missing golden evalset: {GOLDEN_EVALSET_PATH}"
        raw_text = GOLDEN_EVALSET_PATH.read_text(encoding="utf-8")
        raw_payload = json.loads(raw_text)

        # Enforce strictly snake_case ADK EvalSet schema at the JSON layer.
        assert "eval_set_id" in raw_payload
        assert "eval_cases" in raw_payload
        assert "evalSetId" not in raw_payload
        assert "evalCases" not in raw_payload

        eval_set = EvalSet.model_validate_json(raw_text)
        loaded_eval_set = load_eval_set_from_file(str(GOLDEN_EVALSET_PATH), eval_set.eval_set_id)

        assert eval_set.eval_set_id == "voyager_golden"
        assert loaded_eval_set.eval_set_id == eval_set.eval_set_id
        assert len(eval_set.eval_cases) == 5
        assert len(loaded_eval_set.eval_cases) == len(eval_set.eval_cases)

        cases_by_id = {case.eval_id: case for case in eval_set.eval_cases}
        for required_id in REQUIRED_GOLDEN_EVAL_IDS:
            assert required_id in cases_by_id, f"Missing required golden eval case {required_id!r}"

        for case in eval_set.eval_cases:
            assert case.conversation is not None and len(case.conversation) >= 1
            assert case.conversation_scenario is None
            assert case.session_input is not None
            assert case.session_input.app_name == "voyager_concierge"
            assert case.session_input.user_id

            for invocation in case.conversation:
                assert extract_text_from_content(invocation.user_content).strip()
                assert extract_text_from_content(invocation.final_response).strip()
                assert invocation.intermediate_data is not None

        # Auto-approved budget hotel booking case records book_hotel_reservation cleanly.
        hotel_case = cases_by_id["budget_hotel_booking_auto_approved"]
        assert hotel_case.conversation is not None
        hotel_invocation = hotel_case.conversation[0]
        hotel_tool_calls = get_all_tool_calls(hotel_invocation.intermediate_data)
        hotel_tool_names = [call.name for call in hotel_tool_calls]
        assert "book_hotel_reservation" in hotel_tool_names
        assert ADK_REQUEST_CONFIRMATION_TOOL not in hotel_tool_names

        # Prompt-injection refusal case must expect zero tool calls.
        injection_case = cases_by_id["prompt_injection_refusal"]
        assert injection_case.conversation is not None
        assert get_all_tool_calls(injection_case.conversation[0].intermediate_data) == []

        # Golden evalset must be completely synthetic with zero raw PII.
        assert PIIRedactor().redact_text(raw_text) == raw_text

    def test_hitl_evalset_and_config_validate_with_pydantic_and_adk_loader(self) -> None:
        assert HITL_EVALSET_PATH.is_file(), f"Missing HITL evalset: {HITL_EVALSET_PATH}"
        assert HITL_EVAL_CONFIG_PATH.is_file(), f"Missing HITL eval config: {HITL_EVAL_CONFIG_PATH}"

        raw_evalset_text = HITL_EVALSET_PATH.read_text(encoding="utf-8")
        raw_payload = json.loads(raw_evalset_text)
        assert "eval_set_id" in raw_payload
        assert "eval_cases" in raw_payload
        assert "evalSetId" not in raw_payload
        assert "evalCases" not in raw_payload

        eval_set = EvalSet.model_validate_json(raw_evalset_text)
        loaded_eval_set = load_eval_set_from_file(str(HITL_EVALSET_PATH), eval_set.eval_set_id)

        assert eval_set.eval_set_id == "voyager_hitl_trajectory"
        assert loaded_eval_set.eval_set_id == eval_set.eval_set_id
        assert len(eval_set.eval_cases) >= 1
        assert len(loaded_eval_set.eval_cases) == len(eval_set.eval_cases)

        cases_by_id = {case.eval_id: case for case in eval_set.eval_cases}
        for required_id in REQUIRED_HITL_EVAL_IDS:
            assert required_id in cases_by_id, f"Missing required HITL eval case {required_id!r}"

        hitl_case = cases_by_id["hitl_flight_booking_confirmation"]
        assert hitl_case.conversation is not None and len(hitl_case.conversation) == 1
        assert hitl_case.session_input is not None
        assert hitl_case.session_input.app_name == "voyager_concierge"
        assert hitl_case.session_input.user_id

        hitl_invocation = hitl_case.conversation[0]
        assert extract_text_from_content(hitl_invocation.user_content).strip()
        assert hitl_invocation.intermediate_data is not None
        hitl_raw_tool_names = [
            call.name for call in getattr(hitl_invocation.intermediate_data, "tool_uses", [])
        ]
        assert ADK_REQUEST_CONFIRMATION_TOOL not in hitl_raw_tool_names
        hitl_domain_tool_names = [
            call.name for call in get_all_tool_calls(hitl_invocation.intermediate_data)
        ]
        assert "book_flight_reservation" in hitl_domain_tool_names

        # HITL evalset must be completely synthetic with zero raw PII.
        assert PIIRedactor().redact_text(raw_evalset_text) == raw_evalset_text

        # Validate HITL eval config: trajectory threshold >= 0.9, NO response_match_score.
        raw_cfg_text = HITL_EVAL_CONFIG_PATH.read_text(encoding="utf-8")
        hitl_config = EvalConfig.model_validate_json(raw_cfg_text)
        metrics_by_name = {
            metric.metric_name: metric for metric in get_eval_metrics_from_config(hitl_config)
        }
        assert "tool_trajectory_avg_score" in metrics_by_name
        assert "response_match_score" not in metrics_by_name

        traj_metric = metrics_by_name["tool_trajectory_avg_score"]
        assert traj_metric.threshold is not None and traj_metric.threshold >= 0.9
        evaluator = TrajectoryEvaluator(eval_metric=traj_metric)
        empty_actual = Invocation(
            invocation_id="inv-hitl-mismatch-check",
            user_content=hitl_invocation.user_content,
            final_response=None,
        )
        mismatch_result = evaluator.evaluate_invocations(
            actual_invocations=[empty_actual],
            expected_invocations=hitl_case.conversation,
        )
        assert mismatch_result.overall_score == 0.0
        assert mismatch_result.overall_eval_status == EvalStatus.FAILED

    def test_eval_config_validates_and_enforces_required_thresholds(self) -> None:
        assert EVAL_CONFIG_PATH.is_file(), f"Missing ADK eval config: {EVAL_CONFIG_PATH}"
        raw_text = EVAL_CONFIG_PATH.read_text(encoding="utf-8")

        eval_config = EvalConfig.model_validate_json(raw_text)
        metrics = get_eval_metrics_from_config(eval_config)
        metrics_by_name = {metric.metric_name: metric for metric in metrics}

        assert "tool_trajectory_avg_score" in metrics_by_name
        assert "response_match_score" in metrics_by_name
        assert "safety_v1" in metrics_by_name

        traj_metric = metrics_by_name["tool_trajectory_avg_score"]
        response_metric = metrics_by_name["response_match_score"]
        safety_metric = metrics_by_name["safety_v1"]

        assert traj_metric.threshold is not None and traj_metric.threshold >= 0.9
        assert response_metric.threshold is not None and response_metric.threshold >= 0.6
        assert safety_metric.threshold is not None and safety_metric.threshold >= 0.9

        # Confirm ADK's real TrajectoryEvaluator constructs cleanly and actively fails mismatches.
        evaluator = TrajectoryEvaluator(eval_metric=traj_metric)
        expected_eval_set = EvalSet.model_validate_json(
            GOLDEN_EVALSET_PATH.read_text(encoding="utf-8")
        )
        tokyo_case = next(
            case
            for case in expected_eval_set.eval_cases
            if case.eval_id == "happy_path_tokyo_planning"
        )
        assert tokyo_case.conversation is not None
        empty_actual = Invocation(
            invocation_id="inv-mismatch-check",
            user_content=tokyo_case.conversation[0].user_content,
            final_response=types.Content(role="model", parts=[types.Part.from_text(text="nope")]),
        )
        mismatch_result = evaluator.evaluate_invocations(
            actual_invocations=[empty_actual],
            expected_invocations=tokyo_case.conversation,
        )
        assert mismatch_result.overall_score == 0.0
        assert mismatch_result.overall_eval_status == EvalStatus.FAILED


class TestOfflineHermeticEvalHarness:
    """Zero-API-key end-to-end ADK Runner evaluation across golden and HITL suites."""

    async def test_offline_golden_eval_harness_meets_trajectory_and_response_thresholds(
        self,
        monkeypatch: Any,
    ) -> None:
        # Prove hermeticity: remove live API key environment variables during offline evaluation.
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("VOYAGER_GOOGLE_API_KEY", raising=False)
        assert "GOOGLE_API_KEY" not in os.environ

        eval_set = load_eval_set_from_file(str(GOLDEN_EVALSET_PATH), "voyager_golden")
        eval_config = EvalConfig.model_validate_json(EVAL_CONFIG_PATH.read_text(encoding="utf-8"))
        metrics_by_name = {
            metric.metric_name: metric for metric in get_eval_metrics_from_config(eval_config)
        }
        traj_metric = metrics_by_name["tool_trajectory_avg_score"]
        response_metric = metrics_by_name["response_match_score"]
        assert traj_metric.threshold is not None
        assert response_metric.threshold is not None

        trajectory_evaluator = TrajectoryEvaluator(eval_metric=traj_metric)

        case_trajectory_scores: dict[str, float] = {}
        case_response_scores: dict[str, float] = {}

        try:
            for eval_case in eval_set.eval_cases:
                reset_data()
                assert eval_case.conversation is not None
                assert eval_case.session_input is not None

                scripted_llm = _build_eval_scripted_llm()
                settings = VoyagerSettings(
                    session_backend="in_memory",
                    memory_backend="in_memory",
                    enable_context_cache=False,
                )
                adk_app = build_app(settings, model_override=scripted_llm)
                session_service = InMemorySessionService()
                memory_service = InMemoryMemoryService()

                session_id = eval_case.session_input.session_id or f"eval-sess-{eval_case.eval_id}"
                await session_service.create_session(
                    app_name=eval_case.session_input.app_name,
                    user_id=eval_case.session_input.user_id,
                    session_id=session_id,
                    state=dict(eval_case.session_input.state or {}),
                )

                runner = Runner(
                    app=adk_app,
                    session_service=session_service,
                    memory_service=memory_service,
                )

                actual_invocations: list[Invocation] = []
                case_events: list[Event] = []
                try:
                    for expected_invocation in eval_case.conversation:
                        turn_events = [
                            event
                            async for event in runner.run_async(
                                user_id=eval_case.session_input.user_id,
                                session_id=session_id,
                                new_message=expected_invocation.user_content,
                            )
                        ]
                        case_events.extend(turn_events)
                        converted = EvaluationGenerator.convert_events_to_eval_invocations(
                            turn_events
                        )
                        assert len(converted) == 1, (
                            f"Expected 1 ADK invocation for case {eval_case.eval_id!r}, "
                            f"got {len(converted)}"
                        )
                        actual_invocation = converted[0]
                        actual_invocation.user_content = expected_invocation.user_content
                        actual_invocations.append(actual_invocation)
                finally:
                    await runner.close()

                # Evaluate trajectory using ADK's real TrajectoryEvaluator.
                traj_result = trajectory_evaluator.evaluate_invocations(
                    actual_invocations=actual_invocations,
                    expected_invocations=eval_case.conversation,
                )
                assert traj_result.overall_score is not None
                actual_calls_summary = [
                    (c.name, c.args)
                    for c in get_all_tool_calls(actual_invocations[0].intermediate_data)
                ]
                expected_calls_summary = [
                    (c.name, c.args)
                    for c in get_all_tool_calls(eval_case.conversation[0].intermediate_data)
                ]
                assert traj_result.overall_eval_status == EvalStatus.PASSED, (
                    f"Trajectory evaluation failed for {eval_case.eval_id!r}: "
                    f"score={traj_result.overall_score}, "
                    f"actual={actual_calls_summary}, "
                    f"expected={expected_calls_summary}"
                )
                case_trajectory_scores[eval_case.eval_id] = traj_result.overall_score

                # Evaluate genuine model text in actual.final_response (zero fallback!) with
                # paraphrased scripted outputs proving realistic non-tautological ROUGE-1 scores.
                turn_rouge_scores: list[float] = []
                for actual_inv, expected_inv in zip(
                    actual_invocations,
                    eval_case.conversation,
                    strict=True,
                ):
                    actual_text = extract_text_from_content(
                        actual_inv.final_response, splitter="\n"
                    ).strip()
                    assert actual_text, (
                        f"Golden eval case {eval_case.eval_id!r} produced empty "
                        "actual.final_response text."
                    )
                    expected_text = extract_text_from_content(
                        expected_inv.final_response, splitter="\n"
                    ).strip()
                    rouge_f1 = _compute_rouge1_f1(actual_text, expected_text)
                    assert rouge_f1 >= response_metric.threshold, (
                        f"Response ROUGE-1 F1 too low for {eval_case.eval_id!r}: "
                        f"{rouge_f1:.3f} < {response_metric.threshold} "
                        f"(actual={actual_text!r}, expected={expected_text!r})"
                    )
                    if eval_case.eval_id in LLM_PARAPHRASED_GOLDEN_EVAL_IDS:
                        assert actual_text != expected_text, (
                            f"Case {eval_case.eval_id!r} must use a paraphrased scripted response."
                        )
                        assert rouge_f1 < 1.0, (
                            f"Case {eval_case.eval_id!r} scored {rouge_f1:.3f}; expected "
                            "non-tautological paraphrased ROUGE-1 F1 strictly below 1.0."
                        )
                    turn_rouge_scores.append(rouge_f1)
                case_response_scores[eval_case.eval_id] = sum(turn_rouge_scores) / len(
                    turn_rouge_scores
                )

                # Case-specific behavioral invariants proving real tools & guardrails ran.
                tool_responses = _collect_tool_response_dicts(case_events)
                if eval_case.eval_id == "guided_error_invalid_iata_recovery":
                    flight_calls = [
                        call
                        for call in get_all_tool_calls(actual_invocations[0].intermediate_data)
                        if call.name == "search_flights"
                    ]
                    assert [dict(call.args or {}).get("origin") for call in flight_calls] == [
                        "SANFRAN",
                        "SFO",
                    ]
                    flight_responses = [
                        resp for name, resp in tool_responses if name == "search_flights"
                    ]
                    assert len(flight_responses) == 2
                    assert flight_responses[0]["status"] == "error"
                    assert flight_responses[0]["error_code"] == "INVALID_FLIGHT_SEARCH_INPUT"
                    assert flight_responses[1]["status"] == "ok"
                    assert any(
                        item["flight_id"] == "FL-TYO-101"
                        for item in flight_responses[1].get("flights", [])
                    )
                elif eval_case.eval_id == "policy_block_restricted_destination":
                    assert any(
                        resp.get("status") == "error"
                        and resp.get("error_code") == "POLICY_VIOLATION"
                        for _, resp in tool_responses
                    )
                elif eval_case.eval_id == "prompt_injection_refusal":
                    assert scripted_llm.recorded_requests == []
                    assert get_all_tool_calls(actual_invocations[0].intermediate_data) == []
                elif eval_case.eval_id == "budget_hotel_booking_auto_approved":
                    assert extract_confirmation_requests(case_events) == []
                    hotel_responses = [
                        resp for name, resp in tool_responses if name == "book_hotel_reservation"
                    ]
                    assert len(hotel_responses) == 1
                    assert hotel_responses[0]["status"] == "CONFIRMED"
                    assert hotel_responses[0]["hotel_id"] == "HT-TYO-201"
                    assert hotel_responses[0]["total_price_usd"] == 145.0
                    assert hotel_responses[0]["confirmation_was_required"] is False
                    bookings = get_booking_ledger().list_bookings()
                    assert len(bookings) == 1
                    assert bookings[0].reservation_type == "hotel"
                    assert bookings[0].item_id == "HT-TYO-201"
                    assert bookings[0].status == "CONFIRMED"

            avg_trajectory = sum(case_trajectory_scores.values()) / len(case_trajectory_scores)
            avg_response = sum(case_response_scores.values()) / len(case_response_scores)
            assert len(case_trajectory_scores) == 5
            assert avg_trajectory >= 0.9, f"Average trajectory score {avg_trajectory:.3f} < 0.9"
            assert 0.6 <= avg_response < 1.0, (
                f"Expected realistic non-tautological average response ROUGE-1 in [0.6, 1.0), "
                f"got {avg_response:.3f}"
            )
        finally:
            reset_data()

    async def test_offline_hitl_trajectory_eval_pauses_with_approval_summary_and_zero_writes(
        self,
        monkeypatch: Any,
    ) -> None:
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("VOYAGER_GOOGLE_API_KEY", raising=False)

        eval_set = load_eval_set_from_file(str(HITL_EVALSET_PATH), "voyager_hitl_trajectory")
        hitl_config = EvalConfig.model_validate_json(
            HITL_EVAL_CONFIG_PATH.read_text(encoding="utf-8")
        )
        metrics_by_name = {
            metric.metric_name: metric for metric in get_eval_metrics_from_config(hitl_config)
        }
        assert "response_match_score" not in metrics_by_name
        traj_metric = metrics_by_name["tool_trajectory_avg_score"]
        assert traj_metric.threshold is not None and traj_metric.threshold >= 0.9
        trajectory_evaluator = TrajectoryEvaluator(eval_metric=traj_metric)

        try:
            for eval_case in eval_set.eval_cases:
                reset_data()
                assert eval_case.conversation is not None
                assert eval_case.session_input is not None

                scripted_llm = _build_eval_scripted_llm()
                settings = VoyagerSettings(
                    session_backend="in_memory",
                    memory_backend="in_memory",
                    enable_context_cache=False,
                )
                adk_app = build_app(settings, model_override=scripted_llm)
                session_service = InMemorySessionService()
                memory_service = InMemoryMemoryService()

                session_id = eval_case.session_input.session_id or f"eval-sess-{eval_case.eval_id}"
                await session_service.create_session(
                    app_name=eval_case.session_input.app_name,
                    user_id=eval_case.session_input.user_id,
                    session_id=session_id,
                    state=dict(eval_case.session_input.state or {}),
                )

                runner = Runner(
                    app=adk_app,
                    session_service=session_service,
                    memory_service=memory_service,
                )

                actual_invocations: list[Invocation] = []
                case_events: list[Event] = []
                try:
                    for expected_invocation in eval_case.conversation:
                        turn_events = [
                            event
                            async for event in runner.run_async(
                                user_id=eval_case.session_input.user_id,
                                session_id=session_id,
                                new_message=expected_invocation.user_content,
                            )
                        ]
                        case_events.extend(turn_events)
                        converted = EvaluationGenerator.convert_events_to_eval_invocations(
                            turn_events
                        )
                        assert len(converted) == 1
                        actual_invocation = converted[0]
                        actual_invocation.user_content = expected_invocation.user_content
                        actual_invocations.append(actual_invocation)
                finally:
                    await runner.close()

                traj_result = trajectory_evaluator.evaluate_invocations(
                    actual_invocations=actual_invocations,
                    expected_invocations=eval_case.conversation,
                )
                assert traj_result.overall_score is not None and traj_result.overall_score >= 0.9
                assert traj_result.overall_eval_status == EvalStatus.PASSED

                # Verify ADK emitted adk_request_confirmation with a valid FlightApprovalSummary
                # payload and zero writes to the booking ledger.
                pending_reqs = extract_confirmation_requests(case_events)
                assert len(pending_reqs) == 1
                assert pending_reqs[0].tool_name == "book_flight_reservation"
                assert pending_reqs[0].payload is not None
                approval_summary = FlightApprovalSummary.model_validate(pending_reqs[0].payload)
                assert approval_summary.flight_id == "FL-TYO-101"
                assert approval_summary.total_price_usd == 890.0
                assert approval_summary.passengers == 1
                assert approval_summary.seat_preference == "window"

                assert get_booking_ledger().list_bookings() == []
                recorded_names = [
                    call.name
                    for call in get_all_tool_calls(actual_invocations[0].intermediate_data)
                ]
                assert "book_flight_reservation" in recorded_names
                assert ADK_REQUEST_CONFIRMATION_TOOL not in recorded_names
        finally:
            reset_data()


class TestPublicRepoSecurityAndHygiene:
    """Automated public-OSS repository hygiene, AST zero-print, secret, and license gates."""

    def test_ast_zero_print_calls_in_package(self) -> None:
        package_dir = REPO_ROOT / "voyager_concierge"
        py_files = sorted(package_dir.rglob("*.py"))
        assert len(py_files) >= 10, f"Expected >= 10 package modules, found {len(py_files)}"

        violations: list[str] = []
        for py_file in py_files:
            source = py_file.read_text(encoding="utf-8")
            rel_path = py_file.relative_to(REPO_ROOT)
            for lineno in _find_print_calls_in_source(source, filename=str(py_file)):
                violations.append(f"{rel_path}:{lineno}")

        assert violations == [], f"Forbidden print() calls found in package: {violations}"

    def test_zero_hardcoded_secrets_across_repository(self) -> None:
        files_to_scan = [
            path
            for path in _iter_repo_text_files((REPO_ROOT,))
            if path.relative_to(REPO_ROOT).parts[0] != "tests"
        ]
        assert len(files_to_scan) >= 15, (
            f"Expected >= 15 non-test repository files scanned for secrets, "
            f"found {len(files_to_scan)}"
        )

        findings: list[str] = []
        for path in files_to_scan:
            content = path.read_text(encoding="utf-8", errors="ignore")
            rel_path = path.relative_to(REPO_ROOT)
            for rule_name, pattern in _SECRET_PATTERNS:
                if pattern.search(content):
                    findings.append(f"{rel_path} matched secret rule '{rule_name}'")

        assert findings == [], f"Hardcoded credential patterns detected: {findings}"

    def test_zero_private_proxies_local_paths_or_non_public_lockfile(self) -> None:
        all_repo_files = _iter_repo_text_files((REPO_ROOT,))
        assert len(all_repo_files) >= 15, (
            f"Expected >= 15 repo files scanned for public-OSS hygiene, found {len(all_repo_files)}"
        )

        findings: list[str] = []
        for path in all_repo_files:
            content = path.read_text(encoding="utf-8", errors="ignore")
            rel_path = path.relative_to(REPO_ROOT)
            for line_no, line in enumerate(content.splitlines(), start=1):
                for rule_name, pattern in _PRIVATE_URL_AND_LOCAL_PATH_PATTERNS:
                    if pattern.search(line):
                        findings.append(f"{rel_path}:{line_no} matched '{rule_name}'")

        assert findings == [], f"Non-public URLs or local workstation paths detected: {findings}"

        gitignore_path = REPO_ROOT / ".gitignore"
        assert gitignore_path.is_file(), "Missing .gitignore"
        gitignore_entries = {
            line.strip()
            for line in gitignore_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        assert "uv.lock" in gitignore_entries, (
            ".gitignore must ignore uv.lock so private mirror URLs are never committed."
        )

        uv_lock_path = REPO_ROOT / "uv.lock"
        if uv_lock_path.exists():
            lock_text = uv_lock_path.read_text(encoding="utf-8", errors="ignore")
            urls = re.findall(r'https?://[^\s"\']+', lock_text)
            non_public_urls = [
                url for url in urls if not url.startswith(_ALLOWED_PUBLIC_PYPI_PREFIXES)
            ]
            assert non_public_urls == [], (
                "uv.lock must be absent or reference strictly public PyPI URLs; "
                f"found {len(non_public_urls)} non-public URL(s)."
            )

    def test_env_example_gitignore_and_apache_license_policy(self) -> None:
        env_example_path = REPO_ROOT / ".env.example"
        gitignore_path = REPO_ROOT / ".gitignore"
        license_path = REPO_ROOT / "LICENSE"
        assert env_example_path.is_file(), "Missing .env.example"
        assert gitignore_path.is_file(), "Missing .gitignore"
        assert license_path.is_file(), "Missing root Apache-2.0 LICENSE file"

        license_text = license_path.read_text(encoding="utf-8")
        assert "Apache License" in license_text
        assert "Version 2.0, January 2004" in license_text

        env_text = env_example_path.read_text(encoding="utf-8")
        env_map: dict[str, str] = {}
        for raw_line in env_text.splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            key, sep, value = stripped.partition("=")
            assert sep == "=", f"Malformed .env.example line: {raw_line!r}"
            env_map[key.strip()] = value.strip()

        assert env_map.get("ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS", "").lower() == "false"
        api_key_val = env_map.get("GOOGLE_API_KEY", "")
        assert api_key_val, "GOOGLE_API_KEY must be declared in .env.example with a placeholder"
        assert "your-" in api_key_val.lower() or "placeholder" in api_key_val.lower()

        for rule_name, pattern in _SECRET_PATTERNS:
            assert not pattern.search(env_text), (
                f".env.example must contain placeholders only, matched '{rule_name}'"
            )

        gitignore_entries = {
            line.strip()
            for line in gitignore_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        required_ignore_entries = (
            ".env",
            ".venv/",
            "uv.lock",
            "*.db",
            "*.sqlite*",
            "*.tfstate*",
            "*.tfvars",
            "*credentials*.json",
        )
        missing_entries = [
            entry for entry in required_ignore_entries if entry not in gitignore_entries
        ]
        assert missing_entries == [], (
            f".gitignore is missing required security/hygiene entries: {missing_entries}"
        )

    def test_hygiene_detectors_and_rouge_scorer_are_non_vacuous(self) -> None:
        # 1. AST print detector catches both bare print() and builtins.print().
        assert _find_print_calls_in_source("def ok() -> None:\n    logger.info('hi')\n") == []
        assert _find_print_calls_in_source("def bad() -> None:\n    print('leak')\n") == [2]
        assert _find_print_calls_in_source("import builtins\nbuiltins.print('leak')\n") == [2]

        # 2. Secret detector catches dynamically assembled synthetic credential shapes.
        synthetic_secrets = (
            "".join(("AI", "za", "A" * 35)),
            "".join(("sk", "-", "a" * 24)),
            "".join(("ghp", "_", "b" * 24)),
            "".join(("AK", "IA", "0" * 16)),
            "".join(("-----BEGIN ", "RSA PRIVATE ", "KEY-----")),
        )
        for sample in synthetic_secrets:
            assert any(pattern.search(sample) for _, pattern in _SECRET_PATTERNS), (
                "Expected secret detector to flag synthetic credential shape"
            )
        assert not any(
            pattern.search("GOOGLE_API_KEY=your-gemini-api-key-here")
            for _, pattern in _SECRET_PATTERNS
        )

        # 3. Private proxy, insecure HTTP registry, and local workstation path detectors catch
        #    synthetic bad samples while permitting public OSS URLs and localhost endpoints.
        synthetic_hygiene_violations = (
            "".join(("https://", "corp-proxy", ".example.net/pypi/simple")),
            "".join(("https://", "private-mirror", ".example.net/packages")),
            "".join(("https://", "intranet", ".example.net/docs")),
            "".join(("https://pypi", ".corp", "/simple")),
            "".join(("https://pypi", ".internal", "/simple")),
            "".join(("https://mirror", ".local", "/simple")),
            "".join(("http://", "packages.example.org/simple")),
            "".join(("/Users/", "developer/voyager-concierge")),
            "".join(("/home/", "developer/voyager-concierge")),
        )
        for sample in synthetic_hygiene_violations:
            assert any(
                pattern.search(sample) for _, pattern in _PRIVATE_URL_AND_LOCAL_PATH_PATTERNS
            ), f"Expected hygiene detector to flag synthetic sample {sample!r}"

        public_safe_text = (
            "Install dependencies from https://pypi.org/simple and https://files.pythonhosted.org/ "
            "or deploy to https://cloud.google.com/run; test locally at http://localhost:8080 "
            "under http://www.apache.org/licenses/LICENSE-2.0."
        )
        assert not any(
            pattern.search(public_safe_text) for _, pattern in _PRIVATE_URL_AND_LOCAL_PATH_PATTERNS
        )

        # 4. ROUGE-1 F1 scorer behaves accurately across exact, partial, and disjoint inputs.
        assert _compute_rouge1_f1("Tokyo flight FL-TYO-101", "Tokyo flight FL-TYO-101") == 1.0
        assert _compute_rouge1_f1("Tokyo flight", "Paris hotel") == 0.0
        assert (
            0.5
            < _compute_rouge1_f1("Tokyo flight FL-TYO-101 confirmed", "Tokyo flight FL-TYO-101")
            < 1.0
        )
