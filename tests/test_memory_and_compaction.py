"""Tests for persistent sessions, PII-scrubbed semantic memory, and async consolidation."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.adk.agents import InvocationContext, LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.events import Event, EventActions
from google.adk.memory import BaseMemoryService, InMemoryMemoryService
from google.adk.memory.base_memory_service import SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.models.llm_request import LlmRequest
from google.adk.plugins import BasePlugin
from google.adk.sessions import DatabaseSessionService, InMemorySessionService, Session
from google.genai import types

from tests.conftest import (
    JsonLogCapture,
    ScriptedTestLlm,
    SqliteTestUrls,
    extract_function_responses,
    extract_prompt_text,
    make_function_call_response,
    make_text_response,
)
from voyager_concierge.config import VoyagerSettings
from voyager_concierge.memory import (
    AsyncMemoryConsolidator,
    MemoryConsolidationJob,
    SqliteTravelerMemoryService,
    build_async_sqlite_url,
    create_memory_service,
    create_session_service,
    extract_traveler_facts,
)
from voyager_concierge.observability.redaction import PIIRedactor


class TestSessionServiceFactory:
    """Task 4.1: Persistent session service creation, validation, and cross-restart persistence."""

    async def test_sqlite_backend_auto_creates_parent_directories(
        self,
        tmp_path: Path,
    ) -> None:
        nested_db = tmp_path / "deep" / "nested" / "sessions.db"
        assert not nested_db.parent.exists()

        settings = VoyagerSettings(
            session_backend="sqlite",
            session_db_path=str(nested_db),
        )
        service = create_session_service(settings)
        try:
            assert isinstance(service, DatabaseSessionService)
            assert nested_db.parent.is_dir()
            assert service.db_engine.url.drivername == "sqlite+aiosqlite"
            assert Path(service.db_engine.url.database or "") == nested_db
        finally:
            if isinstance(service, DatabaseSessionService):
                await service.close()

    @pytest.mark.parametrize(
        "sync_url",
        [
            "sqlite:///data/sessions.db",
            "sqlite:////tmp/voyager_sessions.db",
            "sqlite:///:memory:",
            "sqlite+pysqlite:///data/sessions.db",
        ],
    )
    def test_rejects_synchronous_sqlite_urls_with_actionable_error(
        self,
        sync_url: str,
    ) -> None:
        settings = VoyagerSettings(
            session_backend="sqlite",
            session_db_path=sync_url,
        )
        with pytest.raises(ValueError, match=r"sqlite\+aiosqlite:///"):
            create_session_service(settings)

        with pytest.raises(ValueError, match=r"sqlite\+aiosqlite:///"):
            build_async_sqlite_url(sync_url)

    async def test_session_events_and_state_persist_across_separate_instances(
        self,
        tmp_sqlite_urls: SqliteTestUrls,
    ) -> None:
        settings = VoyagerSettings(
            session_backend="sqlite",
            session_db_path=str(tmp_sqlite_urls.session_db_path),
        )

        service_one = create_session_service(settings)
        assert isinstance(service_one, DatabaseSessionService)
        try:
            created = await service_one.create_session(
                app_name="voyager_concierge",
                user_id="traveler-42",
                session_id="sess-tokyo-001",
                state={"home_airport": "SFO"},
            )
            turn_event = Event(
                invocation_id="inv-001",
                author="user",
                content=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="Plan a 5-day autumn trip to Tokyo.")],
                ),
                actions=EventActions(
                    state_delta={
                        "destination": "Tokyo",
                        "budget_usd": 4200,
                    }
                ),
            )
            await service_one.append_event(created, turn_event)
        finally:
            await service_one.close()

        assert tmp_sqlite_urls.session_db_path.is_file()

        # Re-open with a completely separate DatabaseSessionService instance.
        service_two = create_session_service(settings)
        assert isinstance(service_two, DatabaseSessionService)
        try:
            reloaded = await service_two.get_session(
                app_name="voyager_concierge",
                user_id="traveler-42",
                session_id="sess-tokyo-001",
            )
            assert reloaded is not None
            assert reloaded.state["home_airport"] == "SFO"
            assert reloaded.state["destination"] == "Tokyo"
            assert reloaded.state["budget_usd"] == 4200
            assert len(reloaded.events) == 1
            event_content = reloaded.events[0].content
            assert event_content is not None and event_content.parts
            assert event_content.parts[0].text == "Plan a 5-day autumn trip to Tokyo."
        finally:
            await service_two.close()

    def test_vertex_ai_backend_constructs_vertex_session_service(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, Any] = {}

        class _FakeVertexAiSessionService:
            def __init__(
                self,
                project: str | None = None,
                location: str | None = None,
                agent_engine_id: str | None = None,
                *,
                express_mode_api_key: str | None = None,
            ) -> None:
                captured["project"] = project
                captured["location"] = location
                captured["agent_engine_id"] = agent_engine_id
                captured["express_mode_api_key"] = express_mode_api_key

        import voyager_concierge.memory.session_factory as session_factory_mod

        monkeypatch.setattr(
            session_factory_mod,
            "VertexAiSessionService",
            _FakeVertexAiSessionService,
        )

        settings = VoyagerSettings(
            session_backend="vertex_ai",
            gcp_project_id="voyager-demo-proj",
            gcp_location="europe-west1",
        )
        service = create_session_service(settings, agent_engine_id="987654321")
        assert isinstance(service, _FakeVertexAiSessionService)
        assert captured == {
            "project": "voyager-demo-proj",
            "location": "europe-west1",
            "agent_engine_id": "987654321",
            "express_mode_api_key": None,
        }

    def test_vertex_ai_backend_requires_gcp_project_id(self) -> None:
        settings = VoyagerSettings(
            session_backend="vertex_ai",
            gcp_project_id=None,
        )
        with pytest.raises(ValueError, match="gcp_project_id"):
            create_session_service(settings)

    def test_in_memory_backend_returns_in_memory_session_service(self) -> None:
        settings = VoyagerSettings(session_backend="in_memory")
        service = create_session_service(settings)
        assert isinstance(service, InMemorySessionService)

    def test_unknown_backend_raises_clear_value_error(self) -> None:
        bad_settings = SimpleNamespace(
            session_backend="redis",
            session_db_path="data/sessions.db",
            gcp_project_id=None,
            gcp_location="us-central1",
        )
        with pytest.raises(ValueError, match="Unsupported session_backend"):
            create_session_service(bad_settings)  # type: ignore[arg-type]


class TestSqliteTravelerMemoryService:
    """Task 4.2: SQLite semantic traveler memory with TF-IDF ranking and mandatory PII scrub."""

    async def test_add_search_tfidf_ranking_scoping_and_delete(
        self,
        tmp_sqlite_urls: SqliteTestUrls,
    ) -> None:
        service = SqliteTravelerMemoryService(db_path=tmp_sqlite_urls.memory_db_path)
        assert isinstance(service, BaseMemoryService)

        await service.add_memory(
            app_name="voyager_concierge",
            user_id="traveler-a",
            memories=[
                MemoryEntry(
                    id="mem-seat-diet",
                    author="user",
                    content=types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    "I always prefer window seats on nonstop flights "
                                    "and strict vegetarian meals with no shellfish."
                                )
                            )
                        ],
                    ),
                    custom_metadata={"category": "flight_preference"},
                ),
                MemoryEntry(
                    id="mem-hotel-kyoto",
                    author="user",
                    content=types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    "I love quiet boutique ryokan hotels in Kyoto near "
                                    "temples with late checkout."
                                )
                            )
                        ],
                    ),
                    custom_metadata={"category": "hotel_preference"},
                ),
                MemoryEntry(
                    id="mem-flight-general",
                    author="user",
                    content=types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text="I fly out of San Francisco airport for work trips."
                            )
                        ],
                    ),
                ),
            ],
        )

        # Different user must remain completely isolated.
        await service.add_memory(
            app_name="voyager_concierge",
            user_id="traveler-b",
            memories=[
                MemoryEntry(
                    id="mem-other-user",
                    author="user",
                    content=types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text="Window seats and vegetarian meals for traveler B."
                            )
                        ],
                    ),
                ),
            ],
        )

        # TF-IDF ranking: query specifically about window seats + vegetarian meals.
        response = await service.search_memory(
            app_name="voyager_concierge",
            user_id="traveler-a",
            query="vegetarian meals and window seats for flight",
        )
        assert isinstance(response, SearchMemoryResponse)
        assert len(response.memories) >= 1
        assert response.memories[0].id == "mem-seat-diet"
        # Other user's memory must never leak into traveler-a's results.
        assert all(entry.id != "mem-other-user" for entry in response.memories)

        # Query about Kyoto boutique hotels ranks hotel preference #1.
        hotel_response = await service.search_memory(
            app_name="voyager_concierge",
            user_id="traveler-a",
            query="quiet boutique ryokan hotel in Kyoto",
        )
        assert hotel_response.memories
        assert hotel_response.memories[0].id == "mem-hotel-kyoto"

        # Unrelated query yields empty list.
        empty_response = await service.search_memory(
            app_name="voyager_concierge",
            user_id="traveler-a",
            query="scuba diving certification Patagonia",
        )
        assert empty_response.memories == []

        # Delete specific memory and confirm it is gone while others remain.
        await service.delete_memory(
            app_name="voyager_concierge",
            user_id="traveler-a",
            memory_id="mem-seat-diet",
        )
        after_delete = await service.search_memory(
            app_name="voyager_concierge",
            user_id="traveler-a",
            query="vegetarian meals and window seats",
        )
        assert all(entry.id != "mem-seat-diet" for entry in after_delete.memories)
        still_present = await service.search_memory(
            app_name="voyager_concierge",
            user_id="traveler-a",
            query="boutique ryokan Kyoto",
        )
        assert [m.id for m in still_present.memories] == ["mem-hotel-kyoto"]

    async def test_session_and_events_ingestion_persist_across_restarts(
        self,
        tmp_sqlite_urls: SqliteTestUrls,
    ) -> None:
        service_one = SqliteTravelerMemoryService(db_path=tmp_sqlite_urls.memory_db_path)

        thought_part = types.Part(text="internal chain of thought should be ignored", thought=True)
        visible_part = types.Part.from_text(
            text="Home airport is SFO and I prefer Star Alliance lounges."
        )
        session = Session(
            id="sess-persist-1",
            app_name="voyager_concierge",
            user_id="traveler-persist",
            events=[
                Event(
                    id="evt-1",
                    invocation_id="inv-1",
                    author="user",
                    content=types.Content(role="user", parts=[thought_part, visible_part]),
                )
            ],
        )
        await service_one.add_session_to_memory(session)
        # Re-ingesting the same session is idempotent (no duplicate rows).
        await service_one.add_session_to_memory(session)

        await service_one.add_events_to_memory(
            app_name="voyager_concierge",
            user_id="traveler-persist",
            session_id="sess-persist-2",
            events=[
                Event(
                    id="evt-2",
                    invocation_id="inv-2",
                    author="user",
                    content=types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text="I have a peanut allergy and require gluten-free breakfast."
                            )
                        ],
                    ),
                )
            ],
            custom_metadata={"source": "incremental_delta"},
        )

        # Instantiate a brand-new SqliteTravelerMemoryService pointing to the same DB file.
        service_two = SqliteTravelerMemoryService(db_path=tmp_sqlite_urls.memory_db_path)
        lounge_hits = await service_two.search_memory(
            app_name="voyager_concierge",
            user_id="traveler-persist",
            query="Star Alliance lounges home airport SFO",
        )
        assert len(lounge_hits.memories) == 1
        assert lounge_hits.memories[0].id == "evt-1"
        text_out = lounge_hits.memories[0].content.parts[0].text  # type: ignore[index]
        assert "Star Alliance" in (text_out or "")
        assert "chain of thought" not in (text_out or "")

        allergy_hits = await service_two.search_memory(
            app_name="voyager_concierge",
            user_id="traveler-persist",
            query="peanut allergy gluten-free breakfast",
        )
        assert len(allergy_hits.memories) == 1
        assert allergy_hits.memories[0].id == "evt-2"
        assert allergy_hits.memories[0].custom_metadata.get("source") == "incremental_delta"

    async def test_mandatory_third_sink_pii_redaction_in_raw_sqlite_database(
        self,
        tmp_sqlite_urls: SqliteTestUrls,
    ) -> None:
        """Verify ZERO raw PII strings ever reach the raw SQLite file on disk."""
        raw_card = "4532-0151-1283-0366"
        raw_passport = "AB1234567"
        raw_mrz = "P<USADOE<<JANE<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<"
        raw_email = "jane.traveler@example.com"
        raw_phone = "+1 415-555-0199"
        raw_api_key = "".join(["AIza", "SyFakeTestKey0123456789abcdef"])
        raw_meta_passport = "Z9988776"
        raw_meta_secret = "".join(["sk-", "test-abcdef1234567890"])

        service = SqliteTravelerMemoryService(
            db_path=tmp_sqlite_urls.memory_db_path,
            redactor=PIIRedactor(),
        )
        await service.add_memory(
            app_name="voyager_concierge",
            user_id="traveler-pii",
            memories=[
                MemoryEntry(
                    id="mem-pii-1",
                    author=raw_email,
                    content=types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    "Prefer window seat on flight FL-TYO-101 to Tokyo. "
                                    f"Pay with card {raw_card}, passport number {raw_passport}, "
                                    f"MRZ {raw_mrz}, email {raw_email}, phone {raw_phone}, "
                                    f"and api key {raw_api_key}."
                                )
                            )
                        ],
                    ),
                    custom_metadata={
                        "passport_number": raw_meta_passport,
                        "api_key": raw_meta_secret,
                        "contact_note": f"Reach {raw_email} at {raw_phone}",
                    },
                )
            ],
        )

        # Inspect the raw SQLite database file directly via stdlib sqlite3.
        with sqlite3.connect(str(tmp_sqlite_urls.memory_db_path)) as conn:
            rows = conn.execute("SELECT * FROM traveler_memories").fetchall()

        assert len(rows) == 1
        raw_dump = "\n".join(str(cell) for row in rows for cell in row)

        # Zero raw PII anywhere in the table!
        for forbidden in (
            raw_card,
            raw_card.replace("-", ""),
            raw_passport,
            "P<USADOE<<JANE",
            raw_email,
            "415-555-0199",
            raw_api_key,
            raw_meta_passport,
            raw_meta_secret,
        ):
            assert forbidden not in raw_dump, f"Raw PII leaked to SQLite: {forbidden!r}"

        # Redacted markers MUST be stored.
        for marker in (
            "[REDACTED_CREDIT_CARD]",
            "[REDACTED_PASSPORT]",
            "[REDACTED_EMAIL]",
            "[REDACTED_PHONE]",
            "[REDACTED_API_KEY]",
        ):
            assert marker in raw_dump, f"Expected redaction marker missing: {marker!r}"

        # Benign domain identifiers stay intact for retrieval.
        assert "FL-TYO-101" in raw_dump
        assert "window seat" in raw_dump

        # Searching for raw PII returns zero matches; searching benign preferences succeeds.
        raw_pii_hits = await service.search_memory(
            app_name="voyager_concierge",
            user_id="traveler-pii",
            query=raw_email,
        )
        assert raw_pii_hits.memories == []

        benign_hits = await service.search_memory(
            app_name="voyager_concierge",
            user_id="traveler-pii",
            query="window seat Tokyo",
        )
        assert len(benign_hits.memories) == 1

    def test_create_memory_service_factory_backends(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # 1. sqlite backend
        nested_mem_db = tmp_path / "mem_dir" / "memory.db"
        sqlite_settings = VoyagerSettings(
            memory_backend="sqlite",
            memory_db_path=str(nested_mem_db),
        )
        redactor = PIIRedactor()
        sqlite_service = create_memory_service(sqlite_settings, redactor=redactor)
        assert isinstance(sqlite_service, SqliteTravelerMemoryService)
        assert nested_mem_db.parent.is_dir()

        # 2. in_memory backend
        in_memory_service = create_memory_service(VoyagerSettings(memory_backend="in_memory"))
        assert isinstance(in_memory_service, InMemoryMemoryService)

        # 3. vertex_ai backend (mocked)
        captured: dict[str, Any] = {}

        class _FakeVertexAiMemoryBankService:
            def __init__(
                self,
                project: str | None = None,
                location: str | None = None,
                agent_engine_id: str | None = None,
                *,
                express_mode_api_key: str | None = None,
                credentials: Any = None,
            ) -> None:
                captured["project"] = project
                captured["location"] = location
                captured["agent_engine_id"] = agent_engine_id
                captured["express_mode_api_key"] = express_mode_api_key
                captured["credentials"] = credentials

        import voyager_concierge.memory.traveler_memory as traveler_memory_mod

        monkeypatch.setattr(
            traveler_memory_mod,
            "VertexAiMemoryBankService",
            _FakeVertexAiMemoryBankService,
        )

        vertex_settings = VoyagerSettings(
            memory_backend="vertex_ai",
            gcp_project_id="voyager-memory-proj",
            gcp_location="us-central1",
        )
        vertex_service = create_memory_service(vertex_settings, agent_engine_id="456")
        assert isinstance(vertex_service, _FakeVertexAiMemoryBankService)
        assert captured == {
            "project": "voyager-memory-proj",
            "location": "us-central1",
            "agent_engine_id": "456",
            "express_mode_api_key": None,
            "credentials": None,
        }

        # Missing gcp_project_id raises ValueError
        with pytest.raises(ValueError, match="gcp_project_id"):
            create_memory_service(VoyagerSettings(memory_backend="vertex_ai", gcp_project_id=None))

        # 4. unknown backend raises ValueError
        bad_settings = SimpleNamespace(
            memory_backend="memcached",
            memory_db_path=str(nested_mem_db),
            gcp_project_id=None,
            gcp_location="us-central1",
            enable_cloud_dlp=False,
        )
        with pytest.raises(ValueError, match="Unsupported memory_backend"):
            create_memory_service(bad_settings)  # type: ignore[arg-type]


class _SlowRecordingMemoryService(BaseMemoryService):
    """Test double that sleeps on writes to prove non-blocking enqueue behavior."""

    def __init__(self, *, write_delay_seconds: float = 0.2) -> None:
        self.write_delay_seconds = write_delay_seconds
        self.written_entries: list[MemoryEntry] = []
        self.fail_next_count: int = 0
        self.write_calls: int = 0

    async def add_session_to_memory(self, session: Session) -> None:
        del session
        await asyncio.sleep(self.write_delay_seconds)

    async def add_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        memories: Sequence[MemoryEntry],
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        del app_name, user_id, custom_metadata
        self.write_calls += 1
        await asyncio.sleep(self.write_delay_seconds)
        if self.fail_next_count > 0:
            self.fail_next_count -= 1
            raise RuntimeError("Simulated transient SQLite lock timeout")
        self.written_entries.extend(memories)

    async def search_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
    ) -> SearchMemoryResponse:
        del app_name, user_id, query
        return SearchMemoryResponse(memories=list(self.written_entries))


class TestAsyncMemoryConsolidator:
    """Task 4.3: Non-blocking async memory consolidation, backpressure, and resilience."""

    async def test_enqueue_turn_is_non_blocking_under_200ms_memory_write_and_holds_task_ref(
        self,
    ) -> None:
        slow_memory = _SlowRecordingMemoryService(write_delay_seconds=0.2)
        consolidator = AsyncMemoryConsolidator(
            memory_service=slow_memory,
            redactor=PIIRedactor(),
            max_queue_size=16,
        )

        start = time.perf_counter()
        accepted = consolidator.enqueue_turn(
            app_name="voyager_concierge",
            user_id="traveler-fast",
            session_id="sess-fast-1",
            user_text=(
                "Please remember I always prefer window seats and vegetarian meals. "
                "My email is traveler@example.com and card is 4532-0151-1283-0366."
            ),
            assistant_text="Noted your flight and dietary preferences.",
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert accepted is True
        assert elapsed_ms < 50.0, f"enqueue_turn blocked for {elapsed_ms:.2f}ms (expected < 50ms)"
        # Strong background task reference MUST be held while worker is active.
        assert consolidator.active_task_count == 1
        assert consolidator.is_running is True

        await consolidator.flush(timeout=2.0)
        assert consolidator.processed_count == 1
        assert consolidator.persisted_facts_count >= 1
        assert len(slow_memory.written_entries) >= 1

        # Verify consolidator scrubbed PII BEFORE passing entries to memory_service.
        stored_text = "\n".join(
            part.text
            for entry in slow_memory.written_entries
            for part in (entry.content.parts or [])
            if part.text
        )
        assert "window seats" in stored_text.lower()
        assert "vegetarian" in stored_text.lower()
        assert "traveler@example.com" not in stored_text
        assert "4532-0151-1283-0366" not in stored_text

        await consolidator.shutdown()
        assert consolidator.active_task_count == 0
        assert consolidator.is_running is False

    async def test_extracts_facts_scrubs_pii_and_persists_to_sqlite_memory_service(
        self,
        tmp_sqlite_urls: SqliteTestUrls,
    ) -> None:
        memory_service = SqliteTravelerMemoryService(
            db_path=tmp_sqlite_urls.memory_db_path,
            redactor=PIIRedactor(),
        )
        consolidator = AsyncMemoryConsolidator(
            memory_service=memory_service,
            redactor=PIIRedactor(),
        )

        # Verify helper extracts meaningful preferences and skips pure chit-chat.
        extracted = extract_traveler_facts(
            "Hello there! I am based in Seattle and prefer nonstop flights in business class. "
            "I am allergic to shellfish."
        )
        assert len(extracted) >= 2
        assert any("nonstop" in fact.lower() for fact in extracted)
        assert any("shellfish" in fact.lower() for fact in extracted)

        assert isinstance(
            MemoryConsolidationJob(
                app_name="voyager_concierge",
                user_id="traveler-e2e",
                session_id="sess-e2e",
                user_text="I love boutique hotels.",
            ),
            MemoryConsolidationJob,
        )

        consolidator.enqueue_turn(
            app_name="voyager_concierge",
            user_id="traveler-e2e",
            session_id="sess-e2e",
            user_text=(
                "I prefer aisle seats on red-eye flights and quiet boutique hotels. "
                "My passport number is CD7654321 and phone is (415) 555-0199."
            ),
        )
        await consolidator.flush(timeout=2.0)

        hits = await memory_service.search_memory(
            app_name="voyager_concierge",
            user_id="traveler-e2e",
            query="aisle seats boutique hotels",
        )
        assert hits.memories
        top_text = hits.memories[0].content.parts[0].text or ""  # type: ignore[index]
        assert "aisle seats" in top_text.lower()
        assert "CD7654321" not in top_text
        assert "415" not in top_text

        await consolidator.shutdown()
        assert consolidator.active_task_count == 0

    async def test_queue_full_backpressure_drops_gracefully_and_logs_warning(
        self,
        json_log_capture: JsonLogCapture,
    ) -> None:
        slow_memory = _SlowRecordingMemoryService(write_delay_seconds=0.25)
        consolidator = AsyncMemoryConsolidator(
            memory_service=slow_memory,
            redactor=PIIRedactor(),
            max_queue_size=1,
        )

        # Enqueue back-to-back without yielding so the bounded queue fills immediately.
        first = consolidator.enqueue_turn(
            app_name="voyager_concierge",
            user_id="traveler-bp",
            session_id="sess-bp",
            user_text="I prefer window seats.",
        )
        second = consolidator.enqueue_turn(
            app_name="voyager_concierge",
            user_id="traveler-bp",
            session_id="sess-bp",
            user_text="I prefer vegan meals.",
        )

        assert first is True
        assert second is False
        assert consolidator.dropped_count == 1

        records = json_log_capture.records()
        warning_records = [
            rec
            for rec in records
            if rec.get("severity") == "WARNING"
            and rec.get("event_type") == "MEMORY_CONSOLIDATION_DROPPED"
        ]
        assert len(warning_records) == 1
        assert warning_records[0]["metadata"]["dropped_count"] == 1

        await consolidator.shutdown(drain=False)
        assert consolidator.active_task_count == 0

    async def test_worker_exception_increments_error_count_logs_error_and_stays_alive(
        self,
        json_log_capture: JsonLogCapture,
    ) -> None:
        flaky_memory = _SlowRecordingMemoryService(write_delay_seconds=0.01)
        flaky_memory.fail_next_count = 1
        consolidator = AsyncMemoryConsolidator(
            memory_service=flaky_memory,
            redactor=PIIRedactor(),
        )

        # Turn 1 fails inside memory_service.add_memory.
        consolidator.enqueue_turn(
            app_name="voyager_concierge",
            user_id="traveler-err",
            session_id="sess-err-1",
            user_text="I prefer quiet hotels near parks.",
        )
        # Turn 2 must still be processed by the SAME live worker!
        consolidator.enqueue_turn(
            app_name="voyager_concierge",
            user_id="traveler-err",
            session_id="sess-err-2",
            user_text="I prefer nonstop flights with window seats.",
        )

        await consolidator.flush(timeout=2.0)

        assert consolidator.error_count == 1
        assert consolidator.processed_count == 1
        assert consolidator.is_running is True
        assert len(flaky_memory.written_entries) >= 1
        persisted_texts = [
            part.text
            for entry in flaky_memory.written_entries
            for part in (entry.content.parts or [])
            if part.text
        ]
        assert any("nonstop" in text.lower() for text in persisted_texts)

        error_records = [
            rec
            for rec in json_log_capture.records()
            if rec.get("severity") == "ERROR"
            and rec.get("event_type") == "MEMORY_CONSOLIDATION_ERROR"
        ]
        assert len(error_records) == 1
        assert error_records[0]["metadata"]["error_count"] == 1

        await consolidator.shutdown()
        assert consolidator.active_task_count == 0

    async def test_fallback_to_add_events_for_in_memory_service_and_shutdown_rejects_new_turns(
        self,
    ) -> None:
        in_mem = InMemoryMemoryService()
        consolidator = AsyncMemoryConsolidator(
            memory_service=in_mem,
            redactor=PIIRedactor(),
        )
        consolidator.enqueue_turn(
            app_name="voyager_concierge",
            user_id="traveler-inmem",
            session_id="sess-inmem",
            user_text="I prefer aisle seats and gluten-free meals.",
        )
        await consolidator.flush(timeout=2.0)
        assert consolidator.error_count == 0
        assert consolidator.processed_count == 1

        hits = await in_mem.search_memory(
            app_name="voyager_concierge",
            user_id="traveler-inmem",
            query="aisle seats gluten-free",
        )
        assert hits.memories

        await consolidator.shutdown()
        assert consolidator.active_task_count == 0
        # After shutdown, enqueue_turn rejects cleanly without starting new tasks.
        assert (
            consolidator.enqueue_turn(
                app_name="voyager_concierge",
                user_id="traveler-inmem",
                session_id="sess-inmem",
                user_text="I prefer window seats.",
            )
            is False
        )
        assert consolidator.active_task_count == 0

    async def test_shutdown_cancels_slow_worker_cleanly_without_hanging(
        self,
        json_log_capture: JsonLogCapture,
    ) -> None:
        very_slow_memory = _SlowRecordingMemoryService(write_delay_seconds=2.0)
        consolidator = AsyncMemoryConsolidator(
            memory_service=very_slow_memory,
            redactor=PIIRedactor(),
        )
        consolidator.enqueue_turn(
            app_name="voyager_concierge",
            user_id="traveler-slow",
            session_id="sess-slow",
            user_text="I prefer nonstop flights.",
        )
        await asyncio.sleep(0.02)

        start = time.perf_counter()
        await consolidator.shutdown(drain=True, timeout=0.05)
        elapsed = time.perf_counter() - start

        assert elapsed < 0.5, f"shutdown took too long ({elapsed:.2f}s)"
        assert consolidator.active_task_count == 0
        assert consolidator.is_running is False
        assert any(
            rec.get("event_type") == "MEMORY_CONSOLIDATION_SHUTDOWN_TIMEOUT"
            for rec in json_log_capture.records()
        )


def _make_model_callback_context(*, session_id: str = "sess-budget-001") -> CallbackContext:
    """Create a real ADK CallbackContext for testing before_model_callback."""
    agent = LlmAgent(
        name="voyager_concierge",
        model=ScriptedTestLlm(default_text="ok"),
        instruction="Travel concierge.",
    )
    session = Session(
        id=session_id,
        app_name="voyager_concierge",
        user_id="traveler-budget",
    )
    inv_ctx = InvocationContext(
        session_service=InMemorySessionService(),
        invocation_id="inv-budget-001",
        agent=agent,
        session=session,
    )
    return CallbackContext(inv_ctx)


def _text_content(role: str, text: str) -> types.Content:
    return types.Content(role=role, parts=[types.Part.from_text(text=text)])


def _fc_content(*calls: tuple[str | None, str, dict[str, Any]]) -> types.Content:
    return types.Content(
        role="model",
        parts=[
            types.Part(function_call=types.FunctionCall(id=cid, name=name, args=args))
            for cid, name, args in calls
        ],
    )


def _fr_content(*responses: tuple[str | None, str, dict[str, Any]]) -> types.Content:
    return types.Content(
        role="user",
        parts=[
            types.Part(function_response=types.FunctionResponse(id=cid, name=name, response=resp))
            for cid, name, resp in responses
        ],
    )


def _assert_no_orphaned_tool_turns(contents: list[types.Content]) -> None:
    """Assert every function_response matches a preceding function_call (both id and id=None)."""
    seen_call_ids: set[str] = set()
    pending_unidentified_calls: list[str] = []

    for idx, content in enumerate(contents):
        parts = content.parts or []
        fcs = [p.function_call for p in parts if p.function_call is not None]
        frs = [p.function_response for p in parts if p.function_response is not None]

        if frs:
            assert idx > 0, f"Orphaned function_response at index 0: {frs}"
            for fr in frs:
                if fr.id is not None:
                    assert fr.id in seen_call_ids, (
                        f"Orphaned id-matched function_response id={fr.id!r} at index {idx}"
                    )
                else:
                    assert pending_unidentified_calls, (
                        f"Orphaned id=None function_response name={fr.name!r} at index {idx}"
                    )
                    if fr.name in pending_unidentified_calls:
                        pending_unidentified_calls.remove(fr.name)
                    else:
                        pytest.fail(
                            f"Orphaned id=None function_response name={fr.name!r} at index {idx}; "
                            f"unmatched calls={pending_unidentified_calls}"
                        )

        for fc in fcs:
            if fc.id is not None:
                seen_call_ids.add(fc.id)
            else:
                pending_unidentified_calls.append(fc.name or "")


class TestContextBudgetPlugin:
    """Task 5.2: Context token budgeting with strict tool-pair integrity across edge cases."""

    async def test_leaves_small_history_untouched_and_returns_none(
        self,
        json_log_capture: JsonLogCapture,
    ) -> None:
        from voyager_concierge.plugins.context_budget import ContextBudgetPlugin

        plugin = ContextBudgetPlugin(max_context_tokens=5000)
        assert isinstance(plugin, BasePlugin)

        original = [
            _text_content("user", "Hello, help me plan a Tokyo trip."),
            _text_content("model", "Sure! What dates are you considering?"),
            _text_content("user", "July 10 to July 15 from SFO."),
        ]
        request = LlmRequest(model="gemini-2.5-flash", contents=list(original))
        cb_ctx = _make_model_callback_context()

        result = await plugin.before_model_callback(callback_context=cb_ctx, llm_request=request)

        assert result is None
        assert len(request.contents) == len(original)
        assert request.contents == original
        assert not any(
            rec.get("event_type") == "CONTEXT_COMPACTED" for rec in json_log_capture.records()
        )

    async def test_trims_oldest_turns_preserves_latest_user_and_logs_compaction(
        self,
        json_log_capture: JsonLogCapture,
    ) -> None:
        from voyager_concierge.plugins.context_budget import (
            ContextBudgetPlugin,
            estimate_contents_tokens,
        )

        old_user = _text_content("user", "Old turn one: " + ("Tokyo hotels " * 40))
        old_model = _text_content("model", "Old reply one: " + ("Shinjuku options " * 40))
        mid_user = _text_content("user", "Old turn two: " + ("Paris flights " * 40))
        mid_model = _text_content("model", "Old reply two: " + ("CDG departures " * 40))
        latest_user = _text_content("user", "Latest question: book FL-TYO-101 please.")

        contents = [old_user, old_model, mid_user, mid_model, latest_user]
        full_tokens = estimate_contents_tokens(contents)
        latest_tokens = estimate_contents_tokens([latest_user])
        budget = latest_tokens + 20
        assert full_tokens > budget

        plugin = ContextBudgetPlugin(max_context_tokens=budget)
        request = LlmRequest(model="gemini-2.5-flash", contents=contents)
        original_list_ref = request.contents
        cb_ctx = _make_model_callback_context(session_id="sess-compact-log")

        result = await plugin.before_model_callback(callback_context=cb_ctx, llm_request=request)

        assert result is None
        assert request.contents is original_list_ref  # Mutated in place
        assert request.contents[-1] == latest_user
        assert estimate_contents_tokens(request.contents) <= budget
        assert len(request.contents) < 5

        compaction_logs = [
            rec
            for rec in json_log_capture.records()
            if rec.get("event_type") == "CONTEXT_COMPACTED"
        ]
        assert len(compaction_logs) == 1
        meta = compaction_logs[0]["metadata"]
        assert meta["tokens_before"] == full_tokens
        assert meta["tokens_after"] == estimate_contents_tokens(request.contents)
        assert meta["tokens_after"] < meta["tokens_before"]
        assert meta["dropped_turns"] >= 2
        assert compaction_logs[0]["session_id"] == "sess-compact-log"

    async def test_edge_case_a_trim_boundary_on_id_matched_function_response(self) -> None:
        """Edge case (a): boundary lands directly on a function_response with matching id."""
        from voyager_concierge.plugins.context_budget import (
            ContextBudgetPlugin,
            estimate_contents_tokens,
        )

        # Case a1: Completed tool exchange followed by latest user turn; budget fits
        # [fr, model, latest] but NOT [fc, fr, model, latest]. Must NOT orphan fr!
        old_user = _text_content("user", "Search flights SFO to HND " + ("context " * 25))
        fc = _fc_content(("call-101", "search_flights", {"origin": "SFO", "destination": "HND"}))
        fr = _fr_content(("call-101", "search_flights", {"flights": ["FL-TYO-101"]}))
        model_reply = _text_content("model", "Found FL-TYO-101 at $890.")
        latest_user = _text_content("user", "Tell me about Tokyo weather.")

        # Choose budget right between [fr, model_reply, latest_user] and
        # [fc, fr, model_reply, latest_user].
        naive_orphan_tokens = estimate_contents_tokens([fr, model_reply, latest_user])
        with_fc_tokens = estimate_contents_tokens([fc, fr, model_reply, latest_user])
        budget = (naive_orphan_tokens + with_fc_tokens) // 2

        plugin = ContextBudgetPlugin(max_context_tokens=budget)
        request = LlmRequest(
            model="gemini-2.5-flash",
            contents=[old_user, fc, fr, model_reply, latest_user],
        )
        cb_ctx = _make_model_callback_context()

        assert (
            await plugin.before_model_callback(callback_context=cb_ctx, llm_request=request) is None
        )
        _assert_no_orphaned_tool_turns(request.contents)
        assert request.contents[-1] == latest_user

        # Case a2: Active in-flight tool call at the tail [old_u, old_m, active_u, fc, fr].
        old_u = _text_content("user", "Very old request " + ("padding " * 60))
        old_m = _text_content("model", "Very old answer " + ("padding " * 60))
        active_u = _text_content("user", "Search flights to Tokyo.")
        active_fc = _fc_content(("call-active", "search_flights", {"destination": "TYO"}))
        active_fr = _fr_content(("call-active", "search_flights", {"status": "ok", "count": 5}))

        tight_budget = estimate_contents_tokens([active_fr]) + 2
        active_plugin = ContextBudgetPlugin(max_context_tokens=tight_budget)
        active_req = LlmRequest(
            model="gemini-2.5-flash",
            contents=[old_u, old_m, active_u, active_fc, active_fr],
        )
        assert (
            await active_plugin.before_model_callback(
                callback_context=cb_ctx, llm_request=active_req
            )
            is None
        )
        _assert_no_orphaned_tool_turns(active_req.contents)
        assert active_req.contents == [active_u, active_fc, active_fr]

    async def test_edge_case_b_trim_boundary_on_none_id_adjacent_pair(self) -> None:
        """Edge case (b): boundary lands on function_response with id=None (adjacent pair)."""
        from voyager_concierge.plugins.context_budget import (
            ContextBudgetPlugin,
            estimate_contents_tokens,
        )

        old_user = _text_content("user", "Find Tokyo hotels " + ("history " * 30))
        fc_none = _fc_content((None, "search_hotels", {"city": "Tokyo"}))
        fr_none = _fr_content((None, "search_hotels", {"hotels": ["HT-TYO-201"]}))
        model_reply = _text_content("model", "HT-TYO-201 is $145/night.")
        latest_user = _text_content("user", "Is it refundable?")

        naive_orphan_tokens = estimate_contents_tokens([fr_none, model_reply, latest_user])
        with_fc_tokens = estimate_contents_tokens([fc_none, fr_none, model_reply, latest_user])
        budget = (naive_orphan_tokens + with_fc_tokens) // 2

        plugin = ContextBudgetPlugin(max_context_tokens=budget)
        request = LlmRequest(
            model="gemini-2.5-flash",
            contents=[old_user, fc_none, fr_none, model_reply, latest_user],
        )
        cb_ctx = _make_model_callback_context()

        assert (
            await plugin.before_model_callback(callback_context=cb_ctx, llm_request=request) is None
        )
        _assert_no_orphaned_tool_turns(request.contents)
        assert request.contents[-1] == latest_user

        # Also test active tail with id=None pair where older turn is trimmed.
        stale_u = _text_content("user", "Old turn " + ("text " * 50))
        stale_m = _text_content("model", "Old reply " + ("text " * 50))
        cur_u = _text_content("user", "Check Tokyo advisory.")
        cur_fc = _fc_content((None, "check_travel_advisory", {"destination": "Tokyo"}))
        cur_fr = _fr_content((None, "check_travel_advisory", {"advisory_level": 1}))

        active_req = LlmRequest(
            model="gemini-2.5-flash",
            contents=[stale_u, stale_m, cur_u, cur_fc, cur_fr],
        )
        tight_plugin = ContextBudgetPlugin(
            max_context_tokens=estimate_contents_tokens([cur_fr]) + 1
        )
        assert (
            await tight_plugin.before_model_callback(
                callback_context=cb_ctx, llm_request=active_req
            )
            is None
        )
        _assert_no_orphaned_tool_turns(active_req.contents)
        assert active_req.contents == [cur_u, cur_fc, cur_fr]

    @pytest.mark.parametrize("use_ids", [True, False])
    async def test_edge_case_c_parallel_multi_call_batch_never_split(
        self,
        use_ids: bool,
    ) -> None:
        """Edge case (c): parallel [fc1, fc2] -> [fr1, fr2] (both combined and split Contents)."""
        from voyager_concierge.plugins.context_budget import (
            ContextBudgetPlugin,
            estimate_contents_tokens,
        )

        id1 = "par-1" if use_ids else None
        id2 = "par-2" if use_ids else None

        old_u = _text_content("user", "Old conversation " + ("noise " * 40))
        old_m = _text_content("model", "Old reply " + ("noise " * 40))
        cur_u = _text_content("user", "Research Tokyo flights and hotels in parallel.")
        par_fc = _fc_content(
            (id1, "search_flights", {"origin": "SFO", "destination": "TYO"}),
            (id2, "search_hotels", {"city": "Tokyo"}),
        )
        # Split responses across TWO consecutive Content messages so naive slicing can cut
        # directly between fr1 and fr2.
        par_fr1 = _fr_content((id1, "search_flights", {"flights": ["FL-TYO-101"]}))
        par_fr2 = _fr_content((id2, "search_hotels", {"hotels": ["HT-TYO-201"]}))
        cb_ctx = _make_model_callback_context()

        # 1. Active parallel batch at tail: boundary right between fr1 and fr2.
        between_budget = estimate_contents_tokens([par_fr2]) + 2
        req_active = LlmRequest(
            model="gemini-2.5-flash",
            contents=[old_u, old_m, cur_u, par_fc, par_fr1, par_fr2],
        )
        plugin = ContextBudgetPlugin(max_context_tokens=between_budget)
        assert (
            await plugin.before_model_callback(callback_context=cb_ctx, llm_request=req_active)
            is None
        )
        _assert_no_orphaned_tool_turns(req_active.contents)
        assert req_active.contents == [cur_u, par_fc, par_fr1, par_fr2]

        # 2. Completed parallel batch followed by another user turn (boundary between fr1 & fr2).
        combined_fr = _fr_content(
            (id1, "search_flights", {"flights": ["FL-TYO-101"]}),
            (id2, "search_hotels", {"hotels": ["HT-TYO-201"]}),
        )
        summary = _text_content("model", "Combined flight and hotel summary.")
        follow_up = _text_content("user", "Great, now estimate the budget.")
        for batch_items in (
            [cur_u, par_fc, par_fr1, par_fr2, summary, follow_up],
            [cur_u, par_fc, combined_fr, summary, follow_up],
        ):
            mid_budget = estimate_contents_tokens([par_fr2, summary, follow_up]) + 2
            req_done = LlmRequest(model="gemini-2.5-flash", contents=list(batch_items))
            plugin_done = ContextBudgetPlugin(max_context_tokens=mid_budget)
            assert (
                await plugin_done.before_model_callback(
                    callback_context=cb_ctx, llm_request=req_done
                )
                is None
            )
            _assert_no_orphaned_tool_turns(req_done.contents)
            assert req_done.contents[-1] == follow_up

    async def test_edge_case_d_chained_tool_turns_and_exhaustive_budget_sweep(self) -> None:
        """Edge case (d): user -> fc1 -> fr1 -> fc2 -> fr2 -> model across ALL cut budgets."""
        from voyager_concierge.plugins.context_budget import (
            ContextBudgetPlugin,
            estimate_contents_tokens,
        )

        cb_ctx = _make_model_callback_context()

        # 1. Single long chained turn where [fc1, fr1] is bulky and dropped as an atomic pair.
        u_chain = _text_content("user", "Plan Tokyo trip and estimate budget.")
        fc1 = _fc_content(("ch-1", "search_flights", {"origin": "SFO", "destination": "HND"}))
        fr1 = _fr_content(("ch-1", "search_flights", {"payload": "flight-data " * 60}))
        fc2 = _fc_content((None, "estimate_trip_budget", {"flight_price_usd": 890, "nights": 5}))
        fr2 = _fr_content((None, "estimate_trip_budget", {"total_estimated_cost_usd": 2400.0}))
        m_final = _text_content("model", "Your Tokyo trip totals $2,400 USD.")

        single_chain = [u_chain, fc1, fr1, fc2, fr2, m_final]
        keep_second_pair_budget = estimate_contents_tokens([u_chain, fc2, fr2, m_final]) + 2
        assert estimate_contents_tokens(single_chain) > keep_second_pair_budget

        req_single = LlmRequest(model="gemini-2.5-flash", contents=list(single_chain))
        plugin_single = ContextBudgetPlugin(max_context_tokens=keep_second_pair_budget)
        assert (
            await plugin_single.before_model_callback(
                callback_context=cb_ctx, llm_request=req_single
            )
            is None
        )
        _assert_no_orphaned_tool_turns(req_single.contents)
        assert req_single.contents == [u_chain, fc2, fr2, m_final]

        # 2. Exhaustive budget sweep across EVERY token threshold on a mixed multi-turn history
        #    containing id-matched, id=None, parallel batch, and chained tool turns!
        u_old = _text_content("user", "Compare Paris and London.")
        fc_par = _fc_content(
            ("p-1", "search_flights", {"origin": "JFK", "destination": "CDG"}),
            (None, "search_hotels", {"city": "Paris"}),
        )
        fr_par_1 = _fr_content(("p-1", "search_flights", {"flights": ["FL-PAR-201"]}))
        fr_par_2 = _fr_content((None, "search_hotels", {"hotels": ["HT-PAR-301"]}))
        m_old = _text_content("model", "Paris options ready.")
        u_latest = _text_content("user", "Now check Tokyo.")

        full_history = [
            u_old,
            fc_par,
            fr_par_1,
            fr_par_2,
            m_old,
            u_chain,
            fc1,
            fr1,
            fc2,
            fr2,
            m_final,
            u_latest,
        ]
        total_tokens = estimate_contents_tokens(full_history)

        for budget in range(1, total_tokens + 5, 3):
            sweep_req = LlmRequest(model="gemini-2.5-flash", contents=list(full_history))
            sweep_plugin = ContextBudgetPlugin(max_context_tokens=budget)
            result = await sweep_plugin.before_model_callback(
                callback_context=cb_ctx, llm_request=sweep_req
            )
            assert result is None
            assert len(sweep_req.contents) >= 1
            assert sweep_req.contents[-1] == u_latest
            _assert_no_orphaned_tool_turns(sweep_req.contents)


class TestMultiTurnPersistenceAndMemoryRecallE2E:
    """Task 7.3: Cross-runner persistent SQLite session + async memory recall E2E."""

    async def test_multi_turn_sqlite_session_and_async_memory_recall_across_runners(
        self,
        tmp_sqlite_urls: SqliteTestUrls,
    ) -> None:
        from google.adk.models.llm_response import LlmResponse

        from voyager_concierge.agent import build_runner

        raw_email = "secret.traveler@example.com"
        raw_card = "4532-0151-1283-0366"

        settings = VoyagerSettings(
            session_backend="sqlite",
            session_db_path=str(tmp_sqlite_urls.session_db_path),
            memory_backend="sqlite",
            memory_db_path=str(tmp_sqlite_urls.memory_db_path),
            enable_context_cache=False,
        )

        # ---- Runner #1: Turn 1 persists session state & enqueues async memory ----
        def _turn1_handler(req: LlmRequest) -> LlmResponse:
            responses = extract_function_responses(req)
            if not any(fr.name == "save_traveler_preference" for fr in responses):
                return make_function_call_response(
                    "save_traveler_preference",
                    {"category": "seat", "value": "window"},
                    call_id="fc-save-seat",
                )
            return make_text_response(
                "Saved your window seat preference and noted your vegetarian meals."
            )

        llm_1 = ScriptedTestLlm(responder=_turn1_handler)
        session_service_1 = create_session_service(settings)
        memory_service_1 = create_memory_service(settings)
        consolidator_1 = AsyncMemoryConsolidator(
            memory_service=memory_service_1,
            redactor=PIIRedactor(),
        )
        assert isinstance(session_service_1, DatabaseSessionService)
        assert isinstance(memory_service_1, SqliteTravelerMemoryService)

        runner_1 = build_runner(
            settings,
            model_override=llm_1,
            session_service=session_service_1,
            memory_service=memory_service_1,
            consolidator=consolidator_1,
        )
        try:
            await session_service_1.create_session(
                app_name="voyager_concierge",
                user_id="traveler-persist-e2e",
                session_id="sess-cross-runner-1",
            )
            turn1_events = [
                event
                async for event in runner_1.run_async(
                    user_id="traveler-persist-e2e",
                    session_id="sess-cross-runner-1",
                    new_message=types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    "Please remember I always prefer window seats on nonstop "
                                    "flights and vegetarian meals. "
                                    f"Contact {raw_email}, card {raw_card}."
                                )
                            )
                        ],
                    ),
                )
            ]
            assert turn1_events
            await consolidator_1.flush(timeout=3.0)
            assert consolidator_1.processed_count >= 1
            assert consolidator_1.persisted_facts_count >= 1
        finally:
            await runner_1.close()
            await session_service_1.close()

        assert tmp_sqlite_urls.session_db_path.is_file()
        assert tmp_sqlite_urls.memory_db_path.is_file()

        # Verify raw memory.db on disk has ZERO raw PII bytes.
        with sqlite3.connect(str(tmp_sqlite_urls.memory_db_path)) as conn:
            mem_rows = conn.execute(
                "SELECT content_text, custom_metadata_json FROM traveler_memories"
            ).fetchall()
        assert mem_rows
        raw_mem_dump = "\n".join(str(cell) for row in mem_rows for cell in row)
        assert raw_email not in raw_mem_dump
        assert raw_card not in raw_mem_dump
        assert "window seats" in raw_mem_dump.lower()

        # ---- Runner #2: Completely separate Runner/Services reading same SQLite DBs ----
        captured_turn2_prompt: list[str] = []
        captured_recall_result: list[dict[str, Any]] = []

        def _turn2_handler(req: LlmRequest) -> LlmResponse:
            responses = extract_function_responses(req)
            recall_resps = [fr for fr in responses if fr.name == "recall_traveler_preferences"]
            if not recall_resps:
                captured_turn2_prompt.append(extract_prompt_text(req))
                return make_function_call_response(
                    "recall_traveler_preferences",
                    {"query": "window seats nonstop flights vegetarian meals"},
                    call_id="fc-recall-prefs",
                )
            if isinstance(recall_resps[-1].response, dict):
                captured_recall_result.append(dict(recall_resps[-1].response))
            return make_text_response(
                "I remember you prefer window seats on nonstop flights and vegetarian meals."
            )

        llm_2 = ScriptedTestLlm(responder=_turn2_handler)
        session_service_2 = create_session_service(settings)
        memory_service_2 = create_memory_service(settings)
        consolidator_2 = AsyncMemoryConsolidator(
            memory_service=memory_service_2,
            redactor=PIIRedactor(),
        )
        assert isinstance(session_service_2, DatabaseSessionService)
        assert isinstance(memory_service_2, SqliteTravelerMemoryService)

        runner_2 = build_runner(
            settings,
            model_override=llm_2,
            session_service=session_service_2,
            memory_service=memory_service_2,
            consolidator=consolidator_2,
        )
        try:
            persisted_session = await session_service_2.get_session(
                app_name="voyager_concierge",
                user_id="traveler-persist-e2e",
                session_id="sess-cross-runner-1",
            )
            assert persisted_session is not None
            assert len(persisted_session.events) >= 2
            assert persisted_session.state.get("user:preferences", {}).get("seat") == "window"

            turn2_events = [
                event
                async for event in runner_2.run_async(
                    user_id="traveler-persist-e2e",
                    session_id="sess-cross-runner-1",
                    new_message=types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text="What flight seat and meal preferences do you remember?"
                            )
                        ],
                    ),
                )
            ]
            assert turn2_events
            # Also verify a brand-new session on Runner #2 recalls long-term memory with zero PII.
            await session_service_2.create_session(
                app_name="voyager_concierge",
                user_id="traveler-persist-e2e",
                session_id="sess-cross-runner-2",
            )
            turn3_events = [
                event
                async for event in runner_2.run_async(
                    user_id="traveler-persist-e2e",
                    session_id="sess-cross-runner-2",
                    new_message=types.Content(
                        role="user",
                        parts=[
                            types.Part.from_text(
                                text="What flight seat and meal preferences do you remember?"
                            )
                        ],
                    ),
                )
            ]
            assert turn3_events
            await consolidator_2.flush(timeout=3.0)
        finally:
            await runner_2.close()
            await session_service_2.close()

        # Verify persisted Turn 1 history + scrubbed <PAST_CONVERSATIONS> on the same session.
        assert len(captured_turn2_prompt) == 2
        same_session_prompt = captured_turn2_prompt[0]
        assert "<PAST_CONVERSATIONS>" in same_session_prompt
        past_block = same_session_prompt.split("<PAST_CONVERSATIONS>", 1)[1].split(
            "</PAST_CONVERSATIONS>", 1
        )[0]
        assert "window seats" in past_block.lower()
        assert raw_email not in past_block
        assert raw_card not in past_block

        # Verify a brand-new session on Runner #2 has scrubbed memory and ZERO raw PII anywhere.
        fresh_session_prompt = captured_turn2_prompt[1]
        assert "<PAST_CONVERSATIONS>" in fresh_session_prompt
        assert "window seats" in fresh_session_prompt.lower()
        assert raw_email not in fresh_session_prompt
        assert raw_card not in fresh_session_prompt

        # Verify recall_traveler_preferences returned persisted session state + SQLite memories.
        assert len(captured_recall_result) == 2
        for recall_payload in captured_recall_result:
            assert recall_payload["status"] == "ok"
            assert recall_payload["memory_service_available"] is True
            assert recall_payload["state_preferences"].get("seat") == "window"
            memory_matches = recall_payload["memory_matches"]
            assert any("vegetarian" in match.lower() for match in memory_matches)
            assert all(raw_email not in match and raw_card not in match for match in memory_matches)
