"""Persistent SQLite semantic traveler memory with mandatory PII redaction.

Implements ADK's :class:`~google.adk.memory.BaseMemoryService` backed by SQLite
(via ``aiosqlite``) with:

1. **Mandatory 3rd-sink PII scrubbing**: every memory text, author, session ID,
   and ``custom_metadata`` payload is passed through
   :class:`~voyager_concierge.observability.redaction.PIIRedactor` (or
   :class:`~voyager_concierge.observability.redaction.CloudDlpRedactor`)
   *before* any SQL ``INSERT``/``UPDATE`` executes, ensuring raw PII never lands
   in the SQLite database file on disk.
2. **TF-IDF cosine similarity retrieval**: ranks stored traveler preferences
   and memories by relevance within strict ``(app_name, user_id)`` isolation.
3. **Factory dispatch**: :func:`create_memory_service` supports ``sqlite``,
   ``vertex_ai`` (:class:`~google.adk.memory.VertexAiMemoryBankService`), and
   ``in_memory`` (:class:`~google.adk.memory.InMemoryMemoryService`).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite
from google.adk.events import Event
from google.adk.memory import (
    BaseMemoryService,
    InMemoryMemoryService,
    VertexAiMemoryBankService,
)
from google.adk.memory.base_memory_service import SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.adk.sessions import Session
from google.genai import types

from voyager_concierge.config import VoyagerSettings
from voyager_concierge.observability.logging import get_logger, log_structured_event
from voyager_concierge.observability.redaction import (
    PIIRedactor,
    TextAndStructureRedactor,
    create_redactor,
)

logger = get_logger(__name__)

SUPPORTED_MEMORY_BACKENDS: tuple[str, ...] = ("sqlite", "vertex_ai", "in_memory")
DEFAULT_MAX_SEARCH_RESULTS = 10

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "this",
        "to",
        "was",
        "we",
        "were",
        "with",
    }
)

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS traveler_memories (
    id TEXT NOT NULL,
    app_name TEXT NOT NULL,
    user_id TEXT NOT NULL,
    session_id TEXT,
    author TEXT NOT NULL,
    role TEXT NOT NULL,
    content_text TEXT NOT NULL,
    custom_metadata_json TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (app_name, user_id, id)
)
"""

_CREATE_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_traveler_memories_scope
    ON traveler_memories (app_name, user_id)
"""


@dataclass(frozen=True)
class _StoredMemoryRecord:
    """Normalized internal row ready for PII-scrubbed SQLite persistence."""

    memory_id: str
    app_name: str
    user_id: str
    session_id: str | None
    author: str
    role: str
    content_text: str
    custom_metadata: dict[str, Any]
    timestamp: str
    created_at: float


def _normalize_token(token: str) -> str:
    """Apply lightweight, deterministic English singularization for TF-IDF recall."""
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _tokenize_for_tfidf(text: str) -> list[str]:
    """Tokenize ``text`` into normalized terms for TF-IDF cosine similarity."""
    raw_tokens = [_normalize_token(tok) for tok in _TOKEN_PATTERN.findall(text.lower())]
    if not raw_tokens:
        return []
    filtered = [tok for tok in raw_tokens if tok not in _STOPWORDS]
    return filtered if filtered else raw_tokens


def _compute_tfidf_vector(
    token_counts: Counter[str],
    idf_by_term: Mapping[str, float],
    default_idf: float,
) -> dict[str, float]:
    """Compute sublinear TF-IDF weights for a document or query."""
    return {
        term: (1.0 + math.log(count)) * idf_by_term.get(term, default_idf)
        for term, count in token_counts.items()
        if count > 0
    }


def _cosine_similarity(vec_a: Mapping[str, float], vec_b: Mapping[str, float]) -> float:
    """Compute cosine similarity between two sparse TF-IDF vectors."""
    if not vec_a or not vec_b:
        return 0.0
    smaller, larger = (vec_a, vec_b) if len(vec_a) <= len(vec_b) else (vec_b, vec_a)
    dot = sum(weight * larger[term] for term, weight in smaller.items() if term in larger)
    if dot <= 0.0:
        return 0.0
    norm_a = math.sqrt(sum(weight * weight for weight in vec_a.values()))
    norm_b = math.sqrt(sum(weight * weight for weight in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _extract_visible_text(content: types.Content | None) -> str:
    """Extract concatenated non-thought text parts from an ADK ``types.Content``."""
    if content is None or not content.parts:
        return ""
    fragments: list[str] = []
    for part in content.parts:
        if getattr(part, "thought", False):
            continue
        if part.text and part.text.strip():
            fragments.append(part.text.strip())
    return "\n".join(fragments)


def _format_utc_timestamp(epoch_seconds: float | None = None) -> str:
    """Format an epoch timestamp (or now) as an ISO-8601 UTC string."""
    ts = epoch_seconds if epoch_seconds is not None else time.time()
    return datetime.fromtimestamp(ts, tz=UTC).isoformat().replace("+00:00", "Z")


class SqliteTravelerMemoryService(BaseMemoryService):
    """SQLite-backed semantic memory service with mandatory pre-write PII scrubbing."""

    def __init__(
        self,
        db_path: str | Path = "data/memory.db",
        *,
        redactor: TextAndStructureRedactor | None = None,
        max_search_results: int = DEFAULT_MAX_SEARCH_RESULTS,
        min_score: float = 0.0,
    ) -> None:
        raw_path = str(db_path).strip()
        if not raw_path:
            raise ValueError("db_path for SqliteTravelerMemoryService must not be empty.")
        if raw_path == ":memory:":
            raise ValueError(
                "SqliteTravelerMemoryService requires a file-backed SQLite path; "
                "use InMemoryMemoryService for ephemeral in-memory storage."
            )

        self._db_path = Path(raw_path).expanduser()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._redactor: TextAndStructureRedactor = (
            redactor if redactor is not None else PIIRedactor()
        )
        self._max_search_results = max(1, max_search_results)
        self._min_score = max(0.0, min_score)
        self._lock = asyncio.Lock()
        self._schema_initialized = False

    @property
    def db_path(self) -> Path:
        """Return the resolved filesystem path to the SQLite memory database."""
        return self._db_path

    async def _ensure_schema(self, conn: aiosqlite.Connection) -> None:
        if self._schema_initialized:
            return
        await conn.execute("PRAGMA journal_mode=WAL")
        await conn.execute(_CREATE_TABLE_SQL)
        await conn.execute(_CREATE_INDEX_SQL)
        await conn.commit()
        self._schema_initialized = True

    def _scrub_record(self, record: _StoredMemoryRecord) -> _StoredMemoryRecord:
        """Apply mandatory 3rd-sink PII redaction to every text and metadata field."""
        scrubbed_text = self._redactor.redact_text(record.content_text)
        scrubbed_author = self._redactor.redact_text(record.author)
        scrubbed_session_id = (
            self._redactor.redact_text(record.session_id) if record.session_id is not None else None
        )
        scrubbed_metadata_raw = self._redactor.redact_structure(record.custom_metadata)
        scrubbed_metadata: dict[str, Any] = (
            scrubbed_metadata_raw
            if isinstance(scrubbed_metadata_raw, dict)
            else {"value": scrubbed_metadata_raw}
        )
        return _StoredMemoryRecord(
            memory_id=record.memory_id,
            app_name=record.app_name,
            user_id=record.user_id,
            session_id=scrubbed_session_id,
            author=scrubbed_author,
            role=record.role,
            content_text=scrubbed_text,
            custom_metadata=scrubbed_metadata,
            timestamp=record.timestamp,
            created_at=record.created_at,
        )

    def _serialize_metadata(self, metadata: Mapping[str, Any]) -> str:
        """Serialize already-scrubbed metadata to JSON with redacting fallback."""

        def _safe_default(value: Any) -> str:
            return self._redactor.redact_text(str(value))

        return json.dumps(dict(metadata), default=_safe_default, ensure_ascii=False)

    async def _upsert_records(self, records: Sequence[_StoredMemoryRecord]) -> int:
        if not records:
            return 0

        scrubbed_rows: list[tuple[Any, ...]] = []
        for record in records:
            clean = self._scrub_record(record)
            if not clean.content_text.strip():
                continue
            scrubbed_rows.append(
                (
                    clean.memory_id,
                    clean.app_name,
                    clean.user_id,
                    clean.session_id,
                    clean.author,
                    clean.role,
                    clean.content_text,
                    self._serialize_metadata(clean.custom_metadata),
                    clean.timestamp,
                    clean.created_at,
                )
            )

        if not scrubbed_rows:
            return 0

        async with self._lock:
            async with aiosqlite.connect(str(self._db_path)) as conn:
                await self._ensure_schema(conn)
                await conn.executemany(
                    """
                    INSERT INTO traveler_memories (
                        id,
                        app_name,
                        user_id,
                        session_id,
                        author,
                        role,
                        content_text,
                        custom_metadata_json,
                        timestamp,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(app_name, user_id, id) DO UPDATE SET
                        session_id = excluded.session_id,
                        author = excluded.author,
                        role = excluded.role,
                        content_text = excluded.content_text,
                        custom_metadata_json = excluded.custom_metadata_json,
                        timestamp = excluded.timestamp,
                        created_at = excluded.created_at
                    """,
                    scrubbed_rows,
                )
                await conn.commit()

        return len(scrubbed_rows)

    def _events_to_records(
        self,
        *,
        app_name: str,
        user_id: str,
        events: Sequence[Event],
        session_id: str | None = None,
        custom_metadata: Mapping[str, object] | None = None,
    ) -> list[_StoredMemoryRecord]:
        base_metadata: dict[str, Any] = dict(custom_metadata) if custom_metadata else {}
        records: list[_StoredMemoryRecord] = []
        for event in events:
            text = _extract_visible_text(event.content)
            if not text:
                continue
            event_metadata = dict(base_metadata)
            if event.custom_metadata:
                event_metadata.update(event.custom_metadata)
            if session_id:
                event_metadata.setdefault("session_id", session_id)
            role = (event.content.role if event.content and event.content.role else None) or (
                "user" if event.author == "user" else "model"
            )
            created_at = float(event.timestamp) if event.timestamp else time.time()
            memory_id = event.id or f"evt-{uuid.uuid4().hex}"
            records.append(
                _StoredMemoryRecord(
                    memory_id=memory_id,
                    app_name=app_name,
                    user_id=user_id,
                    session_id=session_id,
                    author=event.author or "user",
                    role=role,
                    content_text=text,
                    custom_metadata=event_metadata,
                    timestamp=_format_utc_timestamp(created_at),
                    created_at=created_at,
                )
            )
        return records

    async def add_session_to_memory(self, session: Session) -> None:
        """Ingest all visible text events from ``session`` into PII-scrubbed SQLite memory."""
        records = self._events_to_records(
            app_name=session.app_name,
            user_id=session.user_id,
            events=session.events,
            session_id=session.id,
        )
        written = await self._upsert_records(records)
        log_structured_event(
            logger,
            "TRAVELER_MEMORY_SESSION_INGESTED",
            "Persisted session events to PII-scrubbed traveler memory.",
            level=logging.DEBUG,
            session_id=session.id,
            metadata={
                "app_name": session.app_name,
                "user_id": session.user_id,
                "records_written": written,
            },
        )

    async def add_events_to_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        events: Sequence[Event],
        session_id: str | None = None,
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Incrementally ingest a sequence of events into PII-scrubbed SQLite memory."""
        records = self._events_to_records(
            app_name=app_name,
            user_id=user_id,
            events=events,
            session_id=session_id,
            custom_metadata=custom_metadata,
        )
        written = await self._upsert_records(records)
        log_structured_event(
            logger,
            "TRAVELER_MEMORY_EVENTS_INGESTED",
            "Persisted event delta to PII-scrubbed traveler memory.",
            level=logging.DEBUG,
            session_id=session_id,
            metadata={
                "app_name": app_name,
                "user_id": user_id,
                "records_written": written,
            },
        )

    async def add_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        memories: Sequence[MemoryEntry],
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Persist explicit :class:`MemoryEntry` records after mandatory PII redaction."""
        base_metadata: dict[str, Any] = dict(custom_metadata) if custom_metadata else {}
        records: list[_StoredMemoryRecord] = []
        for entry in memories:
            text = _extract_visible_text(entry.content)
            if not text:
                continue
            merged_metadata = dict(base_metadata)
            if entry.custom_metadata:
                merged_metadata.update(entry.custom_metadata)
            now = time.time()
            role = (entry.content.role if entry.content and entry.content.role else None) or "user"
            session_id_raw = merged_metadata.get("session_id")
            session_id = str(session_id_raw) if session_id_raw is not None else None
            records.append(
                _StoredMemoryRecord(
                    memory_id=entry.id or f"mem-{uuid.uuid4().hex}",
                    app_name=app_name,
                    user_id=user_id,
                    session_id=session_id,
                    author=entry.author or "traveler_memory",
                    role=role,
                    content_text=text,
                    custom_metadata=merged_metadata,
                    timestamp=entry.timestamp or _format_utc_timestamp(now),
                    created_at=now,
                )
            )

        written = await self._upsert_records(records)
        log_structured_event(
            logger,
            "TRAVELER_MEMORY_ITEMS_STORED",
            "Persisted explicit traveler memory entries.",
            level=logging.DEBUG,
            metadata={
                "app_name": app_name,
                "user_id": user_id,
                "records_written": written,
            },
        )

    async def search_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        query: str,
    ) -> SearchMemoryResponse:
        """Rank stored memories for ``(app_name, user_id)`` by TF-IDF cosine similarity."""
        query_tokens = _tokenize_for_tfidf(query)
        if not query_tokens:
            return SearchMemoryResponse(memories=[])

        async with self._lock:
            async with aiosqlite.connect(str(self._db_path)) as conn:
                await self._ensure_schema(conn)
                cursor = await conn.execute(
                    """
                    SELECT id, author, role, content_text, custom_metadata_json,
                           timestamp, created_at
                    FROM traveler_memories
                    WHERE app_name = ? AND user_id = ?
                    """,
                    (app_name, user_id),
                )
                rows = list(await cursor.fetchall())

        if not rows:
            return SearchMemoryResponse(memories=[])

        doc_token_counts: list[Counter[str]] = []
        document_frequency: Counter[str] = Counter()
        for row in rows:
            tokens = _tokenize_for_tfidf(str(row[3]))
            counts = Counter(tokens)
            doc_token_counts.append(counts)
            for term in counts:
                document_frequency[term] += 1

        total_docs = len(rows)
        default_idf = math.log((total_docs + 1.0) / 1.0) + 1.0
        idf_by_term: dict[str, float] = {
            term: math.log((total_docs + 1.0) / (df + 1.0)) + 1.0
            for term, df in document_frequency.items()
        }

        query_vec = _compute_tfidf_vector(Counter(query_tokens), idf_by_term, default_idf)

        scored: list[tuple[float, float, str, MemoryEntry]] = []
        for row, counts in zip(rows, doc_token_counts, strict=True):
            if not counts:
                continue
            doc_vec = _compute_tfidf_vector(counts, idf_by_term, default_idf)
            similarity = _cosine_similarity(query_vec, doc_vec)
            if similarity <= self._min_score:
                continue

            memory_id = str(row[0])
            author = str(row[1])
            role = str(row[2])
            content_text = str(row[3])
            raw_metadata = str(row[4])
            timestamp = str(row[5])
            created_at = float(row[6])

            try:
                parsed_metadata = json.loads(raw_metadata)
                metadata: dict[str, Any] = (
                    dict(parsed_metadata) if isinstance(parsed_metadata, dict) else {}
                )
            except json.JSONDecodeError:
                metadata = {}
            metadata["relevance_score"] = round(similarity, 6)

            entry = MemoryEntry(
                id=memory_id,
                author=author,
                timestamp=timestamp,
                custom_metadata=metadata,
                content=types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=content_text)],
                ),
            )
            scored.append((similarity, created_at, memory_id, entry))

        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        top_entries = [entry for _, _, _, entry in scored[: self._max_search_results]]
        return SearchMemoryResponse(memories=top_entries)

    async def delete_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        memory_id: str | None = None,
    ) -> None:
        """Delete a single memory item by ``memory_id`` within ``(app_name, user_id)``."""
        if not memory_id:
            return
        async with self._lock:
            async with aiosqlite.connect(str(self._db_path)) as conn:
                await self._ensure_schema(conn)
                await conn.execute(
                    """
                    DELETE FROM traveler_memories
                    WHERE app_name = ? AND user_id = ? AND id = ?
                    """,
                    (app_name, user_id, memory_id),
                )
                await conn.commit()


def create_memory_service(
    settings: VoyagerSettings | None = None,
    *,
    redactor: TextAndStructureRedactor | None = None,
    db_path: str | Path | None = None,
    agent_engine_id: str | None = None,
) -> BaseMemoryService:
    """Instantiate an ADK :class:`BaseMemoryService` from :class:`VoyagerSettings`.

    Args:
        settings: Runtime configuration. Defaults to :class:`VoyagerSettings`.
        redactor: Optional PII redactor for the ``sqlite`` backend. Defaults to
            :func:`~voyager_concierge.observability.redaction.create_redactor`.
        db_path: Optional override for ``settings.memory_db_path``.
        agent_engine_id: Optional Vertex AI Agent Engine ID override for
            ``vertex_ai`` backend. Falls back to ``VOYAGER_AGENT_ENGINE_ID``.

    Returns:
        Configured ADK memory service instance.

    Raises:
        ValueError: If ``memory_backend`` is unsupported or required Vertex AI
            configuration is missing.
    """
    resolved_settings = settings if settings is not None else VoyagerSettings()
    backend = resolved_settings.memory_backend

    if backend == "sqlite":
        resolved_redactor: TextAndStructureRedactor = (
            redactor if redactor is not None else create_redactor(resolved_settings)
        )
        target_path = db_path if db_path is not None else resolved_settings.memory_db_path
        log_structured_event(
            logger,
            "MEMORY_SERVICE_INITIALIZED",
            "Initialized PII-scrubbed SQLite semantic traveler memory service.",
            level=logging.INFO,
            metadata={"backend": "sqlite"},
        )
        return SqliteTravelerMemoryService(
            db_path=target_path,
            redactor=resolved_redactor,
        )

    if backend == "vertex_ai":
        project_id = resolved_settings.gcp_project_id
        if not project_id:
            raise ValueError(
                "gcp_project_id is required when memory_backend='vertex_ai'. "
                "Set VOYAGER_GCP_PROJECT_ID or GOOGLE_CLOUD_PROJECT."
            )
        resolved_engine_id = (
            agent_engine_id
            or getattr(resolved_settings, "agent_engine_id", None)
            or os.environ.get("VOYAGER_AGENT_ENGINE_ID")
            or None
        )
        log_structured_event(
            logger,
            "MEMORY_SERVICE_INITIALIZED",
            "Initialized Vertex AI Memory Bank service.",
            level=logging.INFO,
            metadata={
                "backend": "vertex_ai",
                "location": resolved_settings.gcp_location,
            },
        )
        return VertexAiMemoryBankService(
            project=project_id,
            location=resolved_settings.gcp_location,
            agent_engine_id=resolved_engine_id,
        )

    if backend == "in_memory":
        log_structured_event(
            logger,
            "MEMORY_SERVICE_INITIALIZED",
            "Initialized ephemeral in-memory memory service.",
            level=logging.INFO,
            metadata={"backend": "in_memory"},
        )
        return InMemoryMemoryService()

    supported = ", ".join(repr(item) for item in SUPPORTED_MEMORY_BACKENDS)
    raise ValueError(
        f"Unsupported memory_backend '{backend}'. Supported backends are: {supported}."
    )
