"""Non-blocking asynchronous background memory consolidation worker.

Decouples traveler preference extraction and memory persistence from the
user-facing ADK response path:

- :meth:`AsyncMemoryConsolidator.enqueue_turn` uses a bounded ``asyncio.Queue``
  with ``put_nowait`` so callers never block on slow storage I/O.
- Strong references to active background ``asyncio.Task`` instances are kept in
  ``_background_tasks`` and removed via done callbacks to prevent premature GC.
- Extracted traveler facts and metadata are scrubbed through
  :class:`~voyager_concierge.observability.redaction.PIIRedactor` (or any
  :class:`~voyager_concierge.observability.redaction.TextAndStructureRedactor`)
  *before* reaching the underlying :class:`~google.adk.memory.BaseMemoryService`.
- Backpressure (queue full) and downstream persistence exceptions are recorded
  via counters and structured Cloud JSON logs without crashing or blocking the
  request path.
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from google.adk.events import Event
from google.adk.memory import BaseMemoryService
from google.adk.memory.memory_entry import MemoryEntry
from google.genai import types

from voyager_concierge.observability.logging import get_logger, log_structured_event
from voyager_concierge.observability.redaction import (
    PIIRedactor,
    TextAndStructureRedactor,
)

logger = get_logger(__name__)

FactExtractor = Callable[[str, str], list[str]]

_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+|\n+")
_TRAVELER_FACT_CUE_PATTERN = re.compile(
    r"(?i)\b("
    r"prefer(?:s|red|ence|ences)?|love(?:s)?|like(?:s)?|hate(?:s)?|dislike(?:s)?|avoid(?:s)?|"
    r"allerg(?:ic|y|ies)|vegetarian|vegan|gluten[- ]?free|kosher|halal|pescatarian|diet(?:ary)?|"
    r"window|aisle|seat(?:s|ing)?|business\s+class|first\s+class|economy|non[- ]?stop|"
    r"direct\s+flight(?:s)?|red[- ]?eye|loyalty|frequent\s+flyer|miles|lounge(?:s)?|"
    r"star\s+alliance|oneworld|skyteam|boutique|ryokan|hotel(?:s)?|resort(?:s)?|"
    r"budget|home\s+airport|based\s+in|fly\s+out\s+of|travel(?:ing|ling)?\s+with|"
    r"wheelchair|accessible|quiet|late\s+check[- ]?out|early\s+check[- ]?in|"
    r"remember|always|never|note\s+that"
    r")\b"
)


def _utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as ISO-8601."""
    return datetime.now(tz=UTC).isoformat().replace("+00:00", "Z")


def extract_traveler_facts(user_text: str, assistant_text: str = "") -> list[str]:
    """Deterministically extract traveler preferences and constraints from turn text.

    Args:
        user_text: User message text (already PII-scrubbed when called by the worker).
        assistant_text: Assistant reply text (reserved for future/custom extractors).

    Returns:
        Deduplicated list of concise traveler preference/constraint statements.
    """
    del assistant_text
    if not user_text or not user_text.strip():
        return []

    facts: list[str] = []
    seen: set[str] = set()
    for raw_sentence in _SENTENCE_SPLIT_PATTERN.split(user_text.strip()):
        sentence = " ".join(raw_sentence.split()).strip()
        if len(sentence) < 8:
            continue
        if not _TRAVELER_FACT_CUE_PATTERN.search(sentence):
            continue
        normalized = sentence.lower()
        if normalized not in seen:
            seen.add(normalized)
            facts.append(sentence)
    return facts


@dataclass(frozen=True)
class MemoryConsolidationJob:
    """Unit of work queued for background traveler memory consolidation."""

    app_name: str
    user_id: str
    session_id: str | None = None
    user_text: str = ""
    assistant_text: str = ""
    author: str = "user"
    custom_metadata: dict[str, Any] = field(default_factory=dict)
    enqueued_at: str = field(default_factory=_utc_now_iso)


class AsyncMemoryConsolidator:
    """Bounded-queue background worker for non-blocking traveler memory consolidation."""

    def __init__(
        self,
        memory_service: BaseMemoryService,
        *,
        redactor: TextAndStructureRedactor | None = None,
        max_queue_size: int = 128,
        extractor: FactExtractor | None = None,
        shutdown_timeout_seconds: float = 5.0,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be at least 1.")
        if shutdown_timeout_seconds <= 0.0:
            raise ValueError("shutdown_timeout_seconds must be positive.")

        self._memory_service = memory_service
        self._redactor: TextAndStructureRedactor = (
            redactor if redactor is not None else PIIRedactor()
        )
        self._extractor: FactExtractor = (
            extractor if extractor is not None else extract_traveler_facts
        )
        self._max_queue_size = max_queue_size
        self._shutdown_timeout_seconds = shutdown_timeout_seconds

        self._queue: asyncio.Queue[MemoryConsolidationJob] = asyncio.Queue(maxsize=max_queue_size)
        self._background_tasks: set[asyncio.Task[None]] = set()
        self._worker_task: asyncio.Task[None] | None = None
        self._closed = False

        self._enqueued_count = 0
        self._processed_count = 0
        self._persisted_facts_count = 0
        self._dropped_count = 0
        self._error_count = 0

    @property
    def enqueued_count(self) -> int:
        """Total turns successfully accepted into the consolidation queue."""
        return self._enqueued_count

    @property
    def processed_count(self) -> int:
        """Total queued turns successfully processed by the background worker."""
        return self._processed_count

    @property
    def persisted_facts_count(self) -> int:
        """Total scrubbed traveler facts persisted to the memory service."""
        return self._persisted_facts_count

    @property
    def dropped_count(self) -> int:
        """Total turns dropped due to bounded-queue backpressure."""
        return self._dropped_count

    @property
    def error_count(self) -> int:
        """Total worker execution errors caught and logged without crashing."""
        return self._error_count

    @property
    def pending_count(self) -> int:
        """Current number of queued jobs waiting for background processing."""
        return self._queue.qsize()

    @property
    def active_task_count(self) -> int:
        """Number of strongly referenced background tasks currently tracked."""
        return len(self._background_tasks)

    @property
    def is_running(self) -> bool:
        """Return ``True`` when the background worker task is active."""
        return self._worker_task is not None and not self._worker_task.done()

    def _on_task_done(self, task: asyncio.Task[None]) -> None:
        """Clean up task references when a background worker task finishes."""
        self._background_tasks.discard(task)
        if self._worker_task is task:
            self._worker_task = None
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            self._error_count += 1
            log_structured_event(
                logger,
                "MEMORY_CONSOLIDATION_WORKER_CRASHED",
                f"Background memory consolidation worker exited unexpectedly: {type(exc).__name__}",
                level=logging.ERROR,
                metadata={
                    "error_type": type(exc).__name__,
                    "error_count": self._error_count,
                },
            )

    def _ensure_worker_started(self, *, allow_when_closed: bool = False) -> None:
        """Spawn and strongly reference the single background worker on the running loop."""
        if self._closed and not allow_when_closed:
            return
        if self._worker_task is not None and not self._worker_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        task = loop.create_task(self._worker_loop(), name="voyager-memory-consolidator")
        self._worker_task = task
        self._background_tasks.add(task)
        task.add_done_callback(self._on_task_done)

    def enqueue_turn(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str | None = None,
        user_text: str = "",
        assistant_text: str = "",
        author: str = "user",
        custom_metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        """Enqueue a completed turn for non-blocking background memory consolidation.

        Never awaits I/O and never raises on backpressure. Returns ``True`` if
        the job was accepted, or ``False`` if the consolidator is shut down or
        its bounded queue is full.
        """
        if self._closed:
            return False

        job = MemoryConsolidationJob(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            user_text=user_text,
            assistant_text=assistant_text,
            author=author,
            custom_metadata=dict(custom_metadata) if custom_metadata is not None else {},
        )

        try:
            self._queue.put_nowait(job)
        except asyncio.QueueFull:
            self._dropped_count += 1
            log_structured_event(
                logger,
                "MEMORY_CONSOLIDATION_DROPPED",
                "Memory consolidation queue is full; dropping turn under backpressure.",
                level=logging.WARNING,
                session_id=session_id,
                metadata={
                    "app_name": app_name,
                    "user_id": user_id,
                    "max_queue_size": self._max_queue_size,
                    "dropped_count": self._dropped_count,
                },
            )
            return False

        self._enqueued_count += 1
        self._ensure_worker_started()
        return True

    async def _persist_facts(
        self,
        job: MemoryConsolidationJob,
        scrubbed_facts: list[str],
        scrubbed_metadata: dict[str, Any],
    ) -> int:
        """Persist scrubbed facts via ``add_memory``, falling back to ``add_events_to_memory``."""
        scrubbed_author = self._redactor.redact_text(job.author)
        entries = [
            MemoryEntry(
                id=f"mem-{uuid.uuid4().hex}",
                author=scrubbed_author,
                timestamp=job.enqueued_at,
                custom_metadata=dict(scrubbed_metadata),
                content=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=fact)],
                ),
            )
            for fact in scrubbed_facts
        ]

        try:
            await self._memory_service.add_memory(
                app_name=job.app_name,
                user_id=job.user_id,
                memories=entries,
                custom_metadata=scrubbed_metadata,
            )
        except NotImplementedError:
            # ADK InMemoryMemoryService does not implement direct add_memory;
            # fall back cleanly to add_events_to_memory with scrubbed events.
            events = [
                Event(
                    id=entry.id or f"evt-{uuid.uuid4().hex}",
                    invocation_id=f"mem-consolidate-{uuid.uuid4().hex[:12]}",
                    author=scrubbed_author,
                    content=entry.content,
                    custom_metadata=dict(scrubbed_metadata),
                )
                for entry in entries
            ]
            await self._memory_service.add_events_to_memory(
                app_name=job.app_name,
                user_id=job.user_id,
                events=events,
                session_id=job.session_id,
                custom_metadata=scrubbed_metadata,
            )

        return len(entries)

    async def _process_job(self, job: MemoryConsolidationJob) -> None:
        """Extract traveler facts, scrub PII, and persist asynchronously."""
        scrubbed_user_text = self._redactor.redact_text(job.user_text)
        scrubbed_assistant_text = self._redactor.redact_text(job.assistant_text)

        raw_facts = self._extractor(scrubbed_user_text, scrubbed_assistant_text)
        scrubbed_facts = [
            clean_fact
            for fact in raw_facts
            if (clean_fact := self._redactor.redact_text(fact).strip())
        ]
        if not scrubbed_facts:
            return

        base_metadata: dict[str, Any] = dict(job.custom_metadata)
        base_metadata.setdefault("source", "async_memory_consolidator")
        if job.session_id:
            base_metadata.setdefault("session_id", job.session_id)
        scrubbed_meta_raw = self._redactor.redact_structure(base_metadata)
        scrubbed_metadata: dict[str, Any] = (
            scrubbed_meta_raw
            if isinstance(scrubbed_meta_raw, dict)
            else {"value": scrubbed_meta_raw}
        )

        persisted = await self._persist_facts(job, scrubbed_facts, scrubbed_metadata)
        self._persisted_facts_count += persisted
        log_structured_event(
            logger,
            "MEMORY_CONSOLIDATION_PERSISTED",
            "Consolidated scrubbed traveler facts asynchronously.",
            level=logging.DEBUG,
            session_id=job.session_id,
            metadata={
                "app_name": job.app_name,
                "user_id": job.user_id,
                "facts_persisted": persisted,
            },
        )

    async def _worker_loop(self) -> None:
        """Long-lived background consumer resilient to per-job failures."""
        while True:
            job = await self._queue.get()
            try:
                await self._process_job(job)
                self._processed_count += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                self._error_count += 1
                log_structured_event(
                    logger,
                    "MEMORY_CONSOLIDATION_ERROR",
                    f"Background memory consolidation job failed: {type(exc).__name__}",
                    level=logging.ERROR,
                    session_id=job.session_id,
                    metadata={
                        "app_name": job.app_name,
                        "user_id": job.user_id,
                        "error_type": type(exc).__name__,
                        "error_count": self._error_count,
                    },
                    exc_info=True,
                )
            finally:
                self._queue.task_done()

    async def flush(self, *, timeout: float | None = None) -> None:
        """Wait until all currently queued consolidation jobs finish processing."""
        if not self._queue.empty() and not self._closed:
            self._ensure_worker_started()
        if timeout is None:
            await self._queue.join()
        else:
            await asyncio.wait_for(self._queue.join(), timeout=timeout)

    async def shutdown(
        self,
        *,
        drain: bool = True,
        timeout: float | None = None,
    ) -> None:
        """Stop accepting new turns, optionally drain queued jobs, and cancel background tasks."""
        self._closed = True
        resolved_timeout = timeout if timeout is not None else self._shutdown_timeout_seconds

        if drain and not self._queue.empty() and not self.is_running:
            self._ensure_worker_started(allow_when_closed=True)

        if drain and (self.is_running or not self._queue.empty()):
            try:
                await asyncio.wait_for(self._queue.join(), timeout=resolved_timeout)
            except TimeoutError:
                log_structured_event(
                    logger,
                    "MEMORY_CONSOLIDATION_SHUTDOWN_TIMEOUT",
                    "Timed out draining memory consolidation queue; cancelling worker.",
                    level=logging.WARNING,
                    metadata={
                        "pending_count": self._queue.qsize(),
                        "timeout_seconds": resolved_timeout,
                    },
                )

        tasks = list(self._background_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        # Drain any unconsumed items after worker cancellation so queue state stays clean.
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except asyncio.QueueEmpty:
                break

        # Allow scheduled done callbacks to execute and discard finished task references.
        await asyncio.sleep(0)
        self._background_tasks.clear()
        self._worker_task = None
