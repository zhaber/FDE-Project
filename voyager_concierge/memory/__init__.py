"""Persistent session, semantic traveler memory, and async consolidation package.

Exports:
- Persistent ADK session factory (:func:`build_async_sqlite_url`,
  :func:`create_session_service`)
- PII-scrubbed SQLite semantic memory (:class:`SqliteTravelerMemoryService`,
  :func:`create_memory_service`)
- Non-blocking background memory consolidator (:class:`AsyncMemoryConsolidator`,
  :class:`MemoryConsolidationJob`, :func:`extract_traveler_facts`)
"""

from __future__ import annotations

from voyager_concierge.memory.async_worker import (
    AsyncMemoryConsolidator,
    MemoryConsolidationJob,
    extract_traveler_facts,
)
from voyager_concierge.memory.session_factory import (
    build_async_sqlite_url,
    create_session_service,
)
from voyager_concierge.memory.traveler_memory import (
    SqliteTravelerMemoryService,
    create_memory_service,
)

__all__ = [
    "AsyncMemoryConsolidator",
    "MemoryConsolidationJob",
    "SqliteTravelerMemoryService",
    "build_async_sqlite_url",
    "create_memory_service",
    "create_session_service",
    "extract_traveler_facts",
]
