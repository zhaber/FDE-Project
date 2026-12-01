"""Shared pytest fixtures and deterministic test doubles for Voyager Concierge."""

from __future__ import annotations

import inspect
import io
import json
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import Field

LlmResponder = Callable[[LlmRequest], LlmResponse | Awaitable[LlmResponse]]


def make_text_response(text: str) -> LlmResponse:
    """Create a deterministic text-only :class:`LlmResponse`."""
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=text)],
        )
    )


def make_function_call_response(
    name: str,
    args: dict[str, Any] | None = None,
    *,
    call_id: str | None = None,
) -> LlmResponse:
    """Create a deterministic single-tool-call :class:`LlmResponse`."""
    function_call = types.FunctionCall(
        id=call_id,
        name=name,
        args=args or {},
    )
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(function_call=function_call)],
        )
    )


def extract_system_instruction(llm_request: LlmRequest) -> str:
    """Extract normalized system instruction text from an :class:`LlmRequest`."""
    config = llm_request.config
    if config is None or config.system_instruction is None:
        return ""
    instruction = config.system_instruction
    if isinstance(instruction, str):
        return instruction
    if isinstance(instruction, types.Content):
        return "\n".join(part.text for part in (instruction.parts or []) if part.text)
    if isinstance(instruction, list):
        chunks: list[str] = []
        for item in instruction:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, types.Part) and item.text:
                chunks.append(item.text)
        return "\n".join(chunks)
    return str(instruction)


def extract_prompt_text(llm_request: LlmRequest) -> str:
    """Concatenate all text parts across ``llm_request.contents``."""
    chunks: list[str] = []
    for content in llm_request.contents or []:
        for part in content.parts or []:
            if part.text:
                chunks.append(part.text)
    return "\n".join(chunks)


def extract_function_responses(llm_request: LlmRequest) -> list[types.FunctionResponse]:
    """Return all :class:`types.FunctionResponse` parts present in ``llm_request.contents``."""
    responses: list[types.FunctionResponse] = []
    for content in llm_request.contents or []:
        for part in content.parts or []:
            if part.function_response is not None:
                responses.append(part.function_response)
    return responses


class ScriptedTestLlm(BaseLlm):
    """Race-free deterministic :class:`BaseLlm` test double.

    Dispatches responses using a stateless ``responder`` callable or a ``routes``
    mapping keyed by substrings matched against system instruction / prompt text.
    Unlike a shared FIFO queue, concurrent ``ParallelAgent`` branches receive
    deterministic responses regardless of coroutine scheduling order.
    """

    model: str = "scripted-test-llm"
    responder: LlmResponder | None = None
    routes: dict[str, LlmResponder] = Field(default_factory=dict)
    default_text: str = "Scripted test response."
    recorded_requests: list[LlmRequest] = Field(default_factory=list)

    @classmethod
    def supported_models(cls) -> list[str]:
        """Register regex patterns supported by this test double."""
        return [r"scripted-.*"]

    def _resolve_handler(self, llm_request: LlmRequest) -> LlmResponder | None:
        if self.responder is not None:
            return self.responder
        if not self.routes:
            return None

        system_text = extract_system_instruction(llm_request)
        prompt_text = extract_prompt_text(llm_request)
        combined = f"{system_text}\n{prompt_text}"

        # Prefer matches against the agent's system instruction first so parallel
        # sub-agents sharing the same user prompt still route unambiguously.
        for key, handler in self.routes.items():
            if key in system_text:
                return handler
        for key, handler in self.routes.items():
            if key in combined:
                return handler
        return None

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        """Generate a deterministic response matched to ``llm_request``."""
        del stream
        self.recorded_requests.append(llm_request)

        handler = self._resolve_handler(llm_request)
        if handler is None:
            yield make_text_response(self.default_text)
            return

        result = handler(llm_request)
        if inspect.isawaitable(result):
            response = await result
        else:
            response = result
        yield response


@dataclass(frozen=True)
class SqliteTestUrls:
    """Temporary SQLite paths and async SQLAlchemy URLs for hermetic tests."""

    session_db_path: Path
    session_db_url: str
    memory_db_path: Path


class JsonLogCapture:
    """Captures single-line JSON records emitted via :class:`CloudJsonFormatter`."""

    def __init__(
        self,
        *,
        logger: logging.Logger,
        stream: io.StringIO,
        handler: logging.Handler,
    ) -> None:
        self.logger = logger
        self.stream = stream
        self.handler = handler

    def raw_lines(self) -> list[str]:
        """Return all non-empty formatted log lines captured so far."""
        return [line for line in self.stream.getvalue().splitlines() if line.strip()]

    def records(self) -> list[dict[str, Any]]:
        """Parse every captured log line as a JSON object."""
        parsed: list[dict[str, Any]] = []
        for line in self.raw_lines():
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise AssertionError(f"Expected JSON object per log line, got {type(obj).__name__}")
            parsed.append(obj)
        return parsed

    def clear(self) -> None:
        """Clear captured output buffer."""
        self.stream.seek(0)
        self.stream.truncate(0)


@pytest.fixture
def in_memory_span_exporter() -> Iterator[tuple[TracerProvider, InMemorySpanExporter]]:
    """Provide an isolated ``(TracerProvider, InMemorySpanExporter)`` pair."""
    exporter = InMemorySpanExporter()
    resource = Resource.create({"service.name": "voyager-concierge-test"})
    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    try:
        yield tracer_provider, exporter
    finally:
        exporter.clear()
        tracer_provider.shutdown()


@pytest.fixture
def json_log_capture() -> Iterator[JsonLogCapture]:
    """Capture structured JSON logs emitted through ``CloudJsonFormatter``."""
    from voyager_concierge.observability.logging import CloudJsonFormatter

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(CloudJsonFormatter(gcp_project_id="voyager-test-project"))

    target_logger = logging.getLogger("voyager_concierge")
    previous_level = target_logger.level
    previous_propagate = target_logger.propagate
    previous_handlers = list(target_logger.handlers)

    target_logger.handlers.clear()
    target_logger.addHandler(handler)
    target_logger.setLevel(logging.DEBUG)
    target_logger.propagate = False

    capture = JsonLogCapture(logger=target_logger, stream=stream, handler=handler)
    try:
        yield capture
    finally:
        target_logger.removeHandler(handler)
        handler.close()
        target_logger.handlers[:] = previous_handlers
        target_logger.setLevel(previous_level)
        target_logger.propagate = previous_propagate


@pytest.fixture
def tmp_sqlite_urls(tmp_path: Path) -> SqliteTestUrls:
    """Provide ``tmp_path``-backed async SQLite session URL and memory DB path."""
    session_db_path = tmp_path / "sessions.db"
    memory_db_path = tmp_path / "memory.db"
    return SqliteTestUrls(
        session_db_path=session_db_path,
        session_db_url=f"sqlite+aiosqlite:///{session_db_path}",
        memory_db_path=memory_db_path,
    )
