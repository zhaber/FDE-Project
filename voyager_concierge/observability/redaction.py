"""Dual-mode PII redaction for Voyager Concierge.

Provides:
- :class:`PIIRedactor`: deterministic, zero-dependency local scrubber with
  Luhn-verified payment card detection, context-aware passport/MRZ scrubbing,
  SSN, email, phone, and API key/token redaction, plus cycle- and depth-guarded
  recursive container scrubbing.
- :class:`CloudDlpRedactor`: optional Google Cloud DLP (``google-cloud-dlp``)
  adapter that fails closed to :class:`PIIRedactor` whenever Cloud DLP is
  disabled, unconfigured, missing its optional SDK, or raises at runtime.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Protocol

from pydantic import SecretStr

if TYPE_CHECKING:
    from voyager_concierge.config import VoyagerSettings

logger = logging.getLogger(__name__)

# Isolated non-propagating logger used when Cloud DLP fallback warnings occur while a
# log formatter is actively formatting a record, preventing re-entrant formatter calls.
_FALLBACK_LOGGER = logging.getLogger("voyager_concierge._dlp_fallback")
_FALLBACK_LOGGER.propagate = False
if not _FALLBACK_LOGGER.handlers:
    _FALLBACK_LOGGER.addHandler(logging.NullHandler())

_REDACTION_IN_PROGRESS = threading.local()


@contextmanager
def formatting_redaction_scope() -> Iterator[None]:
    """Mark the current thread as actively formatting a structured log record."""
    previous = getattr(_REDACTION_IN_PROGRESS, "in_formatter", False)
    _REDACTION_IN_PROGRESS.in_formatter = True
    try:
        yield
    finally:
        _REDACTION_IN_PROGRESS.in_formatter = previous


DEFAULT_MAX_REDACTION_DEPTH = 16

DEFAULT_DLP_INFO_TYPES: tuple[str, ...] = (
    "CREDIT_CARD_NUMBER",
    "US_SOCIAL_SECURITY_NUMBER",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "PASSPORT",
    "AUTH_TOKEN",
    "GCP_API_KEY",
)

# API keys & bearer/OAuth tokens (applied first so numeric fragments are not split).
_BEARER_TOKEN_PATTERN = re.compile(
    r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/=-]{12,}(?![A-Za-z0-9._~+/=-])"
)
_API_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAIza[0-9A-Za-z_-]{16,}\b"),
    re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bya29\.[A-Za-z0-9._-]{12,}"),
)

# Passport MRZ and context-aware passport number patterns.
_PASSPORT_MRZ_PATTERN = re.compile(r"(?<![A-Za-z0-9])P<[A-Z]{3}[A-Z0-9<]{3,}")
_PASSPORT_CONTEXT_PATTERN = re.compile(
    r"(?i)(\bpassport(?:[_\s-]*(?:number|num|no\.?|id|#))?[\"']?"
    r"\s*(?:[:=#]|\bis\b)?\s*[\"']?)([A-Z0-9]{6,10})(?![A-Za-z0-9])"
)

# Payment card candidate (13-19 digits with optional single space/hyphen separators).
_CREDIT_CARD_CANDIDATE_PATTERN = re.compile(r"(?<![A-Za-z0-9+])(?:\d[ -]?){12,18}\d(?![A-Za-z0-9])")

# SSN patterns (context-aware 9-digit and bare hyphenated).
_SSN_CONTEXT_PATTERN = re.compile(
    r"(?i)(\b(?:ssn|social[_\s-]+security(?:[_\s-]+(?:number|num|no\.?|#))?)[\"']?"
    r"\s*(?:[:=#]|\bis\b)?\s*[\"']?)(\d{3}[ -]?\d{2}[ -]?\d{4})(?![A-Za-z0-9])"
)
_SSN_BARE_PATTERN = re.compile(r"(?<![A-Za-z0-9-])\d{3}-\d{2}-\d{4}(?![A-Za-z0-9-])")

# Email address pattern.
_EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# US & international phone patterns designed to avoid ISO dates and 16-digit ref IDs.
_INTL_PHONE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])\+[1-9]\d{0,2}(?:[ .-]*\(?\d{1,4}\)?){2,5}(?![A-Za-z0-9-])"
)
_US_PAREN_PHONE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9-])\(\d{3}\)[ .-]*\d{3}[ .-]\d{4}(?![A-Za-z0-9-])"
)
_US_SEPARATED_PHONE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9-])(?:1[ .-])?\d{3}[ .-]\d{3}[ .-]\d{4}(?![A-Za-z0-9-])"
)

# Exact normalized sensitive keys -> semantic placeholder (avoids false positives on
# benign fields such as ``max_context_tokens`` or ``prompt_token_count``).
_SENSITIVE_KEY_PLACEHOLDERS: dict[str, str] = {
    "api_key": "[REDACTED_API_KEY]",
    "apikey": "[REDACTED_API_KEY]",
    "x_api_key": "[REDACTED_API_KEY]",
    "authorization": "[REDACTED_SECRET]",
    "auth_header": "[REDACTED_SECRET]",
    "password": "[REDACTED_SECRET]",
    "passwd": "[REDACTED_SECRET]",
    "pwd": "[REDACTED_SECRET]",
    "secret": "[REDACTED_SECRET]",
    "client_secret": "[REDACTED_SECRET]",
    "api_secret": "[REDACTED_SECRET]",
    "private_key": "[REDACTED_SECRET]",
    "token": "[REDACTED_SECRET]",
    "access_token": "[REDACTED_SECRET]",
    "refresh_token": "[REDACTED_SECRET]",
    "id_token": "[REDACTED_SECRET]",
    "bearer_token": "[REDACTED_SECRET]",
    "auth_token": "[REDACTED_SECRET]",
    "api_token": "[REDACTED_SECRET]",
    "session_token": "[REDACTED_SECRET]",
    "passport": "[REDACTED_PASSPORT]",
    "passport_number": "[REDACTED_PASSPORT]",
    "passport_no": "[REDACTED_PASSPORT]",
    "credit_card": "[REDACTED_CREDIT_CARD]",
    "credit_card_number": "[REDACTED_CREDIT_CARD]",
    "card_number": "[REDACTED_CREDIT_CARD]",
    "cc_number": "[REDACTED_CREDIT_CARD]",
    "ssn": "[REDACTED_SSN]",
    "social_security_number": "[REDACTED_SSN]",
}

_SENSITIVE_KEY_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("_api_key", "[REDACTED_API_KEY]"),
    ("_password", "[REDACTED_SECRET]"),
    ("_passwd", "[REDACTED_SECRET]"),
    ("_secret", "[REDACTED_SECRET]"),
    ("_private_key", "[REDACTED_SECRET]"),
    ("_access_token", "[REDACTED_SECRET]"),
    ("_refresh_token", "[REDACTED_SECRET]"),
    ("_auth_token", "[REDACTED_SECRET]"),
    ("_bearer_token", "[REDACTED_SECRET]"),
    ("_passport_number", "[REDACTED_PASSPORT]"),
    ("_credit_card", "[REDACTED_CREDIT_CARD]"),
    ("_card_number", "[REDACTED_CREDIT_CARD]"),
    ("_ssn", "[REDACTED_SSN]"),
)


class TextAndStructureRedactor(Protocol):
    """Structural protocol satisfied by both local and Cloud DLP redactors."""

    def redact_text(self, text: str) -> str:
        """Scrub PII and secrets from a plain-text string."""

    def redact_structure(self, data: Any, *, max_depth: int = DEFAULT_MAX_REDACTION_DEPTH) -> Any:
        """Recursively scrub PII and secrets from nested Python data structures."""


class CloudDlpClientProtocol(Protocol):
    """Minimal structural protocol matching ``google.cloud.dlp_v2.DlpServiceClient``."""

    def deidentify_content(self, *, request: dict[str, Any]) -> Any:
        """Invoke Google Cloud DLP deidentify_content RPC."""


def _passes_luhn(digits: str) -> bool:
    """Return ``True`` when ``digits`` is a 13-19 digit Luhn-valid card number."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    if len(set(digits)) == 1:
        return False

    total = 0
    parity = len(digits) % 2
    for index, char in enumerate(digits):
        digit = int(char)
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _sensitive_key_placeholder(key: Any) -> str | None:
    """Return a redaction placeholder if ``key`` names a sensitive field."""
    if not isinstance(key, str):
        return None
    normalized = key.strip().lower().replace("-", "_").replace(" ", "_")
    exact = _SENSITIVE_KEY_PLACEHOLDERS.get(normalized)
    if exact is not None:
        return exact
    for suffix, placeholder in _SENSITIVE_KEY_SUFFIXES:
        if normalized.endswith(suffix):
            return placeholder
    return None


def _redact_structure_recursive(
    value: Any,
    *,
    text_redactor: Callable[[str], str],
    max_depth: int,
    depth: int,
    active_ids: set[int],
) -> Any:
    """Recursively scrub nested containers with cycle and depth protection."""
    if isinstance(value, SecretStr):
        return "[REDACTED_SECRET]"
    if isinstance(value, str):
        return text_redactor(value)
    if isinstance(value, (bytes, bytearray)):
        decoded = value.decode("utf-8", errors="replace")
        return text_redactor(decoded)
    if value is None or isinstance(value, (bool, int, float)):
        return value

    is_container = isinstance(value, (Mapping, list, tuple, set, frozenset))
    if not is_container:
        return value

    obj_id = id(value)
    if obj_id in active_ids:
        return "[REDACTED_CIRCULAR_REF]"
    if depth >= max_depth:
        return "[REDACTED_MAX_DEPTH]"

    active_ids.add(obj_id)
    try:
        if isinstance(value, Mapping):
            scrubbed_dict: dict[Any, Any] = {}
            for raw_key, raw_item in value.items():
                clean_key = text_redactor(raw_key) if isinstance(raw_key, str) else raw_key
                key_placeholder = _sensitive_key_placeholder(raw_key)
                if key_placeholder is not None:
                    scrubbed_dict[clean_key] = key_placeholder
                else:
                    scrubbed_dict[clean_key] = _redact_structure_recursive(
                        raw_item,
                        text_redactor=text_redactor,
                        max_depth=max_depth,
                        depth=depth + 1,
                        active_ids=active_ids,
                    )
            return scrubbed_dict

        if isinstance(value, list):
            return [
                _redact_structure_recursive(
                    item,
                    text_redactor=text_redactor,
                    max_depth=max_depth,
                    depth=depth + 1,
                    active_ids=active_ids,
                )
                for item in value
            ]

        if isinstance(value, tuple):
            return tuple(
                _redact_structure_recursive(
                    item,
                    text_redactor=text_redactor,
                    max_depth=max_depth,
                    depth=depth + 1,
                    active_ids=active_ids,
                )
                for item in value
            )

        if isinstance(value, frozenset):
            return frozenset(
                _redact_structure_recursive(
                    item,
                    text_redactor=text_redactor,
                    max_depth=max_depth,
                    depth=depth + 1,
                    active_ids=active_ids,
                )
                for item in value
            )

        return {
            _redact_structure_recursive(
                item,
                text_redactor=text_redactor,
                max_depth=max_depth,
                depth=depth + 1,
                active_ids=active_ids,
            )
            for item in value
        }
    finally:
        active_ids.discard(obj_id)


def _default_dlp_client_factory() -> CloudDlpClientProtocol:
    """Lazily import and construct the optional Google Cloud DLP v2 client."""
    from google.cloud import dlp_v2

    client: CloudDlpClientProtocol = dlp_v2.DlpServiceClient()
    return client


class PIIRedactor:
    """Deterministic local PII and secret redactor."""

    @staticmethod
    def _replace_credit_card(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = raw.replace(" ", "").replace("-", "")
        if _passes_luhn(digits):
            return "[REDACTED_CREDIT_CARD]"
        return raw

    @staticmethod
    def _replace_context_passport(match: re.Match[str]) -> str:
        prefix = match.group(1)
        candidate = match.group(2)
        if sum(ch.isdigit() for ch in candidate) >= 4:
            return f"{prefix}[REDACTED_PASSPORT]"
        return match.group(0)

    @staticmethod
    def _replace_intl_phone(match: re.Match[str]) -> str:
        raw = match.group(0)
        digit_count = sum(ch.isdigit() for ch in raw)
        if 8 <= digit_count <= 15:
            return "[REDACTED_PHONE]"
        return raw

    def redact_text(self, text: str) -> str:
        """Scrub payment cards, passports, SSNs, emails, phones, and API keys from text."""
        if not text:
            return text

        scrubbed = _BEARER_TOKEN_PATTERN.sub(r"\1[REDACTED_API_KEY]", text)
        for pattern in _API_KEY_PATTERNS:
            scrubbed = pattern.sub("[REDACTED_API_KEY]", scrubbed)

        scrubbed = _PASSPORT_MRZ_PATTERN.sub("[REDACTED_PASSPORT]", scrubbed)
        scrubbed = _PASSPORT_CONTEXT_PATTERN.sub(self._replace_context_passport, scrubbed)
        scrubbed = _CREDIT_CARD_CANDIDATE_PATTERN.sub(self._replace_credit_card, scrubbed)
        scrubbed = _SSN_CONTEXT_PATTERN.sub(r"\1[REDACTED_SSN]", scrubbed)
        scrubbed = _SSN_BARE_PATTERN.sub("[REDACTED_SSN]", scrubbed)
        scrubbed = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", scrubbed)
        scrubbed = _INTL_PHONE_PATTERN.sub(self._replace_intl_phone, scrubbed)
        scrubbed = _US_PAREN_PHONE_PATTERN.sub("[REDACTED_PHONE]", scrubbed)
        scrubbed = _US_SEPARATED_PHONE_PATTERN.sub("[REDACTED_PHONE]", scrubbed)
        return scrubbed

    def redact_structure(
        self,
        data: Any,
        *,
        max_depth: int = DEFAULT_MAX_REDACTION_DEPTH,
    ) -> Any:
        """Recursively scrub nested containers with cycle and max-depth protection."""
        return _redact_structure_recursive(
            data,
            text_redactor=self.redact_text,
            max_depth=max_depth,
            depth=0,
            active_ids=set(),
        )

    def contains_pii(self, text: str) -> bool:
        """Return ``True`` if ``text`` contains any locally detectable PII/secret."""
        return self.redact_text(text) != text


class CloudDlpRedactor:
    """Google Cloud DLP redactor with fail-closed fallback to :class:`PIIRedactor`."""

    def __init__(
        self,
        *,
        gcp_project_id: str | None = None,
        enabled: bool = False,
        fallback_redactor: PIIRedactor | None = None,
        dlp_client: CloudDlpClientProtocol | None = None,
        client_factory: Callable[[], CloudDlpClientProtocol] | None = None,
        info_types: Sequence[str] | None = None,
    ) -> None:
        self.gcp_project_id = gcp_project_id.strip() if gcp_project_id else None
        self.enabled = enabled
        self.fallback_redactor = fallback_redactor or PIIRedactor()
        self._dlp_client = dlp_client
        self._client_factory = client_factory or _default_dlp_client_factory
        self._info_types = tuple(info_types) if info_types is not None else DEFAULT_DLP_INFO_TYPES
        self._client_unavailable = False
        self._client_lock = threading.Lock()

    def _emit_fallback_warning(self, message: str, *args: Any) -> None:
        """Log a Cloud DLP fallback warning without recursing into active log formatting."""
        if getattr(_REDACTION_IN_PROGRESS, "in_formatter", False):
            _FALLBACK_LOGGER.warning(message, *args)
            return
        logger.warning(message, *args)

    def _get_client(self) -> CloudDlpClientProtocol | None:
        if self._dlp_client is not None:
            return self._dlp_client
        if self._client_unavailable:
            return None

        with self._client_lock:
            if self._dlp_client is not None:
                return self._dlp_client
            if self._client_unavailable:
                return None
            try:
                self._dlp_client = self._client_factory()
            except ImportError:
                self._client_unavailable = True
                self._emit_fallback_warning(
                    "Optional google-cloud-dlp SDK unavailable; "
                    "failing closed to deterministic local PIIRedactor."
                )
                return None
            except Exception as exc:  # noqa: BLE001
                self._emit_fallback_warning(
                    "Failed to initialize Cloud DLP client (%s); "
                    "failing closed to deterministic local PIIRedactor.",
                    type(exc).__name__,
                )
                return None
        return self._dlp_client

    def redact_text(self, text: str) -> str:
        """Redact text via Cloud DLP when enabled, failing closed to local PIIRedactor."""
        if not text:
            return text
        if not (self.enabled and self.gcp_project_id):
            return self.fallback_redactor.redact_text(text)
        if getattr(_REDACTION_IN_PROGRESS, "active", False):
            return self.fallback_redactor.redact_text(text)

        _REDACTION_IN_PROGRESS.active = True
        try:
            client = self._get_client()
            if client is None:
                return self.fallback_redactor.redact_text(text)

            request: dict[str, Any] = {
                "parent": f"projects/{self.gcp_project_id}/locations/global",
                "deidentify_config": {
                    "info_type_transformations": {
                        "transformations": [
                            {
                                "primitive_transformation": {
                                    "replace_with_info_type_config": {},
                                }
                            }
                        ]
                    }
                },
                "inspect_config": {
                    "info_types": [{"name": info_type} for info_type in self._info_types],
                },
                "item": {"value": text},
            }
            try:
                response = client.deidentify_content(request=request)
                dlp_value = str(response.item.value)
            except Exception as exc:  # noqa: BLE001
                self._emit_fallback_warning(
                    "Cloud DLP deidentify_content failed (%s); "
                    "failing closed to deterministic local PIIRedactor.",
                    type(exc).__name__,
                )
                return self.fallback_redactor.redact_text(text)

            # Defense-in-depth: apply local scrubber on DLP output so custom secrets never leak.
            return self.fallback_redactor.redact_text(dlp_value)
        finally:
            _REDACTION_IN_PROGRESS.active = False

    def redact_structure(
        self,
        data: Any,
        *,
        max_depth: int = DEFAULT_MAX_REDACTION_DEPTH,
    ) -> Any:
        """Recursively scrub nested structures with fail-closed Cloud DLP / local redaction."""
        return _redact_structure_recursive(
            data,
            text_redactor=self.redact_text,
            max_depth=max_depth,
            depth=0,
            active_ids=set(),
        )


def create_redactor(
    settings: VoyagerSettings | None = None,
    *,
    dlp_client: CloudDlpClientProtocol | None = None,
) -> PIIRedactor | CloudDlpRedactor:
    """Instantiate the appropriate redactor mode from :class:`VoyagerSettings`."""
    if settings is not None and settings.enable_cloud_dlp:
        return CloudDlpRedactor(
            gcp_project_id=settings.gcp_project_id,
            enabled=True,
            dlp_client=dlp_client,
        )
    return PIIRedactor()
