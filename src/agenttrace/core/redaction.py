"""Mask secrets and personal data before anything leaves the process."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from typing import Any

MASK = "[REDACTED]"

DEFAULT_PATTERNS: dict[str, str] = {
    "api_key": r"\b(?:sk|pk|rk)-[A-Za-z0-9_\-]{16,}\b",
    "aws_access_key": r"\bAKIA[0-9A-Z]{16}\b",
    "bearer_token": r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}",
    "jwt": r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b",
    "email": r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b",
    "password_field": r"(?i)(\"?(?:password|passwd|pwd|secret)\"?\s*[:=]\s*)\"?[^\s\",}]+\"?",
}
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


class Redactor:
    """Applies regex masks (plus a Luhn-checked card-number mask) to text.

    Pass ``patterns`` to add your own, ``disable`` to drop built-ins, or
    ``custom`` for a final function of your own.
    """

    def __init__(
        self,
        patterns: dict[str, str] | None = None,
        disable: Iterable[str] = (),
        custom: Callable[[str], str] | None = None,
        cards: bool = True,
    ) -> None:
        merged = {k: v for k, v in DEFAULT_PATTERNS.items() if k not in set(disable)}
        merged.update(patterns or {})
        self._rules = [re.compile(p) for p in merged.values()]
        self._custom = custom
        self._cards = cards

    def __call__(self, text: str) -> str:
        for rule in self._rules:
            if rule.groups:  # keep the field name, mask the value
                text = rule.sub(lambda m: m.group(1) + MASK, text)
            else:
                text = rule.sub(MASK, text)
        if self._cards:
            text = _CARD.sub(self._mask_card, text)
        if self._custom:
            text = self._custom(text)
        return text

    @staticmethod
    def _mask_card(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        return MASK if 13 <= len(digits) <= 19 and _luhn_ok(digits) else m.group(0)


def serialize(value: Any, max_chars: int = 8000) -> str:
    """Turn any value into a bounded string for a span attribute."""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, default=repr, ensure_ascii=False)
        except (TypeError, ValueError):
            text = repr(value)
    if len(text) > max_chars:
        text = text[:max_chars] + f"... [truncated {len(text) - max_chars} chars]"
    return text
