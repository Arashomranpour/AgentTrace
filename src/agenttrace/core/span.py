"""AgentSpan: a small, agent-friendly handle around an OpenTelemetry span."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from opentelemetry.trace import Span, Status, StatusCode

from . import semconv as sc
from .redaction import serialize

_PRIMITIVES = (str, bool, int, float)


def _attr(value: Any) -> Any:
    if isinstance(value, _PRIMITIVES):
        return value
    if isinstance(value, (list, tuple)) and all(isinstance(v, _PRIMITIVES) for v in value):
        return list(value)
    return serialize(value)


class AgentSpan:
    def __init__(
        self,
        span: Span,
        redact: Callable[[str], str] | None,
        capture_io: bool,
        max_chars: int,
    ) -> None:
        self._span = span
        self._redact = redact
        self._capture_io = capture_io
        self._max_chars = max_chars

    # ids -----------------------------------------------------------------
    @property
    def trace_id(self) -> str:
        return format(self._span.get_span_context().trace_id, "032x")

    @property
    def span_id(self) -> str:
        return format(self._span.get_span_context().span_id, "016x")

    @property
    def otel_span(self) -> Span:
        return self._span

    # data ----------------------------------------------------------------
    def _text(self, value: Any) -> str:
        text = serialize(value, self._max_chars)
        return self._redact(text) if self._redact else text

    def set_input(self, value: Any) -> AgentSpan:
        if self._capture_io and value is not None:
            self._span.set_attribute(sc.INPUT_VALUE, self._text(value))
        return self

    def set_output(self, value: Any) -> AgentSpan:
        if self._capture_io and value is not None:
            self._span.set_attribute(sc.OUTPUT_VALUE, self._text(value))
        return self

    def set_model(self, model: str, system: str | None = None) -> AgentSpan:
        self._span.set_attribute(sc.GEN_AI_REQUEST_MODEL, model)
        if system:
            self._span.set_attribute(sc.GEN_AI_SYSTEM, system)
        return self

    def set_usage(
        self,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cost_usd: float | None = None,
    ) -> AgentSpan:
        if input_tokens is not None:
            self._span.set_attribute(sc.GEN_AI_USAGE_INPUT_TOKENS, int(input_tokens))
        if output_tokens is not None:
            self._span.set_attribute(sc.GEN_AI_USAGE_OUTPUT_TOKENS, int(output_tokens))
        if cost_usd is not None:
            self._span.set_attribute(sc.COST_USD, float(cost_usd))
        return self

    def set_attribute(self, key: str, value: Any) -> AgentSpan:
        self._span.set_attribute(key, _attr(value))
        return self

    def add_event(self, name: str, **attributes: Any) -> AgentSpan:
        attrs = {k: _attr(v) for k, v in attributes.items()}
        if self._redact:
            attrs = {k: self._redact(v) if isinstance(v, str) else v for k, v in attrs.items()}
        self._span.add_event(name, attrs)
        return self

    def record_error(self, exc: BaseException) -> AgentSpan:
        self._span.record_exception(exc)
        self._span.set_attribute(sc.ERROR_TYPE, type(exc).__name__)
        self._span.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {exc}"))
        return self

    def __repr__(self) -> str:  # pragma: no cover
        return f"<AgentSpan trace={self.trace_id} span={self.span_id}>"
