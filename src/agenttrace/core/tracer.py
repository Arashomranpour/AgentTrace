"""AgentTrace: the entry point of the SDK.

Built on OpenTelemetry, but with its own TracerProvider so it never touches
an application's global OTel setup.
"""

from __future__ import annotations

import atexit
import functools
import inspect
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, TypeVar

from opentelemetry import context as otel_context
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)
from opentelemetry.trace import Status, StatusCode

from .. import __version__
from . import semconv as sc
from .redaction import Redactor
from .span import AgentSpan

F = TypeVar("F", bound=Callable[..., Any])

ENV_ENDPOINT = "AGENTTRACE_ENDPOINT"
ENV_API_KEY = "AGENTTRACE_API_KEY"
ENV_DISABLED = "AGENTTRACE_DISABLED"


class AgentTrace:
    """Record traces, spans and events of an AI agent.

    Args:
        project_name: shown as the OTel ``service.name`` and project id.
        api_key: sent as a Bearer token to ``endpoint`` (env: AGENTTRACE_API_KEY).
        endpoint: OTLP/HTTP base URL, e.g. ``http://localhost:4318``
            (env: AGENTTRACE_ENDPOINT). ``/v1/traces`` is appended if missing.
        console: print a summary tree of each finished trace. Defaults to True
            when no endpoint and no exporters are given.
        exporters: extra OTel SpanExporters (exported synchronously).
        capture_io: record inputs/outputs. Turn off for sensitive workloads.
        redact: True for the built-in Redactor, False to disable, or a callable.
        max_chars: cap on any single input/output attribute.
    """

    def __init__(
        self,
        project_name: str,
        api_key: str | None = None,
        endpoint: str | None = None,
        *,
        console: bool | None = None,
        exporters: Sequence[SpanExporter] = (),
        capture_io: bool = True,
        redact: bool | Callable[[str], str] = True,
        max_chars: int = 8000,
    ) -> None:
        self.project_name = project_name
        self.capture_io = capture_io
        self.max_chars = max_chars
        if redact is True:
            self._redact: Callable[[str], str] | None = Redactor()
        elif redact is False:
            self._redact = None
        else:
            self._redact = redact

        self.enabled = os.getenv(ENV_DISABLED, "").lower() not in {"1", "true", "yes"}
        endpoint = endpoint or os.getenv(ENV_ENDPOINT)
        api_key = api_key or os.getenv(ENV_API_KEY)

        self._provider = TracerProvider(
            resource=Resource.create(
                {
                    "service.name": project_name,
                    sc.PROJECT: project_name,
                    sc.SDK_VERSION: __version__,
                }
            )
        )
        if endpoint and self.enabled:
            from ..exporters.otlp import build_otlp_exporter

            self._provider.add_span_processor(
                BatchSpanProcessor(build_otlp_exporter(endpoint, api_key))
            )
        for exp in exporters if self.enabled else ():
            self._provider.add_span_processor(SimpleSpanProcessor(exp))
        if console is None:
            console = not endpoint and not exporters
        if console and self.enabled:
            from ..exporters.console import ConsoleTraceExporter

            self._provider.add_span_processor(SimpleSpanProcessor(ConsoleTraceExporter()))

        self._tracer = self._provider.get_tracer("agenttrace", __version__)
        atexit.register(self.shutdown)

    # core context managers ------------------------------------------------
    @contextmanager
    def _run(
        self,
        name: str,
        span_type: str,
        new_trace: bool,
        input: Any,
        model: str | None,
        attributes: dict[str, Any],
    ) -> Iterator[AgentSpan]:
        ctx = otel_context.Context() if new_trace else None
        with self._tracer.start_as_current_span(
            name,
            context=ctx,
            record_exception=False,
            set_status_on_exception=False,
        ) as otel_span:
            span = AgentSpan(otel_span, self._redact, self.capture_io, self.max_chars)
            span.set_attribute(sc.SPAN_TYPE, span_type)
            if model:
                span.set_model(model)
            for k, v in attributes.items():
                span.set_attribute(k, v)
            span.set_input(input)
            try:
                yield span
            except BaseException as exc:
                if isinstance(exc, (GeneratorExit, KeyboardInterrupt, SystemExit)):
                    otel_span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                else:
                    span.record_error(exc)
                raise
            else:
                if otel_span.status.status_code is StatusCode.UNSET:  # type: ignore[attr-defined]
                    otel_span.set_status(Status(StatusCode.OK))

    def trace(self, name: str, *, input: Any = None, **attributes: Any):
        """Start a new trace (always a new root, even inside another trace)."""
        return self._run(name, sc.SpanType.TRACE, True, input, None, attributes)

    def span(
        self,
        name: str,
        *,
        span_type: str = sc.SpanType.CUSTOM,
        input: Any = None,
        model: str | None = None,
        **attributes: Any,
    ):
        """Start a child span of whatever span is current."""
        return self._run(name, span_type, False, input, model, attributes)

    def llm(self, name: str, *, model: str | None = None, input: Any = None, **attrs: Any):
        return self.span(name, span_type=sc.SpanType.LLM, model=model, input=input, **attrs)

    def tool(self, name: str, *, input: Any = None, **attrs: Any):
        attrs.setdefault(sc.GEN_AI_TOOL_NAME, name)
        return self.span(name, span_type=sc.SpanType.TOOL, input=input, **attrs)

    def agent(self, name: str, *, input: Any = None, **attrs: Any):
        return self.span(name, span_type=sc.SpanType.AGENT, input=input, **attrs)

    # decorator ---------------------------------------------------------------
    def observe(
        self,
        name: str | None = None,
        *,
        span_type: str = sc.SpanType.CUSTOM,
        capture_args: bool = True,
        capture_result: bool = True,
    ) -> Callable[[F], F]:
        """Wrap a sync or async function in a span."""

        def decorator(fn: F) -> F:
            span_name = name or fn.__qualname__
            sig = inspect.signature(fn)

            def _inputs(args: tuple, kwargs: dict) -> Any:
                if not capture_args:
                    return None
                try:
                    bound = sig.bind_partial(*args, **kwargs)
                    return {k: v for k, v in bound.arguments.items() if k not in ("self", "cls")}
                except TypeError:
                    return {"args": args, "kwargs": kwargs}

            if inspect.iscoroutinefunction(fn):

                @functools.wraps(fn)
                async def awrapper(*args: Any, **kwargs: Any) -> Any:
                    inp = _inputs(args, kwargs)
                    with self.span(span_name, span_type=span_type, input=inp) as s:
                        result = await fn(*args, **kwargs)
                        if capture_result:
                            s.set_output(result)
                        return result

                return awrapper  # type: ignore[return-value]

            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                inp = _inputs(args, kwargs)
                with self.span(span_name, span_type=span_type, input=inp) as s:
                    result = fn(*args, **kwargs)
                    if capture_result:
                        s.set_output(result)
                    return result

            return wrapper  # type: ignore[return-value]

        return decorator

    # helpers -------------------------------------------------------------------
    def current_span(self) -> AgentSpan | None:
        span = otel_trace.get_current_span()
        if not span.get_span_context().is_valid:
            return None
        return AgentSpan(span, self._redact, self.capture_io, self.max_chars)

    def flush(self, timeout_ms: int = 5000) -> bool:
        return self._provider.force_flush(timeout_ms)

    def shutdown(self) -> None:
        self._provider.shutdown()
