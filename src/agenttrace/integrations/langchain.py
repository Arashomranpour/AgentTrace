"""LangChain and LangGraph integration.

Usage::

    handler = tracer.langchain_handler()
    graph.invoke(state, config={"callbacks": [handler]})

Each chain, LangGraph node, chat model / LLM call, tool and retriever becomes a
span, with the parent/child structure LangChain reports. Spans nest under any
AgentTrace span that is current when the run starts (e.g. ``tracer.trace``).
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
from uuid import UUID

from opentelemetry import trace as otel_trace
from opentelemetry.trace import Span, Status, StatusCode

try:
    from langchain_core.callbacks import BaseCallbackHandler
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "The LangChain integration needs langchain-core: pip install 'agenttrace-mcp[langchain]'"
    ) from exc

from ..core import semconv as sc
from ..core.span import AgentSpan

if TYPE_CHECKING:
    from ..core.tracer import AgentTrace

_HIDDEN_TAG = "langsmith:hidden"


def _run_name(serialized: dict[str, Any] | None, kwargs: dict[str, Any], default: str) -> str:
    if kwargs.get("name"):
        return str(kwargs["name"])
    if serialized:
        if serialized.get("name"):
            return str(serialized["name"])
        ident = serialized.get("id")
        if isinstance(ident, list) and ident:
            return str(ident[-1])
    return default


def _message_text(msg: Any) -> Any:
    content = getattr(msg, "content", msg)
    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls:
        return {"content": content, "tool_calls": tool_calls}
    return content


def _messages_payload(messages: list[list[Any]]) -> list[dict[str, Any]]:
    flat = messages[0] if len(messages) == 1 else [m for batch in messages for m in batch]
    return [{"role": getattr(m, "type", "message"), "content": _message_text(m)} for m in flat]


class AgentTraceCallbackHandler(BaseCallbackHandler):
    """LangChain callback handler that records runs as AgentTrace spans."""

    raise_error = False
    run_inline = True  # keep callbacks ordered and on the caller's context

    def __init__(self, tracer: AgentTrace) -> None:
        super().__init__()
        self._at = tracer
        self._spans: dict[UUID, Span] = {}
        self._skipped: dict[UUID, UUID | None] = {}
        self._lock = threading.Lock()

    # plumbing -------------------------------------------------------------
    def _parent_span(self, parent_run_id: UUID | None) -> Span | None:
        with self._lock:
            while parent_run_id is not None and parent_run_id in self._skipped:
                parent_run_id = self._skipped[parent_run_id]
            if parent_run_id is not None and parent_run_id in self._spans:
                return self._spans[parent_run_id]
        current = otel_trace.get_current_span()
        return current if current.get_span_context().is_valid else None

    def _start(
        self,
        run_id: UUID,
        parent_run_id: UUID | None,
        name: str,
        span_type: str,
        tags: list[str] | None,
        metadata: dict[str, Any] | None,
        input: Any = None,
    ) -> AgentSpan | None:
        if tags and _HIDDEN_TAG in tags:
            with self._lock:
                self._skipped[run_id] = parent_run_id
            return None
        parent = self._parent_span(parent_run_id)
        ctx = otel_trace.set_span_in_context(parent) if parent else None
        if parent is None:
            from opentelemetry import context as otel_context

            ctx = otel_context.Context()
        otel_span = self._at._tracer.start_span(name, context=ctx)
        span = AgentSpan(otel_span, self._at._redact, self._at.capture_io, self._at.max_chars)
        span.set_attribute(sc.SPAN_TYPE, span_type)
        span.set_attribute("langchain.run_id", str(run_id))
        md = metadata or {}
        if md.get("langgraph_node"):
            span.set_attribute("langgraph.node", str(md["langgraph_node"]))
        if md.get("langgraph_step") is not None:
            span.set_attribute("langgraph.step", int(md["langgraph_step"]))
        if md.get("thread_id"):
            span.set_attribute("session.id", str(md["thread_id"]))
        if tags:
            span.set_attribute("langchain.tags", [str(t) for t in tags])
        span.set_input(input)
        with self._lock:
            self._spans[run_id] = otel_span
        return span

    def _get(self, run_id: UUID) -> AgentSpan | None:
        with self._lock:
            otel_span = self._spans.get(run_id)
        if otel_span is None:
            return None
        return AgentSpan(otel_span, self._at._redact, self._at.capture_io, self._at.max_chars)

    def _end(self, run_id: UUID, output: Any = None, error: BaseException | None = None) -> None:
        with self._lock:
            self._skipped.pop(run_id, None)
            otel_span = self._spans.pop(run_id, None)
        if otel_span is None:
            return
        span = AgentSpan(otel_span, self._at._redact, self._at.capture_io, self._at.max_chars)
        if error is not None:
            span.record_error(error)
        else:
            span.set_output(output)
            otel_span.set_status(Status(StatusCode.OK))
        otel_span.end()

    # chains / LangGraph nodes ---------------------------------------------
    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = _run_name(serialized, kwargs, "chain")
        is_node = bool((metadata or {}).get("langgraph_node")) and parent_run_id is not None
        span_type = sc.SpanType.AGENT if is_node else sc.SpanType.CHAIN
        self._start(run_id, parent_run_id, name, span_type, tags, metadata, inputs)

    def on_chain_end(self, outputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, outputs)

    def on_chain_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        # LangGraph uses an exception to pause on interrupt(); that is not a failure.
        if type(error).__name__ in {"GraphInterrupt", "NodeInterrupt", "ParentCommand"}:
            span = self._get(run_id)
            if span:
                span.add_event("graph_interrupt", reason=type(error).__name__)
            self._end(run_id, None)
            return
        self._end(run_id, error=error)

    # LLMs -------------------------------------------------------------------
    def _llm_start(
        self,
        serialized: dict[str, Any],
        payload: Any,
        run_id: UUID,
        parent_run_id: UUID | None,
        tags: list[str] | None,
        metadata: dict[str, Any] | None,
        kwargs: dict[str, Any],
    ) -> None:
        name = _run_name(serialized, kwargs, "llm")
        span = self._start(run_id, parent_run_id, name, sc.SpanType.LLM, tags, metadata, payload)
        if span is None:
            return
        params = kwargs.get("invocation_params") or {}
        md = metadata or {}
        model = (
            params.get("model")
            or params.get("model_name")
            or md.get("ls_model_name")
            or params.get("_type")
        )
        if model:
            span.set_model(str(model), md.get("ls_provider"))
        for key in ("temperature", "max_tokens"):
            if params.get(key) is not None:
                span.set_attribute(f"gen_ai.request.{key}", params[key])

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        payload = prompts[0] if len(prompts) == 1 else prompts
        self._llm_start(serialized, payload, run_id, parent_run_id, tags, metadata, kwargs)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        payload = _messages_payload(messages)
        self._llm_start(serialized, payload, run_id, parent_run_id, tags, metadata, kwargs)

    def on_llm_end(self, response: Any, *, run_id: UUID, **kwargs: Any) -> None:
        span = self._get(run_id)
        if span is not None:
            in_tok = out_tok = 0
            found = False
            outputs = []
            for gens in getattr(response, "generations", []) or []:
                for gen in gens:
                    msg = getattr(gen, "message", None)
                    usage = getattr(msg, "usage_metadata", None) if msg is not None else None
                    if usage:
                        found = True
                        in_tok += int(usage.get("input_tokens", 0) or 0)
                        out_tok += int(usage.get("output_tokens", 0) or 0)
                    outputs.append(_message_text(msg) if msg is not None else gen.text)
            llm_output = getattr(response, "llm_output", None) or {}
            token_usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
            if not found and token_usage:
                found = True
                in_tok = int(token_usage.get("prompt_tokens", token_usage.get("input_tokens", 0)))
                out_tok = int(
                    token_usage.get("completion_tokens", token_usage.get("output_tokens", 0))
                )
            if found:
                span.set_usage(in_tok, out_tok)
            model_name = llm_output.get("model_name") or llm_output.get("model")
            if model_name:
                span.set_attribute("gen_ai.response.model", str(model_name))
            output = outputs[0] if len(outputs) == 1 else outputs
            self._end(run_id, output)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, error=error)

    # tools --------------------------------------------------------------------
    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = _run_name(serialized, kwargs, "tool")
        span = self._start(
            run_id, parent_run_id, name, sc.SpanType.TOOL, tags, metadata, inputs or input_str
        )
        if span is not None:
            span.set_attribute(sc.GEN_AI_TOOL_NAME, name)

    def on_tool_end(self, output: Any, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, getattr(output, "content", output))

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, error=error)

    # retrievers ---------------------------------------------------------------
    def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        name = _run_name(serialized, kwargs, "retriever")
        self._start(run_id, parent_run_id, name, sc.SpanType.RETRIEVER, tags, metadata, query)

    def on_retriever_end(self, documents: Sequence[Any], *, run_id: UUID, **kwargs: Any) -> None:
        docs = [
            {"content": getattr(d, "page_content", str(d)), "metadata": getattr(d, "metadata", {})}
            for d in documents
        ]
        span = self._get(run_id)
        if span is not None:
            span.set_attribute("retrieval.documents.count", len(docs))
        self._end(run_id, docs)

    def on_retriever_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._end(run_id, error=error)

    # misc -------------------------------------------------------------------
    def on_retry(self, retry_state: Any, *, run_id: UUID, **kwargs: Any) -> None:
        span = self._get(run_id)
        if span is not None:
            attempt = getattr(retry_state, "attempt_number", None)
            outcome = getattr(retry_state, "outcome", None)
            exc = outcome.exception() if outcome is not None and outcome.failed else None
            span.add_event(
                "retry",
                attempt=attempt if attempt is not None else -1,
                error=repr(exc) if exc else "",
            )
