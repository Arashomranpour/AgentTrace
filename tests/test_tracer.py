import asyncio
import io

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from agenttrace import AgentTrace, Redactor
from agenttrace.core import semconv as sc
from agenttrace.exporters import ConsoleTraceExporter
from agenttrace.exporters.otlp import traces_url


@pytest.fixture
def mem():
    return InMemorySpanExporter()


@pytest.fixture
def tracer(mem):
    t = AgentTrace("test-project", exporters=[mem])
    yield t
    t.shutdown()


def by_name(mem):
    return {s.name: s for s in mem.get_finished_spans()}


def test_parent_child_and_ids(tracer, mem):
    with tracer.trace("analysis") as root:
        with tracer.llm("llm_call", model="gpt-4o") as llm:
            llm.set_usage(input_tokens=120, output_tokens=45, cost_usd=0.002)
        with tracer.tool("sql_query", input={"sql": "SELECT 1"}) as tool:
            tool.set_output([[1]])
    spans = by_name(mem)
    assert set(spans) == {"analysis", "llm_call", "sql_query"}
    assert spans["analysis"].parent is None
    for child in ("llm_call", "sql_query"):
        assert spans[child].parent.span_id == spans["analysis"].context.span_id
        assert spans[child].context.trace_id == spans["analysis"].context.trace_id
    assert len(root.trace_id) == 32 and len(root.span_id) == 16
    a = spans["llm_call"].attributes
    assert a[sc.SPAN_TYPE] == "llm"
    assert a[sc.GEN_AI_REQUEST_MODEL] == "gpt-4o"
    assert a[sc.GEN_AI_USAGE_INPUT_TOKENS] == 120
    assert spans["sql_query"].attributes[sc.GEN_AI_TOOL_NAME] == "sql_query"
    assert spans["sql_query"].attributes[sc.INPUT_VALUE] == '{"sql": "SELECT 1"}'
    assert spans["analysis"].status.status_code is StatusCode.OK
    assert spans["analysis"].resource.attributes["service.name"] == "test-project"


def test_trace_inside_trace_starts_new_root(tracer, mem):
    with tracer.trace("outer"), tracer.trace("inner"):
        pass
    spans = by_name(mem)
    assert spans["inner"].parent is None
    assert spans["inner"].context.trace_id != spans["outer"].context.trace_id


def test_exception_recorded_and_reraised(tracer, mem):
    with pytest.raises(ValueError), tracer.trace("t"), tracer.span("boom"):
        raise ValueError("bad sql")
    spans = by_name(mem)
    boom = spans["boom"]
    assert boom.status.status_code is StatusCode.ERROR
    assert "bad sql" in boom.status.description
    assert boom.attributes[sc.ERROR_TYPE] == "ValueError"
    assert any(e.name == "exception" for e in boom.events)
    assert spans["t"].status.status_code is StatusCode.ERROR


def test_events(tracer, mem):
    with tracer.trace("t"), tracer.span("s") as s:
        s.add_event("retry_started", attempt=2, reason={"code": 429})
    ev = by_name(mem)["s"].events[0]
    assert ev.name == "retry_started"
    assert ev.attributes["attempt"] == 2
    assert ev.attributes["reason"] == '{"code": 429}'


def test_redaction(tracer, mem):
    secret = "key sk-abcdefghijklmnopqrstuvwx mail ana@example.com card 4111 1111 1111 1111"
    with tracer.trace("t", input=secret):
        pass
    value = by_name(mem)["t"].attributes[sc.INPUT_VALUE]
    assert "sk-abc" not in value and "ana@" not in value and "4111" not in value
    assert value.count("[REDACTED]") == 3


def test_redactor_keeps_non_luhn_numbers():
    assert Redactor()("order 1234 5678 9012 3456") == "order 1234 5678 9012 3456"
    assert Redactor()('{"password": "hunter2"}') == '{"password": [REDACTED]}'


def test_capture_io_off(mem):
    t = AgentTrace("p", exporters=[mem], capture_io=False)
    with t.trace("t", input="private") as s:
        s.set_output("private")
    attrs = mem.get_finished_spans()[0].attributes
    assert sc.INPUT_VALUE not in attrs and sc.OUTPUT_VALUE not in attrs
    t.shutdown()


def test_observe_sync_and_async(tracer, mem):
    @tracer.observe(span_type="tool")
    def add(a, b=2):
        return a + b

    @tracer.observe("fetch")
    async def fetch(x):
        await asyncio.sleep(0)
        return x * 2

    with tracer.trace("t"):
        assert add(1) == 3
        assert asyncio.run(fetch(4)) == 8
    spans = by_name(mem)
    add_span = next(s for n, s in spans.items() if n.endswith("add"))
    assert add_span.attributes[sc.INPUT_VALUE] == '{"a": 1}'
    assert add_span.attributes[sc.OUTPUT_VALUE] == "3"
    assert spans["fetch"].attributes[sc.OUTPUT_VALUE] == "8"


def test_async_concurrency_keeps_parents(tracer, mem):
    async def worker(name):
        with tracer.span(name):
            await asyncio.sleep(0.01)
            with tracer.span(name + "_child"):
                await asyncio.sleep(0.01)

    async def main():
        with tracer.trace("t"):
            await asyncio.gather(worker("a"), worker("b"))

    asyncio.run(main())
    s = by_name(mem)
    assert s["a_child"].parent.span_id == s["a"].context.span_id
    assert s["b_child"].parent.span_id == s["b"].context.span_id


def test_console_output():
    buf = io.StringIO()
    t = AgentTrace("p", exporters=[ConsoleTraceExporter(out=buf)])
    with t.trace("customer_analysis"):
        with t.llm("llm_call", model="gpt-4o") as s:
            s.set_usage(10, 5)
        with pytest.raises(RuntimeError), t.tool("database_query"):
            raise RuntimeError("timeout")
    out = buf.getvalue()
    assert "Trace: customer_analysis  [ERROR]" in out
    assert "├── llm_call (llm, gpt-4o)" in out and "tokens 10→5" in out
    assert "└── database_query (tool)" in out and "RuntimeError: timeout" in out
    assert "Tokens: 10 in / 5 out" in out
    t.shutdown()


def test_disabled_env(monkeypatch, mem):
    monkeypatch.setenv("AGENTTRACE_DISABLED", "1")
    t = AgentTrace("p", exporters=[mem])
    with t.trace("t"):
        pass
    assert mem.get_finished_spans() == ()
    t.shutdown()


def test_traces_url():
    assert traces_url("http://localhost:4318") == "http://localhost:4318/v1/traces"
    assert traces_url("http://h/v1/traces/") == "http://h/v1/traces"
