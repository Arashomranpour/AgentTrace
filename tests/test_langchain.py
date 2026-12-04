"""Integration tests against real LangChain / LangGraph runs (fake LLM, no API key)."""

import itertools
import sys
from typing import TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from agenttrace import AgentTrace
from agenttrace.core import semconv as sc


class State(TypedDict, total=False):
    question: str
    sql: str
    rows: list
    answer: str


def _llm(*texts):
    return GenericFakeChatModel(
        messages=itertools.cycle(
            [
                AIMessage(
                    content=t,
                    usage_metadata={"input_tokens": 50, "output_tokens": 10, "total_tokens": 60},
                )
                for t in texts
            ]
        )
    )


def build_graph(fail_sql: bool = False):
    llm = _llm("SELECT region, SUM(revenue) FROM sales GROUP BY region", "North grew 15%.")

    @tool
    def run_sql(query: str) -> list:
        """Run a SQL query."""
        if fail_sql:
            raise ValueError("no such column: revenue")
        return [["North", 115], ["South", 90]]

    def planner(state: State) -> State:
        return {"sql": llm.invoke(state["question"]).content}

    def executor(state: State) -> State:
        return {"rows": run_sql.invoke({"query": state["sql"]})}

    def analyst(state: State) -> State:
        return {"answer": llm.invoke(f"Analyse {state['rows']}").content}

    g = StateGraph(State)
    g.add_node("planner", planner)
    g.add_node("executor", executor)
    g.add_node("analyst", analyst)
    g.add_edge(START, "planner")
    g.add_edge("planner", "executor")
    g.add_edge("executor", "analyst")
    g.add_edge("analyst", END)
    return g.compile()


@pytest.fixture
def mem():
    return InMemorySpanExporter()


@pytest.fixture
def tracer(mem):
    t = AgentTrace("lg", exporters=[mem])
    yield t
    t.shutdown()


def _check_graph_structure(spans):
    by_name = {}
    for s in spans:
        by_name.setdefault(s.name, []).append(s)
    root = by_name["LangGraph"][0]
    assert root.parent is None
    trace_ids = {s.context.trace_id for s in spans}
    assert len(trace_ids) == 1, "everything must belong to one trace"
    for node in ("planner", "executor", "analyst"):
        span = by_name[node][0]
        assert span.parent.span_id == root.context.span_id
        assert span.attributes[sc.SPAN_TYPE] == "agent"
        assert span.attributes["langgraph.node"] == node
    llm_spans = [s for s in spans if s.attributes.get(sc.SPAN_TYPE) == "llm"]
    assert len(llm_spans) == 2
    for s in llm_spans:
        assert s.attributes[sc.GEN_AI_USAGE_INPUT_TOKENS] == 50
        assert s.attributes[sc.GEN_AI_USAGE_OUTPUT_TOKENS] == 10
        assert s.parent.span_id in {
            by_name["planner"][0].context.span_id,
            by_name["analyst"][0].context.span_id,
        }
    sql = by_name["run_sql"][0]
    assert sql.attributes[sc.SPAN_TYPE] == "tool"
    assert sql.parent.span_id == by_name["executor"][0].context.span_id
    return by_name


def test_langgraph_run_is_traced(tracer, mem):
    out = build_graph().invoke(
        {"question": "Revenue by region?"}, config={"callbacks": [tracer.langchain_handler()]}
    )
    assert out["answer"] == "North grew 15%."
    spans = mem.get_finished_spans()
    by_name = _check_graph_structure(spans)
    assert "SELECT region" in by_name["planner"][0].attributes[sc.OUTPUT_VALUE]
    assert "North" in by_name["run_sql"][0].attributes[sc.OUTPUT_VALUE]
    assert all(s.status.status_code is StatusCode.OK for s in spans)
    # LangGraph's internal plumbing (hidden runs) must not show up as spans
    assert not any(s.name.startswith("ChannelWrite") for s in spans)


@pytest.mark.skipif(
    sys.version_info < (3, 11),
    reason="LangChain only propagates callbacks to nested runs in async code on Python 3.11+; "
    "on 3.10 nodes must pass `config` to child runnables explicitly (LangChain limitation)",
)
async def test_langgraph_async_run_is_traced(tracer, mem):
    out = await build_graph().ainvoke(
        {"question": "Revenue by region?"}, config={"callbacks": [tracer.langchain_handler()]}
    )
    assert out["answer"] == "North grew 15%."
    _check_graph_structure(mem.get_finished_spans())


def test_tool_failure_marks_tool_node_and_graph(tracer, mem):
    with pytest.raises(ValueError):
        build_graph(fail_sql=True).invoke(
            {"question": "Revenue?"}, config={"callbacks": [tracer.langchain_handler()]}
        )
    spans = {s.name: s for s in mem.get_finished_spans()}
    for name in ("run_sql", "executor", "LangGraph"):
        assert spans[name].status.status_code is StatusCode.ERROR, name
    assert "no such column" in spans["run_sql"].status.description
    assert "analyst" not in spans


def test_graph_nests_under_manual_trace(tracer, mem):
    with tracer.trace("user_request") as root:
        build_graph().invoke({"question": "q"}, config={"callbacks": [tracer.langchain_handler()]})
    spans = {s.name: s for s in mem.get_finished_spans()}
    assert spans["LangGraph"].parent.span_id == int(root.span_id, 16)
    assert len({s.context.trace_id for s in spans.values()}) == 1


def test_handler_is_reusable_and_leak_free(tracer, mem):
    handler = tracer.langchain_handler()
    graph = build_graph()
    for _ in range(3):
        graph.invoke({"question": "q"}, config={"callbacks": [handler]})
    assert handler._spans == {} and handler._skipped == {}
    roots = [s for s in mem.get_finished_spans() if s.parent is None]
    assert len(roots) == 3 and len({s.context.trace_id for s in roots}) == 3
