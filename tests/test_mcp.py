"""MCP server: tool logic on real stored traces, plus an end-to-end stdio session."""

import json
import os
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agenttrace import AgentTrace, mcp_server
from agenttrace.store import TraceStore
from tests.test_langchain import build_graph

EXPECTED_TOOLS = {
    "list_traces",
    "get_trace",
    "get_failed_spans",
    "get_slow_spans",
    "analyze_trace",
    "compare_traces",
    "get_stats",
}


@pytest.fixture
def populated(db, monkeypatch):
    tracer = AgentTrace("sales-agent", store=db)
    handler = tracer.langchain_handler()
    build_graph().invoke({"question": "Revenue by region?"}, config={"callbacks": [handler]})
    with pytest.raises(ValueError):
        build_graph(fail_sql=True).invoke({"question": "Revenue?"}, config={"callbacks": [handler]})
    # a run that recovers from a failed retrieval and loops on a tool
    with tracer.trace("research_agent"):
        try:
            with tracer.span("vector_search", span_type="retriever"):
                raise TimeoutError("vector store timed out")
        except TimeoutError:
            pass
        for _ in range(3):
            with tracer.tool("web_search", input={"q": "same query"}) as t:
                t.set_output([])
    tracer.shutdown()
    monkeypatch.setattr(mcp_server, "_store", TraceStore(db))
    traces = {t["name"]: t for t in mcp_server.list_traces()["traces"]}
    return traces


def test_list_traces(populated):
    res = mcp_server.list_traces(status="error")
    assert res["ok"] and res["count"] == 1
    assert res["traces"][0]["name"] == "LangGraph"
    assert mcp_server.list_traces(limit=1)["traces"][0]["name"] == "research_agent"


def test_get_trace_tree(populated):
    good = next(
        t for t in mcp_server.list_traces(status="ok")["traces"] if t["name"] == "LangGraph"
    )
    res = mcp_server.get_trace(good["trace_id"][:10], max_chars=40)
    assert res["ok"]
    root = res["tree"][0]
    assert root["name"] == "LangGraph"
    assert [c["name"] for c in root["children"]] == ["planner", "executor", "analyst"]
    llm = root["children"][0]["children"][0]
    assert llm["span_type"] == "llm" and llm["input_tokens"] == 50
    assert "more chars" in root["input"] or len(root["input"]) <= 40
    no_io = mcp_server.get_trace(good["trace_id"], include_io=False)
    assert "input" not in no_io["tree"][0]


def test_failed_spans(populated):
    res = mcp_server.get_failed_spans()
    names = [s["name"] for s in res["spans"]]
    assert "run_sql" in names and "vector_search" in names
    sql = next(s for s in res["spans"] if s["name"] == "run_sql")
    assert sql["exception"]["type"] == "ValueError"


def test_analyze_failed_run_finds_origin(populated):
    bad = mcp_server.list_traces(status="error")["traces"][0]
    res = mcp_server.analyze_trace(bad["trace_id"])
    assert res["ok"]
    assert res["failure"]["name"] == "run_sql"
    assert res["failure"]["path"] == "LangGraph > executor > run_sql"
    assert "no such column" in res["failure"]["message"]
    assert res["failure"]["input"] is not None
    assert any("arguments" in c for c in res["what_to_check"])


def test_analyze_recovered_errors_loops_and_empty_results(populated):
    t = next(t for t in mcp_server.list_traces()["traces"] if t["name"] == "research_agent")
    res = mcp_server.analyze_trace(t["trace_id"])
    assert res["failure"] is None
    assert res["recovered_errors"][0]["name"] == "vector_search"
    text = " ".join(res["findings"])
    assert "caught" in text and "Possible loop" in text and "empty result" in text


def test_compare_good_vs_bad(populated):
    langgraph = [t for t in mcp_server.list_traces()["traces"] if t["name"] == "LangGraph"]
    bad, good = langgraph  # newest first
    res = mcp_server.compare_traces(good["trace_id"], bad["trace_id"])
    assert res["ok"]
    assert res["first_divergence"]["a"] == "executor > run_sql"
    assert "error" in res["first_divergence"]["reason"]
    assert "analyst" in res["steps_only_in_a"]
    assert res["delta"]["error_count"] == 3


def test_stats(populated):
    res = mcp_server.get_stats()
    assert res["ok"] and res["traces"] == 3 and res["failed_traces"] == 1
    assert {t["name"] for t in res["top_tools"]} >= {"run_sql", "web_search"}


def test_errors_are_returned_not_raised(populated):
    assert mcp_server.get_trace("ffffffff")["ok"] is False
    assert mcp_server.get_trace("abc")["ok"] is False


async def test_stdio_end_to_end(populated, db):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "agenttrace.mcp_server", "--db", str(db)],
        env={**os.environ},
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        init = await session.initialize()
        assert init.serverInfo.name == "agenttrace"
        tools = await session.list_tools()
        assert {t.name for t in tools.tools} == EXPECTED_TOOLS
        for t in tools.tools:
            assert t.annotations is None or not getattr(t.annotations, "destructiveHint", False)
        result = await session.call_tool("list_traces", {"status": "error"})
        payload = json.loads(result.content[0].text)
        assert payload["ok"] and payload["traces"][0]["name"] == "LangGraph"
        tid = payload["traces"][0]["trace_id"]
        analysis = json.loads(
            (await session.call_tool("analyze_trace", {"trace_id": tid[:8]})).content[0].text
        )
        assert analysis["failure"]["name"] == "run_sql"
