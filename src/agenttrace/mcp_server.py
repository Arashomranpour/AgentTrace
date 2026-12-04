"""AgentTrace MCP server: lets an AI agent debug another agent's runs.

Read-only. It reads the local trace store that ``AgentTrace(store=True)``
writes (default ~/.agenttrace/traces.db, or $AGENTTRACE_DB / --db).

Run:  agenttrace-mcp            (stdio, for Claude Desktop / Cursor / any MCP client)
      agenttrace-mcp --db path/to/traces.db
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

from . import __version__
from .analysis import analyze, compare, span_tree
from .store.sqlite import ENV_DB, TraceStore

INSTRUCTIONS = """\
AgentTrace records the execution of AI agents (LLM calls, tools, sub-agents,
retries, errors, latency, tokens). Use these tools to debug agent runs:
1. list_traces (status="error" for failures) or get_stats for an overview.
2. analyze_trace(trace_id) for a diagnosis: failing span, root-cause candidates,
   bottlenecks and token use.
3. get_trace for the full span tree with inputs/outputs when you need evidence.
4. compare_traces(good, bad) to see where a failing run diverged from a good one.
Trace ids accept a unique prefix (>= 6 chars). All tools are read-only.
"""

mcp = FastMCP("agenttrace", instructions=INSTRUCTIONS)
_store = TraceStore()


def _err(exc: Exception) -> dict[str, Any]:
    return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _clip(text: Any, max_chars: int) -> Any:
    if isinstance(text, str) and len(text) > max_chars:
        return text[:max_chars] + f"... [{len(text) - max_chars} more chars]"
    return text


@mcp.tool()
def list_traces(
    limit: int = 20,
    status: Literal["all", "error", "ok"] = "all",
    name_contains: str | None = None,
    project: str | None = None,
    since_minutes: float | None = None,
) -> dict[str, Any]:
    """List recent agent runs (newest first) with status, duration, span/error
    counts, tokens and cost. Use status="error" to find failed runs."""
    try:
        traces = _store.list_traces(limit, status, name_contains, project, since_minutes)
        return {"ok": True, "count": len(traces), "traces": traces}
    except Exception as exc:
        return _err(exc)


@mcp.tool()
def get_trace(trace_id: str, include_io: bool = True, max_chars: int = 1500) -> dict[str, Any]:
    """Full span tree of one run: every LLM call, tool, node and step with
    timing, status, model, tokens, events, errors and (optionally) inputs/outputs."""
    try:
        tid = _store.resolve_trace_id(trace_id)
        spans = _store.spans(tid)
        if not include_io:
            for s in spans:
                s.pop("input", None)
                s.pop("output", None)
        else:
            for s in spans:
                s["input"] = _clip(s.get("input"), max_chars)
                s["output"] = _clip(s.get("output"), max_chars)
        return {"ok": True, "summary": _store.trace_summary(tid), "tree": span_tree(spans)}
    except Exception as exc:
        return _err(exc)


@mcp.tool()
def get_failed_spans(
    trace_id: str | None = None, since_minutes: float | None = None, limit: int = 20
) -> dict[str, Any]:
    """Spans that ended in error, newest first, with exception type, message and
    the tail of the stack trace. Scope to one trace or a recent time window."""
    try:
        tid = _store.resolve_trace_id(trace_id) if trace_id else None
        spans = _store.find_spans(
            trace_id=tid, status="error", since_minutes=since_minutes, limit=limit
        )
        return {"ok": True, "count": len(spans), "spans": spans}
    except Exception as exc:
        return _err(exc)


@mcp.tool()
def get_slow_spans(
    trace_id: str | None = None,
    min_duration_ms: float = 0,
    span_type: Literal["any", "llm", "tool", "agent", "chain", "retriever", "custom"] = "any",
    since_minutes: float | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Slowest operations (by duration), optionally within one trace or of one
    span type, to find latency bottlenecks."""
    try:
        tid = _store.resolve_trace_id(trace_id) if trace_id else None
        spans = _store.find_spans(
            trace_id=tid,
            min_duration_ms=min_duration_ms,
            since_minutes=since_minutes,
            order="slowest",
            limit=500 if span_type != "any" else limit,
        )
        if span_type != "any":
            spans = [s for s in spans if s["span_type"] == span_type][:limit]
        return {"ok": True, "count": len(spans), "spans": spans}
    except Exception as exc:
        return _err(exc)


@mcp.tool()
def analyze_trace(trace_id: str) -> dict[str, Any]:
    """Diagnose one run: outcome, the span where the failure originated and how
    it propagated, retries, the critical path and bottlenecks, token use per
    model, and concrete things to check."""
    try:
        tid = _store.resolve_trace_id(trace_id)
        return {"ok": True, **analyze(_store.trace_summary(tid), _store.spans(tid))}
    except Exception as exc:
        return _err(exc)


@mcp.tool()
def compare_traces(trace_id_a: str, trace_id_b: str) -> dict[str, Any]:
    """Compare two runs (e.g. a good one and a failing one): status, duration and
    token deltas, steps only in one run, per-step changes, and the first step
    where they diverged."""
    try:
        a = _store.resolve_trace_id(trace_id_a)
        b = _store.resolve_trace_id(trace_id_b)
        return {
            "ok": True,
            **compare(
                _store.trace_summary(a), _store.spans(a), _store.trace_summary(b), _store.spans(b)
            ),
        }
    except Exception as exc:
        return _err(exc)


@mcp.tool()
def get_stats(since_hours: float = 24, project: str | None = None) -> dict[str, Any]:
    """Overview of a time window: run count, error rate, latency p50/p95, tokens,
    cost, per-model usage, most used tools and most common error types."""
    try:
        return {"ok": True, **_store.stats(since_hours, project)}
    except Exception as exc:
        return _err(exc)


def main(argv: list[str] | None = None) -> None:
    global _store
    parser = argparse.ArgumentParser(prog="agenttrace-mcp", description=__doc__.split("\n")[0])
    parser.add_argument(
        "--db", help=f"trace database (default: ${ENV_DB} or ~/.agenttrace/traces.db)"
    )
    parser.add_argument("--version", action="version", version=f"agenttrace-mcp {__version__}")
    args = parser.parse_args(argv)
    if args.db:
        os.environ[ENV_DB] = args.db
    _store = TraceStore(args.db)
    print(f"agenttrace-mcp {__version__} reading {_store.path}", file=sys.stderr)
    mcp.run()


if __name__ == "__main__":
    main()
