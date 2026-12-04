import sqlite3
import threading
import time

import pytest

from agenttrace import AgentTrace
from agenttrace.store import SQLiteSpanExporter, TraceStore


def _run(tracer, name, fail=False, tokens=(100, 20), sleep=0.0):
    try:
        with tracer.trace(name, input={"q": name}):
            with tracer.llm("plan", model="gpt-4o-mini") as s:
                s.set_usage(*tokens, cost_usd=0.001)
            with tracer.tool("run_sql", input={"sql": "SELECT 1"}) as t:
                time.sleep(sleep)
                if fail:
                    raise ValueError("no such column: revenu")
                t.set_output([[1]])
    except ValueError:
        pass


def test_store_roundtrip_and_listing(stored):
    tracer, store = stored
    _run(tracer, "ok_run")
    _run(tracer, "bad_run", fail=True)
    tracer.flush()

    all_traces = store.list_traces()
    assert [t["name"] for t in all_traces] == ["bad_run", "ok_run"]  # newest first
    bad, ok = all_traces
    assert bad["status"] == "error" and bad["error_count"] == 2  # tool + root
    assert ok["status"] == "ok" and ok["span_count"] == 3
    assert ok["input_tokens"] == 100 and ok["output_tokens"] == 20
    assert ok["cost_usd"] == pytest.approx(0.001)
    assert ok["project"] == "test-agent"

    assert [t["name"] for t in store.list_traces(status="error")] == ["bad_run"]
    assert [t["name"] for t in store.list_traces(status="ok")] == ["ok_run"]
    assert [t["name"] for t in store.list_traces(name_contains="ok_")] == ["ok_run"]
    assert store.list_traces(project="other") == []
    assert len(store.list_traces(since_minutes=5)) == 2


def test_spans_and_failed_spans(stored):
    tracer, store = stored
    _run(tracer, "bad_run", fail=True)
    tracer.flush()
    tid = store.list_traces()[0]["trace_id"]
    spans = store.spans(tid)
    assert {s["name"] for s in spans} == {"bad_run", "plan", "run_sql"}
    tool = next(s for s in spans if s["name"] == "run_sql")
    assert tool["input"] == '{"sql": "SELECT 1"}'
    assert tool["error_type"] == "ValueError"

    failed = store.find_spans(trace_id=tid, status="error")
    sql_fail = next(s for s in failed if s["name"] == "run_sql")
    assert sql_fail["exception"]["type"] == "ValueError"
    assert "revenu" in sql_fail["exception"]["message"]
    assert "ValueError" in sql_fail["exception"]["stacktrace_tail"]


def test_prefix_resolution(stored):
    tracer, store = stored
    _run(tracer, "r")
    tracer.flush()
    tid = store.list_traces()[0]["trace_id"]
    assert store.resolve_trace_id(tid[:8]) == tid
    assert store.resolve_trace_id(tid.upper()) == tid
    with pytest.raises(ValueError):
        store.resolve_trace_id("abc")
    with pytest.raises(LookupError):
        store.resolve_trace_id("ffffffffff")


def test_slow_spans_and_stats(stored):
    tracer, store = stored
    _run(tracer, "slow", sleep=0.12)
    _run(tracer, "fast")
    _run(tracer, "broken", fail=True)
    tracer.flush()
    slow_trace = store.list_traces(name_contains="slow")[0]["trace_id"]
    slowest = store.find_spans(order="slowest", limit=1)[0]
    assert slowest["trace_id"] == slow_trace  # the root or its sleeping tool
    assert slowest["duration_ms"] >= 90  # coarse clocks (Windows) round to ~15.6ms
    stats = store.stats()
    assert stats["traces"] == 3 and stats["failed_traces"] == 1
    assert stats["error_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert stats["latency_ms"]["max"] >= 90
    assert stats["models"][0]["model"] == "gpt-4o-mini"
    assert stats["models"][0]["calls"] == 3
    assert stats["top_tools"][0] == {
        "name": "run_sql",
        "calls": 3,
        "errors": 1,
        "avg_ms": stats["top_tools"][0]["avg_ms"],
    }
    assert stats["error_types"][0]["error_type"] == "ValueError"


def test_missing_db_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="store=True"):
        TraceStore(tmp_path / "nope.db").list_traces()


def test_reader_is_read_only(stored, db):
    tracer, store = stored
    _run(tracer, "r")
    tracer.flush()
    conn = store._conn()
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM spans")
    conn.close()


def test_retention_prunes_old_traces(db):
    tracer = AgentTrace("p", store=db)
    _run(tracer, "old")
    tracer.shutdown()
    conn = sqlite3.connect(db)
    week = int(8 * 86400 * 1e9)
    conn.execute("UPDATE spans SET start_ns = start_ns - ?, end_ns = end_ns - ?", (week, week))
    conn.commit()
    conn.close()
    exporter = SQLiteSpanExporter(db, retention_days=7)  # prunes on start
    exporter.shutdown()
    assert TraceStore(db).list_traces() == []


def test_concurrent_threads_and_two_processes_style_writers(db):
    tracer_a = AgentTrace("a", store=db)
    tracer_b = AgentTrace("b", store=db)  # second writer on the same file

    def work(tracer, i):
        _run(tracer, f"run-{i}", fail=i % 5 == 0)

    threads = [
        threading.Thread(target=work, args=(tracer_a if i % 2 else tracer_b, i)) for i in range(40)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    tracer_a.shutdown()
    tracer_b.shutdown()

    store = TraceStore(db)
    traces = store.list_traces(limit=100)
    assert len(traces) == 40
    assert all(t["span_count"] == 3 for t in traces)
    assert sum(t["status"] == "error" for t in traces) == 8
    assert {t["project"] for t in traces} == {"a", "b"}


def test_export_failure_never_breaks_the_agent(db, caplog):
    tracer = AgentTrace("p", store=db)
    exporter = next(
        p.span_exporter
        for p in tracer._provider._active_span_processor._span_processors
        if hasattr(p, "span_exporter") and isinstance(p.span_exporter, SQLiteSpanExporter)
    )
    exporter._conn.close()  # simulate a broken database connection
    with tracer.trace("still_works"):
        pass
    tracer.flush()
    tracer.shutdown()
    assert "failed to write" in caplog.text
