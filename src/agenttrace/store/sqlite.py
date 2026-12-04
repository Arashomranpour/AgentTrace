"""Local trace store on SQLite.

The SDK writes finished spans here (``SQLiteSpanExporter``), and the MCP server
reads them (``TraceStore``) so an AI agent can debug another agent's runs
without any backend. WAL mode lets the writer and readers work concurrently.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import StatusCode

from ..core import semconv as sc

log = logging.getLogger("agenttrace")

ENV_DB = "AGENTTRACE_DB"
SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS spans (
    span_id         TEXT PRIMARY KEY,
    trace_id        TEXT NOT NULL,
    parent_span_id  TEXT,
    project         TEXT,
    name            TEXT NOT NULL,
    span_type       TEXT,
    status          TEXT NOT NULL,
    status_message  TEXT,
    error_type      TEXT,
    start_ns        INTEGER NOT NULL,
    end_ns          INTEGER NOT NULL,
    duration_ms     REAL NOT NULL,
    model           TEXT,
    input_tokens    INTEGER,
    output_tokens   INTEGER,
    cost_usd        REAL,
    input           TEXT,
    output          TEXT,
    attributes      TEXT NOT NULL,
    events          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id);
CREATE INDEX IF NOT EXISTS idx_spans_root ON spans(parent_span_id, start_ns);
CREATE INDEX IF NOT EXISTS idx_spans_start ON spans(start_ns);
CREATE INDEX IF NOT EXISTS idx_spans_status ON spans(status);
"""

_KNOWN = {
    sc.SPAN_TYPE,
    sc.GEN_AI_REQUEST_MODEL,
    sc.GEN_AI_USAGE_INPUT_TOKENS,
    sc.GEN_AI_USAGE_OUTPUT_TOKENS,
    sc.COST_USD,
    sc.INPUT_VALUE,
    sc.OUTPUT_VALUE,
    sc.ERROR_TYPE,
}


def default_db_path() -> Path:
    env = os.getenv(ENV_DB)
    if env:
        return Path(env).expanduser()
    return Path.home() / ".agenttrace" / "traces.db"


def _connect(path: Path, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=10)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=10, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=10000")
    conn.row_factory = sqlite3.Row
    return conn


def _status(span: ReadableSpan) -> str:
    code = span.status.status_code
    return "error" if code is StatusCode.ERROR else "ok" if code is StatusCode.OK else "unset"


def _row(span: ReadableSpan) -> tuple:
    attrs = dict(span.attributes or {})
    start = span.start_time or 0
    end = span.end_time or start
    parent = span.parent.span_id if span.parent and span.parent.is_valid else None
    events = [
        {
            "name": e.name,
            "timestamp_ns": e.timestamp,
            "attributes": {
                k: v if not isinstance(v, tuple) else list(v)
                for k, v in (e.attributes or {}).items()
            },
        }
        for e in span.events
    ]
    extra = {
        k: (list(v) if isinstance(v, tuple) else v) for k, v in attrs.items() if k not in _KNOWN
    }
    project = (span.resource.attributes or {}).get(sc.PROJECT) if span.resource else None
    return (
        format(span.context.span_id, "016x"),
        format(span.context.trace_id, "032x"),
        format(parent, "016x") if parent else None,
        project,
        span.name,
        attrs.get(sc.SPAN_TYPE, "custom"),
        _status(span),
        span.status.description,
        attrs.get(sc.ERROR_TYPE),
        start,
        end,
        (end - start) / 1e6,
        attrs.get(sc.GEN_AI_REQUEST_MODEL),
        attrs.get(sc.GEN_AI_USAGE_INPUT_TOKENS),
        attrs.get(sc.GEN_AI_USAGE_OUTPUT_TOKENS),
        attrs.get(sc.COST_USD),
        attrs.get(sc.INPUT_VALUE),
        attrs.get(sc.OUTPUT_VALUE),
        json.dumps(extra, default=str),
        json.dumps(events, default=str),
    )


def init_db(path: Path) -> None:
    conn = _connect(path)
    try:
        with conn:
            conn.executescript(_SCHEMA)
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
    finally:
        conn.close()


class SQLiteSpanExporter(SpanExporter):
    """Writes finished spans to a local SQLite file.

    Args:
        path: database file (default ``~/.agenttrace/traces.db`` or $AGENTTRACE_DB).
        retention_days: on start-up, delete traces older than this (None = keep all).
    """

    def __init__(self, path: str | Path | None = None, retention_days: float | None = 30) -> None:
        self.path = Path(path).expanduser() if path else default_db_path()
        init_db(self.path)
        self._conn = _connect(self.path)
        self._lock = threading.Lock()
        self._closed = False
        if retention_days is not None:
            self.prune(retention_days)

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if self._closed:
            return SpanExportResult.FAILURE
        try:
            rows = [_row(s) for s in spans]
            with self._lock, self._conn:
                self._conn.executemany(
                    f"INSERT OR REPLACE INTO spans VALUES ({','.join('?' * 20)})", rows
                )
            return SpanExportResult.SUCCESS
        except Exception:  # never break the user's agent because of tracing
            log.exception("agenttrace: failed to write %d span(s) to %s", len(spans), self.path)
            return SpanExportResult.FAILURE

    def prune(self, older_than_days: float) -> int:
        cutoff = time.time_ns() - int(older_than_days * 86400 * 1e9)
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM spans WHERE trace_id IN ("
                " SELECT trace_id FROM spans GROUP BY trace_id HAVING MAX(end_ns) < ?)",
                (cutoff,),
            )
        return cur.rowcount

    def shutdown(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._conn.close()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


# ---------------------------------------------------------------------------
# Read side (used by the MCP server; opened read-only)
# ---------------------------------------------------------------------------

_TRACE_SUMMARY = """
SELECT r.trace_id, r.name, r.project, r.start_ns, r.end_ns,
       (MAX(s.end_ns) - MIN(s.start_ns)) / 1e6 AS duration_ms,
       COUNT(*) AS span_count,
       SUM(s.status = 'error') AS error_count,
       COALESCE(SUM(s.input_tokens), 0) AS input_tokens,
       COALESCE(SUM(s.output_tokens), 0) AS output_tokens,
       COALESCE(SUM(s.cost_usd), 0) AS cost_usd,
       r.status AS root_status, r.status_message AS root_message
FROM spans r JOIN spans s ON s.trace_id = r.trace_id
WHERE r.parent_span_id IS NULL {where}
GROUP BY r.span_id
{having}
ORDER BY r.start_ns DESC, r.rowid DESC
LIMIT ?
"""


def _iso(ns: int | None) -> str | None:
    if not ns:
        return None
    return (
        time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(ns / 1e9)) + f".{int(ns % 1e9 / 1e6):03d}Z"
    )


class TraceStore:
    """Read-only queries over the local trace database."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path).expanduser() if path else default_db_path()

    def _conn(self) -> sqlite3.Connection:
        if not self.path.exists():
            raise FileNotFoundError(
                f"No trace database at {self.path}. Run an agent with "
                "AgentTrace(..., store=True) first, or set AGENTTRACE_DB."
            )
        return _connect(self.path, readonly=True)

    def _query(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        conn = self._conn()
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    @staticmethod
    def _summary(row: dict[str, Any]) -> dict[str, Any]:
        errors = int(row["error_count"] or 0)
        return {
            "trace_id": row["trace_id"],
            "name": row["name"],
            "project": row["project"],
            "status": "error" if row["root_status"] == "error" else "ok",
            "started_at": _iso(row["start_ns"]),
            "duration_ms": round(row["duration_ms"] or 0, 1),
            "span_count": row["span_count"],
            "error_count": errors,
            "input_tokens": row["input_tokens"],
            "output_tokens": row["output_tokens"],
            "cost_usd": round(row["cost_usd"], 6),
        }

    def resolve_trace_id(self, trace_id: str) -> str:
        """Accept a full id or a unique prefix (>= 6 chars)."""
        tid = trace_id.strip().lower()
        if len(tid) == 32:
            return tid
        if len(tid) < 6:
            raise ValueError("trace_id prefix must be at least 6 characters")
        rows = self._query(
            "SELECT DISTINCT trace_id FROM spans WHERE trace_id LIKE ? LIMIT 2", (tid + "%",)
        )
        if not rows:
            raise LookupError(f"no trace matches {trace_id!r}")
        if len(rows) > 1:
            raise LookupError(f"trace_id prefix {trace_id!r} is ambiguous")
        return rows[0]["trace_id"]

    def list_traces(
        self,
        limit: int = 20,
        status: str = "all",
        name_contains: str | None = None,
        project: str | None = None,
        since_minutes: float | None = None,
    ) -> list[dict[str, Any]]:
        where, params = [], []
        if name_contains:
            where.append("r.name LIKE ?")
            params.append(f"%{name_contains}%")
        if project:
            where.append("r.project = ?")
            params.append(project)
        if since_minutes:
            where.append("r.start_ns >= ?")
            params.append(time.time_ns() - int(since_minutes * 60e9))
        if status == "error":
            where.append("r.status = 'error'")
        elif status in ("ok", "success"):
            where.append("r.status != 'error'")
        having = ""
        sql = _TRACE_SUMMARY.format(where="".join(" AND " + w for w in where), having=having)
        rows = self._query(sql, [*params, max(1, min(int(limit), 500))])
        return [self._summary(r) for r in rows]

    def spans(self, trace_id: str) -> list[dict[str, Any]]:
        rows = self._query("SELECT * FROM spans WHERE trace_id = ? ORDER BY start_ns", (trace_id,))
        for r in rows:
            r["attributes"] = json.loads(r["attributes"])
            r["events"] = json.loads(r["events"])
            r["started_at"] = _iso(r["start_ns"])
            r["duration_ms"] = round(r["duration_ms"], 2)
        return rows

    def trace_summary(self, trace_id: str) -> dict[str, Any] | None:
        sql = _TRACE_SUMMARY.format(where=" AND r.trace_id = ?", having="")
        rows = self._query(sql, (trace_id, 1))
        return self._summary(rows[0]) if rows else None

    def find_spans(
        self,
        *,
        trace_id: str | None = None,
        status: str | None = None,
        min_duration_ms: float = 0,
        since_minutes: float | None = None,
        order: str = "recent",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        where, params = ["duration_ms >= ?"], [min_duration_ms]
        if trace_id:
            where.append("trace_id = ?")
            params.append(trace_id)
        if status:
            where.append("status = ?")
            params.append(status)
        if since_minutes:
            where.append("start_ns >= ?")
            params.append(time.time_ns() - int(since_minutes * 60e9))
        order_by = "duration_ms DESC" if order == "slowest" else "start_ns DESC, rowid DESC"
        rows = self._query(
            "SELECT span_id, trace_id, parent_span_id, name, span_type, status, status_message,"
            " error_type, duration_ms, model, start_ns, events FROM spans"
            f" WHERE {' AND '.join(where)} ORDER BY {order_by} LIMIT ?",
            [*params, max(1, min(int(limit), 500))],
        )
        for r in rows:
            r["started_at"] = _iso(r.pop("start_ns"))
            r["duration_ms"] = round(r["duration_ms"], 2)
            events = json.loads(r.pop("events"))
            exc = next((e for e in events if e["name"] == "exception"), None)
            if exc:
                a = exc["attributes"]
                r["exception"] = {
                    "type": a.get("exception.type"),
                    "message": a.get("exception.message"),
                    "stacktrace_tail": "\n".join(
                        str(a.get("exception.stacktrace", "")).strip().splitlines()[-6:]
                    ),
                }
        return rows

    def stats(self, since_hours: float = 24, project: str | None = None) -> dict[str, Any]:
        since = time.time_ns() - int(since_hours * 3600e9)
        pwhere, pparams = ("AND project = ?", [project]) if project else ("", [])
        traces = self.list_traces(limit=500, project=project, since_minutes=since_hours * 60)
        durations = sorted(t["duration_ms"] for t in traces)

        def pct(p: float) -> float | None:
            if not durations:
                return None
            return durations[min(len(durations) - 1, int(round(p * (len(durations) - 1))))]

        tools = self._query(
            "SELECT name, COUNT(*) AS calls, SUM(status='error') AS errors,"
            " ROUND(AVG(duration_ms), 1) AS avg_ms FROM spans"
            f" WHERE span_type = 'tool' AND start_ns >= ? {pwhere}"
            " GROUP BY name ORDER BY calls DESC LIMIT 10",
            [since, *pparams],
        )
        models = self._query(
            "SELECT model, COUNT(*) AS calls, COALESCE(SUM(input_tokens),0) AS input_tokens,"
            " COALESCE(SUM(output_tokens),0) AS output_tokens,"
            " ROUND(COALESCE(SUM(cost_usd),0), 6) AS cost_usd FROM spans"
            f" WHERE model IS NOT NULL AND start_ns >= ? {pwhere}"
            " GROUP BY model ORDER BY calls DESC",
            [since, *pparams],
        )
        errors = self._query(
            "SELECT COALESCE(error_type, 'unknown') AS error_type, COUNT(*) AS count FROM spans"
            f" WHERE status = 'error' AND start_ns >= ? {pwhere}"
            " GROUP BY error_type ORDER BY count DESC LIMIT 10",
            [since, *pparams],
        )
        failed = sum(1 for t in traces if t["status"] == "error")
        return {
            "window_hours": since_hours,
            "traces": len(traces),
            "failed_traces": failed,
            "error_rate": round(failed / len(traces), 4) if traces else 0.0,
            "latency_ms": {"p50": pct(0.5), "p95": pct(0.95), "max": pct(1.0)},
            "input_tokens": sum(t["input_tokens"] for t in traces),
            "output_tokens": sum(t["output_tokens"] for t in traces),
            "cost_usd": round(sum(t["cost_usd"] for t in traces), 6),
            "models": models,
            "top_tools": tools,
            "error_types": errors,
        }
