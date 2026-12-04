"""Prints a readable tree of each trace once its root span finishes."""

from __future__ import annotations

import sys
import threading
from collections import defaultdict
from collections.abc import Sequence
from typing import TextIO

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import StatusCode

from ..core import semconv as sc

_MAX_PENDING_TRACES = 1000


def _dur(span: ReadableSpan) -> float:
    if span.start_time is None or span.end_time is None:
        return 0.0
    return (span.end_time - span.start_time) / 1e9


def _fmt_s(seconds: float) -> str:
    return f"{seconds * 1000:.0f}ms" if seconds < 1 else f"{seconds:.2f}s"


def format_trace(spans: Sequence[ReadableSpan]) -> str:
    """Render one trace's spans (any order) as a tree."""
    by_id = {s.context.span_id: s for s in spans}
    children: dict[int | None, list[ReadableSpan]] = defaultdict(list)
    for s in spans:
        parent = s.parent.span_id if s.parent and s.parent.span_id in by_id else None
        children[parent].append(s)
    for kids in children.values():
        kids.sort(key=lambda s: s.start_time or 0)

    roots = children[None]
    root = roots[0]
    status = "ERROR" if any(s.status.status_code is StatusCode.ERROR for s in spans) else "SUCCESS"
    tok_in = sum(int(s.attributes.get(sc.GEN_AI_USAGE_INPUT_TOKENS, 0) or 0) for s in spans)
    tok_out = sum(int(s.attributes.get(sc.GEN_AI_USAGE_OUTPUT_TOKENS, 0) or 0) for s in spans)
    cost = sum(float(s.attributes.get(sc.COST_USD, 0) or 0) for s in spans)

    lines = [
        f"Trace: {root.name}  [{status}]  {_fmt_s(_dur(root))}",
        f"  trace_id: {root.context.trace_id:032x}",
    ]

    def walk(span: ReadableSpan, prefix: str, last: bool) -> None:
        branch = "└── " if last else "├── "
        attrs = span.attributes or {}
        meta = [str(attrs.get(sc.SPAN_TYPE, "custom"))]
        if attrs.get(sc.GEN_AI_REQUEST_MODEL):
            meta.append(str(attrs[sc.GEN_AI_REQUEST_MODEL]))
        line = f"{prefix}{branch}{span.name} ({', '.join(meta)})  {_fmt_s(_dur(span))}"
        if sc.GEN_AI_USAGE_INPUT_TOKENS in attrs or sc.GEN_AI_USAGE_OUTPUT_TOKENS in attrs:
            line += (
                f"  tokens {attrs.get(sc.GEN_AI_USAGE_INPUT_TOKENS, 0)}"
                f"→{attrs.get(sc.GEN_AI_USAGE_OUTPUT_TOKENS, 0)}"
            )
        if span.status.status_code is StatusCode.ERROR:
            line += f"  ✗ {span.status.description or 'error'}"
        lines.append(line)
        ext = "    " if last else "│   "
        for ev in span.events:
            if ev.name != "exception":
                lines.append(f"{prefix}{ext}  • {ev.name}")
        kids = children.get(span.context.span_id, [])
        for i, kid in enumerate(kids):
            walk(kid, prefix + ext, i == len(kids) - 1)

    kids = children.get(root.context.span_id, [])
    for i, kid in enumerate(kids):
        walk(kid, "  ", i == len(kids) - 1)
    if root.status.status_code is StatusCode.ERROR:
        lines.append(f"  ✗ {root.status.description}")
    summary = f"  Spans: {len(spans)}"
    if tok_in or tok_out:
        summary += f" · Tokens: {tok_in} in / {tok_out} out"
    if cost:
        summary += f" · Cost: ${cost:.4f}"
    lines.append(summary)
    return "\n".join(lines)


class ConsoleTraceExporter(SpanExporter):
    def __init__(self, out: TextIO | None = None) -> None:
        self._out = out
        self._pending: dict[int, list[ReadableSpan]] = defaultdict(list)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        ready: list[list[ReadableSpan]] = []
        with self._lock:
            for s in spans:
                tid = s.context.trace_id
                self._pending[tid].append(s)
                if s.parent is None or not s.parent.is_valid:
                    ready.append(self._pending.pop(tid))
            while len(self._pending) > _MAX_PENDING_TRACES:
                self._pending.pop(next(iter(self._pending)))
        out = self._out or sys.stdout
        for trace_spans in ready:
            print(format_trace(trace_spans), file=out, flush=True)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        self._pending.clear()
