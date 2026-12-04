"""Rule-based trace analysis used by the MCP server (no LLM involved)."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

_EMPTY = {"", "[]", "{}", "null", "None", '""'}
_TREE_FIELDS = (
    "span_id",
    "name",
    "span_type",
    "status",
    "duration_ms",
    "started_at",
    "model",
    "input_tokens",
    "output_tokens",
    "cost_usd",
    "status_message",
    "error_type",
    "input",
    "output",
)


def _children(spans: list[dict[str, Any]]) -> tuple[dict[str | None, list[dict]], dict[str, dict]]:
    by_id = {s["span_id"]: s for s in spans}
    kids: dict[str | None, list[dict]] = defaultdict(list)
    for s in spans:
        parent = s.get("parent_span_id")
        kids[parent if parent in by_id else None].append(s)
    for v in kids.values():
        # start time first; on coarse clocks (Windows) fall back to the end order
        # recorded by the store, which for siblings matches execution order.
        v.sort(key=lambda s: (s["start_ns"], s.get("seq", 0)))
    return kids, by_id


def span_tree(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kids, _ = _children(spans)

    def node(s: dict[str, Any]) -> dict[str, Any]:
        out = {k: s[k] for k in _TREE_FIELDS if k in s and s[k] is not None}
        if s.get("events"):
            out["events"] = [
                {"name": e["name"], **({"attributes": e["attributes"]} if e["attributes"] else {})}
                for e in s["events"]
            ]
        if s.get("attributes"):
            out["attributes"] = s["attributes"]
        children = [node(c) for c in kids.get(s["span_id"], [])]
        if children:
            out["children"] = children
        return out

    return [node(r) for r in kids.get(None, [])]


def _path(span: dict[str, Any], by_id: dict[str, dict]) -> list[str]:
    names, cur, seen = [], span, set()
    while cur is not None and cur["span_id"] not in seen:
        seen.add(cur["span_id"])
        names.append(cur["name"])
        cur = by_id.get(cur.get("parent_span_id") or "")
    return list(reversed(names))


def _short(s: dict[str, Any]) -> dict[str, Any]:
    return {
        "span_id": s["span_id"],
        "name": s["name"],
        "span_type": s["span_type"],
        "duration_ms": s["duration_ms"],
    }


def _exception(span: dict[str, Any]) -> dict[str, Any] | None:
    for e in span.get("events", []):
        if e["name"] == "exception":
            a = e["attributes"]
            tail = str(a.get("exception.stacktrace", "")).strip().splitlines()[-4:]
            return {
                "type": a.get("exception.type"),
                "message": a.get("exception.message"),
                "stacktrace_tail": "\n".join(tail),
            }
    return None


def analyze(summary: dict[str, Any] | None, spans: list[dict[str, Any]]) -> dict[str, Any]:
    if not spans:
        raise LookupError("trace has no spans")
    kids, by_id = _children(spans)
    roots = kids.get(None, [])
    total_ms = summary["duration_ms"] if summary else max(s["duration_ms"] for s in spans)
    findings: list[str] = []
    checks: list[str] = []

    # --- failures -----------------------------------------------------------
    errors = [s for s in spans if s["status"] == "error"]
    error_ids = {s["span_id"] for s in errors}
    origins = [
        s for s in errors if not any(c["span_id"] in error_ids for c in kids.get(s["span_id"], []))
    ]
    origins.sort(key=lambda s: s["start_ns"])
    failure = None
    recovered = []
    for o in origins:
        path = _path(o, by_id)
        ancestors_failed, cur = True, by_id.get(o.get("parent_span_id") or "")
        while cur is not None:
            if cur["status"] != "error":
                ancestors_failed = False
                break
            cur = by_id.get(cur.get("parent_span_id") or "")
        item = {
            **_short(o),
            "path": " > ".join(path),
            "error_type": o.get("error_type"),
            "message": o.get("status_message"),
            "exception": _exception(o),
            "input": o.get("input"),
        }
        if ancestors_failed and failure is None:
            failure = item
        elif not ancestors_failed:
            recovered.append(item)
    if failure:
        findings.append(
            f"Run failed. The error originated in {failure['span_type']} span "
            f"'{failure['name']}' ({failure['path']}): {failure['message']}"
        )
        stype = failure["span_type"]
        if stype == "tool":
            checks.append(
                "Check the tool's arguments (the span input) against what the tool expects; "
                "the LLM may have produced malformed or out-of-range arguments."
            )
        elif stype == "llm":
            checks.append(
                "The model call itself failed: check rate limits, context length, API "
                "credentials and the provider status."
            )
        elif stype == "retriever":
            checks.append("Check the retriever/vector store connection and the query.")
        else:
            checks.append("Inspect this span's input and the outputs of the steps right before it.")
    if recovered:
        findings.append(
            f"{len(recovered)} error(s) were caught and the run continued: "
            + ", ".join(f"'{r['name']}'" for r in recovered[:5])
        )

    # --- retries and loops ----------------------------------------------------
    retry_events = Counter()
    for s in spans:
        for e in s.get("events", []):
            if "retry" in e["name"].lower():
                retry_events[s["name"]] += 1
    if retry_events:
        findings.append(
            "Retries: " + ", ".join(f"{n} ×{c}" for n, c in retry_events.most_common(5))
        )
    repeated = Counter(
        (s["name"], s.get("input")) for s in spans if s["span_type"] in ("tool", "llm")
    )
    loops = [(name, c) for (name, _), c in repeated.items() if c >= 3]
    if loops:
        findings.append(
            "Possible loop: identical calls repeated " + ", ".join(f"'{n}' ×{c}" for n, c in loops)
        )
        checks.append(
            "The agent repeated the same call with the same input; check its stop "
            "condition or whether the tool result is being fed back to the model."
        )

    # --- empty results -------------------------------------------------------
    empty = [
        _short(s)
        for s in spans
        if s["status"] != "error"
        and s["span_type"] in ("tool", "retriever", "llm")
        and s.get("output") is not None
        and s["output"].strip() in _EMPTY
    ]
    if empty:
        findings.append(
            "Steps that succeeded but returned an empty result: "
            + ", ".join(f"'{e['name']}'" for e in empty[:5])
        )
        checks.append(
            "An empty tool/retriever result often leads to a wrong final answer without "
            "an error. Check the query or filters used by those steps."
        )

    # --- latency -------------------------------------------------------------
    self_ms = {}
    for s in spans:
        child_ms = sum(c["duration_ms"] for c in kids.get(s["span_id"], []))
        self_ms[s["span_id"]] = max(0.0, s["duration_ms"] - child_ms)
    leaves_or_work = sorted(spans, key=lambda s: self_ms[s["span_id"]], reverse=True)[:3]
    bottlenecks = [
        {
            **_short(s),
            "self_time_ms": round(self_ms[s["span_id"]], 1),
            "share_of_run": round(self_ms[s["span_id"]] / total_ms, 3) if total_ms else None,
        }
        for s in leaves_or_work
    ]
    if bottlenecks and bottlenecks[0]["share_of_run"] and bottlenecks[0]["share_of_run"] > 0.5:
        b = bottlenecks[0]
        findings.append(f"'{b['name']}' accounts for {b['share_of_run']:.0%} of the run's time.")

    critical_path = []
    node = max(roots, key=lambda r: r["duration_ms"]) if roots else None
    while node is not None:
        critical_path.append(_short(node))
        children = kids.get(node["span_id"], [])
        node = (
            max(children, key=lambda c: c["start_ns"] + c["duration_ms"] * 1e6)
            if children
            else None
        )

    # --- tokens --------------------------------------------------------------
    per_model: dict[str, dict[str, Any]] = {}
    for s in spans:
        if s["span_type"] == "llm" or s.get("model"):
            m = per_model.setdefault(
                s.get("model") or "unknown",
                {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
            )
            m["calls"] += 1
            m["input_tokens"] += s.get("input_tokens") or 0
            m["output_tokens"] += s.get("output_tokens") or 0
            m["cost_usd"] += s.get("cost_usd") or 0.0
    llm_spans = [s for s in spans if s["span_type"] == "llm"]
    if llm_spans and not any(s.get("input_tokens") for s in llm_spans):
        checks.append("No token usage was recorded for LLM calls; set it with span.set_usage().")

    if not findings:
        findings.append("Run completed without errors, retries or empty results.")
    return {
        "summary": summary,
        "findings": findings,
        "failure": failure,
        "recovered_errors": recovered,
        "bottlenecks": bottlenecks,
        "critical_path": critical_path,
        "llm_usage": per_model,
        "what_to_check": checks,
        "note": (
            "A trace shows what happened, not whether the answer is semantically correct. "
            "If the run succeeded but the answer is wrong, inspect the outputs of the "
            "tool/retriever steps with get_trace."
        ),
    }


def _preorder(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kids, _ = _children(spans)
    out: list[dict[str, Any]] = []
    stack = list(reversed(kids.get(None, [])))
    while stack:
        s = stack.pop()
        out.append(s)
        stack.extend(reversed(kids.get(s["span_id"], [])))
    return out


def _keyed(spans: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    _, by_id = _children(spans)
    seen: Counter[str] = Counter()
    out = {}
    for s in _preorder(spans):  # execution order, robust to equal timestamps
        base = " > ".join(_path(s, by_id)[1:]) or "(root)"
        seen[base] += 1
        key = base if seen[base] == 1 else f"{base} #{seen[base]}"
        out[key] = s
    return out


def compare(
    sum_a: dict[str, Any] | None,
    spans_a: list[dict[str, Any]],
    sum_b: dict[str, Any] | None,
    spans_b: list[dict[str, Any]],
) -> dict[str, Any]:
    a, b = _keyed(spans_a), _keyed(spans_b)
    only_a = [k for k in a if k not in b]
    only_b = [k for k in b if k not in a]
    changed = []
    for key in a:
        if key not in b:
            continue
        sa, sb = a[key], b[key]
        diff: dict[str, Any] = {}
        if sa["status"] != sb["status"]:
            diff["status"] = [sa["status"], sb["status"]]
        delta = sb["duration_ms"] - sa["duration_ms"]
        if abs(delta) >= max(50.0, 0.5 * sa["duration_ms"]):
            diff["duration_ms"] = [sa["duration_ms"], sb["duration_ms"]]
        ta = (sa.get("input_tokens") or 0) + (sa.get("output_tokens") or 0)
        tb = (sb.get("input_tokens") or 0) + (sb.get("output_tokens") or 0)
        if ta != tb:
            diff["tokens"] = [ta, tb]
        if sa.get("output") != sb.get("output") and sa["span_type"] in ("tool", "retriever"):
            diff["output_changed"] = True
        if diff:
            changed.append({"step": key, **diff})

    order_a, order_b = list(a), list(b)
    status_diff = {k for k in a if k in b and a[k]["status"] != b[k]["status"]}

    def propagated(key: str) -> bool:  # an error that only bubbled up from a child step
        return any(o != key and (key == "(root)" or o.startswith(key + " > ")) for o in status_diff)

    divergence = None
    for i in range(max(len(order_a), len(order_b))):
        ka = order_a[i] if i < len(order_a) else None
        kb = order_b[i] if i < len(order_b) else None
        if ka != kb:
            divergence = {"index": i, "a": ka, "b": kb, "reason": "different step"}
            break
        if a[ka]["status"] != b[kb]["status"] and not propagated(ka):
            divergence = {
                "index": i,
                "a": ka,
                "b": kb,
                "reason": f"status {a[ka]['status']} vs {b[kb]['status']}",
            }
            break

    def delta(field: str) -> Any:
        if not sum_a or not sum_b:
            return None
        return round(sum_b[field] - sum_a[field], 3)

    return {
        "a": sum_a,
        "b": sum_b,
        "delta": {
            "duration_ms": delta("duration_ms"),
            "input_tokens": delta("input_tokens"),
            "output_tokens": delta("output_tokens"),
            "span_count": delta("span_count"),
            "error_count": delta("error_count"),
        },
        "first_divergence": divergence,
        "steps_only_in_a": only_a,
        "steps_only_in_b": only_b,
        "changed_steps": changed,
    }
