# AgentTrace

**Observability for AI agents.** It records every step of an agent run (LLM calls, tool calls, sub-agents, retries and errors) as a trace you can inspect. Built on OpenTelemetry, so the data also works with any OTel backend.

> Status: **v0.1, Core SDK** (milestone 1 of 6). Next up are LangChain/LangGraph integrations, the FastAPI + PostgreSQL backend, the dashboard and an MCP server for agent-driven debugging.

## Why

When an agent gives a wrong answer, you need to know where it went wrong. Did the LLM misread the task, did the SQL return the wrong rows, did a tool fail, or did the analyst agent misinterpret the data? AgentTrace records the full path of each run so you can find out.

## Install

```bash
pip install agenttrace-otel            # core SDK (console output)
pip install "agenttrace-otel[otlp]"    # + send traces to a backend over OTLP/HTTP
```

## Quick start

```python
from agenttrace import AgentTrace

tracer = AgentTrace(project_name="my-first-agent")

with tracer.trace("customer_analysis", input="Analyse last quarter's sales"):
    with tracer.llm("llm_call", model="gpt-4o-mini") as llm:
        llm.set_usage(input_tokens=420, output_tokens=96)
    with tracer.tool("database_query", input={"sql": "SELECT ..."}) as tool:
        tool.add_event("query_started")
        tool.set_output(rows)
```

```
Trace: customer_analysis  [SUCCESS]  211ms
  trace_id: d80d8095902f2aa88a9dc7c903f2f56c
  ├── llm_call (llm, gpt-4o-mini)  120ms  tokens 420→96
  ├── run_sql (tool)  50ms
  └── analysis_agent (agent)  40ms
        • validation_passed
  Spans: 4 · Tokens: 420 in / 96 out
```

Decorate any function (sync or async):

```python
@tracer.observe(span_type="tool")
def run_sql(query: str) -> list: ...
```

Send traces to a backend or any OpenTelemetry collector:

```python
tracer = AgentTrace("financial-agent", api_key="...", endpoint="http://localhost:4318")
```

## What gets recorded

| Concept | Meaning | In OpenTelemetry |
|---|---|---|
| **Trace** | one full agent run | root span (`agenttrace.span.type=trace`) |
| **Span** | one operation: LLM call, tool, agent, step | child span with parent/child links |
| **Event** | something that happened inside a span (`retry_started`, `validation_failed`) | span event |

Each span records its name, type, start/end time, status, exception, input/output, model, token usage and cost. Attribute names follow the OTel GenAI conventions (`gen_ai.request.model`, `gen_ai.usage.input_tokens`) and the OpenInference names `input.value` and `output.value`.

## Privacy by default

- API keys, AWS keys, bearer tokens, JWTs, emails, passwords and Luhn-valid card numbers are masked **before** they leave the process. Add your own rules with `Redactor(patterns={...})`.
- `capture_io=False` turns off input/output capture completely.
- `AGENTTRACE_DISABLED=1` turns tracing off.
- AgentTrace uses its own `TracerProvider` and never changes your app's global OpenTelemetry setup.

## Roadmap

1. ✅ **Core SDK**: traces, spans, events, context propagation (threads and asyncio), exceptions, redaction, console and OTLP export
2. ⬜ LangChain callback handler and LangGraph node instrumentation
3. ⬜ FastAPI backend with OTLP ingestion, API keys and PostgreSQL (JSONB)
4. ⬜ Dashboard: trace explorer, waterfall timeline, span inspector, analytics
5. ⬜ **MCP server**: `list_traces`, `get_trace`, `get_failed_spans`, `get_slow_spans`, `compare_traces`, so an AI agent can debug another agent's runs
6. ⬜ Production hardening, PyPI and Official MCP Registry

Companion project: [VerifierMCP](https://github.com/Arashomranpour/Verifier_MCP) checks what agents *output*, and AgentTrace shows how they *got there*.

## Development

```bash
pip install -e ".[dev]"
pytest && ruff check .
```

MIT License.
