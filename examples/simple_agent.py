"""Run: python examples/simple_agent.py  (prints the trace tree, saves it for the MCP server)."""

import time

from agenttrace import AgentTrace

tracer = AgentTrace(project_name="my-first-agent", console=True, store=True)


@tracer.observe(span_type="tool")
def run_sql(query: str) -> list[tuple]:
    time.sleep(0.05)
    return [("Q3", 50000)]


with tracer.trace("customer_analysis", input="Analyse last quarter's sales") as trace:
    with tracer.llm("llm_call", model="gpt-4o-mini") as llm:
        time.sleep(0.12)
        llm.set_usage(input_tokens=420, output_tokens=96)
        llm.set_output("SELECT quarter, revenue FROM sales")
    rows = run_sql("SELECT quarter, revenue FROM sales")
    with tracer.agent("analysis_agent", input=rows) as agent:
        agent.add_event("validation_passed", rows=len(rows))
        time.sleep(0.04)
        trace.set_output("Revenue increased by 15%")
