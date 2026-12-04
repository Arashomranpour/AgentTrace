"""A small LangGraph SQL agent traced with AgentTrace. Runs offline (fake LLM).

    pip install "agenttrace-mcp[langchain]" langgraph
    python examples/langgraph_sql_agent.py

It runs the agent twice: once successfully and once with a broken SQL tool.
Both runs go to ~/.agenttrace/traces.db. Then, in Claude Desktop (with the
agenttrace MCP server added), ask: "Why did my last sales agent run fail?"
"""

import itertools
import sqlite3
from typing import TypedDict

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph

from agenttrace import AgentTrace

tracer = AgentTrace("sales-agent", store=True, console=True)
handler = tracer.langchain_handler()

DB = sqlite3.connect(":memory:", check_same_thread=False)
DB.executescript(
    "CREATE TABLE sales(region TEXT, quarter TEXT, revenue REAL);"
    "INSERT INTO sales VALUES ('North','Q2',100),('North','Q3',115),"
    "('South','Q2',95),('South','Q3',90);"
)


class State(TypedDict, total=False):
    question: str
    sql: str
    rows: list
    answer: str


def make_llm(sql: str) -> GenericFakeChatModel:
    replies = [sql, "North grew 15% QoQ; South fell 5%."]
    return GenericFakeChatModel(
        messages=itertools.cycle(
            [
                AIMessage(
                    content=r,
                    usage_metadata={"input_tokens": 180, "output_tokens": 24, "total_tokens": 204},
                )
                for r in replies
            ]
        )
    )


@tool
def run_sql(query: str) -> list:
    """Run a read-only SQL query against the sales database."""
    return [list(r) for r in DB.execute(query).fetchall()]


def build(llm):
    def planner(state: State) -> State:
        return {"sql": llm.invoke(f"Write SQL for: {state['question']}").content}

    def executor(state: State) -> State:
        return {"rows": run_sql.invoke({"query": state["sql"]})}

    def analyst(state: State) -> State:
        return {"answer": llm.invoke(f"Summarise: {state['rows']}").content}

    g = StateGraph(State)
    for name, fn in [("planner", planner), ("executor", executor), ("analyst", analyst)]:
        g.add_node(name, fn)
    g.add_edge(START, "planner")
    g.add_edge("planner", "executor")
    g.add_edge("executor", "analyst")
    g.add_edge("analyst", END)
    return g.compile()


good = build(make_llm("SELECT region, quarter, revenue FROM sales ORDER BY region, quarter"))
bad = build(make_llm("SELECT region, SUM(revenu) FROM sales GROUP BY region"))  # typo

print(
    good.invoke(
        {"question": "How did sales change last quarter?"}, config={"callbacks": [handler]}
    )["answer"]
)
try:
    bad.invoke({"question": "How did sales change last quarter?"}, config={"callbacks": [handler]})
except sqlite3.OperationalError as exc:
    print("Agent failed:", exc)

tracer.shutdown()
print(f"\nTraces saved to {tracer.store_path}")
