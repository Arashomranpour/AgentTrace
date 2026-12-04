"""Attribute names AgentTrace writes on spans.

Where an OpenTelemetry GenAI semantic convention exists we use it, so traces
stay readable by any OTel backend (Jaeger, Tempo, Phoenix, Langfuse ...).
Input/output use the OpenInference names that most LLM tools already read.
"""

PROJECT = "agenttrace.project"
SPAN_TYPE = "agenttrace.span.type"
COST_USD = "agenttrace.cost.usd"
SDK_VERSION = "agenttrace.sdk.version"

INPUT_VALUE = "input.value"
OUTPUT_VALUE = "output.value"

GEN_AI_SYSTEM = "gen_ai.system"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_TOOL_NAME = "gen_ai.tool.name"

ERROR_TYPE = "error.type"


class SpanType:
    TRACE = "trace"
    AGENT = "agent"
    LLM = "llm"
    TOOL = "tool"
    RETRIEVER = "retriever"
    CHAIN = "chain"
    CUSTOM = "custom"
