"""AgentTrace: observability for AI agents, built on OpenTelemetry."""

__version__ = "0.1.0"

from .core.redaction import Redactor  # noqa: E402
from .core.semconv import SpanType  # noqa: E402
from .core.span import AgentSpan  # noqa: E402
from .core.tracer import AgentTrace  # noqa: E402

__all__ = ["AgentSpan", "AgentTrace", "Redactor", "SpanType", "__version__"]
