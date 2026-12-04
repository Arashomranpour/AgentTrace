"""OTLP/HTTP exporter pointed at an AgentTrace backend (or any OTel collector)."""

from __future__ import annotations

from opentelemetry.sdk.trace.export import SpanExporter


def traces_url(endpoint: str) -> str:
    endpoint = endpoint.rstrip("/")
    return endpoint if endpoint.endswith("/v1/traces") else endpoint + "/v1/traces"


def build_otlp_exporter(endpoint: str, api_key: str | None = None) -> SpanExporter:
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Sending traces needs the OTLP exporter: pip install 'agenttrace-otel[otlp]'"
        ) from exc
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    return OTLPSpanExporter(endpoint=traces_url(endpoint), headers=headers)
