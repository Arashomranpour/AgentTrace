import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from agenttrace import AgentTrace


def test_otlp_export_reaches_backend_with_api_key():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, self.headers.get("Authorization"), body))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        t = AgentTrace(
            "p", api_key="at_test_key", endpoint=f"http://127.0.0.1:{server.server_port}"
        )
        with t.trace("financial_analysis"), t.span("calculate_revenue"):
            pass
        assert t.flush()
        t.shutdown()
    finally:
        server.shutdown()

    path, auth, body = received[0]
    assert path == "/v1/traces"
    assert auth == "Bearer at_test_key"
    req = ExportTraceServiceRequest.FromString(body)
    names = {s.name for rs in req.resource_spans for ss in rs.scope_spans for s in ss.spans}
    assert names == {"financial_analysis", "calculate_revenue"}
