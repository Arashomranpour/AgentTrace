import pytest

from agenttrace import AgentTrace
from agenttrace.store import TraceStore


@pytest.fixture
def db(tmp_path):
    return tmp_path / "traces.db"


@pytest.fixture
def stored(db):
    """A tracer writing to a temp SQLite store, plus a reader for it."""
    tracer = AgentTrace("test-agent", store=db)
    yield tracer, TraceStore(db)
    tracer.shutdown()
