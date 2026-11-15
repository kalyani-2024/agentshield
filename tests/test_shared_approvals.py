"""Approvals kept in the database, so any API process can decide them."""

from __future__ import annotations

import sqlite3
import threading

import pytest
from fastapi.testclient import TestClient

from agentshield.api_http.app import create_app
from agentshield.config import Settings
from agentshield.core.models import ContextChunk, Principal, ToolCall, ToolCategory, TrustLevel
from agentshield.service import build_service
from agentshield.storage.sqlite_repo import SQLiteRepository
from tests.servers import SmtpServer

GREY_AREA = {
    "call": {"tool": "send_email",
             "arguments": {"recipient": "partner@vendor-portal.xyz", "body": "invoice"}},
    "session_id": "s-shared",
}


@pytest.fixture
def smtp():
    server = SmtpServer()
    yield server
    server.close()


@pytest.fixture
def settings(tmp_path, smtp):
    """Two API processes would share exactly this: one database file."""
    return dict(
        database_url=f"sqlite:///{tmp_path / 'shield.db'}",
        detector="ml",
        workspace_dir=str(tmp_path / "workspace"),
        smtp_host="127.0.0.1",
        smtp_port=smtp.port,
        smtp_from="agent@example.com",
        smtp_starttls=False,
    )


def worker(settings: dict) -> TestClient:
    return TestClient(create_app(build_service(Settings(**settings))))


def test_tool_call_survives_a_round_trip_through_storage():
    call = ToolCall(
        tool="send_email",
        arguments={"recipient": "a@b.co", "body": "hi"},
        principal=Principal(id="p", roles=("analyst",), allowed_tools=frozenset({"send_email"})),
        category=ToolCategory.COMMUNICATE,
        destination="a@b.co",
        context=[ContextChunk("doc", "report.pdf", TrustLevel.UNTRUSTED)],
        user_authorized=False,
        metadata={"k": 1},
    )
    copy = ToolCall.from_record(call.to_record())
    assert copy.to_record() == call.to_record()
    assert copy.principal.allowed_tools == frozenset({"send_email"})
    assert copy.context[0].trust is TrustLevel.UNTRUSTED


def test_a_call_parked_by_one_worker_is_approved_by_another(settings, smtp):
    first, second = worker(settings), worker(settings)

    parked = first.post("/v1/invoke", json=GREY_AREA).json()
    assert parked["status"] == "PENDING"

    # the second process sees the request with what it needs to show a human
    pending = second.get("/v1/approvals").json()
    assert [row["call_id"] for row in pending] == [parked["call_id"]]
    assert pending[0]["executes_on_approval"] is True
    assert pending[0]["tool"] == "send_email"
    assert pending[0]["risk_score"] == parked["assessment"]["risk_score"]

    approved = second.post(f"/v1/approvals/{parked['call_id']}",
                           json={"decision": "approve"}).json()
    assert approved["status"] == "EXECUTED" and approved["executed"] is True
    assert [m["to"] for m in smtp.messages] == [["partner@vendor-portal.xyz"]]

    # the first process agrees it is decided and will not run it again
    again = first.post(f"/v1/approvals/{parked['call_id']}", json={"decision": "approve"})
    assert again.status_code == 409
    assert len(smtp.messages) == 1


def test_a_parked_call_survives_a_restart(settings, smtp):
    parked = worker(settings).post("/v1/invoke", json=GREY_AREA).json()
    restarted = worker(settings)        # a fresh process, same database
    denied = restarted.post(f"/v1/approvals/{parked['call_id']}",
                            json={"decision": "deny"}).json()
    assert denied["status"] == "DENIED" and denied["executed"] is False
    assert restarted.get(f"/v1/approvals/{parked['call_id']}").json()["status"] == "DENIED"
    assert smtp.messages == []


def test_simultaneous_approvals_execute_once(settings, smtp):
    parked = worker(settings).post("/v1/invoke", json=GREY_AREA).json()
    clients = [worker(settings) for _ in range(4)]
    results: list[int] = []

    def approve(client: TestClient) -> None:
        response = client.post(f"/v1/approvals/{parked['call_id']}",
                               json={"decision": "approve"})
        results.append(response.status_code)

    threads = [threading.Thread(target=approve, args=(c,)) for c in clients]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(results) == [200, 409, 409, 409]
    assert len(smtp.messages) == 1


def test_an_older_database_is_migrated(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE approvals (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                 "call_id TEXT UNIQUE NOT NULL, session_id TEXT, status TEXT NOT NULL, "
                 "requested_at TEXT DEFAULT CURRENT_TIMESTAMP, decided_at TEXT)")
    conn.execute("INSERT INTO approvals (call_id, session_id, status) VALUES ('c1', 's1', 'PENDING')")
    conn.commit()
    conn.close()

    repo = SQLiteRepository(str(path))
    repo.initialize()
    repo.initialize()                    # idempotent
    assert repo.get_approval("c1")["call_payload"] is None
    repo.save_pending_command("c2", "s2", {"call": {"tool": "x"}})
    assert repo.get_approval("c2")["call_payload"] == {"call": {"tool": "x"}}
    assert repo.claim_approval("c1", "PENDING", "DENIED") is True
    assert repo.claim_approval("c1", "PENDING", "APPROVED") is False
    repo.close()


def test_stats_and_alerts_come_from_the_shared_store(settings):
    first, second = worker(settings), worker(settings)
    first.post("/v1/evaluate", json={
        "call": {"tool": "read_file", "arguments": {"path": "notes.txt"}}, "session_id": "a"})
    second.post("/v1/evaluate", json=GREY_AREA)
    for client in (first, second):
        stats = client.get("/v1/stats").json()
        assert stats["decisions"] == {"ALLOW": 1, "REQUIRE_APPROVAL": 1}
        alerts = client.get("/v1/alerts").json()
        assert [a["decision"] for a in alerts] == ["REQUIRE_APPROVAL"]
        assert alerts[0]["tool"] == "send_email"


def test_the_dashboard_is_served(settings):
    client = worker(settings)
    page = client.get("/dashboard")
    assert page.status_code == 200
    assert "AgentShield Monitor" in page.text and "/v1/approvals" in page.text
    assert client.get("/", follow_redirects=False).headers["location"] == "/dashboard"


def test_the_dashboard_page_needs_no_key_but_its_data_does(settings):
    client = worker({**settings, "api_key": "secret"})
    assert client.get("/dashboard").status_code == 200
    assert client.get("/v1/stats").status_code == 401
    assert client.get("/v1/stats", headers={"X-API-Key": "secret"}).status_code == 200
