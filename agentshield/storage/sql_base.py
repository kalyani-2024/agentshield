"""Shared SQL logic for the SQLite and PostgreSQL repositories.

The two backends differ only in how they connect and in the parameter marker
(``?`` vs ``%s``), so all the statement-building lives here once.
"""

from __future__ import annotations

import threading
from typing import Any, Sequence

from agentshield.core.models import Principal, SecurityAssessment
from agentshield.engine.session import Session
from agentshield.storage.repository import Repository, dumps, loads
from agentshield.storage.schema import ADDED_COLUMNS, Dialect, ddl_statements


class SqlRepository(Repository):
    """Backend-agnostic implementation over a DB-API 2.0 connection."""

    #: parameter marker for this backend's driver
    placeholder: str = "?"
    dialect: Dialect

    def __init__(self) -> None:
        self._conn: Any = None
        #: serialises statements; the API serves requests from several threads
        self._lock = threading.RLock()

    # -- subclasses provide these ---------------------------------------
    def _connect(self) -> Any:  # pragma: no cover - trivial
        raise NotImplementedError

    def _upsert_suffix(self, conflict_col: str, update_cols: Sequence[str]) -> str:
        """Dialect-specific ``ON CONFLICT`` clause for upserts."""
        assignments = ", ".join(f"{c}=excluded.{c}" for c in update_cols)
        return f" ON CONFLICT({conflict_col}) DO UPDATE SET {assignments}"

    # -- lifecycle -------------------------------------------------------
    def initialize(self) -> None:
        if self._conn is None:
            self._conn = self._connect()
        cur = self._conn.cursor()
        for statement in ddl_statements(self.dialect):
            cur.execute(statement)
        self._conn.commit()
        self._add_missing_columns()

    def _add_missing_columns(self) -> None:
        """Bring a database created by an earlier version up to date."""
        for table, column, type_template in ADDED_COLUMNS:
            column_type = type_template.format(json=self.dialect.json)
            if self.dialect.name == "postgres":
                self._execute(
                    f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {column_type}"
                )
            else:
                existing = {row[1] for row in self._execute(f"PRAGMA table_info({table})")}
                if column not in existing:
                    self._execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")
        self._commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # -- helpers ---------------------------------------------------------
    def _q(self, sql: str) -> str:
        """Rewrite the ``?`` markers in a statement to this backend's marker."""
        if self.placeholder == "?":
            return sql
        return sql.replace("?", self.placeholder)

    def _json(self, value: Any) -> Any:
        """Encode a value for a JSON column. SQLite stores text; Postgres
        overrides this to use a JSONB adapter."""
        return dumps(value)

    def _execute(self, sql: str, params: Sequence[Any] = ()) -> Any:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(self._q(sql), tuple(params))
            except Exception:
                # leave the connection usable for the next request
                self._conn.rollback()
                raise
            return cur

    def _commit(self) -> None:
        with self._lock:
            self._conn.commit()

    def _rows(self, cur: Any) -> list[dict]:
        columns = [c[0] for c in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]

    # -- writes ----------------------------------------------------------
    def save_assessment(self, assessment: SecurityAssessment) -> None:
        call = assessment.call
        self._execute(
            "INSERT INTO tool_calls "
            "(call_id, session_id, principal_id, tool, category, destination, "
            " arguments, source_framework, user_authorized) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
            + self._upsert_suffix("call_id", ("destination", "category")),
            [
                call.call_id,
                call.session_id,
                call.principal.id,
                call.tool,
                call.category.value,
                call.destination,
                self._json(call.arguments),
                call.source_framework,
                1 if call.user_authorized else 0,
            ],
        )
        self._execute(
            "INSERT INTO policy_decisions "
            "(call_id, session_id, decision, risk_score, session_state, "
            " resulting_state, reason, signals, latency_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                call.call_id,
                call.session_id,
                assessment.decision.value,
                assessment.risk_score,
                assessment.session_state,
                assessment.resulting_state,
                assessment.reason,
                self._json([s.to_dict() for s in assessment.signals]),
                assessment.latency_ms,
            ],
        )
        self._commit()

    def save_event(
        self, event_type: str, call_id: str | None, session_id: str | None, payload: dict
    ) -> None:
        self._execute(
            "INSERT INTO security_events (type, call_id, session_id, payload) "
            "VALUES (?, ?, ?, ?)",
            [event_type, call_id, session_id, self._json(payload)],
        )
        self._commit()

    def save_incident(self, incident: dict) -> None:
        self._execute(
            "INSERT INTO incidents (kind, session_id, tool, risk_score, reason, detail) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [
                incident.get("kind", "UNKNOWN"),
                incident.get("session_id"),
                incident.get("tool"),
                incident.get("risk_score"),
                incident.get("reason"),
                self._json(incident),
            ],
        )
        self._commit()

    def upsert_session(self, session: Session) -> None:
        self._execute(
            "INSERT INTO sessions (session_id, principal_id, state, cumulative_risk) "
            "VALUES (?, ?, ?, ?)"
            + self._upsert_suffix(
                "session_id", ("state", "cumulative_risk", "principal_id")
            ),
            [
                session.session_id,
                session.principal_id,
                session.state.name,
                session.cumulative_risk,
            ],
        )
        self._commit()

    def upsert_principal(self, principal: Principal) -> None:
        self._execute(
            "INSERT INTO principals (id, display_name, roles, allowed_tools) "
            "VALUES (?, ?, ?, ?)"
            + self._upsert_suffix(
                "id", ("display_name", "roles", "allowed_tools")
            ),
            [
                principal.id,
                principal.display_name,
                self._json(list(principal.roles)),
                self._json(sorted(principal.allowed_tools)),
            ],
        )
        self._commit()

    def record_approval(self, call_id: str, session_id: str | None, status: str) -> None:
        decided = status in ("APPROVED", "DENIED", "EXECUTED", "FAILED")
        now_expr = self.dialect.now if decided else "NULL"
        self._execute(
            f"INSERT INTO approvals (call_id, session_id, status, decided_at) "
            f"VALUES (?, ?, ?, {now_expr})"
            + self._upsert_suffix("call_id", ("status", "decided_at")),
            [call_id, session_id, status],
        )
        self._commit()

    # -- reads -----------------------------------------------------------
    def recent_decisions(self, limit: int = 50, session_id: str | None = None) -> list[dict]:
        # the tool and destination come from the call itself, for display
        select = (
            "SELECT d.*, c.tool, c.destination FROM policy_decisions d "
            "LEFT JOIN tool_calls c ON c.call_id = d.call_id "
        )
        if session_id:
            cur = self._execute(
                select + "WHERE d.session_id = ? ORDER BY d.id DESC LIMIT ?",
                [session_id, limit],
            )
        else:
            cur = self._execute(select + "ORDER BY d.id DESC LIMIT ?", [limit])
        rows = self._rows(cur)
        for row in rows:
            row["signals"] = loads(row.get("signals"))
        return rows

    def list_incidents(self, limit: int = 50) -> list[dict]:
        cur = self._execute("SELECT * FROM incidents ORDER BY id DESC LIMIT ?", [limit])
        rows = self._rows(cur)
        for row in rows:
            row["detail"] = loads(row.get("detail"))
        return rows

    #: an approval with the call and decision it is about, for display
    _APPROVAL_SELECT = (
        "SELECT a.*, c.tool AS call_tool, c.destination AS call_destination, "
        "c.arguments AS call_arguments, d.risk_score AS decision_risk, "
        "d.reason AS decision_reason FROM approvals a "
        "LEFT JOIN tool_calls c ON c.call_id = a.call_id "
        "LEFT JOIN policy_decisions d ON d.call_id = a.call_id "
    )

    def _approval_rows(self, cur: Any) -> list[dict]:
        rows = self._rows(cur)
        for row in rows:
            row["call_payload"] = loads(row.get("call_payload"))
            row["call_arguments"] = loads(row.get("call_arguments"))
        return rows

    def list_approvals(self, status: str | None = "PENDING", limit: int = 50) -> list[dict]:
        if status:
            cur = self._execute(
                self._APPROVAL_SELECT + "WHERE a.status = ? ORDER BY a.id DESC LIMIT ?",
                [status, limit],
            )
        else:
            cur = self._execute(self._APPROVAL_SELECT + "ORDER BY a.id DESC LIMIT ?", [limit])
        return self._approval_rows(cur)

    def get_approval(self, call_id: str) -> dict | None:
        rows = self._approval_rows(
            self._execute(self._APPROVAL_SELECT + "WHERE a.call_id = ?", [call_id])
        )
        return rows[0] if rows else None

    def save_pending_command(self, call_id: str, session_id: str | None, payload: dict) -> None:
        self._execute(
            "INSERT INTO approvals (call_id, session_id, status, call_payload) "
            "VALUES (?, ?, 'PENDING', ?)"
            + self._upsert_suffix("call_id", ("call_payload",)),
            [call_id, session_id, self._json(payload)],
        )
        self._commit()

    def claim_approval(self, call_id: str, expected: str, new: str) -> bool:
        with self._lock:
            cur = self._execute(
                f"UPDATE approvals SET status = ?, decided_at = {self.dialect.now} "
                "WHERE call_id = ? AND status = ?",
                [new, call_id, expected],
            )
            claimed = cur.rowcount == 1
            self._commit()
        return claimed

    def decision_counts(self) -> dict[str, int]:
        cur = self._execute(
            "SELECT decision, COUNT(*) FROM policy_decisions GROUP BY decision"
        )
        return {row[0]: int(row[1]) for row in cur.fetchall()}

    def recent_alerts(self, limit: int = 50) -> list[dict]:
        cur = self._execute(
            "SELECT d.call_id, d.session_id, d.decision, d.risk_score, d.reason, "
            "d.evaluated_at, c.tool, c.destination FROM policy_decisions d "
            "LEFT JOIN tool_calls c ON c.call_id = d.call_id "
            "WHERE d.decision IN ('BLOCK', 'REQUIRE_APPROVAL') "
            "ORDER BY d.id DESC LIMIT ?",
            [limit],
        )
        rows = self._rows(cur)
        for row in rows:
            kind = "CALL_BLOCKED" if row["decision"] == "BLOCK" else "APPROVAL_REQUIRED"
            row["message"] = (
                f"[{kind}] {row.get('tool')} -> {row.get('destination') or 'n/a'} "
                f"risk={row['risk_score']} reason={row['reason']}"
            )
        return rows

    def counts(self) -> dict[str, int]:
        tables = (
            "principals", "sessions", "tool_calls", "policy_decisions",
            "incidents", "security_events", "approvals",
        )
        result: dict[str, int] = {}
        for table in tables:
            cur = self._execute(f"SELECT COUNT(*) FROM {table}")
            result[table] = int(cur.fetchone()[0])
        return result
