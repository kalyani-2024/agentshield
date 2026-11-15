"""PostgreSQL-backed repository - the deployment target from the design doc.

Uses psycopg (v3).  The connection string is supplied through configuration and
never hard-coded here.
"""

from __future__ import annotations

import time
from typing import Any

from agentshield.storage.schema import POSTGRES
from agentshield.storage.sql_base import SqlRepository


class PostgresRepository(SqlRepository):
    placeholder = "%s"
    dialect = POSTGRES

    def __init__(self, dsn: str, connect_attempts: int = 10) -> None:
        super().__init__()
        self.dsn = dsn
        self.connect_attempts = connect_attempts

    def _connect(self):
        import psycopg  # imported lazily so SQLite users need no driver

        # in a container stack the database can come up a moment after the API
        for attempt in range(1, self.connect_attempts + 1):
            try:
                return psycopg.connect(self.dsn)
            except psycopg.OperationalError:
                if attempt == self.connect_attempts:
                    raise
                time.sleep(min(5.0, 0.5 * attempt))

    #: arbitrary key for the advisory lock that serialises schema setup
    _SCHEMA_LOCK = 7_391_001

    def initialize(self) -> None:
        """Create the schema, one process at a time.

        Several API workers start together, and concurrent ``CREATE TABLE IF
        NOT EXISTS`` statements can still collide in PostgreSQL's catalogue.
        A session advisory lock makes the others wait for the first.
        """
        if self._conn is None:
            self._conn = self._connect()
        self._conn.execute("SELECT pg_advisory_lock(%s)", (self._SCHEMA_LOCK,))
        try:
            super().initialize()
        finally:
            self._conn.execute("SELECT pg_advisory_unlock(%s)", (self._SCHEMA_LOCK,))
            self._conn.commit()

    def _json(self, value: Any) -> Any:
        from psycopg.types.json import Jsonb

        return Jsonb(value)
