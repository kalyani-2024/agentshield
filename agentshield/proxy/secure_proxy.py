"""Proxy pattern: the agent never touches a real tool directly."""

from __future__ import annotations

from typing import Any

from agentshield.core.exceptions import ApprovalRequired, ToolCallBlocked
from agentshield.core.models import Decision, SecurityAssessment, ToolCall
from agentshield.engine.events import EventType, SecurityEvent
from agentshield.engine.pipeline import SecurityEngine
from agentshield.proxy.commands import CommandStatus, ToolCommand, build_command
from agentshield.proxy.tools import Tool, ToolRegistry


class ApprovalQueue:
    """Holds commands that need a human decision before they may run."""

    def __init__(self) -> None:
        self._pending: dict[str, ToolCommand] = {}

    def add(self, command: ToolCommand) -> str:
        self._pending[command.call.call_id] = command
        return command.call.call_id

    def get(self, call_id: str) -> ToolCommand:
        try:
            return self._pending[call_id]
        except KeyError:
            raise KeyError(f"no pending command {call_id!r}") from None

    def pending(self) -> list[ToolCommand]:
        return list(self._pending.values())

    def approve(self, call_id: str) -> Any:
        """Approve and run a queued command."""
        command = self._pending.pop(call_id)
        command.approve()
        return command.execute()

    def deny(self, call_id: str) -> ToolCommand:
        command = self._pending.pop(call_id)
        return command.deny()

    def contains(self, call_id: str) -> bool:
        return call_id in self._pending

    def __len__(self) -> int:
        return len(self._pending)


class PersistentApprovalQueue(ApprovalQueue):
    """An approval queue kept in the repository, shared by every API process.

    A parked call is stored with everything needed to rebuild it, so the human
    may approve it through any process, after a restart, or never.  Approval
    first *claims* the row (PENDING -> APPROVED in one conditional UPDATE); only
    the process whose claim succeeds executes the call, so it runs exactly once.
    """

    def __init__(self, repository: Any, registry: ToolRegistry, scan_limit: int = 500) -> None:
        super().__init__()
        self.repository = repository
        self.registry = registry
        self.scan_limit = scan_limit

    def add(self, command: ToolCommand) -> str:
        call = command.call
        assessment = command.assessment
        self.repository.save_pending_command(
            call.call_id,
            call.session_id,
            {
                "call": call.to_record(),
                "risk_score": assessment.risk_score if assessment else None,
                "reason": assessment.reason if assessment else "",
            },
        )
        return call.call_id

    def _rebuild(self, row: dict | None) -> ToolCommand | None:
        if not row or row.get("status") != "PENDING" or not row.get("call_payload"):
            return None
        payload = row["call_payload"]
        call = ToolCall.from_record(payload["call"])
        if call.tool not in self.registry:
            return None
        return build_command(call, self.registry.get(call.tool))

    def get(self, call_id: str) -> ToolCommand:
        command = self._rebuild(self.repository.get_approval(call_id))
        if command is None:
            raise KeyError(f"no pending command {call_id!r}")
        return command

    def contains(self, call_id: str) -> bool:
        return self._rebuild(self.repository.get_approval(call_id)) is not None

    def pending(self) -> list[ToolCommand]:
        rows = self.repository.list_approvals(status="PENDING", limit=self.scan_limit)
        return [cmd for cmd in map(self._rebuild, rows) if cmd is not None]

    def approve(self, call_id: str) -> Any:
        command = self.get(call_id)
        if not self.repository.claim_approval(call_id, "PENDING", "APPROVED"):
            raise KeyError(f"call {call_id!r} was decided by someone else")
        command.approve()
        try:
            result = command.execute()
        except Exception:
            self.repository.record_approval(call_id, command.call.session_id, "FAILED")
            raise
        self.repository.record_approval(call_id, command.call.session_id, "EXECUTED")
        return result

    def deny(self, call_id: str) -> ToolCommand:
        command = self.get(call_id)
        if not self.repository.claim_approval(call_id, "PENDING", "DENIED"):
            raise KeyError(f"call {call_id!r} was decided by someone else")
        return command.deny()

    def __len__(self) -> int:
        return len(self.pending())


class SecureToolProxy:
    """Stands in for the real tool registry and enforces the engine's decision.

    Only ALLOW reaches the tool.  REQUIRE_APPROVAL parks the command in the
    approval queue, and BLOCK never executes anything.
    """

    def __init__(
        self,
        engine: SecurityEngine,
        registry: ToolRegistry | None = None,
        approvals: ApprovalQueue | None = None,
    ) -> None:
        self.engine = engine
        self.registry = registry or ToolRegistry()
        self.approvals = approvals or ApprovalQueue()

    def register(self, tool: Tool, name: str | None = None) -> Tool:
        return self.registry.register(tool, name)

    def invoke(self, call: ToolCall, raise_on_deny: bool = True) -> ToolCommand:
        """Evaluate and, if permitted, execute a call.

        Returns the command in every case, so a caller that prefers inspecting
        ``command.status`` over catching exceptions can pass
        ``raise_on_deny=False``.
        """
        tool = self.registry.get(call.tool)
        command = build_command(call, tool)
        assessment = self.engine.evaluate(call)
        command.assessment = assessment

        if assessment.decision is Decision.BLOCK:
            command.deny()
            if raise_on_deny:
                raise ToolCallBlocked(assessment)
            return command

        if assessment.decision is Decision.REQUIRE_APPROVAL:
            self.approvals.add(command)
            if raise_on_deny:
                raise ApprovalRequired(assessment)
            return command

        return self._execute(command, assessment)

    def _execute(
        self, command: ToolCommand, assessment: SecurityAssessment
    ) -> ToolCommand:
        try:
            command.execute()
        except Exception as error:
            self.engine.bus.publish(
                SecurityEvent(
                    type=EventType.TOOL_FAILED,
                    assessment=assessment,
                    payload={"tool": command.call.tool, "error": str(error)},
                )
            )
            raise
        self.engine.bus.publish(
            SecurityEvent(
                type=EventType.TOOL_EXECUTED,
                assessment=assessment,
                payload={"tool": command.call.tool, "status": command.status.value},
            )
        )
        return command

    def approve(self, call_id: str) -> Any:
        """Human approval path: run a command that was parked by the policy."""
        command = self.approvals.get(call_id)
        result = self.approvals.approve(call_id)
        # a command rebuilt from storage carries no assessment object; the
        # event still names the call and session so the audit trail is whole
        self.engine.bus.publish(
            SecurityEvent(
                type=EventType.TOOL_EXECUTED,
                assessment=command.assessment,
                payload={
                    "tool": command.call.tool,
                    "call_id": call_id,
                    "session_id": command.call.session_id,
                    "status": CommandStatus.EXECUTED.value,
                    "approved_by_human": True,
                },
            )
        )
        return result

    def deny(self, call_id: str) -> ToolCommand:
        return self.approvals.deny(call_id)
