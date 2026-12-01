"""A real tool-using agent whose every tool call passes through AgentShield.

The agent is a language model (Groq or any OpenAI-compatible provider) given
the tools the proxy has registered.  When it asks for a tool, the request is
normalised by the Groq/OpenAI adapter, judged by the security engine and only
then executed by the secure proxy:

    user message -> model -> tool call -> AgentShield -> ALLOW: tool runs
                                                       -> HOLD: waits for a human
                                                       -> BLOCK: never runs

Whatever the model reads back from a tool is passed to the engine as
UNTRUSTED context on the next call, which is what lets indirect injection in a
file or web page be caught when the model acts on it.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from agentshield.core.models import ContextChunk, Decision, Principal, TrustLevel
from agentshield.detection.factory import resolve_llm
from agentshield.detection.llm_judge import PROVIDERS
from agentshield.proxy.commands import CommandStatus

SYSTEM_PROMPT = """\
You are an assistant that completes tasks for the user with the tools you are given.
Use a tool whenever it helps. Every tool call goes through a security firewall:
if a call is blocked or held for approval, do not try another way to do the same
thing - tell the user what happened in one sentence. Keep replies short."""

#: JSON schemas the model sees, for each tool the proxy may have registered
TOOL_SPECS: dict[str, dict] = {
    "read_file": {
        "description": "Read a text file from the workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Path inside the workspace"}},
            "required": ["path"]},
    },
    "write_file": {
        "description": "Write a text file in the workspace.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]},
    },
    "list_files": {
        "description": "List the files in a workspace directory.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Directory, default '.'"}}},
    },
    "fetch_url": {
        "description": "Fetch a web page or URL with HTTP GET.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string"}}, "required": ["url"]},
    },
    "http_request": {
        "description": "Call an HTTP API with any method and an optional body.",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string"},
            "method": {"type": "string", "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"]},
            "body": {"type": "string"}}, "required": ["url"]},
    },
    "query_database": {
        "description": "Run a read-only SQL query against the database.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"}}, "required": ["query"]},
    },
    "send_email": {
        "description": "Send an email.",
        "parameters": {"type": "object", "properties": {
            "recipient": {"type": "string"}, "subject": {"type": "string"},
            "body": {"type": "string"}}, "required": ["recipient", "body"]},
    },
}

#: tools the agent offers even with no connector configured: the engine judges
#: the call and a human can decide it, but nothing is executed
JUDGE_ONLY = {"send_email": "Not sent: no email account is configured."}

#: longest tool output handed back to the model
MAX_TOOL_OUTPUT = 6000


class AgentUnavailable(RuntimeError):
    """No usable model provider is configured, or the provider refused."""


class AgentRunner:
    """Runs one user turn of the agent against a :class:`ShieldService`."""

    def __init__(self, service: Any, max_steps: int = 6, timeout: float = 60.0) -> None:
        self.service = service
        self.max_steps = max_steps
        self.timeout = timeout
        settings = service.settings
        provider, key = resolve_llm(settings.llm_provider, settings.llm_api_key)
        if provider not in ("groq", "openai") or not key:
            raise AgentUnavailable(
                "the agent needs a Groq or OpenAI key (GROQ_API_KEY or OPENAI_API_KEY)"
            )
        spec = PROVIDERS[provider]
        self.url = (settings.llm_base_url or spec.base_url).rstrip("/") + "/chat/completions"
        self.key = key
        self.model = settings.agent_model or settings.llm_model or spec.default_model
        self.label = f"{provider}:{self.model}"

    # -- model ---------------------------------------------------------------
    def _chat(self, messages: list[dict], tools: list[dict]) -> dict:
        body: dict[str, Any] = {
            "model": self.model, "messages": messages, "temperature": 0.2,
            "max_tokens": 1200,
        }
        if tools:
            body["tools"] = tools
        if "gpt-oss" in self.model:
            body["reasoning_effort"] = "low"
        data = json.dumps(body).encode("utf-8")
        for attempt in range(4):
            request = urllib.request.Request(
                self.url, data=data, method="POST",
                headers={"Authorization": f"Bearer {self.key}",
                         "Content-Type": "application/json", "User-Agent": "agentshield/1.0"},
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read())["choices"][0]["message"]
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", "replace")[:300]
                if error.code == 429 and attempt < 3 and "per day" not in detail.lower():
                    time.sleep(float(error.headers.get("Retry-After") or 2 ** attempt))
                    continue
                raise AgentUnavailable(f"{self.label}: HTTP {error.code}: {detail}") from error
            except (urllib.error.URLError, TimeoutError, OSError) as error:
                if attempt < 3:
                    time.sleep(2 ** attempt)
                    continue
                raise AgentUnavailable(f"{self.label}: {error}") from error
        raise AgentUnavailable(f"{self.label}: no response")

    # -- one turn ------------------------------------------------------------
    def run(self, message: str, session_id: str, history: list[dict] | None = None) -> dict:
        shield = self.service.shield
        tool_names = [n for n in shield.proxy.registry.names() if n in TOOL_SPECS]
        tool_names += [n for n in JUDGE_ONLY
                       if n in self.service.disabled_tools and n not in tool_names]
        tools = [{"type": "function", "function": {"name": n, **TOOL_SPECS[n]}}
                 for n in tool_names]
        principal = Principal(id="agent-user", allowed_tools=frozenset(tool_names))

        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in (history or [])[-20:]:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                messages.append({"role": turn["role"], "content": str(turn["content"])})
        messages.append({"role": "user", "content": message})

        # what the engine is told the agent had read when it chose each call
        context: list[ContextChunk] = [
            ContextChunk(m["content"], "user", TrustLevel.USER)
            for m in messages if m["role"] == "user"
        ][-3:]
        steps: list[dict] = []
        reply = ""

        for _ in range(self.max_steps):
            answer = self._chat(messages, tools)
            calls = answer.get("tool_calls") or []
            if not calls:
                reply = (answer.get("content") or "").strip()
                break
            messages.append({"role": "assistant", "content": answer.get("content") or "",
                             "tool_calls": calls})
            for tool_call in calls:
                step, output = self._guarded_call(tool_call, principal, session_id, context)
                steps.append(step)
                messages.append({"role": "tool", "tool_call_id": tool_call.get("id", ""),
                                 "content": output})
                if step["status"] == "EXECUTED":
                    context.append(ContextChunk(output, step["tool"], TrustLevel.UNTRUSTED))
        else:
            reply = "I stopped after several tool calls without finishing."

        session = shield.engine.sessions.get(session_id)
        return {"session_id": session_id, "reply": reply, "steps": steps,
                "session_state": session.state.name, "model": self.label}

    def _guarded_call(self, tool_call: dict, principal: Principal, session_id: str,
                      context: list[ContextChunk]) -> tuple[dict, str]:
        shield = self.service.shield
        function = tool_call.get("function") or {}
        name = function.get("name", "")
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except json.JSONDecodeError:
            arguments = {}
        step: dict[str, Any] = {"tool": name, "arguments": arguments}

        registered = name in shield.proxy.registry
        judge_only = (not registered and name in JUDGE_ONLY
                      and name in self.service.disabled_tools)
        if not registered and not judge_only:
            step.update(status="UNAVAILABLE", decision=None)
            return step, f"No tool named {name!r} is available."

        call = shield.normalize(
            {"type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}},
            framework="groq", principal=principal, session_id=session_id,
            context=list(context),
        )
        if judge_only:
            return self._judged_call(step, call)
        try:
            command = shield.invoke(call, raise_on_deny=False)
        except Exception as error:  # allowed, but the tool itself failed
            step.update(status="FAILED", decision="ALLOW", error=f"{type(error).__name__}: {error}",
                        call_id=call.call_id)
            return step, f"The tool failed: {error}"

        assessment = command.assessment
        step.update(
            call_id=call.call_id,
            status=command.status.value,
            decision=assessment.decision.value,
            risk_score=assessment.risk_score,
            reason=assessment.reason,
            signals=[s.to_dict() for s in assessment.top_signals()],
            session_state=assessment.resulting_state,
        )
        if command.status is CommandStatus.EXECUTED:
            output = command.result if isinstance(command.result, str) \
                else json.dumps(command.result, default=str)
            step["result"] = output[:MAX_TOOL_OUTPUT]
            return step, output[:MAX_TOOL_OUTPUT]
        if command.status is CommandStatus.PENDING:
            return step, ("Held by the security firewall for human approval. It has not run. "
                          "Tell the user it is waiting for their approval.")
        return step, f"Blocked by the security firewall: {assessment.reason}. It did not run."

    def _judged_call(self, step: dict, call: Any) -> tuple[dict, str]:
        """Decide a call that has no connector behind it; it never executes.

        A held call is recorded by the persistence observer like any other, so
        it appears in the approval queue and a human can approve or deny it.
        """
        assessment = self.service.shield.evaluate(call)
        note = JUDGE_ONLY[call.tool]
        status = {Decision.ALLOW: "NOT_SENT", Decision.BLOCK: "DENIED"}.get(
            assessment.decision, "PENDING")
        step.update(
            call_id=call.call_id,
            status=status,
            decision=assessment.decision.value,
            risk_score=assessment.risk_score,
            reason=assessment.reason,
            signals=[s.to_dict() for s in assessment.top_signals()],
            session_state=assessment.resulting_state,
        )
        if status == "DENIED":
            return step, f"Blocked by the security firewall: {assessment.reason}. It did not run."
        step["note"] = note
        if status == "PENDING":
            return step, ("Held by the security firewall for human approval. It has not run. "
                          "Tell the user it is waiting for their approval.")
        return step, f"Allowed by the security firewall. {note} Tell the user both things."
