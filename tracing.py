"""Records every step of the agent in Sentry: the whole run, each model call and each tool call.

Off unless SENTRY_DSN is set. The model still runs on this computer; only the record goes to Sentry.
"""
import json
import os
from contextlib import contextmanager
from contextvars import ContextVar
from uuid import uuid4

import sentry_sdk
from sentry_sdk.integrations.openai import OpenAIIntegration

AGENT = "Web Research Agent"
_run_id: ContextVar[str | None] = ContextVar("run_id", default=None)


def start() -> bool:
    dsn = os.getenv("SENTRY_DSN")
    if not dsn:
        return False
    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=1.0,
        server_name="local",  # not the name of this computer
        release=os.getenv("AGENT_VERSION") or None,  # tells runs before and after a change apart
        # The spans below cover the model calls. With this on too, each one would be counted twice.
        disabled_integrations=[OpenAIIntegration()],
    )
    return True


def finish() -> None:
    """Waits until everything is sent, because a short program ends sooner than that."""
    sentry_sdk.flush(timeout=20)


def may_record_text() -> bool:
    """With private documents connected, their text must not leave this computer."""
    return not os.getenv("DOC_CHAT_KEY")


class Step:
    def __init__(self, span):
        self.span = span

    def note(self, **values) -> None:
        """note(usage__input_tokens=5) records gen_ai.usage.input_tokens."""
        for key, value in values.items():
            if value is not None:
                self.span.set_attribute("gen_ai." + key.replace("__", "."), value)

    def text(self, **values) -> None:
        if may_record_text():
            self.note(**{key: value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                         for key, value in values.items()})

    def failed(self, kind: str, message: str) -> None:
        self.span.status = "error"
        self.span.set_attribute("error.type", kind)
        if may_record_text():
            self.span.set_attribute("sentry.status.message", message[:200])


@contextmanager
def step(operation: str, name: str):
    """operation is invoke_agent, chat or execute_tool: the three kinds that Sentry knows."""
    token = _run_id.set(uuid4().hex) if operation == "invoke_agent" else None
    attributes = {
        "sentry.op": f"gen_ai.{operation}",
        "gen_ai.operation.name": operation,
        "gen_ai.agent.name": AGENT,
    }
    if run_id := _run_id.get():
        attributes["gen_ai.conversation.id"] = run_id
    try:
        with sentry_sdk.start_span(name=f"{operation} {name}", attributes=attributes) as span:
            yield Step(span)
    finally:
        if token:
            _run_id.reset(token)
