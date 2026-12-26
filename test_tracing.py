"""What reaches Sentry, checked with a pretend Sentry and a pretend Ollama."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import sentry_sdk
from sentry_sdk.transport import Transport

import measure
import tracing
from agent import run_agent
from tools import Toolbox


@pytest.fixture
def ollama(monkeypatch):
    """Answers like Ollama: first a broken tool call, then a good one, then the answer."""
    def tool(expression):
        call = {"id": "c", "type": "function",
                "function": {"name": "calculate", "arguments": json.dumps({"expression": expression})}}
        return {"role": "assistant", "content": None, "tool_calls": [call]}
    replies = [tool("1/0"), tool("2+2"), {"role": "assistant", "content": "It is 4."}]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({
                "id": "x", "object": "chat.completion", "created": 1, "model": "local-ai",
                "choices": [{"index": 0, "finish_reason": "stop", "message": replies.pop(0)}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 7, "total_tokens": 107}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_URL", f"http://127.0.0.1:{server.server_port}/v1")
    yield
    server.shutdown()


@pytest.fixture
def sent(monkeypatch):
    spans = []

    class Pretend(Transport):
        def capture_envelope(self, envelope):
            for item in envelope.items:
                if item.type == "span":
                    spans.extend(item.payload.json["items"])

    real = sentry_sdk.init
    monkeypatch.setattr(sentry_sdk, "init", lambda **options: real(transport=Pretend, **options))
    monkeypatch.setenv("SENTRY_DSN", "https://key@o1.ingest.sentry.io/1")
    monkeypatch.delenv("DOC_CHAT_KEY", raising=False)
    assert tracing.start()
    yield spans
    real()


def values(span):
    return {key: item["value"] for key, item in span["attributes"].items()}


def test_every_step_is_recorded_once(ollama, sent):
    assert run_agent("What is 2+2?", Toolbox("q")) == "It is 4."
    tracing.finish()
    steps = [s for s in sent if values(s).get("sentry.op", "").startswith("gen_ai.")]
    names = sorted(s["name"] for s in steps)
    assert names == ["chat local-ai"] * 3 + ["execute_tool calculate"] * 2 + ["invoke_agent Web Research Agent"]

    chat = next(values(s) for s in steps if s["name"].startswith("chat"))
    assert (chat["gen_ai.usage.input_tokens"], chat["gen_ai.usage.output_tokens"]) == (100, 7)
    assert len({values(s)["gen_ai.conversation.id"] for s in steps}) == 1

    failed = [s for s in steps if s["status"] == "error"]
    assert len(failed) == 1 and "division by zero" in values(failed[0])["sentry.status.message"]


def test_private_documents_stay_on_this_computer(ollama, sent, monkeypatch):
    monkeypatch.setenv("DOC_CHAT_KEY", "k")
    run_agent("What is my salary?", Toolbox("q"))
    tracing.finish()
    assert sent and "salary" not in json.dumps(sent) and "It is 4" not in json.dumps(sent)


def test_nothing_is_sent_without_a_key(monkeypatch):
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    assert tracing.start() is False


def test_measuring_counts_tokens_and_failed_tools(ollama, monkeypatch, tmp_path):
    monkeypatch.setitem(measure.QUESTIONS, "What is 2+2?", [r"\b4\b"])
    monkeypatch.setitem(measure.ALL, "What is 2+2?", [r"\b4\b"])
    result = measure.ask("What is 2+2?")
    assert (result["model_calls"], result["tokens_in"], len(result["errors"])) == (3, 300, 1)
    monkeypatch.setattr(measure, "RESULTS", tmp_path)
    for name, runs in {"before_1": result, "before_2": result | {"errors": []}, "after": result}.items():
        (tmp_path / f"{name}.json").write_text(json.dumps({"q": runs}), encoding="utf-8")
    table = measure.compare("before", "after")
    assert "| failed tool calls | 0.5 | 1 |" in table and "| right answers | 1 | 1 |" in table


def test_an_answer_that_only_mentions_the_right_word_is_not_right():
    question = "Which river is longer, the Nile or the Indus?"
    assert measure.is_right(question, "The Nile is longer than the Indus.")
    assert not measure.is_right(question, "There is no comparison of the Nile and the Indus in these results.")


def test_the_key_is_found_and_saved_without_losing_other_settings(tmp_path):
    from setup_key import key_in, save

    dsn = "https://abc123@o45.ingest.us.sentry.io/678"
    assert key_in(f'    dsn="{dsn}",') == dsn
    assert key_in("https://sentry.io/welcome") is None
    file = tmp_path / ".env"
    file.write_text("OLLAMA_MODEL=local-ai\nSENTRY_DSN=old\n", encoding="utf-8")
    save(dsn, file)
    assert file.read_text(encoding="utf-8") == f"OLLAMA_MODEL=local-ai\nSENTRY_DSN={dsn}\n"
