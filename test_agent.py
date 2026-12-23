"""Run with: pytest   (no API key or internet needed)"""
import json
import socket

import httpx
import pytest
from openai.types.chat import ChatCompletionMessage

import tools
from agent import run_agent
from tools import Toolbox, calculate, check_public, fetch_page


def calls(*items):
    return ChatCompletionMessage.model_validate({"role": "assistant", "tool_calls": [
        {"id": f"c{i}", "type": "function",
         "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}
        for i, (name, args) in enumerate(items)]})


def says(text):
    return ChatCompletionMessage(role="assistant", content=text)


def script(*replies):
    """A pretend model that plays fixed replies and records what it was sent."""
    queue, seen = list(replies), []

    def llm(messages, tools):
        seen.append((list(messages), tools))
        return queue.pop(0)
    return llm, seen


def fake_search(query):
    return [{"title": "Lahore", "url": "https://example.com/lahore", "snippet": "A city."}]


def test_agent_searches_reads_and_answers():
    llm, seen = script(calls(("web_search", {"query": "lahore"})),
                       calls(("read_page", {"url": "https://example.com/lahore"})),
                       says("Done"))
    box = Toolbox("Tell me about Lahore", fake_search, lambda url: "Page text")
    assert run_agent("Tell me about Lahore", box, llm) == "Done"
    assert seen[-1][0][-1]["content"] == "Page text"
    assert box.opened == ["https://example.com/lahore"]


def test_bad_tool_calls_are_reported_not_fatal():
    llm, seen = script(calls(("web_search", "{broken"), ("delete_all", {}), ("calculate", {"expression": "1/0"})),
                       says("ok"))
    assert run_agent("q", Toolbox("q", fake_search), llm) == "ok"
    results = [m["content"] for m in seen[-1][0] if m["role"] == "tool"]
    assert len(results) == 3 and all(r.startswith("Error") for r in results)


def test_step_limit_forces_an_answer_without_tools():
    llm, seen = script(*[calls(("calculate", {"expression": "1+1"}))] * 3, says("Best guess"))
    assert run_agent("q", Toolbox("q"), llm, max_steps=3) == "Best guess"
    assert seen[-1][1] is None


def test_agent_cannot_open_urls_it_was_told_about_by_a_page():
    box = Toolbox("Summarise https://example.com/a.", fake_search, lambda url: "text")
    assert box.run("read_page", {"url": "https://example.com/a"}) == "text"
    assert box.run("read_page", {"url": "https://evil.test/?secret=1"}).startswith("Error")


@pytest.mark.parametrize("url", ["http://127.0.0.1/", "http://169.254.169.254/latest", "http://[::1]/",
                                 "http://10.0.0.5/", "file:///etc/passwd"])
def test_private_addresses_are_refused(url):
    with pytest.raises(ValueError):
        check_public(url)


def test_redirect_to_private_address_is_refused(monkeypatch):
    def resolve(host, port, **_):
        ip = "93.184.215.14" if host == "ok.example" else host
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port))]
    monkeypatch.setattr(tools.socket, "getaddrinfo", resolve)
    transport = httpx.MockTransport(lambda r: httpx.Response(302, headers={"location": "http://127.0.0.1/admin"}))
    with pytest.raises(ValueError, match="public internet"):
        fetch_page("http://ok.example/", httpx.Client(transport=transport))


def test_page_text_leaves_out_scripts(monkeypatch):
    monkeypatch.setattr(tools, "check_public", lambda url: None)
    html = "<html><script>bad()</script><h1>Title</h1><p>Body</p></html>"
    transport = httpx.MockTransport(lambda r: httpx.Response(200, html=html))
    assert fetch_page("http://ok.example/", httpx.Client(transport=transport)) == "Title\nBody"


def test_calculator_is_exact_and_refuses_code():
    assert calculate("(120-95)/95*100").startswith("26.3")
    for bad in ["__import__('os')", "9**9**9", "'a'*9"]:
        with pytest.raises((ValueError, SyntaxError)):
            calculate(bad)
