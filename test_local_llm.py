from types import SimpleNamespace

import pytest

import local_llm
from local_llm import settings


def test_default_is_local(monkeypatch):
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    assert settings() == ("http://localhost:11434/v1", "local-ai")


@pytest.mark.parametrize("name, value", [
    ("OLLAMA_URL", "https://api.openai.com/v1"),
    ("OLLAMA_URL", "http://localhost@api.example.com/v1"),
    ("OLLAMA_URL", "http://localhost.example.com/v1"),
    ("OLLAMA_MODEL", "qwen3-vl:235b-cloud"),
])
def test_anything_online_is_refused(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError):
        settings()


def test_an_endless_reply_is_cut_and_asked_for_once_more(monkeypatch):
    replies, limits = ["length", "stop"], []

    class Client:
        def __init__(self, **_):
            self.chat = SimpleNamespace(completions=self)

        def create(self, **options):
            limits.append(options["max_tokens"])
            message = SimpleNamespace(content="hello", model_dump=lambda **_: {})
            choice = SimpleNamespace(message=message, finish_reason=replies.pop(0))
            return SimpleNamespace(choices=[choice], usage=None, model="m")

    monkeypatch.setattr(local_llm, "OpenAI", Client)
    monkeypatch.setenv("MODEL_MAX_TOKENS", "50")
    assert local_llm.chat([]).content == "hello"
    assert limits == [50, 50] and not replies
