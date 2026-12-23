import pytest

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
