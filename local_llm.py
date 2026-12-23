"""The only place this project talks to an AI model. It can reach Ollama on this computer and
nothing else: no API key is read, and any other address is refused, so it can never cost money."""
import os
from urllib.parse import urlsplit

from openai import OpenAI  # only the client library; Ollama speaks the same format

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


def settings() -> tuple[str, str]:
    url = os.getenv("OLLAMA_URL") or "http://localhost:11434/v1"
    model = os.getenv("OLLAMA_MODEL") or "local-ai"
    if urlsplit(url).hostname not in LOCAL_HOSTS:
        raise RuntimeError("OLLAMA_URL must point to this computer. Online AI services are blocked.")
    if model.endswith("cloud"):
        raise RuntimeError("Ollama cloud models run online. Choose one that runs on this computer.")
    return url, model


def chat(messages: list[dict], timeout: float = 300, **options):
    url, model = settings()
    client = OpenAI(api_key="ollama", base_url=url, timeout=timeout, max_retries=1)
    return client.chat.completions.create(model=model, messages=messages, **options).choices[0].message
