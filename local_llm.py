"""The only place this project talks to an AI model. It can reach Ollama on this computer and
nothing else: no API key is read, and any other address is refused, so it can never cost money."""
import os
import time
from urllib.parse import urlsplit

from openai import OpenAI  # only the client library; Ollama speaks the same format

from tracing import step

calls: list[dict] = []  # time and tokens of every model call, for measure.py
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


def settings() -> tuple[str, str]:
    url = os.getenv("OLLAMA_URL") or "http://localhost:11434/v1"
    model = os.getenv("OLLAMA_MODEL") or "local-ai"
    if urlsplit(url).hostname not in LOCAL_HOSTS:
        raise RuntimeError("OLLAMA_URL must point to this computer. Online AI services are blocked.")
    if model.endswith("cloud"):
        raise RuntimeError("Ollama cloud models run online. Choose one that runs on this computer.")
    return url, model


def chat(messages: list[dict], timeout: float | None = None, **options):
    """A small model sometimes repeats itself without end. Without a limit, one such call took 30 minutes."""
    limit = int(os.getenv("MODEL_MAX_TOKENS") or 3000)
    reply, finished = _chat(messages, timeout, max_tokens=limit, **options)
    if not finished:  # it hardly ever happens twice
        reply, _ = _chat(messages, timeout, max_tokens=limit, **options)
    return reply


def _chat(messages: list[dict], timeout: float | None, **options):
    timeout = timeout or float(os.getenv("MODEL_TIMEOUT") or 300)
    url, model = settings()
    client = OpenAI(api_key="ollama", base_url=url, timeout=timeout, max_retries=1)
    with step("chat", model) as call:
        call.note(provider__name="ollama", request__model=model)
        call.text(input__messages=messages)
        began = time.perf_counter()
        response = client.chat.completions.create(model=model, messages=messages, **options)
        reply, usage = response.choices[0].message, response.usage
        tokens_in = usage.prompt_tokens if usage else None
        tokens_out = usage.completion_tokens if usage else None
        call.note(response__model=response.model, usage__input_tokens=tokens_in, usage__output_tokens=tokens_out,
                  response__finish_reasons=response.choices[0].finish_reason)
        call.text(output__messages=[reply.model_dump(exclude_none=True)])
        finished = response.choices[0].finish_reason != "length"
        if not finished:
            call.failed("TooLong", f"Stopped after {tokens_out} tokens")
        calls.append({"seconds": time.perf_counter() - began, "in": tokens_in or 0, "out": tokens_out or 0})
    return reply, finished
