"""Mistral configuration shared by the CLI and the agents."""

import os
import re
from functools import cached_property
from langsmith import traceable

from mistralai.client import Mistral
from mistralai.client.utils.retries import BackoffStrategy, RetryConfig

from .ecotracker import Stopwatch, record


EMBEDDING_MODEL = "mistral-embed"
RAG_ANSWER_MODEL = "mistral-small-latest"
INTAKE_MODEL = "mistral-small-latest"
CLAUDE_INTAKE_MODEL = "claude-sonnet-5-5"
LEGAL_RESEARCH_MODEL = "mistral-small-latest"

# Mistral SDK retries: quota (429), server errors (5xx) and network drops.
# Delay of 0.5 s doubled on each attempt, capped at 8 s, giving up after 30 s in total.
RETRY = RetryConfig(
    "backoff",
    BackoffStrategy(initial_interval=500, max_interval=8_000, exponent=2, max_elapsed_time=30_000),
    retry_connection_errors=True,
    status_codes_override=["429", "5XX"],
)
MAX_ERROR_LENGTH = 300
# Common shapes of secrets in an error message (headers, parameters, keys).
_SECRET = re.compile(r"(?i)(bearer\s+|api[_-]?key[\"'=:\s]+|x-api-key[\"'=:\s]+)[^\s\"',;]+")


def mask_secrets(message: str, *secrets: str) -> str:
    """Removes known keys and secret patterns from a message, then truncates it."""
    for secret in secrets:
        if secret:
            message = message.replace(secret, "***")
    message = _SECRET.sub(lambda m: m.group(1) + "***", message)
    message = " ".join(message.split())
    return message if len(message) <= MAX_ERROR_LENGTH else message[:MAX_ERROR_LENGTH] + "…"


def api_error(action: str, exc: Exception) -> ValueError:
    """Readable error: type, HTTP status if any and original message, with the key masked."""
    status = getattr(exc, "status_code", None)
    details = mask_secrets(str(exc), os.getenv("MISTRAL_API_KEY", "").strip())
    prefix = f"{type(exc).__name__}" + (f", HTTP {status}" if status else "")
    return ValueError(f"Mistral {action} request failed ({prefix}): {details}")


class Models:
    def __init__(self, *, chat_model: str):
        self.embedding_model = EMBEDDING_MODEL
        self.chat_model = chat_model

    @cached_property
    def client(self) -> Mistral:
        key = os.getenv("MISTRAL_API_KEY", "").strip()
        if not key:
            raise ValueError("Set MISTRAL_API_KEY in .env or your environment.")
        return Mistral(api_key=key, retry_config=RETRY)

    @traceable(run_type="embedding", name="mistral_embed")
    def embed(self, texts: list[str]) -> list[list[float]]:
        client = self.client
        try:
            with Stopwatch() as stopwatch:
                response = client.embeddings.create(model=self.embedding_model, inputs=texts)
            usage = getattr(response, "usage", None)
            record(
                source="embed", kind="embedding", provider="mistralai", model=self.embedding_model,
                input_tokens=getattr(usage, "prompt_tokens", None), output_tokens=None, latency=stopwatch.elapsed,
            )
            rows = sorted(response.data, key=lambda row: row.index)
            if [row.index for row in rows] != list(range(len(texts))):
                raise ValueError("Unexpected embedding response indices.")
            return [list(row.embedding) for row in rows]
        except Exception as exc:
            raise api_error("embedding", exc) from None

    @traceable(run_type="llm", name="mistral_chat")
    def chat(self, system: str, payload: str) -> str:
        client = self.client
        try:
            with Stopwatch() as stopwatch:
                response = client.chat.complete(
                    model=self.chat_model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": payload}],
                    temperature=0,
                    response_format={"type": "json_object"},
                )
            usage = getattr(response, "usage", None)
            record(
                source="chat", provider="mistralai", model=self.chat_model,
                input_tokens=getattr(usage, "prompt_tokens", None),
                output_tokens=getattr(usage, "completion_tokens", None), latency=stopwatch.elapsed,
            )
            content = response.choices[0].message.content
            if not isinstance(content, str):
                raise ValueError("Unexpected response content.")
            return content
        except Exception as exc:
            raise api_error("chat", exc) from None
