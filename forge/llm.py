"""Ollama client with schema-constrained output, validation and repair.

This module exists because of one line in the brief: *every stage runs on a
small, imperfect open model*. A 7B model asked for JSON will, often enough to
matter, wrap it in prose, emit markdown fences, truncate, invent fields, or
return `top_k: "five"`. Every one of those breaks a downstream stage.

Three defences, in order of how much they buy:

1. **Schema-constrained decoding.** Ollama accepts a JSON Schema in `format`
   and constrains sampling to it. This removes most malformation at the source
   rather than cleaning it up afterwards.
2. **Pydantic validation.** Constrained decoding still permits semantically
   wrong output (a `chunk_overlap` larger than `chunk_size`), so the parsed
   object is validated against the real model.
3. **Repair retries.** On failure the validation error is fed back verbatim.
   Small models are surprisingly good at fixing a specific complaint and
   hopeless at "try again".

If all three fail the caller gets an exception, not a silently-empty object.
A stage that cannot produce valid output should stop the run, because the
alternative is a factory that reports success over a hole.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

DEFAULT_HOST = "http://localhost:11434"


class LLMError(RuntimeError):
    """Raised when the model cannot produce valid output after all retries."""


@dataclass
class Usage:
    """Token and latency accounting, aggregated across a whole run.

    Carried everywhere so the budget stretch goal is a policy decision rather
    than a retrofit, and so the report can state honestly what a run cost.
    """
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    repairs: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, other: "Usage") -> None:
        self.calls += other.calls
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.seconds += other.seconds
        self.repairs += other.repairs

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "seconds": round(self.seconds, 1),
            "json_repairs": self.repairs,
        }


@dataclass
class BudgetExceeded(RuntimeError):
    """Raised when a run passes its token or wall-clock ceiling."""
    message: str = ""

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message


@dataclass
class Budget:
    """Token / latency ceiling for one factory run (stretch goal)."""
    max_tokens: int | None = None
    max_seconds: float | None = None
    usage: Usage = field(default_factory=Usage)

    def check(self) -> None:
        if self.max_tokens and self.usage.total_tokens > self.max_tokens:
            raise BudgetExceeded(
                f"token budget exhausted: {self.usage.total_tokens} > {self.max_tokens}"
            )
        if self.max_seconds and self.usage.seconds > self.max_seconds:
            raise BudgetExceeded(
                f"time budget exhausted: {self.usage.seconds:.0f}s > {self.max_seconds:.0f}s"
            )


def _extract_json(text: str) -> str:
    """Pull a JSON object out of whatever the model actually said.

    Only used as a backstop -- with schema-constrained decoding the raw text is
    normally already clean. Handles ```json fences and leading prose.
    """
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    if text.startswith("{") or text.startswith("["):
        return text
    first = min(
        (i for i in (text.find("{"), text.find("[")) if i != -1),
        default=-1,
    )
    if first == -1:
        return text
    closing = "}" if text[first] == "{" else "]"
    last = text.rfind(closing)
    return text[first : last + 1] if last > first else text[first:]


class LLM:
    """Thin Ollama wrapper. One instance per run so usage aggregates."""

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        host: str = DEFAULT_HOST,
        temperature: float = 0.1,
        timeout: float = 300.0,
        budget: Budget | None = None,
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.budget = budget or Budget()
        self._client = httpx.Client(timeout=timeout)

    # -- plumbing ---------------------------------------------------------

    def _chat(self, messages: list[dict], fmt: dict | str | None, temperature: float | None) -> str:
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature if temperature is None else temperature
            },
        }
        if fmt is not None:
            payload["format"] = fmt

        started = time.monotonic()
        try:
            resp = self._client.post(f"{self.host}/api/chat", json=payload)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"Ollama request failed: {exc}") from exc
        elapsed = time.monotonic() - started

        data = resp.json()
        self.budget.usage.calls += 1
        self.budget.usage.seconds += elapsed
        self.budget.usage.prompt_tokens += int(data.get("prompt_eval_count") or 0)
        self.budget.usage.completion_tokens += int(data.get("eval_count") or 0)
        self.budget.check()
        return data.get("message", {}).get("content", "")

    # -- public API -------------------------------------------------------

    def text(self, system: str, user: str, temperature: float | None = None) -> str:
        """Free-text generation. Used only where the output *is* prose (the
        generated agent's own answers, the system prompt it writes)."""
        return self._chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            fmt=None,
            temperature=temperature,
        ).strip()

    def structured(
        self,
        system: str,
        user: str,
        schema: type[T],
        retries: int = 2,
        temperature: float | None = None,
    ) -> T:
        """Generate and validate an instance of `schema`.

        Raises LLMError rather than returning a partially-valid object: a stage
        that silently degrades is worse than one that stops, because the run
        continues and the final report claims a score it did not earn.
        """
        json_schema = schema.model_json_schema()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        last_error = ""
        for attempt in range(retries + 1):
            raw = self._chat(messages, fmt=json_schema, temperature=temperature)
            try:
                return schema.model_validate_json(_extract_json(raw))
            except (ValidationError, json.JSONDecodeError) as exc:
                last_error = str(exc)[:800]
                self.budget.usage.repairs += 1
                if attempt == retries:
                    break
                # Feed the specific complaint back. "Try again" does not work
                # on a small model; a named field and reason usually does.
                messages = messages[:2] + [
                    {"role": "assistant", "content": raw[:2000]},
                    {
                        "role": "user",
                        "content": (
                            "That output was rejected by the validator with this error:\n"
                            f"{last_error}\n\n"
                            "Return corrected JSON only. Fix exactly what the error names; "
                            "keep everything else identical."
                        ),
                    },
                ]

        raise LLMError(
            f"{schema.__name__} could not be produced after {retries + 1} attempts. "
            f"Last validation error: {last_error}"
        )

    def available(self) -> bool:
        try:
            r = self._client.get(f"{self.host}/api/version", timeout=5.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def close(self) -> None:
        self._client.close()


def embed(texts: list[str], model: str = "nomic-embed-text", host: str = DEFAULT_HOST) -> list[list[float]]:
    """Batch embeddings for the retrieval layer.

    Separate from `LLM` because it is a different model and should not be
    counted against the generation token budget.
    """
    out: list[list[float]] = []
    with httpx.Client(timeout=120.0) as client:
        for t in texts:
            r = client.post(f"{host}/api/embeddings", json={"model": model, "prompt": t})
            r.raise_for_status()
            out.append(r.json()["embedding"])
    return out
