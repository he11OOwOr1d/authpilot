"""LLM wrapper: structured output + cost/latency accounting for two providers.

- Claude (Anthropic SDK, native structured outputs) for models named claude-*
- Groq (open-weight models: Llama, gpt-oss) via JSON mode + Pydantic validation + one repair retry

Keys are read from the environment or from a local, git-ignored .env file.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def _load_dotenv() -> None:
    env = Path(__file__).resolve().parents[1] / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]
CLAUDE_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]


def _has_claude() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def _has_groq() -> bool:
    return bool(os.environ.get("GROQ_API_KEY"))


def available_models() -> list[str]:
    return (CLAUDE_MODELS if _has_claude() else []) + (GROQ_MODELS if _has_groq() else [])


DEFAULT_MODEL = os.environ.get("PA_MODEL") or (available_models() or ["claude-opus-5-5"])[0]

# USD per 1M tokens (input, output)
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    # Groq on-demand list prices (the free tier is billed $0; we report list price for comparison)
    "openai/gpt-oss-120b": (0.15, 0.75),
    "openai/gpt-oss-20b": (0.075, 0.30),
    # qwen/qwen3.8-27b: no list price known to us -> cost reported as n/a
}
# Models that accept the server-side refusal fallback
_FALLBACK_OK = {"claude-opus-5-5", "claude-sonnet-5-5"}


def llm_available(model: str | None = None) -> bool:
    if model is None:
        return bool(available_models())
    return _has_claude() if model.startswith("claude") else _has_groq()


@dataclass
class CallStats:
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    calls: int = 0
    refusals: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def cost_usd(self) -> float:
        pin, pout = PRICES.get(self.model, (0.0, 0.0))
        return (self.input_tokens * pin + self.output_tokens * pout) / 1e6

    def add(self, other: "CallStats") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.latency_s += other.latency_s
        self.calls += other.calls
        self.refusals += other.refusals
        self.errors += other.errors


_client = None


def _get_client():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic(max_retries=4)
    return _client


def structured_call(
    schema: type[T],
    system: str,
    user_content: list[dict] | str,
    model: str = DEFAULT_MODEL,
    effort: str = "low",
    max_tokens: int = 8000,
) -> tuple[T | None, CallStats]:
    """One LLM call that returns a validated Pydantic object (or None on refusal/error)."""
    if not model.startswith("claude"):
        return _groq_call(schema, system, user_content, model, effort, max_tokens)
    import anthropic

    stats = CallStats(model=model, calls=1)
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user_content}],
        output_format=schema,
        output_config={"effort": effort},
    )
    if model in _FALLBACK_OK:
        kwargs["betas"] = ["server-side-fallback-2026-07-01"]
        kwargs["fallbacks"] = "default"

    t0 = time.perf_counter()
    try:
        resp = _get_client().beta.messages.parse(**kwargs)
    except anthropic.RateLimitError as e:
        stats.errors.append(f"rate_limit: {e}")
        return None, stats
    except anthropic.APIStatusError as e:
        stats.errors.append(f"api_{e.status_code}: {e.message}")
        return None, stats
    except anthropic.APIConnectionError as e:
        stats.errors.append(f"connection: {e}")
        return None, stats
    finally:
        stats.latency_s = time.perf_counter() - t0

    stats.input_tokens = resp.usage.input_tokens
    stats.output_tokens = resp.usage.output_tokens
    if resp.stop_reason == "refusal":
        stats.refusals = 1
        return None, stats
    if resp.stop_reason == "max_tokens":
        stats.errors.append("max_tokens")
        return None, stats
    return resp.parsed_output, stats


# ------------------------------------------------------------------ Groq (open-weight models)

_groq = None


def _get_groq():
    global _groq
    if _groq is None:
        import groq
        _groq = groq.Groq(max_retries=8)  # SDK honours retry-after on 429 (free-tier rate limits)
    return _groq


def _as_text(user_content: list[dict] | str) -> str:
    if isinstance(user_content, str):
        return user_content
    return "\n".join(b["text"] for b in user_content if b.get("type") == "text")  # text-only models


def _groq_call(schema: type[T], system: str, user_content, model: str, effort: str,
               max_tokens: int) -> tuple[T | None, CallStats]:
    import json

    import groq
    from pydantic import ValidationError

    stats = CallStats(model=model)
    sys_prompt = (f"{system}\n\nRespond with a single JSON object that validates against this JSON Schema "
                  f"(no prose, no markdown):\n{json.dumps(schema.model_json_schema())}")
    messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": _as_text(user_content)}]
    extra = {"reasoning_effort": effort if effort in ("low", "medium", "high") else "low"} \
        if model.startswith("openai/gpt-oss") else {"temperature": 0}

    for attempt in range(2):  # one repair retry if the JSON does not validate
        stats.calls += 1
        t0 = time.perf_counter()
        try:
            resp = _get_groq().chat.completions.create(
                model=model, messages=messages, max_completion_tokens=max_tokens,
                response_format={"type": "json_object"}, **extra)
        except groq.RateLimitError as e:
            stats.errors.append(f"rate_limit: {e}")
            return None, stats
        except groq.APIStatusError as e:
            stats.errors.append(f"api_{e.status_code}: {e.message}"[:300])
            return None, stats
        except groq.APIConnectionError as e:
            stats.errors.append(f"connection: {e}")
            return None, stats
        finally:
            stats.latency_s += time.perf_counter() - t0
        stats.input_tokens += resp.usage.prompt_tokens
        stats.output_tokens += resp.usage.completion_tokens
        choice = resp.choices[0]
        if choice.finish_reason == "length":
            stats.errors.append("max_tokens")
            return None, stats
        raw = choice.message.content or ""
        try:
            return schema.model_validate_json(raw), stats
        except ValidationError as e:
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": f"That JSON did not validate: {str(e)[:800]}\nReturn corrected JSON only."}]
    stats.errors.append("schema_validation")
    return None, stats
