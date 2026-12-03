"""Thin wrapper around the Anthropic SDK: structured output + cost/latency accounting."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = os.environ.get("PA_MODEL", "claude-opus-5-5")

# USD per 1M tokens (input, output)
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
# Models that accept the server-side refusal fallback
_FALLBACK_OK = {"claude-opus-5-5", "claude-sonnet-5-5"}


def llm_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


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
    """One Claude call that returns a validated Pydantic object (or None on refusal/error)."""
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
