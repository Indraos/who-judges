"""Token / USD accounting across providers."""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass, field

from .config import ModelSpec


@dataclass
class ProviderUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0


class CostTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_provider: dict[tuple[str, str], ProviderUsage] = defaultdict(
            ProviderUsage
        )  # (provider, "sync"|"batch") -> usage
        self._judge_call_count = 0

    def add(
        self, spec: ModelSpec, input_tokens: int, output_tokens: int, *, batch: bool
    ) -> None:
        mult = 0.5 if batch else 1.0
        usd = (
            input_tokens * spec.input_per_mtok / 1_000_000
            + output_tokens * spec.output_per_mtok / 1_000_000
        ) * mult
        key = (spec.provider, "batch" if batch else "sync")
        with self._lock:
            u = self._by_provider[key]
            u.input_tokens += input_tokens
            u.output_tokens += output_tokens
            u.usd += usd

    def bump_judge_calls(self, n: int = 1) -> int:
        with self._lock:
            self._judge_call_count += n
            return self._judge_call_count

    @property
    def judge_calls(self) -> int:
        return self._judge_call_count

    def total_usd(self) -> float:
        with self._lock:
            return sum(u.usd for u in self._by_provider.values())

    def breakdown(self) -> dict[str, ProviderUsage]:
        with self._lock:
            return {f"{p}:{kind}": u for (p, kind), u in self._by_provider.items()}

    def format(self) -> str:
        lines = [f"Total: ${self.total_usd():.3f}"]
        for label, u in sorted(self.breakdown().items()):
            lines.append(
                f"  {label}: in={u.input_tokens:,} out={u.output_tokens:,} "
                f"${u.usd:.3f}"
            )
        return "\n".join(lines)
