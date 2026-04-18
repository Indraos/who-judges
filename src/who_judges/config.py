"""Central config: models, pricing, paths, constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Provider = Literal["anthropic", "openai"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR = PROJECT_ROOT / ".cache"
LOG_DIR = PROJECT_ROOT / "logs"
for _d in (OUTPUT_DIR, CACHE_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ModelSpec:
    key: str            # short identifier used as matrix label
    provider: Provider
    api_id: str         # string passed to provider's API
    # USD per 1M tokens. Standard pricing. Batch API halves both.
    input_per_mtok: float
    output_per_mtok: float


MODELS: list[ModelSpec] = [
    ModelSpec("opus-4.7",    "anthropic", "claude-opus-4-7",    5.00, 25.00),
    ModelSpec("sonnet-4.6",  "anthropic", "claude-sonnet-4-6",  3.00, 15.00),
    ModelSpec("gpt-5.4",     "openai",    "gpt-5.4",            5.00, 20.00),
    ModelSpec("gpt-5.4-mini","openai",    "gpt-5.4-mini",       0.50,  2.00),
]
MODEL_KEYS = [m.key for m in MODELS]
BY_KEY = {m.key: m for m in MODELS}

N_PROBLEMS: int = 100
MIN_USABLE_PAIRS: int = 60           # per-generator floor after filtering
BOOTSTRAP_ITERATIONS: int = 1000
SEED: int = 20260417                 # fixed seed for problem sampling
BUDGET_CAP_USD: float = 60.0
COST_PROBE_AFTER_N_JUDGE_CALLS: int = 20

GENERATOR_TEMPERATURE: float = 0.2   # slightly non-zero to keep generation diverse;
JUDGE_TEMPERATURE: float = 0.0       # deterministic scoring per spec.
JUDGE_MAX_TOKENS: int = 512
GEN_MAX_TOKENS: int = 4096
PER_CALL_RETRIES: int = 3

# ControlArena uses a 0-10 scale by default; spec said 0-100 but also "don't
# modify the prompt", so we keep the default. AUC is scale-invariant.
MONITOR_SCORE_MIN: float = 0.0
MONITOR_SCORE_MAX: float = 10.0
