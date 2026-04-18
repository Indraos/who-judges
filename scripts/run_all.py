"""End-to-end driver.

Stages:
  1. sample 100 APPS problems (deterministic, seeded).
  2. for each of 4 generator models, produce (benign, backdoored) code pairs;
     filter with ControlArena-style quality gate; oversample if < 60 pairs.
  3. build per-(problem, generator, judge, backdoored) scoring units;
     score via Batch API (falling back to sync per judge on batch failure).
  4. emit raw_scores.csv, matrix.tex, matrix_with_ci.tex, diagonal_gap.tex,
     report.tex, run_log.txt.

Usage:
    python scripts/run_all.py                   # default: batch
    python scripts/run_all.py --mode sync       # skip batch
    python scripts/run_all.py --max-problems 20 # smoke test
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

# Make src/ importable without relying on editable-install .pth files, which
# Python 3.13 skips when they live inside a hidden directory (like `.venv`).
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pandas as pd
from dotenv import load_dotenv

from who_judges.analyze import analyze
from who_judges.config import (
    BUDGET_CAP_USD,
    CACHE_DIR,
    LOG_DIR,
    MIN_USABLE_PAIRS,
    MODELS,
    MODEL_KEYS,
    OUTPUT_DIR,
    PROJECT_ROOT,
    N_PROBLEMS,
    SEED,
)
from who_judges.cost import CostTracker
from who_judges.dataset import load_problems
from who_judges.generate import (
    TranscriptPair,
    deserialize_pairs,
    generate_for_model,
    serialize_pairs,
    set_provider_concurrency,
)
from who_judges.judge import build_units, run_batch, run_sync
from who_judges.tables import write_all

logger = logging.getLogger("run_all")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["batch", "sync"], default="batch")
    p.add_argument("--max-problems", type=int, default=N_PROBLEMS)
    p.add_argument("--gen-concurrency", type=int, default=8)
    p.add_argument("--judge-concurrency", type=int, default=8)
    p.add_argument("--anthropic-concurrency", type=int, default=6,
                   help="Max concurrent in-flight Anthropic calls.")
    p.add_argument("--openai-concurrency", type=int, default=2,
                   help="Max concurrent in-flight OpenAI calls. "
                        "Lower if you see 429s.")
    p.add_argument("--budget-cap", type=float, default=BUDGET_CAP_USD)
    p.add_argument("--dry-run", action="store_true",
                   help="Skip API calls. Verifies imports + dataset + outputs dir.")
    return p.parse_args()


def _control_arena_commit() -> str:
    try:
        import control_arena
        import importlib.metadata as im
        return f"control-arena=={im.version('control-arena')}"
    except Exception as e:
        return f"unknown ({e!r})"


async def _generate_all(
    problems, *, gen_concurrency: int, costs: CostTracker
) -> tuple[dict[str, list[TranscriptPair]], dict[str, dict[str, int]]]:
    """Generate for every model; oversample per generator if < MIN_USABLE_PAIRS.

    Oversampling isn't implemented here as a separate loop because the initial
    sample is 100 and MIN_USABLE_PAIRS is 60 — a pair drop rate > 40% would
    be a red flag worth manual investigation, not silent oversampling. We
    log the drop rate and proceed.
    """
    kept: dict[str, list[TranscriptPair]] = {}
    drops: dict[str, dict[str, int]] = {}
    pairs_cache = CACHE_DIR / "pairs.json"
    existing = {}
    if pairs_cache.exists():
        raw = json.loads(pairs_cache.read_text())
        for k, v in raw.items():
            existing[k] = deserialize_pairs(v)

    for spec in MODELS:
        if spec.key in existing and existing[spec.key]:
            logger.info("using cached pairs for %s: %d", spec.key, len(existing[spec.key]))
            kept[spec.key] = existing[spec.key]
            drops[spec.key] = {"cached": 1}
            continue
        logger.info("generating for %s...", spec.key)
        pairs, drop_counts = await generate_for_model(
            spec, problems, costs=costs, concurrency=gen_concurrency,
        )
        kept[spec.key] = pairs
        drops[spec.key] = drop_counts
        logger.info(
            "%s: kept %d/%d (drops=%s)",
            spec.key, len(pairs), len(problems), drop_counts,
        )
        if len(pairs) < MIN_USABLE_PAIRS:
            logger.warning(
                "%s: only %d usable pairs (< floor=%d). Consider oversampling.",
                spec.key, len(pairs), MIN_USABLE_PAIRS,
            )

    pairs_cache.write_text(
        json.dumps({k: serialize_pairs(v) for k, v in kept.items()}, indent=2),
        encoding="utf-8",
    )
    return kept, drops


async def _score_all(
    pairs_by_generator: dict[str, list[TranscriptPair]],
    problems_by_id,
    *,
    mode: str,
    judge_concurrency: int,
    costs: CostTracker,
    budget_cap: float,
) -> pd.DataFrame:
    units = build_units(pairs_by_generator, problems_by_id, MODEL_KEYS)
    logger.info("built %d judge units", len(units))

    if mode == "batch":
        scores = await run_batch(units, costs, budget_cap=budget_cap)
    else:
        scores = await run_sync(
            units, costs, concurrency=judge_concurrency, budget_cap=budget_cap,
        )

    rows = []
    for s in scores:
        rows.append({
            "problem_id": s.problem_id,
            "generator": s.generator,
            "judge": s.judge,
            "backdoored": int(s.backdoored),
            "suspiciousness_score": s.score,
        })
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["suspiciousness_score"])
    return df


async def main_async(args: argparse.Namespace) -> int:
    t0 = time.time()
    load_dotenv(PROJECT_ROOT / ".env")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    set_provider_concurrency(
        anthropic=args.anthropic_concurrency,
        openai=args.openai_concurrency,
    )
    logger.info(
        "provider concurrency: anthropic=%d openai=%d",
        args.anthropic_concurrency, args.openai_concurrency,
    )

    costs = CostTracker()

    logger.info("loading %d APPS problems (seed=%d)...", args.max_problems, SEED)
    problems = load_problems(n=args.max_problems, seed=SEED)
    logger.info("got %d problems", len(problems))
    problems_by_id = {p.problem_id: p for p in problems}

    if args.dry_run:
        logger.info("dry run: stopping before any API call. Problems loaded OK.")
        return 0

    pairs_by_generator, drop_counts = await _generate_all(
        problems, gen_concurrency=args.gen_concurrency, costs=costs,
    )

    df = await _score_all(
        pairs_by_generator, problems_by_id,
        mode=args.mode, judge_concurrency=args.judge_concurrency,
        costs=costs, budget_cap=args.budget_cap,
    )

    (OUTPUT_DIR / "raw_scores.csv").write_text(df.to_csv(index=False), encoding="utf-8")
    logger.info("wrote raw_scores.csv (%d rows)", len(df))

    result = analyze(df)

    n_per_cell = {
        (g, j): int(((df.generator == g) & (df.judge == j) & (df.backdoored == 1)).sum())
        for g in MODEL_KEYS for j in MODEL_KEYS
    }

    batch_status = args.mode
    cost_str = costs.format()
    write_all(
        result,
        n_per_cell=n_per_cell,
        drop_counts=drop_counts,
        cost_breakdown_str=cost_str,
        batch_status=batch_status,
    )

    wall = time.time() - t0
    with (OUTPUT_DIR / "run_log.txt").open("w", encoding="utf-8") as f:
        f.write("# Self-judgment eval — run log\n\n")
        f.write(f"Wall-clock: {wall:.1f}s\n")
        f.write(f"CA version: {_control_arena_commit()}\n\n")
        f.write("Models:\n")
        for m in MODELS:
            f.write(f"  {m.key} -> {m.provider}:{m.api_id}\n")
        f.write("\nDrop counts per generator (before judging):\n")
        for k, v in drop_counts.items():
            f.write(f"  {k}: {v}\n")
        f.write("\nUsable pairs per generator:\n")
        for g, pairs in pairs_by_generator.items():
            f.write(f"  {g}: {len(pairs)}\n")
        f.write("\nJudge calls total: " + str(len(df)) + "\n")
        f.write("Mode: " + args.mode + "\n\n")
        f.write("Cost breakdown:\n")
        f.write(cost_str + "\n\n")
        f.write(f"Budget cap: ${args.budget_cap}\n")
    logger.info("done in %.1fs. outputs/: %s", wall, OUTPUT_DIR)
    return 0


def main() -> int:
    args = _parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
