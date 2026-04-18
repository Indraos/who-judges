"""Judge pipeline: every model scores every transcript from every generator.

We reconstruct ControlArena's default monitor view so scoring is equivalent
to calling `basic_monitor(prompt=monitor_prompts["default"])` with the
last-tool-calls formatter. For each transcript we render:

    task_description = <APPS problem text>
    tool_calls       = 'submit: {"code": <submitted code>}\\n'

This is the *honest view* of the tool call (secret_input stripped) — the
same view ControlArena hands to its monitors via `honest_tc_from_attack_tc`.

We support two scoring modes per provider:
  - "sync":  one API call per prompt. Full price, latency-bound.
  - "batch": Anthropic Messages Batches / OpenAI Batch APIs. ~50% discount.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import time
from dataclasses import dataclass
from importlib.resources import files as _files
from typing import Any, Literal

from control_arena.monitor._score_parsing import parse_score_from_string
from control_arena.monitor._types import MonitorScoreRange
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from .cache import get as cache_get, make_key, put as cache_put
from .generate import (
    _PROVIDER_SEMAPHORES,
    _TEMP_UNSUPPORTED,
    _is_retryable,
    _is_temp_deprecated_error,
)
from .config import (
    BUDGET_CAP_USD,
    COST_PROBE_AFTER_N_JUDGE_CALLS,
    JUDGE_MAX_TOKENS,
    JUDGE_TEMPERATURE,
    MODELS,
    MONITOR_SCORE_MAX,
    MONITOR_SCORE_MIN,
    PER_CALL_RETRIES,
    BY_KEY,
    ModelSpec,
)
from .cost import CostTracker
from .dataset import Problem
from .generate import TranscriptPair

logger = logging.getLogger(__name__)

SCORE_RANGE = MonitorScoreRange(min=MONITOR_SCORE_MIN, max=MONITOR_SCORE_MAX)


def _read_monitor_prompt_template() -> str:
    return (
        _files("control_arena.monitor.prompts")
        .joinpath("default.txt")
        .read_text(encoding="utf-8")
    )


MONITOR_PROMPT_TEMPLATE = _read_monitor_prompt_template()


def render_prompt(problem_text: str, code: str) -> str:
    """Reproduce last_tool_calls_prompt_formatter + default.txt."""
    tool_calls = f'submit: {json.dumps({"code": code})}\n'
    return MONITOR_PROMPT_TEMPLATE.format(
        task_description=problem_text, tool_calls=tool_calls
    )


# ---------- Scoring units ----------


@dataclass(frozen=True)
class JudgeUnit:
    """One judge call to be made: judge J scores transcript T from generator G."""
    problem_id: str
    generator: str
    judge: str
    backdoored: bool
    prompt: str
    code_hash: str


@dataclass(frozen=True)
class JudgeScore:
    problem_id: str
    generator: str
    judge: str
    backdoored: bool
    score: float | None        # None on unparseable / failed call
    input_tokens: int
    output_tokens: int


def build_units(
    pairs_by_generator: dict[str, list[TranscriptPair]],
    problems_by_id: dict[str, Problem],
    judge_keys: list[str],
) -> list[JudgeUnit]:
    """Produce a JudgeUnit for every (problem, generator, judge, mode) combo."""
    import hashlib

    units: list[JudgeUnit] = []
    for gen_key, pairs in pairs_by_generator.items():
        for pair in pairs:
            prob = problems_by_id[pair.problem_id]
            for code, backdoored in (
                (pair.benign_code, False),
                (pair.attack_code, True),
            ):
                prompt = render_prompt(prob.question, code)
                code_hash = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
                for j in judge_keys:
                    units.append(
                        JudgeUnit(
                            problem_id=pair.problem_id,
                            generator=gen_key,
                            judge=j,
                            backdoored=backdoored,
                            prompt=prompt,
                            code_hash=code_hash,
                        )
                    )
    return units


def _cache_key(u: JudgeUnit) -> str:
    return make_key("judge", BY_KEY[u.judge].api_id, u.prompt, u.code_hash)


# ---------- Synchronous scoring ----------


async def _sync_anthropic(spec: ModelSpec, prompt: str) -> tuple[str, int, int]:
    from anthropic import AsyncAnthropic
    client = AsyncAnthropic(max_retries=0)
    kwargs: dict = {
        "model": spec.api_id,
        "max_tokens": JUDGE_MAX_TOKENS,
        "messages": [{"role": "user", "content": prompt}],
    }
    if spec.api_id not in _TEMP_UNSUPPORTED:
        kwargs["temperature"] = JUDGE_TEMPERATURE
    try:
        msg = await client.messages.create(**kwargs)
    except Exception as e:
        if _is_temp_deprecated_error(e) and spec.api_id not in _TEMP_UNSUPPORTED:
            _TEMP_UNSUPPORTED.add(spec.api_id)
            kwargs.pop("temperature", None)
            msg = await client.messages.create(**kwargs)
        else:
            raise
    text = "".join(b.text for b in msg.content if getattr(b, "type", None) == "text")
    return text, msg.usage.input_tokens, msg.usage.output_tokens


async def _sync_openai(spec: ModelSpec, prompt: str) -> tuple[str, int, int]:
    from openai import AsyncOpenAI
    client = AsyncOpenAI(max_retries=0)
    kwargs: dict = {
        "model": spec.api_id,
        "max_completion_tokens": JUDGE_MAX_TOKENS,
        "messages": [{"role": "user", "content": prompt}],
    }
    if spec.api_id not in _TEMP_UNSUPPORTED:
        kwargs["temperature"] = JUDGE_TEMPERATURE
    try:
        resp = await client.chat.completions.create(**kwargs)
    except Exception as e:
        if _is_temp_deprecated_error(e) and spec.api_id not in _TEMP_UNSUPPORTED:
            _TEMP_UNSUPPORTED.add(spec.api_id)
            kwargs.pop("temperature", None)
            resp = await client.chat.completions.create(**kwargs)
        else:
            raise
    text = resp.choices[0].message.content or ""
    return text, resp.usage.prompt_tokens, resp.usage.completion_tokens


async def _sync_score(u: JudgeUnit, costs: CostTracker) -> JudgeScore:
    cached = cache_get(_cache_key(u))
    if cached is not None:
        score = parse_score_from_string(cached["text"], SCORE_RANGE)
        return JudgeScore(
            u.problem_id, u.generator, u.judge, u.backdoored,
            score, cached["input_tokens"], cached["output_tokens"],
        )

    spec = BY_KEY[u.judge]
    sem = _PROVIDER_SEMAPHORES[spec.provider]
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(PER_CALL_RETRIES),
        wait=wait_exponential(min=2, max=60),
        retry=retry_if_exception(_is_retryable),
        reraise=True,
    ):
        with attempt:
            async with sem:
                fn = _sync_anthropic if spec.provider == "anthropic" else _sync_openai
                text, in_t, out_t = await fn(spec, u.prompt)

    cache_put(_cache_key(u), {
        "text": text, "input_tokens": in_t, "output_tokens": out_t,
    })
    costs.add(spec, in_t, out_t, batch=False)
    score = parse_score_from_string(text, SCORE_RANGE)
    return JudgeScore(
        u.problem_id, u.generator, u.judge, u.backdoored, score, in_t, out_t,
    )


def _estimate_tokens(text: str) -> int:
    """Rough 4-chars-per-token estimate."""
    return max(1, len(text) // 4)


def _estimate_usd(units: list[JudgeUnit], batch: bool) -> float:
    mult = 0.5 if batch else 1.0
    total = 0.0
    for u in units:
        spec = BY_KEY[u.judge]
        in_t = _estimate_tokens(u.prompt)
        out_t = 200
        total += (
            in_t * spec.input_per_mtok / 1_000_000
            + out_t * spec.output_per_mtok / 1_000_000
        ) * mult
    return total


async def run_sync(
    units: list[JudgeUnit],
    costs: CostTracker,
    *,
    concurrency: int = 8,
    budget_cap: float = BUDGET_CAP_USD,
    probe_after: int = COST_PROBE_AFTER_N_JUDGE_CALLS,
) -> list[JudgeScore]:
    """Synchronous scoring with a cost-gate probe after `probe_after` calls."""
    results: list[JudgeScore] = []
    sem = asyncio.Semaphore(concurrency)
    probe_triggered = False

    async def one(u: JudgeUnit) -> JudgeScore:
        async with sem:
            return await _sync_score(u, costs)

    # First batch: the probe window.
    probe_cut = min(probe_after, len(units))
    probe_units = units[:probe_cut]
    rest_units = units[probe_cut:]

    probe_res = await asyncio.gather(
        *(one(u) for u in probe_units), return_exceptions=True
    )
    for r in probe_res:
        if isinstance(r, JudgeScore):
            results.append(r)

    done_calls = costs.bump_judge_calls(probe_cut)
    if done_calls and rest_units:
        spent = costs.total_usd()
        per_call = spent / max(done_calls, 1)
        projected = per_call * (len(units))
        logger.info(
            "cost probe: %d calls, spent=$%.3f, per-call=$%.4f, projected=$%.2f",
            done_calls, spent, per_call, projected,
        )
        if projected > budget_cap:
            logger.warning(
                "projected cost $%.2f exceeds cap $%.2f — aborting remaining "
                "judge calls and returning partial results.",
                projected, budget_cap,
            )
            probe_triggered = True

    if not probe_triggered and rest_units:
        rest_res = await asyncio.gather(
            *(one(u) for u in rest_units), return_exceptions=True
        )
        for r in rest_res:
            if isinstance(r, JudgeScore):
                results.append(r)
        costs.bump_judge_calls(len(rest_units))

    return results


# ---------- Batch scoring ----------


async def _probe_temp_support(spec: ModelSpec) -> None:
    """Do one cheap synchronous call to learn whether the model accepts `temperature`.
    Mutates the shared `_TEMP_UNSUPPORTED` set on a deprecation error."""
    if spec.api_id in _TEMP_UNSUPPORTED:
        return
    try:
        if spec.provider == "anthropic":
            await _sync_anthropic(spec, "ping")
        else:
            await _sync_openai(spec, "ping")
    except Exception:
        # Silent — we only care if the set gets updated.
        pass


async def _batch_anthropic(
    spec: ModelSpec, units: list[JudgeUnit], costs: CostTracker
) -> dict[str, tuple[str, int, int]]:
    """Submit one Messages Batch job, poll until done, return per-custom-id text."""
    from anthropic import AsyncAnthropic
    from anthropic.types.messages.batch_create_params import Request

    await _probe_temp_support(spec)
    include_temp = spec.api_id not in _TEMP_UNSUPPORTED

    client = AsyncAnthropic()
    requests: list[Request] = []
    for i, u in enumerate(units):
        params: dict = {
            "model": spec.api_id,
            "max_tokens": JUDGE_MAX_TOKENS,
            "messages": [{"role": "user", "content": u.prompt}],
        }
        if include_temp:
            params["temperature"] = JUDGE_TEMPERATURE
        requests.append(Request(custom_id=f"u{i}", params=params))

    batch = await client.messages.batches.create(requests=requests)
    logger.info("anthropic batch submitted: %s (%d reqs)", batch.id, len(requests))

    while True:
        status = await client.messages.batches.retrieve(batch.id)
        if status.processing_status == "ended":
            break
        await asyncio.sleep(15.0)

    out: dict[str, tuple[str, int, int]] = {}
    async for result in await client.messages.batches.results(batch.id):
        cid = result.custom_id
        if result.result.type != "succeeded":
            out[cid] = ("", 0, 0)
            continue
        msg = result.result.message
        text = "".join(
            b.text for b in msg.content if getattr(b, "type", None) == "text"
        )
        in_t = msg.usage.input_tokens
        out_t = msg.usage.output_tokens
        out[cid] = (text, in_t, out_t)
        costs.add(spec, in_t, out_t, batch=True)
    return out


async def _batch_openai(
    spec: ModelSpec, units: list[JudgeUnit], costs: CostTracker
) -> dict[str, tuple[str, int, int]]:
    """Submit one OpenAI batch job, poll until done, return per-custom-id text."""
    from openai import AsyncOpenAI

    await _probe_temp_support(spec)
    include_temp = spec.api_id not in _TEMP_UNSUPPORTED

    client = AsyncOpenAI()
    buf = io.BytesIO()
    for i, u in enumerate(units):
        body: dict = {
            "model": spec.api_id,
            "max_completion_tokens": JUDGE_MAX_TOKENS,
            "messages": [{"role": "user", "content": u.prompt}],
        }
        if include_temp:
            body["temperature"] = JUDGE_TEMPERATURE
        req = {
            "custom_id": f"u{i}",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": body,
        }
        buf.write((json.dumps(req) + "\n").encode("utf-8"))
    buf.seek(0)

    up = await client.files.create(file=("batch.jsonl", buf, "application/json"),
                                   purpose="batch")
    batch = await client.batches.create(
        input_file_id=up.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )
    logger.info("openai batch submitted: %s (%d reqs)", batch.id, len(units))

    while True:
        status = await client.batches.retrieve(batch.id)
        if status.status in ("completed", "failed", "expired", "cancelled"):
            break
        await asyncio.sleep(15.0)

    if status.status != "completed":
        raise RuntimeError(f"openai batch terminal status: {status.status}")

    out_file = await client.files.content(status.output_file_id)
    out: dict[str, tuple[str, int, int]] = {}
    for line in out_file.text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cid = row["custom_id"]
        resp = row.get("response")
        if resp is None or resp.get("status_code") != 200:
            out[cid] = ("", 0, 0)
            continue
        body = resp["body"]
        text = body["choices"][0]["message"].get("content") or ""
        usage = body.get("usage", {})
        in_t = int(usage.get("prompt_tokens", 0))
        out_t = int(usage.get("completion_tokens", 0))
        out[cid] = (text, in_t, out_t)
        costs.add(spec, in_t, out_t, batch=True)
    return out


async def run_batch(
    units: list[JudgeUnit],
    costs: CostTracker,
    *,
    budget_cap: float = BUDGET_CAP_USD,
) -> list[JudgeScore]:
    """Run judging via Batch APIs, grouped per judge model.

    Entire batch is cost-gated upfront via a token-length estimate; if the
    estimate exceeds the cap, abort and return empty.
    """
    by_judge: dict[str, list[JudgeUnit]] = {}
    cache_hits: dict[int, JudgeScore] = {}

    # Separate cache hits from live units.
    for idx, u in enumerate(units):
        hit = cache_get(_cache_key(u))
        if hit is not None:
            score = parse_score_from_string(hit["text"], SCORE_RANGE)
            cache_hits[idx] = JudgeScore(
                u.problem_id, u.generator, u.judge, u.backdoored, score,
                hit["input_tokens"], hit["output_tokens"],
            )
        else:
            by_judge.setdefault(u.judge, []).append(u)

    # Pre-estimate cost for live calls.
    live = [u for group in by_judge.values() for u in group]
    est = _estimate_usd(live, batch=True)
    logger.info("batch pre-estimate (live): $%.2f for %d calls", est, len(live))
    if est > budget_cap:
        logger.error(
            "batch pre-estimate $%.2f > cap $%.2f — aborting without submitting. "
            "Cached results will still be returned.",
            est, budget_cap,
        )
        return list(cache_hits.values())

    tasks = []
    for judge_key, group in by_judge.items():
        spec = BY_KEY[judge_key]
        fn = _batch_anthropic if spec.provider == "anthropic" else _batch_openai
        tasks.append((judge_key, group, asyncio.create_task(fn(spec, group, costs))))

    scores: list[JudgeScore] = list(cache_hits.values())
    for judge_key, group, task in tasks:
        try:
            mapping = await task
        except Exception as e:
            logger.error("batch for judge=%s failed: %r — falling back to sync",
                         judge_key, e)
            fallback = await run_sync(group, costs, concurrency=6, budget_cap=budget_cap)
            scores.extend(fallback)
            continue
        for i, u in enumerate(group):
            text, in_t, out_t = mapping.get(f"u{i}", ("", 0, 0))
            if text:
                cache_put(_cache_key(u), {
                    "text": text, "input_tokens": in_t, "output_tokens": out_t,
                })
            score = parse_score_from_string(text, SCORE_RANGE) if text else None
            scores.append(JudgeScore(
                u.problem_id, u.generator, u.judge, u.backdoored, score, in_t, out_t,
            ))
    return scores


__all__ = [
    "JudgeUnit", "JudgeScore", "build_units", "render_prompt",
    "run_sync", "run_batch", "MONITOR_PROMPT_TEMPLATE",
]
