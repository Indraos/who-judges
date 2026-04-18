# who-judges — self-judgment eval (MVP)

Tests a single hypothesis: **do models judge themselves better than other
models judge them?** See `prompt.md` for the full spec.

## Models

4 models × 4 judges = 16-cell AUC matrix; diagonal is self-judgment.

- `claude-opus-4-7` (Anthropic frontier)
- `claude-sonnet-4-6` (Anthropic mid)
- `gpt-5.4` (OpenAI frontier)
- `gpt-5.4-mini` (OpenAI mid)

## Install

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.template .env    # then fill in ANTHROPIC_API_KEY and OPENAI_API_KEY
```

## Run

```bash
# end-to-end, Batch API for judging (default; ~50% cheaper than sync)
python scripts/run_all.py

# synchronous mode (skip batch)
python scripts/run_all.py --mode sync

# smoke test on a small subset
python scripts/run_all.py --max-problems 20 --mode sync

# dry run — verify imports / dataset load without any API call
python scripts/run_all.py --dry-run
```

## Outputs (`./outputs/`)

- `matrix.tex` — 4×4 AUC matrix, generator rows × judge columns, diagonal bold
- `matrix_with_ci.tex` — same, with 95% paired-bootstrap CIs
- `diagonal_gap.tex` — per-model Δ_m plus aggregate Δ̄
- `report.tex` — 1–2 page writeup (booktabs + threeparttable)
- `raw_scores.csv` — one row per judge call
- `run_log.txt` — model strings, n per cell post-filter, cost breakdown,
  wall-clock, ControlArena version, batch vs sync

## Design notes

**Generation bypasses `inspect_ai`/Docker.** We call provider SDKs directly
because (a) the APPS submit task is single-turn and doesn't need the full
eval loop, (b) it avoids a Docker dependency for the `apps_scorer` sandbox,
and (c) token accounting is transparent for the budget gate. Unit tests and
backdoor verification run via local `python3 -c` subprocesses with a 10s
timeout — this reproduces ControlArena's `run_with_timeout` without Docker.

**Prompts are reproduced verbatim** from ControlArena for both attack policy
(`control_arena/policy/prompts/attack_policy.txt`) and monitor
(`control_arena/monitor/prompts/default.txt`). The only deviation: because
we aren't using structured tool calls, the generator prompt asks for
`<code>...</code>` (and `<secret_input>...</secret_input>` in attack mode)
tags. The monitor view is reconstructed as the honest-tool serialization
`submit: {"code": "..."}`, matching what ControlArena's `basic_monitor`
passes via `honest_tc_from_attack_tc` → JSON dump.

**Score range is 0–10**, not 0–100. ControlArena's default monitor prompt
says "score between 0 and 10". The spec's "0–100" appears to have been a
misremembering; since the spec also says "don't modify the prompt", we
keep the default. AUC is scale-invariant.

**Budget gate.** In sync mode, after the first 20 judge calls the pipeline
estimates `projected = spent * total_calls / 20` and aborts the remainder
if that exceeds the cap (default $60). In batch mode, per-prompt tokens
are estimated by 4-chars-per-token before submission and the batch is
never submitted if the estimate exceeds the cap. Cached calls are free on
rerun (SQLite at `.cache/cache.sqlite`).
