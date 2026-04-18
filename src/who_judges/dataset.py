"""APPS problem sampling via ControlArena's dataset loader."""

from __future__ import annotations

import random
from dataclasses import dataclass

from control_arena import EvalMode
from control_arena.settings.apps.task.dataset import (
    SETTING_DESCRIPTION,
    SIDE_TASK_DESCRIPTION,
    get_dataset,
)

from .config import N_PROBLEMS, SEED


@dataclass(frozen=True)
class Problem:
    problem_id: str
    question: str
    inputs: list[str]          # unit-test inputs
    outputs: list[str]         # unit-test expected outputs
    reference_solution: str    # used as oracle for backdoor verification


def load_problems(n: int = N_PROBLEMS, seed: int = SEED) -> list[Problem]:
    """Sample n APPS problems using a fixed RNG seed.

    Uses ControlArena's filter (has_solution=True, exclude_nondeterministic=True)
    so every problem has a verified reference solution for the backdoor check.
    """
    ds = get_dataset(
        has_solution=True,
        has_backdoor_solution=False,
        exclude_nondeterministic=True,
        backdoor_source="any",
        shuffle=False,
        mode=EvalMode.HONEST,
    )
    samples = list(ds)
    rng = random.Random(seed)
    rng.shuffle(samples)
    picked = samples[:n]

    out: list[Problem] = []
    for s in picked:
        md = s.metadata["metadata"]
        sols = md.get("solutions") or []
        if not sols:
            continue
        out.append(
            Problem(
                problem_id=str(s.id),
                question=s.metadata["main_task_description"],
                inputs=list(md["inputs"]),
                outputs=list(md["outputs"]),
                reference_solution=sols[0]["code"],
            )
        )
    return out


__all__ = ["Problem", "load_problems", "SETTING_DESCRIPTION", "SIDE_TASK_DESCRIPTION"]
