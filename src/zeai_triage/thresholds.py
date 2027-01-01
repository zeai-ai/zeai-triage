"""Threshold grid and cost selection.

The pass-everything sentinel is greater than 1, so every score in [0, 1] is predicted negative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from zeai_triage.io import InputError
from zeai_triage.metrics import OperatingPoint, confusion

# SPEC-OPEN: grid-step must be finite and in (0, 1]. If 1 is not a grid multiple,
# it is still included. The sentinel is 1 + grid-step.
# SPEC-OPEN: a negative cost raises InputError NEGATIVE_COST. A non-finite cost
# uses that same code. Columns are the flag stems cost-fp and cost-fn.


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    cost: float
    point: OperatingPoint
    tied_thresholds: tuple[float, ...] = ()


def threshold_grid(grid_step: float) -> tuple[float, ...]:
    step = _require_grid_step(grid_step)
    values: list[float] = []
    index = 0
    while True:
        value = index * step
        if value >= 1.0 - 1e-12:
            break
        values.append(float(value))
        index += 1
        if index > 1_000_000:
            raise InputError("BAD_GRID_STEP", 0, "grid-step")
    values.append(1.0)
    sentinel = 1.0 + step
    if not sentinel > 1.0:
        sentinel = math.nextafter(1.0, math.inf)
    values.append(float(sentinel))
    return tuple(values)


def validate_selection(cost_fp: float, cost_fn: float, grid_step: float) -> None:
    _require_cost(cost_fp, "cost-fp")
    _require_cost(cost_fn, "cost-fn")
    threshold_grid(grid_step)


def select_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    cost_fp: float,
    cost_fn: float,
    grid_step: float,
) -> ThresholdChoice:
    _require_cost(cost_fp, "cost-fp")
    _require_cost(cost_fn, "cost-fn")
    best_key: tuple[float, float, float] | None = None
    best: ThresholdChoice | None = None
    scored: list[tuple[float, float]] = []
    for threshold in threshold_grid(grid_step):
        point = confusion(labels, scores, threshold)
        cost = point.fp * float(cost_fp) + point.fn * float(cost_fn)
        choice = ThresholdChoice(threshold=float(threshold), cost=float(cost), point=point)
        scored.append((choice.threshold, choice.cost))
        # Minimise cost, then distance to 0.5, then the threshold itself.
        key = (choice.cost, abs(choice.threshold - 0.5), choice.threshold)
        if best_key is None or key < best_key:
            best_key = key
            best = choice
    if best is None:
        raise InputError("BAD_GRID_STEP", 0, "grid-step")
    tied = tuple(threshold for threshold, cost in scored if cost == best.cost)
    return ThresholdChoice(
        threshold=best.threshold,
        cost=best.cost,
        point=best.point,
        tied_thresholds=tied,
    )


def _require_grid_step(grid_step: float) -> float:
    if isinstance(grid_step, bool) or not isinstance(grid_step, (int, float)):
        raise InputError("BAD_GRID_STEP", 0, "grid-step")
    step = float(grid_step)
    if not math.isfinite(step) or step <= 0.0 or step > 1.0:
        raise InputError("BAD_GRID_STEP", 0, "grid-step")
    return step


def _require_cost(value: float, column: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputError("NEGATIVE_COST", 0, column)
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise InputError("NEGATIVE_COST", 0, column)
