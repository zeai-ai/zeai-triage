"""Warnings and labelled report fields for select and run."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from zeai_triage.calibration import (
    apply_isotonic,
    fit_isotonic,
    raw_cutoff_for_calibrated,
    stratified_split,
)
from zeai_triage.io import InputError
from zeai_triage.metrics import OperatingPoint, confusion
from zeai_triage.thresholds import ThresholdChoice, select_threshold, threshold_grid

TIE_BREAK = (
    "lowest cost, then closest to 0.5, then the smaller threshold"
)
NEAR_DEGENERATE = 0.05
SMALL_TEST_ROWS = 1000
SMALL_TEST_CLASS = 100
UNSTABLE_SPAN = 0.10
DEFAULT_STABILITY_SEEDS = 20
RAW_EQUIVALENT_DERIVATION = (
    "Smallest raw score whose isotonic-calibrated value is greater than or "
    "equal to the calibrated threshold. The calibrator is fit on the fit "
    "split only. sklearn interpolates linearly between isotonic knots and "
    "clips outside the fit range. Flagging raw scores at or above this cutoff "
    "matches flagging calibrated scores at or above the calibrated threshold."
)


@dataclass(frozen=True)
class SeedStability:
    seeds: tuple[int, ...]
    raw_thresholds: tuple[float, ...]
    calibrated_thresholds: tuple[float, ...]
    raw_equivalent_thresholds: tuple[float | None, ...]
    raw_test_fpr: tuple[float | None, ...]
    raw_test_tpr: tuple[float | None, ...]
    calibrated_test_fpr: tuple[float | None, ...]
    calibrated_test_tpr: tuple[float | None, ...]
    skipped_seeds: tuple[int, ...]


def flags_nothing(point: OperatingPoint) -> bool:
    return point.tp + point.fp == 0


def flags_everything(point: OperatingPoint) -> bool:
    return point.tn + point.fn == 0


def near_flags_nothing(point: OperatingPoint) -> bool:
    if flags_nothing(point) or point.recall is None or point.fpr is None:
        return False
    return point.recall <= NEAR_DEGENERATE and point.fpr <= NEAR_DEGENERATE


def near_flags_everything(point: OperatingPoint) -> bool:
    if flags_everything(point) or point.recall is None or point.fpr is None:
        return False
    return point.recall >= 1.0 - NEAR_DEGENERATE and point.fpr >= 1.0 - NEAR_DEGENERATE


def degenerate_warnings(
    score_kind: str,
    threshold: float,
    point: OperatingPoint,
    split_name: str,
) -> list[str]:
    label = f"{score_kind} threshold {_fmt(threshold)}"
    where = f"the {split_name} split"
    if flags_nothing(point):
        return [
            (
                f"Cost-optimal {label} flags nothing: it predicts no positives "
                f"on {where}."
            )
        ]
    if flags_everything(point):
        return [
            (
                f"Cost-optimal {label} flags everything: it predicts every row "
                f"positive on {where}."
            )
        ]
    if near_flags_nothing(point):
        return [
            (
                f"Cost-optimal {label} is near flag-nothing: TPR "
                f"{_pct(point.recall)} and FPR {_pct(point.fpr)} on {where}."
            )
        ]
    if near_flags_everything(point):
        return [
            (
                f"Cost-optimal {label} is near flag-everything: TPR "
                f"{_pct(point.recall)} and FPR {_pct(point.fpr)} on {where}."
            )
        ]
    return []


def tie_warnings(score_kind: str, choice: ThresholdChoice) -> list[str]:
    tied = choice.tied_thresholds
    if len(tied) <= 1:
        return []
    return [
        (
            f"{score_kind} minimum cost is tied across {len(tied)} thresholds "
            f"from {_fmt(tied[0])} to {_fmt(tied[-1])}; chose "
            f"{_fmt(choice.threshold)} by tie-break ({TIE_BREAK})."
        )
    ]


def score_tie_payload(scores: np.ndarray, threshold: float) -> dict[str, object]:
    values = np.asarray(scores, dtype=np.float64)
    unique = np.unique(values)
    equal = int(np.count_nonzero(values == threshold))
    below = unique[unique < threshold]
    above = unique[unique >= threshold]
    previous = float(below[-1]) if below.size else None
    next_score = float(above[0]) if above.size else None
    in_gap = previous is not None and next_score is not None and previous < threshold < next_score
    on_tied_value = equal > 1
    # Do not write neighbouring score values: outputs must not contain per-row scores.
    return {
        "unique_scores": int(unique.size),
        "rows_equal_to_threshold": equal,
        "threshold_inside_gap": bool(in_gap),
        "threshold_on_tied_score_value": bool(on_tied_value),
    }


def score_tie_warnings(
    score_kind: str,
    scores: np.ndarray,
    threshold: float,
    split_name: str,
) -> list[str]:
    payload = score_tie_payload(scores, threshold)
    warnings: list[str] = []
    equal = int(payload["rows_equal_to_threshold"])
    if equal > 1:
        warnings.append(
            f"{score_kind} threshold {_fmt(threshold)} sits on a tied score "
            f"shared by {equal} rows on the {split_name} split."
        )
    if payload["threshold_inside_gap"]:
        warnings.append(
            f"{score_kind} threshold {_fmt(threshold)} falls in a gap between "
            f"observed scores on the {split_name} split; nearby thresholds can "
            f"give the same labels."
        )
    return warnings


def small_split_warnings(test_labels: np.ndarray) -> list[str]:
    n_test = int(test_labels.shape[0])
    n_pos = int(np.count_nonzero(test_labels == 1))
    n_neg = int(np.count_nonzero(test_labels == 0))
    warnings: list[str] = []
    if n_test < SMALL_TEST_ROWS or min(n_pos, n_neg) < SMALL_TEST_CLASS:
        warnings.append(
            f"Test split is small ({n_test} rows, {n_pos} positive, {n_neg} "
            f"negative). Held-out rates can move a lot with the random seed; "
            f"treat one seed as a single draw."
        )
    return warnings


def stability_seeds(seed: int, count: int) -> tuple[int, ...]:
    if count <= 0:
        return ()
    seeds: list[int] = []
    value = int(seed)
    limit = 2**31 - 1
    while len(seeds) < count:
        if value not in seeds:
            seeds.append(value)
        value += 1
        if value > limit:
            value = 0
    return tuple(seeds)


def measure_seed_stability(
    ids: tuple[str, ...],
    labels: np.ndarray,
    scores: np.ndarray,
    fractions: tuple[float, float, float],
    seed: int,
    cost_fp: float,
    cost_fn: float,
    grid_step: float,
    count: int,
) -> SeedStability:
    raw_thresholds: list[float] = []
    calibrated_thresholds: list[float] = []
    raw_equivalents: list[float | None] = []
    raw_fpr: list[float | None] = []
    raw_tpr: list[float | None] = []
    cal_fpr: list[float | None] = []
    cal_tpr: list[float | None] = []
    used: list[int] = []
    skipped: list[int] = []
    sentinel = threshold_grid(grid_step)[-1]
    for probe in stability_seeds(seed, count):
        try:
            parts = stratified_split(ids, labels, scores, fractions, probe)
            model = fit_isotonic(parts.fit.scores, parts.fit.labels)
            raw = select_threshold(
                parts.select.labels,
                parts.select.scores,
                cost_fp,
                cost_fn,
                grid_step,
            )
            calibrated_select = apply_isotonic(model, parts.select.scores)
            calibrated = select_threshold(
                parts.select.labels,
                calibrated_select,
                cost_fp,
                cost_fn,
                grid_step,
            )
            raw_eq = raw_cutoff_for_calibrated(
                model,
                calibrated.threshold,
                sentinel,
            )
        except InputError:
            skipped.append(probe)
            continue
        test_raw = confusion(parts.test.labels, parts.test.scores, raw.threshold)
        test_cal = confusion(
            parts.test.labels,
            apply_isotonic(model, parts.test.scores),
            calibrated.threshold,
        )
        used.append(probe)
        raw_thresholds.append(raw.threshold)
        calibrated_thresholds.append(calibrated.threshold)
        raw_equivalents.append(None if raw_eq > 1.0 else raw_eq)
        raw_fpr.append(test_raw.fpr)
        raw_tpr.append(test_raw.recall)
        cal_fpr.append(test_cal.fpr)
        cal_tpr.append(test_cal.recall)
    return SeedStability(
        seeds=tuple(used),
        raw_thresholds=tuple(raw_thresholds),
        calibrated_thresholds=tuple(calibrated_thresholds),
        raw_equivalent_thresholds=tuple(raw_equivalents),
        raw_test_fpr=tuple(raw_fpr),
        raw_test_tpr=tuple(raw_tpr),
        calibrated_test_fpr=tuple(cal_fpr),
        calibrated_test_tpr=tuple(cal_tpr),
        skipped_seeds=tuple(skipped),
    )


def stability_payload(result: SeedStability) -> dict[str, object]:
    return {
        "seeds": list(result.seeds),
        "skipped_seeds": list(result.skipped_seeds),
        "n_seeds": len(result.seeds),
        "raw_thresholds": list(result.raw_thresholds),
        "calibrated_thresholds": list(result.calibrated_thresholds),
        "raw_equivalent_thresholds": list(result.raw_equivalent_thresholds),
        "raw_threshold_span": _span(result.raw_thresholds),
        "calibrated_threshold_span": _span(result.calibrated_thresholds),
        "raw_equivalent_span": _span(
            tuple(value for value in result.raw_equivalent_thresholds if value is not None)
        ),
        "raw_test_fpr": _range_payload(result.raw_test_fpr),
        "raw_test_tpr": _range_payload(result.raw_test_tpr),
        "calibrated_test_fpr": _range_payload(result.calibrated_test_fpr),
        "calibrated_test_tpr": _range_payload(result.calibrated_test_tpr),
        "unstable": stability_is_unstable(result),
        "note": (
            "Each probe seed refits the split, calibrator, and thresholds. "
            "The reported operating point is still the one from --seed. "
            "A wide range means that operating point is seed-sensitive."
        ),
    }


def stability_is_unstable(result: SeedStability) -> bool:
    if len(result.seeds) < 2:
        return False
    if len(set(result.raw_thresholds)) > 1 or len(set(result.calibrated_thresholds)) > 1:
        return True
    for series in (
        result.raw_test_fpr,
        result.raw_test_tpr,
        result.calibrated_test_fpr,
        result.calibrated_test_tpr,
    ):
        span = _numeric_span(series)
        if span is not None and span >= UNSTABLE_SPAN:
            return True
    return False


def stability_warnings(result: SeedStability) -> list[str]:
    if not result.seeds:
        return []
    payload = stability_payload(result)
    cal_fpr = payload["calibrated_test_fpr"]
    cal_tpr = payload["calibrated_test_tpr"]
    raw_fpr = payload["raw_test_fpr"]
    if not stability_is_unstable(result):
        return [
            (
                f"Seed-stability check over {len(result.seeds)} seeds found a "
                f"narrow range on this split; still treat one seed as one draw."
            )
        ]
    parts = [
        f"Results are sensitive to the random split seed across {len(result.seeds)} seeds."
    ]
    if isinstance(cal_fpr, dict) and cal_fpr["min"] is not None:
        parts.append(
            f"Calibrated test FPR ranged {_pct(cal_fpr['min'])} to {_pct(cal_fpr['max'])}"
            f" and TPR {_pct(cal_tpr['min'])} to {_pct(cal_tpr['max'])}."
        )
    if isinstance(raw_fpr, dict) and raw_fpr["min"] is not None:
        parts.append(
            f"Raw test FPR ranged {_pct(raw_fpr['min'])} to {_pct(raw_fpr['max'])}."
        )
    parts.append("Rerun with other seeds before treating one threshold as stable.")
    return [" ".join(parts)]


def choice_payload(
    choice: ThresholdChoice,
    scores: np.ndarray,
    split_name: str,
) -> dict[str, object]:
    return {
        "threshold": choice.threshold,
        "cost": choice.cost,
        "cost_split": split_name,
        "tied_thresholds": list(choice.tied_thresholds),
        "tie_break": TIE_BREAK,
        "score_ties": score_tie_payload(scores, choice.threshold),
        "flags_nothing": flags_nothing(choice.point),
        "flags_everything": flags_everything(choice.point),
        "near_flags_nothing": near_flags_nothing(choice.point),
        "near_flags_everything": near_flags_everything(choice.point),
    }


def _span(values: tuple[float, ...]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "max": None}
    return {"min": float(min(values)), "max": float(max(values))}


def _range_payload(values: tuple[float | None, ...]) -> dict[str, float | None]:
    present = [float(value) for value in values if value is not None]
    if not present:
        return {"min": None, "max": None}
    return {"min": min(present), "max": max(present)}


def _numeric_span(values: tuple[float | None, ...]) -> float | None:
    present = [float(value) for value in values if value is not None]
    if len(present) < 2:
        return None
    return max(present) - min(present)


def _fmt(value: object) -> str:
    if value is None:
        return "null"
    number = float(value)
    return format(number, ".12g")


def _pct(value: float | None) -> str:
    if value is None:
        return "undefined"
    return f"{100.0 * float(value):.1f}%"
