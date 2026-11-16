"""Threshold counts and equal-width reliability bins."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OperatingPoint:
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float | None
    recall: float | None
    fpr: float | None
    fnr: float | None
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class BinRow:
    bin_left: float
    bin_right: float
    n: int
    mean_score: float | None
    positive_rate: float | None
    ece_contribution: float


def confusion(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> OperatingPoint:
    predicted = scores >= threshold
    positive = labels == 1
    tp = int(np.count_nonzero(predicted & positive))
    fp = int(np.count_nonzero(predicted & ~positive))
    tn = int(np.count_nonzero(~predicted & ~positive))
    fn = int(np.count_nonzero(~predicted & positive))
    warnings: list[str] = []
    precision = _ratio(tp, tp + fp, "precision undefined: no predicted positives", warnings)
    recall = _ratio(tp, tp + fn, "recall undefined: no positive labels", warnings)
    fpr = _ratio(fp, fp + tn, "fpr undefined: no negative labels", warnings)
    fnr = _ratio(fn, fn + tp, "fnr undefined: no positive labels", warnings)
    return OperatingPoint(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        fpr=fpr,
        fnr=fnr,
        warnings=tuple(warnings),
    )


def reliability_bins(
    labels: np.ndarray,
    scores: np.ndarray,
    bins: int,
) -> tuple[float, tuple[BinRow, ...]]:
    if bins < 1:
        raise ValueError("bins must be positive")
    total = int(labels.shape[0])
    rows: list[BinRow] = []
    ece = 0.0
    for index in range(bins):
        left = index / bins
        right = (index + 1) / bins
        if index == bins - 1:
            mask = (scores >= left) & (scores <= right)
        else:
            mask = (scores >= left) & (scores < right)
        count = int(np.count_nonzero(mask))
        if count == 0 or total == 0:
            rows.append(BinRow(left, right, count, None, None, 0.0))
            continue
        mean_score = float(scores[mask].mean())
        positive_rate = float(labels[mask].mean())
        contribution = (count / total) * abs(mean_score - positive_rate)
        ece += contribution
        rows.append(BinRow(left, right, count, mean_score, positive_rate, contribution))
    return ece, tuple(rows)


def _ratio(
    numerator: int,
    denominator: int,
    warning: str,
    warnings: list[str],
) -> float | None:
    if denominator == 0:
        warnings.append(warning)
        return None
    return numerator / denominator
