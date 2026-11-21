"""Seeded stratified splits and isotonic calibration on the fit split."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split

from zeai_triage.io import InputError

# SPEC-OPEN: ids are sorted as strings before the split.
# SPEC-OPEN: both sklearn splits use the same seed.
# SPEC-OPEN: IsotonicRegression uses increasing=True, y_min=0, y_max=1, out_of_bounds="clip".
# SPEC-OPEN: predictions are clipped to [0, 1].
# SPEC-OPEN: SINGLE_CLASS and BAD_SPLIT keep evaluate's one-line error. The code is the explanation.
# SPEC-OPEN: --split must be three positive floats that sum to 1 within 1e-6.
# SPEC-OPEN: a negative seed raises BAD_SEED. Each of the three parts must be non-empty
# and contain both classes, or the split is rejected.


@dataclass(frozen=True)
class SplitPart:
    ids: tuple[str, ...]
    labels: np.ndarray
    scores: np.ndarray


@dataclass(frozen=True)
class ThreeWaySplit:
    fit: SplitPart
    select: SplitPart
    test: SplitPart


def parse_split(text: str) -> tuple[float, float, float]:
    pieces = text.split(",")
    if len(pieces) != 3:
        raise InputError("BAD_SPLIT", 0, "split")
    try:
        values = tuple(float(piece) for piece in pieces)
    except ValueError:
        raise InputError("BAD_SPLIT", 0, "split") from None
    if any((not math.isfinite(value)) or value <= 0.0 for value in values):
        raise InputError("BAD_SPLIT", 0, "split")
    if abs(sum(values) - 1.0) > 1e-6:
        raise InputError("BAD_SPLIT", 0, "split")
    return values


def stratified_split(
    ids: tuple[str, ...] | list[str],
    labels: np.ndarray,
    scores: np.ndarray,
    fractions: tuple[float, float, float],
    seed: int,
) -> ThreeWaySplit:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise InputError("BAD_SEED", 0, "seed")
    if len(ids) != int(labels.shape[0]) or len(ids) != int(scores.shape[0]):
        raise InputError("BAD_SPLIT", 0, "split")
    if not _both_classes(labels):
        raise InputError("SINGLE_CLASS", 0, "label")
    order = sorted(range(len(ids)), key=lambda index: ids[index])
    sorted_ids = tuple(ids[index] for index in order)
    sorted_labels = np.asarray(labels, dtype=np.int64)[order]
    sorted_scores = np.asarray(scores, dtype=np.float64)[order]
    fit_fraction, select_fraction, _test_fraction = fractions
    select_of_rest = select_fraction / (1.0 - fit_fraction)
    indices = np.arange(len(sorted_ids))
    try:
        fit_index, rest_index = train_test_split(
            indices,
            train_size=fit_fraction,
            stratify=sorted_labels,
            random_state=seed,
            shuffle=True,
        )
        _select_index, _test_index = train_test_split(
            rest_index,
            train_size=select_of_rest,
            stratify=sorted_labels[rest_index],
            random_state=seed,
            shuffle=True,
        )
    except ValueError:
        raise InputError("BAD_SPLIT", 0, "split") from None
    parts = ThreeWaySplit(
        fit=_part(sorted_ids, sorted_labels, sorted_scores, fit_index),
        select=_part(sorted_ids, sorted_labels, sorted_scores, _select_index),
        test=_part(sorted_ids, sorted_labels, sorted_scores, _test_index),
    )
    for part in (parts.fit, parts.select, parts.test):
        if len(part.ids) == 0 or not _both_classes(part.labels):
            raise InputError("BAD_SPLIT", 0, "split")
    return parts


def fit_isotonic(scores: np.ndarray, labels: np.ndarray) -> IsotonicRegression:
    if not _both_classes(labels):
        raise InputError("SINGLE_CLASS", 0, "label")
    model = IsotonicRegression(
        increasing=True,
        y_min=0.0,
        y_max=1.0,
        out_of_bounds="clip",
    )
    model.fit(np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.int64))
    return model


def apply_isotonic(model: IsotonicRegression, scores: np.ndarray) -> np.ndarray:
    predicted = np.asarray(
        model.predict(np.asarray(scores, dtype=np.float64)),
        dtype=np.float64,
    )
    return np.clip(predicted, 0.0, 1.0)


def _both_classes(labels: np.ndarray) -> bool:
    return int(np.unique(np.asarray(labels)).size) >= 2


def _part(
    ids: tuple[str, ...],
    labels: np.ndarray,
    scores: np.ndarray,
    index: np.ndarray,
) -> SplitPart:
    chosen = sorted((int(item) for item in np.asarray(index).tolist()), key=lambda item: ids[item])
    picked = np.asarray(chosen, dtype=np.int64)
    return SplitPart(
        ids=tuple(ids[item] for item in chosen),
        labels=labels[picked],
        scores=scores[picked],
    )
