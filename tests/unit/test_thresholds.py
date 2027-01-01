from pathlib import Path

import numpy as np
import pytest

from zeai_triage.io import InputError, load_scores
from zeai_triage.metrics import confusion
from zeai_triage.thresholds import select_threshold, threshold_grid

ROOT = Path(__file__).resolve().parents[2]
SEPARABLE = ROOT / "examples" / "synthetic" / "separable.csv"


def test_separable_selects_half_at_cost_zero() -> None:
    table = load_scores(SEPARABLE, score_column="score")
    choice = select_threshold(table.labels, table.scores, 1, 1, 0.01)
    assert abs(choice.threshold - 0.5) <= 1e-12
    assert choice.cost == 0.0
    assert (choice.point.tp, choice.point.fp, choice.point.fn) == (2, 0, 0)


def test_equality_at_the_threshold_is_positive() -> None:
    labels = np.array([1])
    scores = np.array([0.5])
    caught = confusion(labels, scores, 0.5)
    assert (caught.tp, caught.fn) == (1, 0)
    choice = select_threshold(labels, scores, 1, 1, 0.01)
    assert abs(choice.threshold - 0.5) <= 1e-12
    assert choice.point.tp == 1
    assert choice.cost == 0.0


def test_grid_has_zero_one_and_pass_everything() -> None:
    grid = threshold_grid(0.01)
    assert grid[0] == 0.0
    assert 1.0 in grid
    assert grid[-1] > 1.0
    labels = np.array([0, 1])
    scores = np.array([0.0, 1.0])
    at_zero = confusion(labels, scores, grid[0])
    assert at_zero.tp + at_zero.fp == 2
    at_one = confusion(labels, scores, 1.0)
    assert (at_one.tp, at_one.fp, at_one.tn, at_one.fn) == (1, 0, 1, 0)
    passed = confusion(labels, scores, grid[-1])
    assert (passed.tp, passed.fp) == (0, 0)
    assert passed.tn + passed.fn == 2


def test_negative_cost_is_rejected() -> None:
    labels = np.array([0, 1])
    scores = np.array([0.2, 0.8])
    with pytest.raises(InputError) as caught_fp:
        select_threshold(labels, scores, -1, 1, 0.01)
    assert (caught_fp.value.code, caught_fp.value.row, caught_fp.value.column) == (
        "NEGATIVE_COST",
        0,
        "cost-fp",
    )
    with pytest.raises(InputError) as caught_fn:
        select_threshold(labels, scores, 1, -0.25, 0.01)
    assert caught_fn.value.column == "cost-fn"
    assert "text" not in str(caught_fn.value)


def test_tie_break_prefers_closer_to_half_then_smaller() -> None:
    labels = np.array([0, 1])
    scores = np.array([0.0, 1.0])
    # Both costs are zero, so every grid point ties. Step 0.2 has no 0.5.
    # 0.4 and 0.6 are equally close; the smaller one wins.
    tied = select_threshold(labels, scores, 0, 0, 0.2)
    assert abs(tied.threshold - 0.4) <= 1e-12
    assert len(tied.tied_thresholds) > 1
    assert tied.threshold in tied.tied_thresholds

    # 0.4 incurs a false positive. 0.6 and 0.8 cost 0, and 0.6 is closer to 0.5.
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.8, 0.9])
    closer = select_threshold(labels, scores, 1, 1, 0.2)
    assert abs(closer.threshold - 0.6) <= 1e-12
    assert closer.cost == 0.0
