import subprocess
import sys

import numpy as np
import pytest

from zeai_triage.calibration import apply_isotonic, fit_isotonic, stratified_split
from zeai_triage.io import InputError


def _rows(per_class: int) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    ids = tuple(f"s{index:04d}" for index in range(per_class * 2))
    labels = np.array([0] * per_class + [1] * per_class)
    scores = np.linspace(0.05, 0.95, per_class * 2)
    return ids, labels, scores


def test_splits_are_disjoint_and_cover_every_row() -> None:
    ids, labels, scores = _rows(20)
    parts = stratified_split(ids, labels, scores, (0.4, 0.3, 0.3), 20261109)
    groups = (set(parts.fit.ids), set(parts.select.ids), set(parts.test.ids))
    assert groups[0].isdisjoint(groups[1])
    assert groups[0].isdisjoint(groups[2])
    assert groups[1].isdisjoint(groups[2])
    assert groups[0] | groups[1] | groups[2] == set(ids)
    assert len(groups[0]) + len(groups[1]) + len(groups[2]) == len(ids)


def test_same_seed_repeats_the_split_after_sorting() -> None:
    ids, labels, scores = _rows(15)
    shuffled = list(reversed(range(len(ids))))
    ids_b = tuple(ids[index] for index in shuffled)
    labels_b = labels[shuffled]
    scores_b = scores[shuffled]
    first = stratified_split(ids, labels, scores, (0.4, 0.3, 0.3), 7)
    second = stratified_split(ids_b, labels_b, scores_b, (0.4, 0.3, 0.3), 7)
    for part, again in (
        (first.fit, second.fit),
        (first.select, second.select),
        (first.test, second.test),
    ):
        assert part.ids == again.ids
        assert part.labels.tolist() == again.labels.tolist()
        assert part.scores.tolist() == pytest.approx(again.scores.tolist())


def test_isotonic_fit_stays_inside_unit_interval() -> None:
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    model = fit_isotonic(scores, labels)
    predicted = apply_isotonic(model, np.array([0.0, 0.5, 1.0]))
    assert predicted.tolist() == pytest.approx([0.0, 0.5, 1.0], abs=1e-12)
    assert np.all((predicted >= 0.0) & (predicted <= 1.0))


def test_single_class_or_impossible_split_exits_2() -> None:
    single = _reject(("a", "b"), [1, 1], [0.2, 0.4])
    assert single.returncode == 2
    assert single.stderr.strip() == "SINGLE_CLASS row=0 column=label"
    impossible = _reject(("a", "b"), [0, 1], [0.2, 0.8])
    assert impossible.returncode == 2
    assert impossible.stderr.strip() == "BAD_SPLIT row=0 column=split"
    with pytest.raises(InputError) as caught:
        stratified_split(("a", "b"), np.array([1, 1]), np.array([0.2, 0.4]), (0.4, 0.3, 0.3), 1)
    assert str(caught.value) == "SINGLE_CLASS row=0 column=label"


def _reject(ids: tuple[str, ...], labels: list[int], scores: list[float]) -> subprocess.CompletedProcess[str]:
    program = """
import sys
import numpy as np
from zeai_triage.calibration import stratified_split
from zeai_triage.io import InputError
ids = tuple(sys.argv[1].split(","))
labels = np.array([int(item) for item in sys.argv[2].split(",")])
scores = np.array([float(item) for item in sys.argv[3].split(",")])
try:
    stratified_split(ids, labels, scores, (0.4, 0.3, 0.3), 1)
except InputError as exc:
    print(str(exc), file=sys.stderr)
    raise SystemExit(2) from None
raise SystemExit(0)
"""
    return subprocess.run(
        [
            sys.executable,
            "-c",
            program,
            ",".join(ids),
            ",".join(str(item) for item in labels),
            ",".join(str(item) for item in scores),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
