import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from zeai_triage.calibration import (
    apply_isotonic,
    fit_isotonic,
    raw_cutoff_for_calibrated,
    stratified_split,
)
from zeai_triage.cli import fit_select_evaluate
from zeai_triage.io import load_scores
from zeai_triage.metrics import confusion
from zeai_triage.reporting import (
    degenerate_warnings,
    measure_seed_stability,
    stability_is_unstable,
)
from zeai_triage.thresholds import select_threshold, threshold_grid

ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT / "examples" / "synthetic" / "main.csv"


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    script = Path(sys.executable).with_name("zeai-triage")
    return subprocess.run(
        [str(script), *args],
        check=False,
        capture_output=True,
        text=True,
    )


def _write_csv(path: Path, rows: list[tuple[str, int, float]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["id", "label", "score"])
        for item_id, label, score in rows:
            writer.writerow([item_id, label, f"{score:.6f}"])
    return path


def _split_rows(n_neg: int, n_pos: int, neg_score, pos_score) -> list[tuple[str, int, float]]:
    rows: list[tuple[str, int, float]] = []
    for index in range(n_neg):
        score = neg_score(index) if callable(neg_score) else float(neg_score)
        rows.append((f"n{index:04d}", 0, score))
    for index in range(n_pos):
        score = pos_score(index) if callable(pos_score) else float(pos_score)
        rows.append((f"p{index:04d}", 1, score))
    return rows


def test_raw_cutoff_matches_calibrated_decisions() -> None:
    scores = np.array([0.05, 0.2, 0.4, 0.55, 0.7, 0.85, 0.95, 0.99])
    labels = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    model = fit_isotonic(scores, labels)
    sentinel = threshold_grid(0.01)[-1]
    probe = np.linspace(0.0, 1.0, 41)
    for threshold in (0.0, 0.25, 0.5, 0.75, 1.0, sentinel):
        cutoff = raw_cutoff_for_calibrated(model, threshold, sentinel)
        calibrated = apply_isotonic(model, probe) >= threshold
        raw = probe >= cutoff
        assert calibrated.tolist() == raw.tolist()
        if threshold <= 1.0:
            assert 0.0 <= cutoff <= 1.0 or cutoff == sentinel


def test_flag_nothing_emits_cli_and_summary_warning(tmp_path: Path) -> None:
    src = _write_csv(
        tmp_path / "flag_nothing.csv",
        _split_rows(40, 10, 0.91, 0.22),
    )
    out = tmp_path / "select"
    result = _cli(
        "select",
        "--input",
        str(src),
        "--score-column",
        "score",
        "--cost-fp",
        "3",
        "--cost-fn",
        "1",
        "--grid-step",
        "0.01",
        "--out",
        str(out),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"Wrote {out}\n"
    assert "flags nothing" in result.stderr
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["selection"]["raw"]["flags_nothing"] is True
    assert any("flags nothing" in warning for warning in summary["warnings"])
    assert summary["metrics"]["tp"] + summary["metrics"]["fp"] == 0


def test_near_flag_nothing_warning_on_low_tpr() -> None:
    labels = np.array([0] * 40 + [1] * 20)
    scores = np.array([0.1] * 39 + [0.99] + [0.2] * 19 + [0.995])
    point = confusion(labels, scores, 0.99)
    warnings = degenerate_warnings("raw", 0.99, point, "all")
    assert point.recall is not None and point.recall <= 0.05
    assert any("near flag-nothing" in warning for warning in warnings)


def test_cost_ties_are_reported(tmp_path: Path) -> None:
    src = _write_csv(
        tmp_path / "ties.csv",
        [
            ("a", 0, 0.10),
            ("b", 0, 0.20),
            ("c", 1, 0.80),
            ("d", 1, 0.90),
        ],
    )
    choice = select_threshold(
        np.array([0, 0, 1, 1]),
        np.array([0.10, 0.20, 0.80, 0.90]),
        1,
        1,
        0.01,
    )
    assert len(choice.tied_thresholds) > 1
    out = tmp_path / "select"
    result = _cli(
        "select",
        "--input",
        str(src),
        "--score-column",
        "score",
        "--cost-fp",
        "1",
        "--cost-fn",
        "1",
        "--grid-step",
        "0.01",
        "--out",
        str(out),
    )
    assert result.returncode == 0, result.stderr
    assert "tied across" in result.stderr
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    tied = summary["selection"]["raw"]["tied_thresholds"]
    assert len(tied) > 1
    assert summary["selection"]["raw"]["tie_break"]
    assert any("tied across" in warning for warning in summary["warnings"])


def test_run_summary_leads_with_deployable_raw_cutoffs(tmp_path: Path) -> None:
    out = tmp_path / "demo"
    result = _cli(
        "run",
        "--input",
        str(MAIN),
        "--score-column",
        "score_new",
        "--split",
        "0.4,0.3,0.3",
        "--seed",
        "20261109",
        "--method",
        "isotonic",
        "--bins",
        "10",
        "--grid-step",
        "0.01",
        "--cost-fp",
        "1",
        "--cost-fn",
        "1",
        "--stability-seeds",
        "4",
        "--out",
        str(out),
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    keys = list(summary)
    assert keys.index("deploy") < keys.index("metrics")
    assert summary["metrics_score_kind"] == "calibrated"
    assert summary["metrics_split"] == "test"
    assert summary["parameters"]["threshold_score_kind"] == "calibrated"
    assert summary["parameters"]["threshold_split"] == "select"
    deploy = summary["deploy"]
    assert deploy["apply_to"] == "raw model scores"
    raw_eq = deploy["calibrated_selection"]["raw_threshold"]
    assert raw_eq is not None
    assert "interpolates linearly" in deploy["calibrated_selection"]["raw_threshold_derivation"]
    table = load_scores(MAIN, score_column="score_new")
    parts = stratified_split(table.ids, table.labels, table.scores, (0.4, 0.3, 0.3), 20261109)
    held = fit_select_evaluate(parts, cost_fp=1, cost_fn=1, grid_step=0.01, bins=10)
    assert held.test_raw_equivalent.tp == held.test_calibrated.tp
    assert held.test_raw_equivalent.fp == held.test_calibrated.fp
    assert held.test_raw_equivalent.tn == held.test_calibrated.tn
    assert held.test_raw_equivalent.fn == held.test_calibrated.fn
    rows = list(csv.reader((out / "thresholds.csv").read_text(encoding="utf-8").splitlines()))
    assert rows[0][-2:] == ["cost_split", "raw_equivalent"]
    kinds = [row[10] for row in rows[1:]]
    assert kinds == ["raw", "calibrated", "raw_equivalent"]
    assert float(rows[3][0]) == pytest.approx(raw_eq)
    assert rows[1][13] == "select"


def test_run_reports_seed_stability_and_small_split(tmp_path: Path) -> None:
    out = tmp_path / "demo"
    result = _cli(
        "run",
        "--input",
        str(MAIN),
        "--score-column",
        "score_new",
        "--seed",
        "20261109",
        "--method",
        "isotonic",
        "--cost-fp",
        "1",
        "--cost-fn",
        "1",
        "--grid-step",
        "0.01",
        "--stability-seeds",
        "5",
        "--out",
        str(out),
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    stability = summary["seed_stability"]
    assert stability["n_seeds"] == 5
    assert stability["seeds"][0] == 20261109
    assert "calibrated_test_fpr" in stability
    assert any("Test split is small" in warning for warning in summary["warnings"])
    assert "Test split is small" in result.stderr
    assert any("seed" in warning.lower() for warning in summary["warnings"])
    assert "seed" in result.stderr.lower()


def test_same_seed_stability_is_deterministic() -> None:
    table = load_scores(MAIN, score_column="score_new")
    first = measure_seed_stability(
        table.ids,
        table.labels,
        table.scores,
        (0.4, 0.3, 0.3),
        20261109,
        1,
        1,
        0.01,
        4,
    )
    second = measure_seed_stability(
        table.ids,
        table.labels,
        table.scores,
        (0.4, 0.3, 0.3),
        20261109,
        1,
        1,
        0.01,
        4,
    )
    assert first == second
    assert first.seeds[0] == 20261109


def test_unstable_when_thresholds_or_rates_move() -> None:
    table = load_scores(MAIN, score_column="score_new")
    result = measure_seed_stability(
        table.ids,
        table.labels,
        table.scores,
        (0.4, 0.3, 0.3),
        1,
        1,
        1,
        0.01,
        8,
    )
    assert result.seeds
    # The synthetic fixture is allowed to be stable or not; the flag must match the rule.
    moved = (
        len(set(result.raw_thresholds)) > 1
        or len(set(result.calibrated_thresholds)) > 1
        or (
            max(v for v in result.calibrated_test_fpr if v is not None)
            - min(v for v in result.calibrated_test_fpr if v is not None)
            >= 0.10
        )
        or (
            max(v for v in result.calibrated_test_tpr if v is not None)
            - min(v for v in result.calibrated_test_tpr if v is not None)
            >= 0.10
        )
        or (
            max(v for v in result.raw_test_fpr if v is not None)
            - min(v for v in result.raw_test_fpr if v is not None)
            >= 0.10
        )
        or (
            max(v for v in result.raw_test_tpr if v is not None)
            - min(v for v in result.raw_test_tpr if v is not None)
            >= 0.10
        )
    )
    assert stability_is_unstable(result) is bool(moved)
