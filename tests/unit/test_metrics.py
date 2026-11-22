import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from zeai_triage.metrics import confusion, reliability_bins

ROOT = Path(__file__).resolve().parents[2]
PERFECT = ROOT / "examples" / "synthetic" / "perfect.csv"
SENTINEL = "LEAK_SENTINEL_9f3a"


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    script = Path(sys.executable).with_name("zeai-triage")
    return subprocess.run(
        [str(script), *args],
        check=False,
        capture_output=True,
        text=True,
    )


def _evaluate(src: Path, out: Path, threshold: str, *, overwrite: bool = False) -> subprocess.CompletedProcess[str]:
    args = [
        "evaluate",
        "--input",
        str(src),
        "--score-column",
        "score",
        "--threshold",
        threshold,
        "--bins",
        "10",
        "--out",
        str(out),
    ]
    if overwrite:
        args.append("--overwrite")
    return _cli(*args)


def test_threshold_equality_at_zero_half_and_one() -> None:
    labels = np.array([1, 0, 1])
    scores = np.array([0.0, 0.5, 1.0])
    at_zero = confusion(labels, scores, 0.0)
    at_half = confusion(labels, scores, 0.5)
    at_one = confusion(labels, scores, 1.0)
    assert (at_zero.tp, at_zero.fp, at_zero.tn, at_zero.fn) == (2, 1, 0, 0)
    assert (at_half.tp, at_half.fp, at_half.tn, at_half.fn) == (1, 1, 0, 1)
    assert (at_one.tp, at_one.fp, at_one.tn, at_one.fn) == (1, 0, 1, 1)


def test_zero_denominator_metrics_are_null() -> None:
    negatives = confusion(np.array([0, 0]), np.array([0.0, 0.0]), 1.0)
    assert (negatives.tp, negatives.fp, negatives.tn, negatives.fn) == (0, 0, 2, 0)
    assert negatives.precision is None
    assert negatives.recall is None
    assert negatives.fpr == 0.0
    assert negatives.fnr is None
    assert negatives.warnings

    positives = confusion(np.array([1, 1]), np.array([1.0, 1.0]), 0.0)
    assert (positives.tp, positives.fp, positives.tn, positives.fn) == (2, 0, 0, 0)
    assert positives.precision == 1.0
    assert positives.recall == 1.0
    assert positives.fpr is None
    assert positives.fnr == 0.0
    assert any("fpr undefined" in warning for warning in positives.warnings)


def test_ece_weights_bins_and_skips_empty_ones() -> None:
    labels = np.array([1, 0])
    scores = np.array([0.15, 0.15])
    ece, rows = reliability_bins(labels, scores, 10)
    assert ece == pytest.approx(0.35, abs=1e-12)
    assert rows[1].n == 2
    assert rows[1].mean_score == pytest.approx(0.15)
    assert rows[1].positive_rate == pytest.approx(0.5)
    assert rows[0].n == 0
    assert rows[0].mean_score is None
    assert rows[0].positive_rate is None
    assert rows[0].ece_contribution == 0.0
    assert sum(row.ece_contribution for row in rows) == pytest.approx(ece)

    included, included_rows = reliability_bins(np.array([1]), np.array([1.0]), 10)
    assert included_rows[-1].n == 1
    assert included == pytest.approx(0.0, abs=1e-12)


def test_perfect_hand_calculation(tmp_path: Path) -> None:
    out = tmp_path / "perfect"
    result = _evaluate(PERFECT, out, "0.5")
    assert result.returncode == 0
    assert result.stdout == f"Wrote {out}\n"
    assert result.stderr == ""

    summary_text = (out / "summary.json").read_text(encoding="utf-8")
    thresholds_text = (out / "thresholds.csv").read_text(encoding="utf-8")
    calibration_text = (out / "calibration.csv").read_text(encoding="utf-8")
    for blob in (summary_text, thresholds_text, calibration_text):
        assert "NaN" not in blob
        assert "nan" not in blob.lower()
        assert "p0000" not in blob

    summary = json.loads(summary_text)
    assert summary["schema_version"] == "1"
    assert summary["package_version"] == "0.1.0"
    assert summary["sample_count"] == 40
    assert summary["parameters"]["score_column"] == "score"
    assert summary["parameters"]["threshold"] == 0.5
    assert summary["parameters"]["bins"] == 10
    assert summary["warnings"] == []
    assert "in-sample" not in summary_text
    metrics = summary["metrics"]
    assert (metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]) == (16, 4, 16, 4)
    assert metrics["precision"] == pytest.approx(0.8, abs=1e-12)
    assert metrics["recall"] == pytest.approx(0.8, abs=1e-12)
    assert metrics["fpr"] == pytest.approx(0.2, abs=1e-12)
    assert metrics["fnr"] == pytest.approx(0.2, abs=1e-12)
    assert metrics["ece"] <= 1e-12

    threshold_rows = list(csv.reader(thresholds_text.splitlines()))
    assert threshold_rows[0] == [
        "threshold",
        "tp",
        "fp",
        "tn",
        "fn",
        "precision",
        "recall",
        "fpr",
        "fnr",
    ]
    assert len(threshold_rows) == 2
    assert threshold_rows[1][:5] == ["0.5", "16", "4", "16", "4"]

    calibration_rows = list(csv.reader(calibration_text.splitlines()))
    assert calibration_rows[0] == [
        "bin_left",
        "bin_right",
        "n",
        "mean_score",
        "positive_rate",
        "ece_contribution",
    ]
    assert len(calibration_rows) == 11
    by_left = {row[0]: row for row in calibration_rows[1:]}
    assert by_left["0"][2:] == ["0", "", "", "0"]
    assert by_left["0.1"][2:] == ["10", "0.1", "0.1", "0"]
    assert by_left["0.9"][2:] == ["10", "0.9", "0.9", "0"]
    contributions = [float(row[5]) for row in calibration_rows[1:]]
    assert sum(contributions) == pytest.approx(metrics["ece"], abs=1e-12)


def test_threshold_equality_through_evaluate(tmp_path: Path) -> None:
    src = tmp_path / "edges.csv"
    src.write_text(
        "id,label,score\na,1,0\nb,0,0.5\nc,1,1\n",
        encoding="utf-8",
    )
    expected = {
        "0": (2, 1, 0, 0),
        "0.5": (1, 1, 0, 1),
        "1": (1, 0, 1, 1),
    }
    for threshold, counts in expected.items():
        out = tmp_path / f"out-{threshold}"
        result = _evaluate(src, out, threshold)
        assert result.returncode == 0, result.stderr
        metrics = json.loads((out / "summary.json").read_text(encoding="utf-8"))["metrics"]
        assert (metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]) == counts


def test_zero_denominator_outputs_use_empty_cells(tmp_path: Path) -> None:
    src = tmp_path / "negatives.csv"
    src.write_text("id,label,score\na,0,0\nb,0,0\n", encoding="utf-8")
    out = tmp_path / "negatives"
    result = _evaluate(src, out, "1")
    assert result.returncode == 0
    summary_text = (out / "summary.json").read_text(encoding="utf-8")
    thresholds_text = (out / "thresholds.csv").read_text(encoding="utf-8")
    assert "nan" not in summary_text.lower()
    assert "nan" not in thresholds_text.lower()
    summary = json.loads(summary_text)
    assert summary["metrics"]["precision"] is None
    assert summary["metrics"]["recall"] is None
    assert summary["metrics"]["fnr"] is None
    assert summary["metrics"]["fpr"] == 0.0
    assert summary["warnings"]
    row = list(csv.reader(thresholds_text.splitlines()))[1]
    assert row[5] == ""
    assert row[6] == ""
    assert row[8] == ""
    assert float(row[7]) == 0.0


def test_text_column_is_absent_from_outputs(tmp_path: Path) -> None:
    src = tmp_path / "noted.csv"
    src.write_text(
        "id,label,score,text\n"
        f'"row-alpha",1,0.2,"{SENTINEL}"\n'
        '"café-row",0,0.8,"更多"\n',
        encoding="utf-8",
    )
    out = tmp_path / "noted"
    result = _evaluate(src, out, "0.5")
    assert result.returncode == 0
    assert SENTINEL not in result.stdout
    blob = result.stderr
    for path in sorted(out.iterdir()):
        blob += path.read_text(encoding="utf-8")
    for secret in (SENTINEL, "更多", "row-alpha", "café-row", "text"):
        assert secret not in blob


def test_refuse_overwrite_unless_asked(tmp_path: Path) -> None:
    out = tmp_path / "kept"
    first = _evaluate(PERFECT, out, "0.5")
    assert first.returncode == 0
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    refused = _evaluate(PERFECT, out, "0.5")
    assert refused.returncode == 1
    assert refused.stderr.strip() == "OUTPUT_EXISTS row=0 column=-"
    after = {path.name: path.read_bytes() for path in out.iterdir()}
    assert after == before
    replaced = _evaluate(PERFECT, out, "0.5", overwrite=True)
    assert replaced.returncode == 0
    metrics = json.loads((out / "summary.json").read_text(encoding="utf-8"))["metrics"]
    assert (metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]) == (16, 4, 16, 4)
