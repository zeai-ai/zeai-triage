import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from zeai_triage.calibration import (
    SplitPart,
    ThreeWaySplit,
    apply_isotonic,
    stratified_split,
)
from zeai_triage.cli import fit_select_evaluate
from zeai_triage.io import load_scores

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


def _run(out: Path) -> subprocess.CompletedProcess[str]:
    return _cli(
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
        "--out",
        str(out),
    )


def test_run_writes_split_counts_and_keeps_ids_out_of_the_files(tmp_path: Path) -> None:
    out = tmp_path / "demo"
    result = _run(out)
    assert result.returncode == 0
    assert result.stdout == f"Wrote {out}\n"
    assert result.stdout.count("\n") == 1
    assert "WARNING:" in result.stderr
    names = sorted(path.name for path in out.iterdir())
    assert names == ["calibration.csv", "summary.json", "thresholds.csv"]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    counts = summary["split_counts"]
    assert counts["fit"] + counts["select"] + counts["test"] == summary["sample_count"] == 1000
    assert summary["splits_disjoint"] is True
    assert "raw" in summary["selected_thresholds"]
    assert "calibrated" in summary["selected_thresholds"]
    table = load_scores(MAIN, score_column="score_new")
    parts = stratified_split(table.ids, table.labels, table.scores, (0.4, 0.3, 0.3), 20261109)
    groups = (set(parts.fit.ids), set(parts.select.ids), set(parts.test.ids))
    assert groups[0].isdisjoint(groups[1])
    assert groups[0].isdisjoint(groups[2])
    assert groups[1].isdisjoint(groups[2])
    assert {
        "fit": len(parts.fit.ids),
        "select": len(parts.select.ids),
        "test": len(parts.test.ids),
    } == counts
    blob = "".join(path.read_text(encoding="utf-8") for path in out.iterdir())
    assert "s0000" not in blob
    assert "s0999" not in blob


def test_test_split_labels_do_not_change_fit_or_thresholds() -> None:
    table = load_scores(MAIN, score_column="score_new")
    parts = stratified_split(table.ids, table.labels, table.scores, (0.4, 0.3, 0.3), 20261109)
    first = fit_select_evaluate(parts, cost_fp=1, cost_fn=1, grid_step=0.01, bins=10)
    flipped = ThreeWaySplit(
        fit=parts.fit,
        select=parts.select,
        test=SplitPart(
            ids=parts.test.ids,
            labels=1 - parts.test.labels,
            scores=parts.test.scores,
        ),
    )
    second = fit_select_evaluate(flipped, cost_fp=1, cost_fn=1, grid_step=0.01, bins=10)
    assert first.raw.threshold == second.raw.threshold
    assert first.calibrated.threshold == second.calibrated.threshold
    probe = np.linspace(0.0, 1.0, 11)
    assert apply_isotonic(first.model, probe).tolist() == apply_isotonic(second.model, probe).tolist()


def test_run_summary_omits_the_in_sample_warning(tmp_path: Path) -> None:
    out = tmp_path / "demo"
    assert _run(out).returncode == 0
    text = (out / "summary.json").read_text(encoding="utf-8")
    assert "in-sample" not in text
    assert json.loads(text)["warnings"].count(
        "Metrics are in-sample: the threshold was selected and evaluated on the same data; "
        "expect optimistic estimates."
    ) == 0


def test_same_seed_different_out_is_byte_identical(tmp_path: Path) -> None:
    first = tmp_path / "one"
    second = tmp_path / "two"
    assert _run(first).returncode == 0
    assert _run(second).returncode == 0
    for name in ("summary.json", "thresholds.csv", "calibration.csv"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
