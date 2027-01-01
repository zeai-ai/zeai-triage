import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEPARABLE = ROOT / "examples" / "synthetic" / "separable.csv"
IN_SAMPLE_METRICS = (
    "Metrics are in-sample: the threshold was selected and evaluated on the same data; "
    "expect optimistic estimates."
)


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    script = Path(sys.executable).with_name("zeai-triage")
    return subprocess.run(
        [str(script), *args],
        check=False,
        capture_output=True,
        text=True,
    )


def _select(src: Path, out: Path, *, overwrite: bool = False) -> subprocess.CompletedProcess[str]:
    args = [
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
    ]
    if overwrite:
        args.append("--overwrite")
    return _cli(*args)


def test_select_separable_target(tmp_path: Path) -> None:
    out = tmp_path / "select"
    result = _select(SEPARABLE, out)
    assert result.returncode == 0
    assert result.stdout == f"Wrote {out}\n"
    assert result.stdout.count("\n") == 1
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["schema_version"] == "1"
    assert abs(summary["parameters"]["threshold"] - 0.5) <= 1e-12
    assert abs(summary["selected_thresholds"]["raw"] - 0.5) <= 1e-12
    assert summary["error_cost"] == 0
    metrics = summary["metrics"]
    assert metrics["precision"] == 1
    assert metrics["recall"] == 1
    assert metrics["fpr"] == 0
    rows = list(csv.reader((out / "thresholds.csv").read_text(encoding="utf-8").splitlines()))
    assert rows[0] == [
        "threshold",
        "tp",
        "fp",
        "tn",
        "fn",
        "precision",
        "recall",
        "fpr",
        "fnr",
        "model",
        "score_kind",
        "split",
        "cost",
    ]
    assert rows[1][9:] == ["none", "raw", "all", "0"]
    calibration = (out / "calibration.csv").read_text(encoding="utf-8").splitlines()
    assert calibration[0] == "bin_left,bin_right,n,mean_score,positive_rate,ece_contribution"


def test_select_warns_in_sample_once(tmp_path: Path) -> None:
    out = tmp_path / "select"
    result = _select(SEPARABLE, out)
    assert result.returncode == 0
    warnings = json.loads((out / "summary.json").read_text(encoding="utf-8"))["warnings"]
    assert warnings.count(IN_SAMPLE_METRICS) == 1
    assert warnings[-1] == IN_SAMPLE_METRICS


def test_two_selects_are_byte_identical(tmp_path: Path) -> None:
    first = tmp_path / "one"
    second = tmp_path / "two"
    assert _select(SEPARABLE, first).returncode == 0
    assert _select(SEPARABLE, second).returncode == 0
    for name in ("summary.json", "thresholds.csv", "calibration.csv"):
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_select_refuses_existing_output(tmp_path: Path) -> None:
    out = tmp_path / "select"
    first = _select(SEPARABLE, out)
    assert first.returncode == 0
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    refused = _select(SEPARABLE, out)
    assert refused.returncode == 1
    assert refused.stderr.strip() == "OUTPUT_EXISTS row=0 column=-"
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before


def test_select_rejects_missing_label(tmp_path: Path) -> None:
    src = tmp_path / "missing.csv"
    src.write_text("id,score\ns1,0.2\n", encoding="utf-8")
    out = tmp_path / "out"
    result = _select(src, out)
    assert result.returncode == 2
    assert result.stderr.strip() == "MISSING_COLUMN row=1 column=label"
    assert not out.exists()
