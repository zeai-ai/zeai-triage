import subprocess
import sys
from pathlib import Path

from zeai_triage import calibration, thresholds


def _script() -> Path:
    return Path(sys.executable).with_name("zeai-triage")


def test_help_lists_evaluate_select_and_run() -> None:
    result = subprocess.run(
        [str(_script()), "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    for name in ("evaluate", "select", "run"):
        assert name in result.stdout


def test_select_and_run_are_not_implemented() -> None:
    for name in ("select", "run"):
        result = subprocess.run(
            [str(_script()), name],
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 1
        assert result.stderr.strip() == f"NOT_IMPLEMENTED row=0 column={name}"


def test_calibration_and_threshold_stubs_are_not_done() -> None:
    assert calibration.IMPLEMENTED is False
    assert thresholds.IMPLEMENTED is False
