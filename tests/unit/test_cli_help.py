import subprocess
import sys
from pathlib import Path

from zeai_triage import calibration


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


def test_run_is_not_implemented() -> None:
    result = subprocess.run(
        [str(_script()), "run"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert result.stderr.strip() == "NOT_IMPLEMENTED row=0 column=run"


def test_calibration_stub_is_not_done() -> None:
    assert calibration.IMPLEMENTED is False
