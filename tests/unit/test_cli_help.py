import subprocess
import sys
from pathlib import Path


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
