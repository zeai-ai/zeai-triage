import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "generate_fixtures.py"
NAMES = ("main.csv", "perfect.csv", "separable.csv")


def generate(out: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--seed", "20261109", "--out", str(out)],
        check=False,
        capture_output=True,
        text=True,
    )


def test_two_generates_are_byte_identical(tmp_path: Path) -> None:
    first = tmp_path / "a"
    second = tmp_path / "b"
    assert generate(first).returncode == 0
    assert generate(second).returncode == 0
    for name in NAMES:
        assert (first / name).read_bytes() == (second / name).read_bytes()


def test_fixtures_match_the_contract(tmp_path: Path) -> None:
    out = tmp_path / "fixtures"
    result = generate(out)
    assert result.returncode == 0
    assert result.stdout == ""

    main_bytes = (out / "main.csv").read_bytes()
    assert main_bytes.count(b"\n") == 1001
    main_rows = list(csv.reader(main_bytes.decode("utf-8").splitlines()))
    assert main_rows[0] == ["id", "label", "score_perspective", "score_new"]
    assert "text" not in main_rows[0]
    body = main_rows[1:]
    assert len(body) == 1000
    assert [row[0] for row in body] == [f"s{index:04d}" for index in range(1000)]
    assert len({row[0] for row in body}) == 1000
    for row in body:
        assert row[1] in {"0", "1"}
        perspective = float(row[2])
        new_score = float(row[3])
        assert 0.0 <= perspective <= 1.0
        assert 0.0 <= new_score <= 1.0
        assert abs(new_score - perspective**2) <= 1e-8

    perfect_rows = list(csv.reader((out / "perfect.csv").read_text(encoding="utf-8").splitlines()))
    assert perfect_rows[0] == ["id", "label", "score"]
    perfect_body = perfect_rows[1:]
    assert len(perfect_body) == 40
    assert len({row[0] for row in perfect_body}) == 40
    expected_groups = (("0.1", 1), ("0.3", 3), ("0.7", 7), ("0.9", 9))
    for group_index, (score, positive_count) in enumerate(expected_groups):
        group = perfect_body[group_index * 10 : (group_index + 1) * 10]
        assert [row[2] for row in group] == [score] * 10
        labels = [int(row[1]) for row in group]
        assert labels == [1] * positive_count + [0] * (10 - positive_count)
        assert all(0.0 <= float(row[2]) <= 1.0 for row in group)

    separable_rows = list(
        csv.reader((out / "separable.csv").read_text(encoding="utf-8").splitlines())
    )
    assert separable_rows[0] == ["id", "label", "score"]
    assert [(row[2], row[1]) for row in separable_rows[1:]] == [
        ("0.1", "0"),
        ("0.2", "0"),
        ("0.8", "1"),
        ("0.9", "1"),
    ]
    assert len({row[0] for row in separable_rows[1:]}) == 4


def test_generated_files_match_committed_examples(tmp_path: Path) -> None:
    out = tmp_path / "fixtures"
    assert generate(out).returncode == 0
    committed = ROOT / "examples" / "synthetic"
    for name in NAMES:
        assert (out / name).read_bytes() == (committed / name).read_bytes()
