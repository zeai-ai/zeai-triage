import subprocess
import sys
from pathlib import Path

import pytest

from zeai_triage.io import InputError, load_scores

SENTINEL = "LEAK_SENTINEL_9f3a"


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    script = Path(sys.executable).with_name("zeai-triage")
    return subprocess.run(
        [str(script), *args],
        check=False,
        capture_output=True,
        text=True,
    )


def write_csv(directory: Path, name: str, content: str) -> Path:
    path = directory / name
    path.write_text(content, encoding="utf-8")
    return path


def test_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    path.write_bytes(b"")
    with pytest.raises(InputError) as caught:
        load_scores(path, score_column="score")
    assert (caught.value.code, caught.value.row, caught.value.column) == ("EMPTY_FILE", 0, "-")


def test_whitespace_file_is_empty(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "blank.csv", "\n\n")
    with pytest.raises(InputError) as caught:
        load_scores(path, score_column="score")
    assert caught.value.code == "EMPTY_FILE"


def test_header_only(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "header.csv", "id,label,score\n")
    with pytest.raises(InputError) as caught:
        load_scores(path, score_column="score")
    assert (caught.value.code, caught.value.row, caught.value.column) == ("HEADER_ONLY", 1, "-")
    assert SENTINEL not in str(caught.value)


REJECT_CASES = [
        ("id,score,text\ns1,0.2,{sentinel}\n", "score", "MISSING_COLUMN", 1, "label"),
        ("label,score\n1,0.2\n", "score", "MISSING_COLUMN", 1, "id"),
        ("id,label\ns1,1\n", "score", "MISSING_COLUMN", 1, "score"),
        ("id,label,score\ns1,1,0.4\n", "score_new", "MISSING_COLUMN", 1, "score_new"),
        (
            "id,label,score,text\ns1,,0.2,{sentinel}\n",
            "score",
            "EMPTY_LABEL",
            2,
            "label",
        ),
        (
            "id,label,score,text\ns1,{sentinel},0.2,note\n",
            "score",
            "BAD_LABEL",
            2,
            "label",
        ),
        (
            "id,label,score,text\ns1,1,0.2,{sentinel}\ns1,0,0.3,{sentinel}\n",
            "score",
            "DUPLICATE_ID",
            3,
            "id",
        ),
        (
            "id,label,score,text\ns1,1,{sentinel},note\n",
            "score",
            "NON_NUMERIC",
            2,
            "score",
        ),
        ("id,label,score\ns1,1,nan\n", "score", "NAN_SCORE", 2, "score"),
        ("id,label,score\ns1,1,NaN\n", "score", "NAN_SCORE", 2, "score"),
        ("id,label,score\ns1,1,inf\n", "score", "INF_SCORE", 2, "score"),
        ("id,label,score\ns1,1,-Infinity\n", "score", "INF_SCORE", 2, "score"),
        ("id,label,score\ns1,1,1.1\n", "score", "SCORE_OUT_OF_RANGE", 2, "score"),
        ("id,label,score\ns1,1,-0.01\n", "score", "SCORE_OUT_OF_RANGE", 2, "score"),
]


@pytest.mark.parametrize(
    ("content", "score_column", "code", "row", "column"),
    REJECT_CASES,
)
def test_reject_cases(
    tmp_path: Path,
    content: str,
    score_column: str,
    code: str,
    row: int,
    column: str,
) -> None:
    path = write_csv(tmp_path, "bad.csv", content.format(sentinel=SENTINEL))
    with pytest.raises(InputError) as caught:
        load_scores(path, score_column=score_column)
    assert (caught.value.code, caught.value.row, caught.value.column) == (code, row, column)
    assert SENTINEL not in str(caught.value)


@pytest.mark.parametrize(
    ("content", "score_column", "code", "row", "column"),
    REJECT_CASES,
)
def test_cli_reject_cases(
    tmp_path: Path,
    content: str,
    score_column: str,
    code: str,
    row: int,
    column: str,
) -> None:
    path = write_csv(tmp_path, "bad.csv", content.format(sentinel=SENTINEL))
    out = tmp_path / "out"
    result = _cli(
        "evaluate",
        "--input",
        str(path),
        "--score-column",
        score_column,
        "--threshold",
        "0.5",
        "--bins",
        "10",
        "--out",
        str(out),
    )
    assert result.returncode == 2
    assert result.stderr.strip() == f"{code} row={row} column={column}"
    assert SENTINEL not in result.stdout
    assert SENTINEL not in result.stderr
    assert not out.exists()


def test_quoted_utf8_round_trip(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        "quoted.csv",
        "id,label,score,text\n"
        f'"a,b",1,"0.5","{SENTINEL}"\n'
        '"café",0,0.25,"更多"\n',
    )
    table = load_scores(path, score_column="score")
    assert table.ids == ("a,b", "café")
    assert table.labels.tolist() == [1, 0]
    assert table.scores.tolist() == pytest.approx([0.5, 0.25])
    assert SENTINEL not in repr(table.ids)
    assert SENTINEL not in repr(table.labels)
    assert SENTINEL not in repr(table.scores)


def test_quoted_newline_does_not_leak(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        "newline.csv",
        "id,label,score,text\n"
        f's1,1,0.5,"{SENTINEL}\nsecond line"\n'
        "s2,0,0.25,plain\n",
    )
    table = load_scores(path, score_column="score")
    assert table.ids == ("s1", "s2")
    assert table.labels.tolist() == [1, 0]
    assert SENTINEL not in repr(table.ids)
    assert "second line" not in repr(table.scores)


def test_valid_edges_and_named_score_column(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        "ok.csv",
        "id,label,score_new,text\n"
        "s1,1,0,ignore\n"
        "s2,0,1,ignore\n"
        "s3,1,-0,ignore\n"
        "s4,0,0.5,ignore\n",
    )
    table = load_scores(path, score_column="score_new")
    assert table.ids == ("s1", "s2", "s3", "s4")
    assert table.labels.tolist() == [1, 0, 1, 0]
    assert table.scores.tolist() == pytest.approx([0.0, 1.0, 0.0, 0.5])
