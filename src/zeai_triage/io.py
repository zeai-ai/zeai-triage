"""Load a score CSV.

Extra columns are ignored. Cell values are never copied into errors.
"""

from __future__ import annotations

import csv
import io
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class InputError(Exception):
    def __init__(self, code: str, row: int, column: str) -> None:
        self.code = code
        self.row = row
        self.column = column
        super().__init__(f"{code} row={row} column={column}")


@dataclass(frozen=True)
class ScoreTable:
    ids: tuple[str, ...]
    labels: np.ndarray
    scores: np.ndarray


def load_scores(
    path: Path,
    score_column: str,
    id_column: str = "id",
    label_column: str = "label",
) -> ScoreTable:
    try:
        data = path.read_bytes()
    except OSError:
        raise InputError("UNREADABLE", 0, "-") from None
    if data.strip() == b"":
        raise InputError("EMPTY_FILE", 0, "-")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise InputError("BAD_ENCODING", 0, "-") from None

    try:
        records = list(csv.reader(io.StringIO(text, newline="")))
    except csv.Error:
        raise InputError("BAD_CSV", 0, "-") from None

    header: list[str] | None = None
    header_row = 0
    data_rows: list[tuple[int, list[str]]] = []
    for record_number, record in enumerate(records, start=1):
        if record == [] or record == [""]:
            continue
        if header is None:
            header = record
            header_row = record_number
            continue
        data_rows.append((record_number, record))

    if header is None:
        raise InputError("EMPTY_FILE", 0, "-")

    indexes: dict[str, int] = {}
    for index, name in enumerate(header):
        indexes.setdefault(name, index)

    for name in (id_column, label_column, score_column):
        if name not in indexes:
            raise InputError("MISSING_COLUMN", header_row, name)

    if not data_rows:
        raise InputError("HEADER_ONLY", header_row, "-")

    id_index = indexes[id_column]
    label_index = indexes[label_column]
    score_index = indexes[score_column]
    ids: list[str] = []
    labels: list[int] = []
    scores: list[float] = []
    seen: set[str] = set()

    for row_number, record in data_rows:
        item_id = _field(record, id_index, id_column, row_number).strip()
        if item_id in seen:
            raise InputError("DUPLICATE_ID", row_number, id_column)
        label = _parse_label(
            _field(record, label_index, label_column, row_number),
            row_number,
            label_column,
        )
        score = _parse_score(
            _field(record, score_index, score_column, row_number),
            row_number,
            score_column,
        )
        seen.add(item_id)
        ids.append(item_id)
        labels.append(label)
        scores.append(score)

    return ScoreTable(
        ids=tuple(ids),
        labels=np.asarray(labels, dtype=np.int64),
        scores=np.asarray(scores, dtype=np.float64),
    )


def _field(record: list[str], index: int, column: str, row_number: int) -> str:
    if index >= len(record):
        raise InputError("MISSING_COLUMN", row_number, column)
    return record[index]


def _parse_label(raw: str, row_number: int, column: str) -> int:
    value = raw.strip()
    if value == "":
        raise InputError("EMPTY_LABEL", row_number, column)
    if value not in {"0", "1"}:
        raise InputError("BAD_LABEL", row_number, column)
    return int(value)


def _parse_score(raw: str, row_number: int, column: str) -> float:
    value_text = raw.strip()
    try:
        value = float(value_text)
    except ValueError:
        raise InputError("NON_NUMERIC", row_number, column) from None
    if math.isnan(value):
        raise InputError("NAN_SCORE", row_number, column)
    if math.isinf(value):
        raise InputError("INF_SCORE", row_number, column)
    if value < 0.0 or value > 1.0:
        raise InputError("SCORE_OUT_OF_RANGE", row_number, column)
    return value
