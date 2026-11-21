"""Command line for zeai-triage."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from zeai_triage.io import InputError, ScoreTable, load_scores
from zeai_triage.metrics import confusion, reliability_bins
from zeai_triage.thresholds import select_threshold, validate_selection


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="zeai-triage")
    sub = parser.add_subparsers(dest="command")

    evaluate = sub.add_parser(
        "evaluate",
        help="Evaluate one score column at one threshold",
    )
    _add_table_arguments(evaluate, threshold=True)

    # SPEC-OPEN: select has evaluate's table flags except --threshold, plus required
    # --cost-fp, --cost-fn, and --grid-step. There is no holdout on this command.
    select = sub.add_parser(
        "select",
        help="Select a threshold on one score column",
    )
    _add_table_arguments(select, threshold=False)
    select.add_argument("--cost-fp", type=float, required=True)
    select.add_argument("--cost-fn", type=float, required=True)
    select.add_argument("--grid-step", type=float, required=True)

    sub.add_parser("run", help="Not implemented")
    return parser


def _add_table_arguments(parser: argparse.ArgumentParser, *, threshold: bool) -> None:
    parser.add_argument("--input", required=True)
    parser.add_argument("--score-column", required=True)
    if threshold:
        parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--out", required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--label-column", default="label")


def run(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "run":
        print("NOT_IMPLEMENTED row=0 column=run", file=sys.stderr)
        return 1
    if args.command == "evaluate":
        return _evaluate(args)
    if args.command == "select":
        return _select(args)
    parser.print_help()
    return 0


def main() -> None:
    sys.exit(run())


def _evaluate(args: argparse.Namespace) -> int:
    if not math.isfinite(args.threshold):
        print("BAD_THRESHOLD row=0 column=threshold", file=sys.stderr)
        return 2
    if args.bins < 1:
        print("BAD_BINS row=0 column=bins", file=sys.stderr)
        return 2
    loaded = _load_table(args)
    if not isinstance(loaded, ScoreTable):
        return loaded

    out = Path(args.out)
    if _output_exists(out, args.overwrite):
        return 1

    point = confusion(loaded.labels, loaded.scores, args.threshold)
    ece, bins = reliability_bins(loaded.labels, loaded.scores, args.bins)
    out.mkdir(parents=True, exist_ok=True)
    _write_summary(out / "summary.json", args, len(loaded.ids), point, ece)
    _write_thresholds(out / "thresholds.csv", args.threshold, point)
    _write_calibration(out / "calibration.csv", bins)
    return 0


def _select(args: argparse.Namespace) -> int:
    # SPEC-OPEN: flag checks run before the CSV read, matching evaluate.
    # SPEC-OPEN: metrics are on the same rows used to choose the threshold.
    # SPEC-OPEN: thresholds.csv adds model, score_kind, split, cost after evaluate's columns.
    if args.bins < 1:
        print("BAD_BINS row=0 column=bins", file=sys.stderr)
        return 2
    try:
        validate_selection(args.cost_fp, args.cost_fn, args.grid_step)
    except InputError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    loaded = _load_table(args)
    if not isinstance(loaded, ScoreTable):
        return loaded
    out = Path(args.out)
    if _output_exists(out, args.overwrite):
        return 1
    try:
        choice = select_threshold(
            loaded.labels,
            loaded.scores,
            args.cost_fp,
            args.cost_fn,
            args.grid_step,
        )
    except InputError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    summary_args = argparse.Namespace(
        id_column=args.id_column,
        label_column=args.label_column,
        score_column=args.score_column,
        threshold=choice.threshold,
        bins=args.bins,
    )
    _ece, bins = reliability_bins(loaded.labels, loaded.scores, args.bins)
    out.mkdir(parents=True, exist_ok=True)
    _write_summary(
        out / "summary.json",
        summary_args,
        len(loaded.ids),
        choice.point,
        _ece,
        extra={
            "selected_thresholds": {"raw": choice.threshold},
            "error_cost": choice.cost,
        },
    )
    _write_thresholds(
        out / "thresholds.csv",
        choice.threshold,
        choice.point,
        extra=[
            ("model", "none"),
            ("score_kind", "raw"),
            ("split", "all"),
            ("cost", _cell(choice.cost)),
        ],
    )
    _write_calibration(out / "calibration.csv", bins)
    return 0


def _load_table(args: argparse.Namespace) -> ScoreTable | int:
    try:
        return load_scores(
            Path(args.input),
            score_column=args.score_column,
            id_column=args.id_column,
            label_column=args.label_column,
        )
    except InputError as exc:
        print(str(exc), file=sys.stderr)
        return 2


def _output_exists(out: Path, overwrite: bool) -> bool:
    if out.exists() and not overwrite:
        print("OUTPUT_EXISTS row=0 column=-", file=sys.stderr)
        return True
    if out.exists() and not out.is_dir():
        print("OUTPUT_EXISTS row=0 column=-", file=sys.stderr)
        return True
    return False


def _package_version() -> str:
    try:
        return version("zeai-triage")
    except PackageNotFoundError:
        return "0.1.0"


def _write_summary(
    path: Path,
    args: argparse.Namespace,
    sample_count: int,
    point,
    ece: float,
    extra: dict[str, object] | None = None,
) -> None:
    if not math.isfinite(ece):
        raise RuntimeError("non-finite metric")
    payload = {
        "schema_version": "1",
        "package_version": _package_version(),
        "parameters": {
            "id_column": args.id_column,
            "label_column": args.label_column,
            "score_column": args.score_column,
            "threshold": args.threshold,
            "bins": args.bins,
        },
        "sample_count": sample_count,
        "metrics": {
            "tp": point.tp,
            "fp": point.fp,
            "tn": point.tn,
            "fn": point.fn,
            "precision": point.precision,
            "recall": point.recall,
            "fpr": point.fpr,
            "fnr": point.fnr,
            "ece": ece,
        },
        "warnings": list(point.warnings),
    }
    # SPEC-OPEN: extra keys are omitted for evaluate, so its summary stays unchanged.
    if extra:
        payload.update(extra)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_thresholds(
    path: Path,
    threshold: float,
    point,
    extra: list[tuple[str, object]] | None = None,
) -> None:
    header = [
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
    row: list[object] = [
        _cell(threshold),
        point.tp,
        point.fp,
        point.tn,
        point.fn,
        _cell(point.precision),
        _cell(point.recall),
        _cell(point.fpr),
        _cell(point.fnr),
    ]
    # SPEC-OPEN: evaluate passes no extra columns. select/run append theirs.
    if extra:
        for name, value in extra:
            header.append(name)
            row.append(value)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerow(row)


def _write_calibration(path: Path, bins) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "bin_left",
                "bin_right",
                "n",
                "mean_score",
                "positive_rate",
                "ece_contribution",
            ]
        )
        for row in bins:
            writer.writerow(
                [
                    _cell(row.bin_left),
                    _cell(row.bin_right),
                    row.n,
                    _cell(row.mean_score),
                    _cell(row.positive_rate),
                    _cell(row.ece_contribution),
                ]
            )


def _cell(value: float | None) -> str:
    if value is None:
        return ""
    if not math.isfinite(value):
        raise RuntimeError("non-finite metric")
    return format(value, ".12g")
