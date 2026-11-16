"""Command line for zeai-triage."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from zeai_triage.io import InputError, load_scores
from zeai_triage.metrics import confusion, reliability_bins


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="zeai-triage")
    sub = parser.add_subparsers(dest="command")

    evaluate = sub.add_parser(
        "evaluate",
        help="Evaluate one score column at one threshold",
    )
    evaluate.add_argument("--input", required=True)
    evaluate.add_argument("--score-column", required=True)
    evaluate.add_argument("--threshold", type=float, required=True)
    evaluate.add_argument("--bins", type=int, default=10)
    evaluate.add_argument("--out", required=True)
    evaluate.add_argument("--overwrite", action="store_true")
    evaluate.add_argument("--id-column", default="id")
    evaluate.add_argument("--label-column", default="label")

    sub.add_parser("select", help="Not implemented")
    sub.add_parser("run", help="Not implemented")
    return parser


def run(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command in {"select", "run"}:
        print(f"NOT_IMPLEMENTED row=0 column={args.command}", file=sys.stderr)
        return 1
    if args.command == "evaluate":
        return _evaluate(args)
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
    try:
        table = load_scores(
            Path(args.input),
            score_column=args.score_column,
            id_column=args.id_column,
            label_column=args.label_column,
        )
    except InputError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    out = Path(args.out)
    if out.exists() and not args.overwrite:
        print("OUTPUT_EXISTS row=0 column=-", file=sys.stderr)
        return 1
    if out.exists() and not out.is_dir():
        print("OUTPUT_EXISTS row=0 column=-", file=sys.stderr)
        return 1

    point = confusion(table.labels, table.scores, args.threshold)
    ece, bins = reliability_bins(table.labels, table.scores, args.bins)
    out.mkdir(parents=True, exist_ok=True)
    _write_summary(out / "summary.json", args, len(table.ids), point, ece)
    _write_thresholds(out / "thresholds.csv", args.threshold, point)
    _write_calibration(out / "calibration.csv", bins)
    return 0


def _package_version() -> str:
    try:
        return version("zeai-triage")
    except PackageNotFoundError:
        return "0.1.0"


def _write_summary(path: Path, args: argparse.Namespace, sample_count: int, point, ece: float) -> None:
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
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_thresholds(path: Path, threshold: float, point) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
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
        )
        # One supplied threshold, not a searched curve.
        writer.writerow(
            [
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
        )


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
