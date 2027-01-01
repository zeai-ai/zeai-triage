"""Command line for zeai-triage."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from zeai_triage.calibration import (
    ThreeWaySplit,
    apply_isotonic,
    fit_isotonic,
    parse_split,
    raw_cutoff_for_calibrated,
    stratified_split,
)
from zeai_triage.io import InputError, ScoreTable, load_scores
from zeai_triage.metrics import OperatingPoint, confusion, reliability_bins
from zeai_triage.reporting import (
    DEFAULT_STABILITY_SEEDS,
    RAW_EQUIVALENT_DERIVATION,
    choice_payload,
    degenerate_warnings,
    measure_seed_stability,
    score_tie_warnings,
    small_split_warnings,
    stability_payload,
    stability_warnings,
    tie_warnings,
)
from zeai_triage.thresholds import (
    ThresholdChoice,
    select_threshold,
    threshold_grid,
    validate_selection,
)

IN_SAMPLE_METRICS = (
    "Metrics are in-sample: the threshold was selected and evaluated on the same data; "
    "expect optimistic estimates."
)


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

    # SPEC-OPEN: --split defaults to 0.4,0.3,0.3. --seed and --method are required.
    # SPEC-OPEN: --method must be isotonic.
    run_command = sub.add_parser(
        "run",
        help="Fit, select, and evaluate on a seeded split",
    )
    _add_table_arguments(run_command, threshold=False)
    run_command.add_argument("--split", default="0.4,0.3,0.3")
    run_command.add_argument("--seed", type=int, required=True)
    run_command.add_argument("--method", required=True)
    run_command.add_argument("--cost-fp", type=float, required=True)
    run_command.add_argument("--cost-fn", type=float, required=True)
    run_command.add_argument("--grid-step", type=float, required=True)
    run_command.add_argument(
        "--stability-seeds",
        type=int,
        default=DEFAULT_STABILITY_SEEDS,
        help=(
            "Number of seeded splits used to check threshold stability "
            f"(default {DEFAULT_STABILITY_SEEDS}; 0 disables the check)"
        ),
    )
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
    if args.command == "evaluate":
        return _evaluate(args)
    if args.command == "select":
        return _select(args)
    if args.command == "run":
        return _run(args)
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
    _write_summary(
        out / "summary.json",
        args,
        len(loaded.ids),
        point,
        ece,
        extra={
            "metrics_score_kind": "raw",
            "metrics_split": "all",
            "metrics_note": (
                "Top-level metrics use raw scores on all input rows at "
                "parameters.threshold."
            ),
        },
    )
    _write_thresholds(out / "thresholds.csv", args.threshold, point)
    _write_calibration(out / "calibration.csv", bins)
    _report_wrote(args.out)
    return 0


def _select(args: argparse.Namespace) -> int:
    # SPEC-OPEN: flag checks run before the CSV read, matching evaluate.
    # SPEC-OPEN: metrics are on the same rows used to choose the threshold.
    # SPEC-OPEN: thresholds.csv adds model, score_kind, split, cost after evaluate's columns.
    # SPEC-OPEN: those cells are none, raw, all, and the error cost. Summary also adds
    # selected_thresholds.raw and error_cost. parameters.threshold is that choice.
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
    extra_warnings = [
        *degenerate_warnings("raw", choice.threshold, choice.point, "all"),
        *tie_warnings("raw", choice),
        *score_tie_warnings("raw", loaded.scores, choice.threshold, "all"),
    ]
    reported = replace(
        choice.point,
        warnings=(*choice.point.warnings, *extra_warnings, IN_SAMPLE_METRICS),
    )
    out.mkdir(parents=True, exist_ok=True)
    _write_summary(
        out / "summary.json",
        summary_args,
        len(loaded.ids),
        reported,
        _ece,
        extra={
            "metrics_score_kind": "raw",
            "metrics_split": "all",
            "metrics_note": (
                "Top-level metrics use raw scores on all input rows at the "
                "selected raw threshold. They are in-sample."
            ),
            "selected_thresholds": {"raw": choice.threshold},
            "error_cost": choice.cost,
            "selection": {
                "raw": choice_payload(choice, loaded.scores, "all"),
            },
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
    _report_wrote(args.out, extra_warnings)
    return 0


def _run(args: argparse.Namespace) -> int:
    # SPEC-OPEN: summary metrics are the calibrated test point. parameters.threshold
    # is the calibrated threshold. calibration.csv bins calibrated test scores.
    # thresholds.csv has two test-split rows (raw, then calibrated). cost is the
    # select-split objective. The test curve is not written and is not used to re-select.
    if args.bins < 1:
        print("BAD_BINS row=0 column=bins", file=sys.stderr)
        return 2
    if args.method != "isotonic":
        print("BAD_METHOD row=0 column=method", file=sys.stderr)
        return 2
    if args.stability_seeds < 0:
        print("BAD_SEED row=0 column=stability-seeds", file=sys.stderr)
        return 2
    try:
        fractions = parse_split(args.split)
        validate_selection(args.cost_fp, args.cost_fn, args.grid_step)
        _require_seed(args.seed)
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
        parts = stratified_split(
            loaded.ids,
            loaded.labels,
            loaded.scores,
            fractions,
            args.seed,
        )
        held = fit_select_evaluate(
            parts,
            cost_fp=args.cost_fp,
            cost_fn=args.cost_fn,
            grid_step=args.grid_step,
            bins=args.bins,
        )
        stability = None
        if args.stability_seeds:
            stability = measure_seed_stability(
                loaded.ids,
                loaded.labels,
                loaded.scores,
                fractions,
                args.seed,
                args.cost_fp,
                args.cost_fn,
                args.grid_step,
                args.stability_seeds,
            )
    except InputError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    summary_args = argparse.Namespace(
        id_column=args.id_column,
        label_column=args.label_column,
        score_column=args.score_column,
        threshold=held.calibrated.threshold,
        bins=args.bins,
        threshold_score_kind="calibrated",
        threshold_split="select",
    )
    fit_ids = set(parts.fit.ids)
    select_ids = set(parts.select.ids)
    test_ids = set(parts.test.ids)
    splits_disjoint = (
        fit_ids.isdisjoint(select_ids)
        and fit_ids.isdisjoint(test_ids)
        and select_ids.isdisjoint(test_ids)
    )
    extra_warnings = _run_warnings(held, parts, stability)
    reported = replace(
        held.test_calibrated,
        warnings=(*held.test_calibrated.warnings, *extra_warnings),
    )
    sentinel = threshold_grid(args.grid_step)[-1]
    raw_equivalent = held.raw_equivalent
    deploy = {
        "apply_to": "raw model scores",
        "decision_rule": "flag a row when its raw score is greater than or equal to the threshold",
        "note": (
            "Users deploy on raw model scores. Lead with these raw cutoffs. "
            "The calibrated threshold is not itself a raw-score cutoff."
        ),
        "raw_selection": {
            "score_kind": "raw",
            "threshold": held.raw.threshold,
            "selected_on": "select",
            "select_cost": held.raw.cost,
            "test_metrics": _metrics_payload(held.test_raw, held.raw_ece),
            "test_metrics_score_kind": "raw",
            "test_metrics_split": "test",
        },
        "calibrated_selection": {
            "score_kind": "calibrated",
            "calibrated_threshold": held.calibrated.threshold,
            "raw_threshold": None if raw_equivalent > 1.0 else raw_equivalent,
            "raw_threshold_or_sentinel": raw_equivalent,
            "flags_nothing": raw_equivalent > 1.0 or raw_equivalent >= sentinel,
            "selected_on": "select",
            "select_cost": held.calibrated.cost,
            "raw_threshold_derivation": RAW_EQUIVALENT_DERIVATION,
            "test_metrics_raw_equivalent": _metrics_payload(
                held.test_raw_equivalent,
                held.raw_ece,
            ),
            "test_metrics_calibrated": _metrics_payload(
                held.test_calibrated,
                held.ece,
            ),
            "test_metrics_split": "test",
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    extra = {
        "metrics_score_kind": "calibrated",
        "metrics_split": "test",
        "metrics_note": (
            "Top-level metrics and parameters.threshold are the calibrated "
            "result on the test split. They are not the raw-score cutoff a "
            "user deploys. See deploy for the raw thresholds and raw-space "
            "test metrics."
        ),
        "seed": args.seed,
        "split_counts": {
            "fit": len(parts.fit.ids),
            "select": len(parts.select.ids),
            "test": len(parts.test.ids),
        },
        "splits_disjoint": splits_disjoint,
        "selected_thresholds": {
            "raw": held.raw.threshold,
            "calibrated": held.calibrated.threshold,
            "calibrated_raw_equivalent": None if raw_equivalent > 1.0 else raw_equivalent,
        },
        "selection": {
            "raw": choice_payload(held.raw, parts.select.scores, "select"),
            "calibrated": choice_payload(
                held.calibrated,
                held.calibrated_select_scores,
                "select",
            ),
        },
        "test_metrics": {
            "raw": _metrics_payload(held.test_raw, held.raw_ece),
            "calibrated": _metrics_payload(held.test_calibrated, held.ece),
            "raw_equivalent_of_calibrated": _metrics_payload(
                held.test_raw_equivalent,
                held.raw_ece,
            ),
        },
    }
    if stability is not None:
        extra["seed_stability"] = stability_payload(stability)
    _write_summary(
        out / "summary.json",
        summary_args,
        len(loaded.ids),
        reported,
        held.ece,
        lead={"deploy": deploy},
        extra=extra,
    )
    _write_thresholds(
        out / "thresholds.csv",
        held.raw.threshold,
        held.test_raw,
        extra=_run_extra("none", "raw", held.raw.cost, held.raw.threshold),
        more_rows=[
            (
                held.calibrated.threshold,
                held.test_calibrated,
                _run_extra(
                    "isotonic",
                    "calibrated",
                    held.calibrated.cost,
                    None if raw_equivalent > 1.0 else raw_equivalent,
                ),
            ),
            (
                raw_equivalent,
                held.test_raw_equivalent,
                _run_extra(
                    "isotonic",
                    "raw_equivalent",
                    held.calibrated.cost,
                    None if raw_equivalent > 1.0 else raw_equivalent,
                ),
            ),
        ],
    )
    _write_calibration(out / "calibration.csv", held.bins)
    _report_wrote(args.out, extra_warnings)
    return 0


@dataclass(frozen=True)
class HeldOutRun:
    model: object
    raw: ThresholdChoice
    calibrated: ThresholdChoice
    test_raw: OperatingPoint
    test_calibrated: OperatingPoint
    test_raw_equivalent: OperatingPoint
    raw_ece: float
    ece: float
    bins: tuple
    raw_equivalent: float
    calibrated_select_scores: object


def fit_select_evaluate(
    parts: ThreeWaySplit,
    cost_fp: float,
    cost_fn: float,
    grid_step: float,
    bins: int,
) -> HeldOutRun:
    """Fit on fit, choose thresholds on select, score the test split."""
    model = fit_isotonic(parts.fit.scores, parts.fit.labels)
    raw = select_threshold(
        parts.select.labels,
        parts.select.scores,
        cost_fp,
        cost_fn,
        grid_step,
    )
    calibrated_select = apply_isotonic(model, parts.select.scores)
    calibrated = select_threshold(
        parts.select.labels,
        calibrated_select,
        cost_fp,
        cost_fn,
        grid_step,
    )
    sentinel = threshold_grid(grid_step)[-1]
    raw_equivalent = raw_cutoff_for_calibrated(
        model,
        calibrated.threshold,
        sentinel,
    )
    test_calibrated_scores = apply_isotonic(model, parts.test.scores)
    raw_ece, _raw_bins = reliability_bins(parts.test.labels, parts.test.scores, bins)
    calibrated_ece, calibrated_bins = reliability_bins(
        parts.test.labels,
        test_calibrated_scores,
        bins,
    )
    return HeldOutRun(
        model=model,
        raw=raw,
        calibrated=calibrated,
        test_raw=confusion(parts.test.labels, parts.test.scores, raw.threshold),
        test_calibrated=confusion(
            parts.test.labels,
            test_calibrated_scores,
            calibrated.threshold,
        ),
        test_raw_equivalent=confusion(
            parts.test.labels,
            parts.test.scores,
            raw_equivalent,
        ),
        raw_ece=raw_ece,
        ece=calibrated_ece,
        bins=calibrated_bins,
        raw_equivalent=raw_equivalent,
        calibrated_select_scores=calibrated_select,
    )


def _run_warnings(held: HeldOutRun, parts: ThreeWaySplit, stability) -> list[str]:
    warnings = [
        *degenerate_warnings("raw", held.raw.threshold, held.raw.point, "select"),
        *degenerate_warnings(
            "calibrated",
            held.calibrated.threshold,
            held.calibrated.point,
            "select",
        ),
        *tie_warnings("raw", held.raw),
        *tie_warnings("calibrated", held.calibrated),
        *score_tie_warnings(
            "raw",
            parts.select.scores,
            held.raw.threshold,
            "select",
        ),
        *score_tie_warnings(
            "calibrated",
            held.calibrated_select_scores,
            held.calibrated.threshold,
            "select",
        ),
        *small_split_warnings(parts.test.labels),
    ]
    if held.raw_equivalent <= 1.0:
        warnings.append(
            "Calibrated threshold "
            f"{held.calibrated.threshold:.12g} maps to raw-score cutoff "
            f"{held.raw_equivalent:.12g}. Flag raw scores at or above that "
            "cutoff. See deploy.calibrated_selection.raw_threshold_derivation."
        )
    else:
        warnings.append(
            "Calibrated threshold "
            f"{held.calibrated.threshold:.12g} maps to flag-nothing on raw "
            "scores: no raw score in [0, 1] reaches that calibrated value."
        )
    if held.test_raw.warnings:
        warnings.extend(f"raw test: {item}" for item in held.test_raw.warnings)
    if stability is not None:
        warnings.extend(stability_warnings(stability))
    # Keep order stable and drop exact duplicates.
    unique: list[str] = []
    for item in warnings:
        if item not in unique:
            unique.append(item)
    return unique


def _run_extra(
    model: str,
    score_kind: str,
    cost: float,
    raw_equivalent: float | None,
) -> list[tuple[str, object]]:
    return [
        ("model", model),
        ("score_kind", score_kind),
        ("split", "test"),
        ("cost", _cell(cost)),
        ("cost_split", "select"),
        ("raw_equivalent", _cell(raw_equivalent) if raw_equivalent is not None else ""),
    ]


def _metrics_payload(point: OperatingPoint, ece: float) -> dict[str, object]:
    return {
        "tp": point.tp,
        "fp": point.fp,
        "tn": point.tn,
        "fn": point.fn,
        "precision": point.precision,
        "recall": point.recall,
        "fpr": point.fpr,
        "fnr": point.fnr,
        "ece": ece,
        "warnings": list(point.warnings),
    }


def _require_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise InputError("BAD_SEED", 0, "seed")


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
        return "0.1.1"


def _write_summary(
    path: Path,
    args: argparse.Namespace,
    sample_count: int,
    point,
    ece: float,
    extra: dict[str, object] | None = None,
    lead: dict[str, object] | None = None,
) -> None:
    if not math.isfinite(ece):
        raise RuntimeError("non-finite metric")
    parameters = {
        "id_column": args.id_column,
        "label_column": args.label_column,
        "score_column": args.score_column,
        "threshold": args.threshold,
        "bins": args.bins,
    }
    if getattr(args, "threshold_score_kind", None):
        parameters["threshold_score_kind"] = args.threshold_score_kind
        parameters["threshold_split"] = args.threshold_split
    payload: dict[str, object] = {
        "schema_version": "1",
        "package_version": _package_version(),
    }
    if lead:
        payload.update(lead)
    payload.update(
        {
            "parameters": parameters,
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
    )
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
    more_rows: list[tuple[float, OperatingPoint, list[tuple[str, object]]]] | None = None,
) -> None:
    entries = [(threshold, point, extra)]
    if more_rows:
        entries.extend(more_rows)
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
    # SPEC-OPEN: evaluate passes no extra columns. select/run append theirs.
    if extra:
        header.extend(name for name, _value in extra)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for item_threshold, item_point, item_extra in entries:
            writer.writerow(_threshold_row(item_threshold, item_point, item_extra))


def _threshold_row(threshold: float, point, extra: list[tuple[str, object]] | None) -> list[object]:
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
    if extra:
        row.extend(value for _name, value in extra)
    return row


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


def _report_wrote(out: str, warnings: tuple[str, ...] | list[str] = ()) -> None:
    # SPEC-OPEN: success stdout is exactly "Wrote {out}" and the path is the --out argument.
    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    print(f"Wrote {out}")


def _cell(value: float | None) -> str:
    if value is None:
        return ""
    if not math.isfinite(value):
        raise RuntimeError("non-finite metric")
    return format(value, ".12g")
