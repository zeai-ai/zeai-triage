"""Command line for zeai-triage."""

from __future__ import annotations

import argparse
import sys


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
    if args.command in {"select", "run", "evaluate"}:
        print(f"NOT_IMPLEMENTED row=0 column={args.command}", file=sys.stderr)
        return 1
    parser.print_help()
    return 0


def main() -> None:
    sys.exit(run())
