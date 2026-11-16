"""Write synthetic CSV fixtures. No downloads."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def format_unit(value: float) -> str:
    return format(float(value), ".10f")


def build_main(seed: int) -> tuple[list[str], list[list[object]]]:
    rng = np.random.default_rng(seed)
    # Draw p, then labels. Nothing else may consume this generator.
    probabilities = rng.uniform(0.05, 0.95, size=1000)
    labels = rng.binomial(1, probabilities)
    squared = probabilities * probabilities
    rows: list[list[object]] = []
    for index in range(1000):
        rows.append(
            [
                f"s{index:04d}",
                int(labels[index]),
                format_unit(float(probabilities[index])),
                format_unit(float(squared[index])),
            ]
        )
    return ["id", "label", "score_perspective", "score_new"], rows


def build_perfect() -> tuple[list[str], list[list[object]]]:
    groups = ((0.1, 1), (0.3, 3), (0.7, 7), (0.9, 9))
    rows: list[list[object]] = []
    index = 0
    for score, positive_count in groups:
        for offset in range(10):
            label = 1 if offset < positive_count else 0
            rows.append([f"p{index:04d}", label, format(score, ".1f")])
            index += 1
    return ["id", "label", "score"], rows


def build_separable() -> tuple[list[str], list[list[object]]]:
    pairs = ((0.1, 0), (0.2, 0), (0.8, 1), (0.9, 1))
    rows = [
        [f"e{index:04d}", label, format(score, ".1f")]
        for index, (score, label) in enumerate(pairs)
    ]
    return ["id", "label", "score"], rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    main_header, main_rows = build_main(args.seed)
    perfect_header, perfect_rows = build_perfect()
    separable_header, separable_rows = build_separable()
    write_csv(args.out / "main.csv", main_header, main_rows)
    write_csv(args.out / "perfect.csv", perfect_header, perfect_rows)
    write_csv(args.out / "separable.csv", separable_header, separable_rows)


if __name__ == "__main__":
    main()
