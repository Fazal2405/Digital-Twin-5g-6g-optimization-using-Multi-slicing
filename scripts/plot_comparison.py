"""Render a compact delivery-ratio comparison plot from the summary CSV."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/multislice-matplotlib")

import matplotlib.pyplot as plt


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/comparison_summary.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/delivery_ratio_comparison.png"))
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    rows = []
    with arguments.input.open(encoding="utf-8", newline="") as input_file:
        rows = list(csv.DictReader(input_file))
    methods = sorted({row["method"] for row in rows})
    slices = ["eMBB", "URLLC", "mMTC"]
    width = 0.8 / max(len(methods), 1)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    for index, method in enumerate(methods):
        values = []
        for slice_name in slices:
            match = next(
                row for row in rows
                if row["method"] == method and row["scope"] == slice_name
            )
            values.append(float(match["delivery_ratio"]))
        positions = [position + index * width for position in range(len(slices))]
        axis.bar(positions, values, width=width, label=method)

    axis.set_xticks(
        [position + width * (len(methods) - 1) / 2 for position in range(len(slices))],
        slices,
    )
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("Packet delivery ratio")
    axis.set_title("Multi-slice delivery ratio on identical test seeds")
    axis.legend()
    figure.tight_layout()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(arguments.output, dpi=160)
    print(f"Wrote plot to {arguments.output}")


if __name__ == "__main__":
    main()
