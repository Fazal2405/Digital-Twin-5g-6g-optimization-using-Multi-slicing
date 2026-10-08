"""Create a method-and-slice mean summary table from raw experiment results."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


METRICS = (
    "delivery_ratio",
    "mean_latency_ms",
    "deadline_violation_rate",
    "reliability",
    "final_queue_packets",
    "mean_fairness",
    "mean_bandwidth_utilization",
    "mean_power_utilization",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/comparison_raw.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/comparison_summary.csv"))
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    with arguments.input.open(encoding="utf-8", newline="") as input_file:
        for row in csv.DictReader(input_file):
            grouped[(row["method"], row["scope"])].append(row)

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(
            output_file, fieldnames=("method", "scope", "num_seeds", *METRICS)
        )
        writer.writeheader()
        for (method, scope), rows in sorted(grouped.items()):
            summary = {"method": method, "scope": scope, "num_seeds": len(rows)}
            for metric in METRICS:
                values = [float(row[metric]) for row in rows if row[metric] != ""]
                summary[metric] = sum(values) / len(values) if values else ""
            writer.writerow(summary)
    print(f"Wrote {len(grouped)} summary rows to {arguments.output}")


if __name__ == "__main__":
    main()
