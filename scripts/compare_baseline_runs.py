"""Compare the single-slice result sets and check training convergence.

  results/comparison/            original code (pre-correction)
  results/comparison_corrected/  after B1-B5 (docs/baseline_corrections.md)
  results/comparison_audited/    after the second audit, B6-B9

Writes results/comparison_audited/run_comparison.md. Convergence uses the
paper's criterion: the mean training reward of the last 100 episodes is within
1% of the mean of the 100 episodes before it.

  python scripts/compare_baseline_runs.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "original": ROOT / "results/comparison/summary.csv",
    "after B1-B5": ROOT / "results/comparison_corrected/summary.csv",
    "after audit (B1-B9)": ROOT / "results/comparison_audited/summary.csv",
}
METRICS = (("average_latency_s", "Latency (ms)", 1e3), ("throughput_mbps", "Throughput (Mb/s)", 1.0),
           ("resource_utilization", "Utilization (%)", 100.0), ("jitter_s", "Jitter (ms)", 1e3))


def load(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as stream:
        return {row["method"]: row for row in csv.DictReader(stream)}


def cell(row: dict | None, field: str, scale: float) -> str:
    if row is None or f"{field}_mean" not in row:
        return "-"
    mean, std = float(row[f"{field}_mean"]) * scale, float(row[f"{field}_std"]) * scale
    return f"{mean:.2f} ± {std:.2f}"


def convergence(curve: list[dict]) -> tuple[float, float, bool]:
    rewards = np.array([point["reward"] for point in curve])
    last, previous = rewards[-100:].mean(), rewards[-200:-100].mean()
    change = abs(last - previous) / abs(previous)
    return float(last), float(change), bool(change <= 0.01)


def main() -> None:
    runs = {name: load(path) for name, path in RUNS.items()}
    methods = list(dict.fromkeys(m for rows in runs.values() for m in rows))
    lines = ["# Single-slice result sets compared", "",
             "Mean ± std. The original run's std is over 10 evaluation episodes of one trained model;",
             "the later runs' std for learned methods is over 3 training seeds (fixed policies: over",
             "evaluation episodes). Original throughput/utilization used the pre-B3 definitions",
             "(achievable rate, allocated bandwidth), so those columns are not comparable.", ""]
    for field, label, scale in METRICS:
        lines += [f"## {label}", "", "| Method | " + " | ".join(runs) + " |", "|---|" + "---:|" * len(runs)]
        lines += [f"| {m} | " + " | ".join(cell(rows.get(m), field, scale) for rows in runs.values()) + " |" for m in methods]
        lines.append("")
    audited = ROOT / "results/comparison_audited/summary.json"
    if audited.exists():
        curves = json.loads(audited.read_text(encoding="utf-8")).get("training_curves", {})
        lines += ["## Training convergence (paper criterion: last-100 mean reward within 1% of previous 100)", "",
                  "| Method | seed | last-100 mean reward | change | converged | last-100 training latency (ms) |",
                  "|---|---:|---:|---:|---|---:|"]
        for method, per_seed in curves.items():
            for seed, curve in per_seed.items():
                last, change, ok = convergence(curve)
                latency = np.mean([p["latency_s"] for p in curve[-100:]]) * 1e3
                lines.append(f"| {method} | {seed} | {last:.1f} | {change * 100:.2f}% | {'yes' if ok else 'no'} | {latency:.1f} |")
        lines.append("")
    output = ROOT / "results/comparison_audited/run_comparison.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
