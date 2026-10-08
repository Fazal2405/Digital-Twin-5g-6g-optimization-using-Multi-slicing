"""Run fixed-seed static-baseline experiments and write a raw-results CSV."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.multislice.baselines import StaticSliceAllocator
from src.multislice.experiments import ExperimentConfig, run_experiment, write_results_csv


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 43, 44))
    parser.add_argument("--output", type=Path, default=Path("results/static_results.csv"))
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    configuration = ExperimentConfig(seeds=tuple(arguments.seeds))
    summaries = run_experiment(
        StaticSliceAllocator(), method="static_40_40_20", config=configuration
    )
    write_results_csv(summaries, arguments.output)
    print(f"Wrote {len(summaries) * 3} raw result rows to {arguments.output}")


if __name__ == "__main__":
    main()
