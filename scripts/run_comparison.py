"""Compare a trained DDPG policy with static allocation on identical seeds."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.multislice.agent import DDPGAgent
from src.multislice.baselines import StaticSliceAllocator
from src.multislice.environment import EnvironmentConfig
from src.multislice.experiments import (
    ExperimentConfig,
    run_ddpg_experiment,
    run_experiment,
    write_results_csv,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/ddpg.pt"))
    parser.add_argument("--seeds", type=int, nargs="+", default=(42, 43, 44))
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--sync-interval", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results/comparison_raw.csv"))
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if not arguments.checkpoint.is_file():
        raise FileNotFoundError(
            f"No DDPG checkpoint at {arguments.checkpoint}. "
            "Run scripts/train_ddpg.py first."
        )
    configuration = ExperimentConfig(
        environment=EnvironmentConfig(num_users=6, episode_steps=arguments.steps),
        seeds=tuple(arguments.seeds),
    )
    static_summaries = run_experiment(
        StaticSliceAllocator(), "static_40_40_20", configuration
    )
    ddpg_summaries = run_ddpg_experiment(
        DDPGAgent.load(arguments.checkpoint),
        "dt_ddpg_multislice",
        configuration,
        sync_interval_steps=arguments.sync_interval,
    )
    write_results_csv(static_summaries + ddpg_summaries, arguments.output)
    print(
        f"Wrote {len(arguments.seeds) * 2 * 3} raw result rows to {arguments.output}"
    )


if __name__ == "__main__":
    main()
