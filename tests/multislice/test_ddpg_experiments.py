import pytest


pytest.importorskip("torch")

from src.multislice.agent import DDPGAgent, DDPGConfig
from src.multislice.environment import EnvironmentConfig
from src.multislice.experiments import ExperimentConfig, run_ddpg_experiment
from src.multislice.traffic import TrafficConfig


def test_ddpg_evaluation_runs_each_fixed_seed_without_exploration():
    configuration = ExperimentConfig(
        environment=EnvironmentConfig(num_users=3, episode_steps=2),
        traffic=TrafficConfig(
            embb_packets_per_step=1,
            embb_burst_probability=0.0,
            mmtc_activity_probability=1.0,
        ),
        seeds=(7, 8),
    )
    agent = DDPGAgent(DDPGConfig(exploration_noise_std=0.0, hidden_dim=8))

    summaries = run_ddpg_experiment(agent, "ddpg", configuration)

    assert [summary.seed for summary in summaries] == [7, 8]
    assert all(summary.method == "ddpg" for summary in summaries)
