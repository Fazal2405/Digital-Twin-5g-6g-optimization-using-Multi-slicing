from src.multislice.baselines import StaticSliceAllocator
from src.multislice.environment import EnvironmentConfig
from src.multislice.experiments import (
    ExperimentConfig,
    run_experiment,
    write_results_csv,
)
from src.multislice.slices import SliceType
from src.multislice.traffic import TrafficConfig


def _config():
    return ExperimentConfig(
        environment=EnvironmentConfig(num_users=3, episode_steps=3),
        traffic=TrafficConfig(
            embb_packets_per_step=1,
            embb_burst_probability=0.0,
            mmtc_activity_probability=1.0,
        ),
        seeds=(7, 8),
    )


def test_experiment_runs_every_seed_and_preserves_slice_results():
    summaries = run_experiment(StaticSliceAllocator(), "static", _config())

    assert [summary.seed for summary in summaries] == [7, 8]
    assert all(set(summary.slice_summaries) == set(SliceType) for summary in summaries)
    assert all(
        summary.slice_summaries[SliceType.URLLC].reliability == 1.0
        for summary in summaries
    )


def test_experiment_csv_preserves_one_row_for_each_seed_and_slice(tmp_path):
    summaries = run_experiment(StaticSliceAllocator(), "static", _config())
    output_path = tmp_path / "results" / "comparison.csv"

    write_results_csv(summaries, output_path)

    rows = output_path.read_text(encoding="utf-8").splitlines()
    assert output_path.exists()
    assert len(rows) == 1 + 2 * len(SliceType)
    assert rows[0].startswith("method,seed,scope,")
