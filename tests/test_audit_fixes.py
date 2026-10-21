"""Regression tests for the second baseline audit (docs/baseline_corrections.md, B5-B8)."""

import collections
import copy
from pathlib import Path

import numpy as np

from src.baselines import DiscreteAllocationCatalog
from src.baselines.runner import calibrate_catalog, summarize
from src.config import load_config
from src.environment import DirectNetworkEnvironment
from src.experiments.seeding import EVAL_SEED_BASE, evaluation_seeds, training_episode_seed

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "paper_config.yaml"


def _visited_states(config, catalog, seeds):
    env = DirectNetworkEnvironment(config)
    counts = collections.Counter()
    for seed in seeds:
        env.reset(seed)
        for _ in range(env.max_steps):
            counts[catalog.encode_network_state(env.snapshot)] += 1
            env.apply_allocation(env.physical.default_allocation())
    return counts


def test_training_scenarios_are_disjoint_across_seeds_and_from_evaluation():
    episodes = 1000
    blocks = {seed: {training_episode_seed(seed, e) for e in range(episodes)} for seed in (42, 43, 44)}
    assert not blocks[42] & blocks[43] and not blocks[42] & blocks[44] and not blocks[43] & blocks[44]
    held_out = set(evaluation_seeds(10))
    assert all(not block & held_out for block in blocks.values())
    assert evaluation_seeds(10)[0] == EVAL_SEED_BASE == 10042   # held-out scenarios unchanged


def test_original_seed_scheme_overlapped_almost_completely():
    """Documents the bug: seed + episode made seeds 42 and 43 share 999 of 1000 scenarios."""
    legacy = {seed: set(range(seed, seed + 1000)) for seed in (42, 43)}
    assert len(legacy[42] & legacy[43]) == 999


def test_legacy_q_state_bins_collapse_to_one_state():
    config = load_config(CONFIG)
    catalog = DiscreteAllocationCatalog(DirectNetworkEnvironment(config).physical)
    counts = _visited_states(config, catalog, evaluation_seeds(5))
    assert counts.most_common(1)[0][1] / sum(counts.values()) > 0.95


def test_calibrated_q_state_bins_use_many_states_without_evaluation_scenarios():
    config = load_config(CONFIG)
    catalog = DiscreteAllocationCatalog(DirectNetworkEnvironment(config).physical)
    calibrate_catalog(config, catalog, [training_episode_seed(42, e) for e in range(20)])
    counts = _visited_states(config, catalog, evaluation_seeds(5))
    assert len(counts) >= 15
    assert counts.most_common(1)[0][1] / sum(counts.values()) < 0.2
    for name, (low, high) in catalog.edges.items():
        assert low < high, name


def test_legacy_switch_keeps_original_q_state_bins():
    config = load_config(CONFIG)
    legacy = copy.deepcopy(config)
    legacy["compatibility"]["legacy_q_state_bins"] = True
    catalog = DiscreteAllocationCatalog(DirectNetworkEnvironment(legacy).physical)
    calibrate_catalog(legacy, catalog, [training_episode_seed(42, 0)])
    assert catalog.edges == DiscreteAllocationCatalog.LEGACY_EDGES


def test_jitter_excludes_the_reset_observation():
    """Step 1's jitter is measured against the reset snapshot's default allocation."""
    config = load_config(CONFIG)
    env = DirectNetworkEnvironment(config)
    env.reset(EVAL_SEED_BASE)
    rng = np.random.default_rng(0)
    while True:
        _, _, done, _ = env.step(rng.uniform(-1.0, 1.0, env.action_dim))
        if done:
            break
    expected = np.mean([row["actual_jitter_s"] for row in env.history[1:]])
    assert np.isclose(summarize(env.history)["jitter_s"], expected)
    assert len(env.history) == config["training"]["steps_per_episode"]
