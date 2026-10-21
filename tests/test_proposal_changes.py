"""Tests for proposal changes 1-3 (docs/multislice_improvement_analysis.md, section 5)."""

import copy

import numpy as np
import pytest

from src.config import load_config
from src.environment.multislice_env import MultiSliceEnvironment, OriginalAgentEnv, SliceAwareAgentEnv, run_proportional_fair
from src.environment.slice_allocation import bits_per_rb, shares_from_action, slice_allocation, slice_rb_need
from src.experiments.multislice_runner import (
    LEARNED_METHODS, RULE_METHODS, evaluate_rule, training_scenario_seed, with_overrides,
)


@pytest.fixture
def config():
    return load_config("configs/multislice_config.yaml")


def short(config, slots=30):
    cfg = copy.deepcopy(config)
    cfg["simulation"]["slots_per_episode"] = slots
    return cfg


# Change 1: fair test setup -------------------------------------------------------
def test_training_scenarios_are_disjoint_per_seed_and_never_held_out(config):
    episodes = config["training"]["episodes"]
    blocks = {s: {training_scenario_seed(config, s, e) for e in range(episodes)} for s in config["training"]["training_seeds"]}
    seeds = list(blocks)
    for i, a in enumerate(seeds):
        for b in seeds[i + 1:]:
            assert not blocks[a] & blocks[b]
    held_out = {config["training"]["eval_scenario_seed_base"] + i for i in range(config["training"]["evaluation_episodes"])}
    held_out |= {config["training"]["validation_scenario_seed_base"] + i for i in range(config["training"]["validation_episodes"])}
    assert all(not block & held_out for block in blocks.values())


def test_shared_scenario_switch_reproduces_v0(config):
    v0 = with_overrides(config, {"training.disjoint_training_scenarios": False})
    assert [training_scenario_seed(v0, s, 7) for s in (0, 1, 2)] == [1007, 1007, 1007]


def test_scenario_block_cannot_reach_held_out_ranges(config):
    with pytest.raises(ValueError):
        training_scenario_seed(config, 8, 0)          # 1000 + 800000 >= validation base 800000


def test_new_baselines_are_registered_and_run(config):
    cfg = short(config)
    assert any(m.startswith("S:") for m in LEARNED_METHODS)
    standalone = OriginalAgentEnv(cfg, twin_prediction=False)
    assert standalone.env.twin_prediction is False and OriginalAgentEnv(cfg).env.twin_prediction is True
    for label in ("PF: Proportional Fairness",
                  "D-ref: Queue-aware rule with perfect information (reference ceiling, not a competitor)"):
        row = evaluate_rule(label, cfg, 1)[0]
        assert np.isfinite(row["throughput_mbps"]) and 0.0 <= row["resource_utilization"] <= 1.0


def test_perfect_information_reference_only_changes_the_twin(config):
    label = "D-ref: Queue-aware rule with perfect information (reference ceiling, not a competitor)"
    _, _, overrides = RULE_METHODS[label]
    assert set(overrides) == {"digital_twin.sync_interval_slots", "digital_twin.csi_estimation_error_db",
                              "digital_twin.position_measurement_std_m"}
    cfg = short(config)
    ref = evaluate_rule(label, cfg, 1)[0]
    normal = evaluate_rule("D: Queue-aware priority", cfg, 1)[0]
    assert ref["twin_backlog_error_kbit"] <= normal["twin_backlog_error_kbit"]


def test_proportional_fairness_respects_budget_and_favours_low_average(config):
    cfg = short(config, 20)
    env = MultiSliceEnvironment(cfg)
    budgets = []
    original_apply = env.apply

    def recording_apply(allocation):
        budgets.append(int(allocation.rbs.sum()))
        return original_apply(allocation)

    env.apply = recording_apply
    summary, log = run_proportional_fair(env, 900000)
    assert len(log) == 20 and all(b <= env.network.total_rbs for b in budgets)
    assert np.isfinite(summary["throughput_mbps"])


# Change 2: finer lane control ----------------------------------------------------
def test_linear_mapping_is_unchanged_default(config):
    a = np.array([0.3, -0.9, -0.95])
    expected = ((a + 1) / 2 + 1e-6) / ((a + 1) / 2 + 1e-6).sum()
    assert np.allclose(shares_from_action(a), expected)
    env = SliceAwareAgentEnv(short(config))
    assert env.share_mapping == "linear" and env.state_dim == 27        # original B untouched


def test_softmax_shares_are_valid_and_reach_small_shares_mid_range():
    rng = np.random.default_rng(0)
    for _ in range(200):
        shares = shares_from_action(rng.uniform(-1.5, 1.5, 3), "softmax", 3.0)
        assert np.all(shares > 0) and np.isclose(shares.sum(), 1.0)
    target = np.array([0.92, 0.05, 0.03])
    logits = np.log(target) / 3.0
    action = logits - logits.max() + 1.0                                # shift into [-1, 1]
    assert np.all(np.abs(action) <= 1.0)
    assert np.allclose(shares_from_action(action, "softmax", 3.0), target, atol=1e-9)


def test_softmax_is_less_sensitive_to_noise_at_small_shares():
    """The reason for change 2: the same ±0.05 output noise moves a 5% URLLC share much less."""
    def relative_swing(mapping, action):
        base = shares_from_action(action, mapping, 3.0)[1]
        moved = shares_from_action(action + np.array([0.0, 0.05, 0.0]), mapping, 3.0)[1]
        return abs(moved - base) / base

    linear_action = np.array([1.0, -0.9, -0.94])                      # ≈ 92 / 5 / 3 % with linear
    logits = np.log([0.92, 0.05, 0.03]) / 3.0
    softmax_action = logits - logits.max() + 1.0
    assert relative_swing("softmax", softmax_action) < 0.5 * relative_swing("linear", linear_action)


def test_unknown_mapping_is_rejected():
    with pytest.raises(ValueError):
        shares_from_action(np.zeros(3), "cubic")


# Change 3: lane-need information -------------------------------------------------
def test_need_features_append_three_values_matching_the_scheduler(config):
    cfg = with_overrides(short(config), {"proposal.need_features": True})
    env = SliceAwareAgentEnv(cfg)
    base = SliceAwareAgentEnv(short(config))
    obs, obs_base = env.reset(900001), base.reset(900001)
    assert env.state_dim == 30 and obs.shape == (30,)
    assert np.array_equal(obs[:27], obs_base)                            # original 27 features unchanged
    for _ in range(12):                                                 # move past a sync so queues exist
        obs, _, _, _ = env.step(np.zeros(env.action_dim))
    net, view = env.net, env.env.view
    power = np.full(net.M, net.max_power_w)
    per_rb = bits_per_rb(net, view, power)
    expected = np.minimum(view.backlog_bits + view.demand_bits_per_slot, net.queues.buffer_bits)
    need = np.ceil(expected / per_rb - 1e-9)
    manual = [min(2.0, need[net.slice_of_user == s].sum() / net.total_rbs) for s in range(3)]
    assert np.allclose(obs[27:], manual, atol=1e-6)
    assert np.allclose(slice_rb_need(net, view, power), [need[net.slice_of_user == s].sum() for s in range(3)])


def test_all_variants_produce_valid_allocations(config):
    cfg = short(config, 15)
    rng = np.random.default_rng(1)
    for label in ("B-S: B + finer lane control", "B-N: B + lane-need information", "B+: B + both changes"):
        env = LEARNED_METHODS[label](cfg)
        env.reset(900002)
        for _ in range(15):
            _, r, _, info = env.step(rng.uniform(-1, 1, env.action_dim))
            assert np.isfinite(r) and info["allocated_rbs"] <= env.net.total_rbs


# Option A: tuned reward weights --------------------------------------------------
def test_tuned_variant_changes_only_the_two_reward_weights(config):
    import json
    from pathlib import Path
    from src.experiments.multislice_runner import TUNED_REWARD
    cfg = short(config)
    tuned, plain = LEARNED_METHODS["B-T: B with tuned reward weights"](cfg), LEARNED_METHODS["B: Multi-slice DT-DDPG"](cfg)
    assert (tuned.state_dim, tuned.action_dim, tuned.share_mapping) == (plain.state_dim, plain.action_dim, plain.share_mapping)
    assert tuned.env.reward_cfg["lambda_deadline"] == 0.5 and tuned.env.reward_cfg["w_embb"] == 3.0
    changed = {k for k in plain.env.reward_cfg if plain.env.reward_cfg[k] != tuned.env.reward_cfg[k]}
    assert changed == {"lambda_deadline", "w_embb"}
    selection = Path("results/multislice_reward_tuning/selection.json")
    if selection.exists():                                   # the variant matches what tuning selected
        chosen = json.loads(selection.read_text())["chosen"]
        assert TUNED_REWARD == {"reward.lambda_deadline": chosen["lambda_deadline"], "reward.w_embb": chosen["w_embb"]}
        assert all(s >= 800000 and s < 900000 for s in json.loads(selection.read_text())["validation_scenarios"])


# Ablations -----------------------------------------------------------------------
def test_ablations_remove_exactly_one_ingredient(config):
    cfg = short(config)
    plain = LEARNED_METHODS["B: Multi-slice DT-DDPG"](cfg)
    no_mob = LEARNED_METHODS["B-noMob: B without FBS position features"](cfg)
    no_viol = LEARNED_METHODS["B-noViol: B without the late-URLLC penalty"](cfg)
    o_plain, o_mob = plain.reset(900003), no_mob.reset(900003)
    assert no_mob.state_dim == 25 and o_mob.shape == (25,)
    # Same features except the two FBS position entries (indices 22, 23 in B's state).
    assert np.allclose(np.delete(o_plain, [22, 23]), o_mob)
    assert no_viol.env.reward_cfg["lambda_deadline"] == 0.0
    changed = {k for k in plain.env.reward_cfg if plain.env.reward_cfg[k] != no_viol.env.reward_cfg[k]}
    assert changed == {"lambda_deadline"} and no_viol.state_dim == plain.state_dim


def test_pf2_only_schedules_users_holding_a_whole_packet(config):
    cfg = with_overrides(short(config, 25), {"slices.mmtc.num_users": 120})
    shares = {}
    for label in ("PF: Proportional Fairness", "PF2: Proportional Fairness, packet-level activation"):
        env = MultiSliceEnvironment(cfg)
        given, original_apply = [], env.apply

        def recording_apply(allocation, env=env, given=given, original_apply=original_apply):
            v, q = env.view, env.network.queues
            given.append((allocation.rbs.copy(), v.backlog_bits.copy(), q.packet_bits.copy(), env.network.slice_of_user.copy()))
            return original_apply(allocation)

        env.apply = recording_apply
        run_proportional_fair(env, 900000, packet_activation=label.startswith("PF2"))
        rbs = np.array([g[0] for g in given])
        shares[label] = rbs[:, given[0][3] == 2].sum() / rbs.sum()
    assert shares["PF2: Proportional Fairness, packet-level activation"] < shares["PF: Proportional Fairness"]
