"""Tests for the multi-slice extension (small deterministic scenarios)."""

import copy

import numpy as np
import pytest

from src.config import load_config
from src.channel.correlated import GaussMarkovRicianChannel, bessel_j0, jakes_correlation
from src.digital_twin.slice_twin import SliceDigitalTwin
from src.environment.multislice_env import (
    RULES, MultiSliceEnvironment, OriginalAgentEnv, SliceAwareAgentEnv, run_rule,
)
from src.environment.slice_allocation import (
    decode_original_action, largest_remainder, shares_from_action, slice_allocation,
)
from src.environment.slice_reward import jain_index, paper_reward_components, slice_reward, slice_reward_components
from src.experiments.multislice_runner import LEARNED_METHODS, evaluate_learned, evaluate_rule, train_learned
from src.network.multislice import MultiSliceNetwork, SliceAllocation
from src.traffic.queues import MultiUserPacketQueues
from src.traffic.slice_traffic import EMBBTraffic


@pytest.fixture
def config():
    return load_config("configs/multislice_config.yaml")


def small_config(config, slots=40):
    cfg = copy.deepcopy(config)
    cfg["simulation"]["slots_per_episode"] = slots
    return cfg


# 1-2 ---------------------------------------------------------------------------
def test_environment_initialises_with_three_slices(config):
    env = MultiSliceEnvironment(config)
    view = env.reset(1)
    assert env.M == 50 and set(np.unique(env.network.slice_of_user)) == {0, 1, 2}
    assert view.gains.shape == (50,) and np.all(view.gains > 0)
    assert np.all(view.backlog_bits == 0)


def test_all_three_slices_generate_traffic(config):
    net = MultiSliceNetwork(config)
    net.reset(3)
    offered = np.zeros(3)
    idle = SliceAllocation(np.zeros(net.M, int), np.full(net.M, net.max_power_w))
    for _ in range(100):
        snap = net.step(idle)
        for s in range(3):
            offered[s] += snap.queue.offered_bits[net.slice_of_user == s].sum()
    assert np.all(offered > 0)


# 3 ------------------------------------------------------------------------------
def test_embb_bursts_and_fading_persist_over_time():
    traffic = EMBBTraffic({"p_on_to_off": 0.02, "p_off_to_on": 0.02, "packets_per_slot_on": 2.0,
                           "packets_per_slot_off": 0.0}, 200, np.random.default_rng(0))
    states = []
    for _ in range(300):
        traffic.sample()
        states.append(traffic.on.copy())
    states = np.array(states, dtype=float)
    lag1 = np.mean(states[1:] == states[:-1])
    assert lag1 > 0.95                         # ON/OFF state persists (independent draws would give ~0.5)
    channel = GaussMarkovRicianChannel(500, 3.5e9, 6.0, 2.2, 0.9, np.random.default_rng(1))
    distances = np.full(500, 300.0)
    first = channel.small_scale_power(distances)
    channel.advance()
    second = channel.small_scale_power(distances)
    assert np.corrcoef(first, second)[0, 1] > 0.6
    assert abs(np.mean(first) - 1.0) < 0.1     # unit-mean Rician power preserved


def test_jakes_correlation_matches_bessel_values():
    assert abs(bessel_j0(0.0) - 1.0) < 1e-12
    assert abs(bessel_j0(2.404825557695773)) < 1e-9        # first zero of J0
    rho = jakes_correlation(10.0, 3.5e9, 1e-3)
    assert 0.8 < rho < 0.95


# 4-6 ------------------------------------------------------------------------------
def test_queue_accounting_identity_and_non_negative_backlog():
    rng = np.random.default_rng(5)
    queues = MultiUserPacketQueues(np.array([1000.0, 300.0, 50.0]), np.array([0, 3, 0]), np.array([5000.0, 1200.0, 200.0]))
    previous = np.zeros(3)
    for slot in range(1, 300):
        stats = queues.step(slot, rng.poisson([2.0, 1.0, 1.5]), rng.uniform(0, 2500, 3))
        assert np.all(stats.backlog_bits >= 0)
        np.testing.assert_allclose(stats.backlog_start_bits, previous)
        np.testing.assert_allclose(
            stats.backlog_bits, previous + stats.accepted_bits - stats.served_bits - stats.deadline_dropped_bits, atol=1e-6)
        np.testing.assert_allclose(stats.offered_bits, stats.accepted_bits + stats.overflow_dropped_bits)
        assert np.all(stats.served_bits <= stats.available_bits + 1e-6)
        previous = stats.backlog_bits


def test_urllc_deadline_violation_is_counted_exactly_at_deadline():
    queues = MultiUserPacketQueues(np.array([100.0]), np.array([3]), np.array([1000.0]))
    s1 = queues.step(1, np.array([1]), np.array([0.0]))       # arrives, no capacity
    s2 = queues.step(2, np.array([0]), np.array([0.0]))
    assert s1.deadline_violations[0] == 0 and s2.deadline_violations[0] == 0
    s3 = queues.step(3, np.array([0]), np.array([0.0]))       # third slot used up -> violation
    assert s3.deadline_violations[0] == 1 and s3.deadline_dropped_bits[0] == 100.0 and s3.backlog_bits[0] == 0
    queues.reset()
    queues.step(1, np.array([1]), np.array([0.0]))
    queues.step(2, np.array([0]), np.array([0.0]))
    s = queues.step(3, np.array([0]), np.array([100.0]))      # served in its last allowed slot
    assert s.deadline_violations[0] == 0 and s.completed_packets[0] == 1
    assert s.completed_delay_slots[0].tolist() == [3]


# 7-8 ------------------------------------------------------------------------------
def test_allocations_respect_budget_for_random_actions(config):
    rng = np.random.default_rng(0)
    b = SliceAwareAgentEnv(small_config(config))
    a = OriginalAgentEnv(small_config(config))
    b.reset(2), a.reset(2)
    for _ in range(30):
        alloc_b, shares, _ = b.decode(rng.uniform(-1, 1, b.action_dim))
        alloc_a = decode_original_action(a.net, rng.uniform(-1, 1, a.action_dim))
        for alloc, net in ((alloc_b, b.net), (alloc_a, a.net)):
            assert alloc.rbs.sum() <= net.total_rbs and np.all(alloc.rbs >= 0)
            assert np.all(alloc.power_w >= net.min_power_w - 1e-12) and np.all(alloc.power_w <= net.max_power_w + 1e-12)
        assert np.isclose(shares.sum(), 1.0)
        b.step(rng.uniform(-1, 1, b.action_dim))


def test_action_mapping_behaviour(config):
    assert largest_remainder(np.array([1, 1, 1]), 100).tolist() == [34, 33, 33]
    assert largest_remainder(np.array([0.0, 0.0]), 5).sum() == 5
    np.testing.assert_allclose(shares_from_action(np.zeros(3)), np.full(3, 1 / 3))
    shares = shares_from_action(np.array([1.0, -1.0, -1.0]))
    assert shares[0] > 0.99
    env = MultiSliceEnvironment(config)
    env.reset(4)
    alloc = slice_allocation(env.network, env.view, np.array([0.5, 0.3, 0.2]), np.full(3, env.network.max_power_w))
    per_slice = [alloc.rbs[env.network.slice_of_user == s].sum() for s in range(3)]
    assert per_slice == [50, 30, 20]
    with pytest.raises(ValueError):
        slice_allocation(env.network, env.view, np.array([0.5, 0.5, 0.5]), np.full(3, 0.1))


# 9-10 -----------------------------------------------------------------------------
def test_reward_components_hand_computed():
    queues = MultiUserPacketQueues(np.array([1000.0, 100.0, 50.0]), np.array([0, 2, 0]), np.array([1e4, 1e3, 500.0]))
    stats = queues.step(1, np.array([2, 1, 1]), np.array([1000.0, 100.0, 0.0]))
    slice_of_user = np.array([0, 1, 2])
    cfg = {"w_embb": 1.0, "w_urllc": 1.0, "w_mmtc": 1.0, "lambda_queue": 0.5,
           "lambda_deadline": 1.0, "lambda_fairness": 0.5, "lambda_stability": 0.05, "beta_power": 0.01}
    parts = slice_reward_components(stats, slice_of_user, np.array([0.5, 0.3, 0.2]), np.full(3, 1 / 3),
                                    np.array([1.0, 1.0, 0.0]), np.array([1500.0, 100.0, 50.0]), 1.0, cfg,
                                    np.array([1e4, 1e3, 500.0]))
    # eMBB: 1000 of min(2000 available, 1500 nominal) bits served
    assert np.isclose(parts["utility_embb"], 1000 / 1500)
    assert parts["utility_urllc"] == 1.0          # 1 completed, 0 lost
    assert parts["utility_mmtc"] == 1.0           # nothing completed or lost yet
    assert np.isclose(parts["fairness_penalty"], 1 - jain_index(np.array([1000 / 1500, 1.0, 1.0])))
    assert np.isclose(parts["queue_penalty"], np.mean([1000 / 1e4, 0.0, 50 / 500]))
    assert np.isclose(parts["stability_penalty"], 0.5 * (abs(0.5 - 1 / 3) + abs(0.3 - 1 / 3) + abs(0.2 - 1 / 3)))
    assert np.isclose(parts["power_penalty"], 2 / 3)
    expected = (parts["utility_embb"] + 2.0) / 3 - 0.5 * parts["queue_penalty"] - 0.5 * parts["fairness_penalty"] \
        - 0.05 * parts["stability_penalty"] - 0.01 * 2 / 3
    assert np.isclose(slice_reward(parts, cfg), expected)
    # a URLLC packet that misses its deadline lowers U_u and raises the deadline penalty
    queues.step(2, np.array([0, 1, 0]), np.zeros(3))
    late = queues.step(3, np.array([0, 0, 0]), np.zeros(3))
    late_parts = slice_reward_components(late, slice_of_user, np.full(3, 1 / 3), np.full(3, 1 / 3), np.zeros(3),
                                         np.array([1500.0, 100.0, 50.0]), 1.0, cfg, np.array([1e4, 1e3, 500.0]))
    assert late_parts["utility_urllc"] == 0.0 and late_parts["deadline_penalty"] == 1.0
    eq16 = paper_reward_components(stats, np.array([1e6, 0.0, 1e5]), np.array([2e5, 0, 0]), np.zeros(3),
                                   np.array([0.1, 0.1, 0.1]), np.zeros(3), 1.0,
                                   {"latency_cap_s": 0.05, "processing_delay_s": 0.001, "bandwidth_change_weight": 0.1,
                                    "bandwidth_change_unit_hz": 1e6, "sync_error_weight": 0.05, "power_weight": 0.01,
                                    "power_unit_w": 1.0})
    assert np.isclose(eq16["latency_term"], (0.001 + 2000 / 1e6) + 0.05 + (0.001 + 50 / 1e5))
    assert np.isclose(eq16["bandwidth_change_term"], 0.1 * 0.2)
    assert all(np.isfinite(v) for v in eq16.values())


def test_utilization_definition_is_bounded_and_not_allocation(config):
    env = MultiSliceEnvironment(small_config(config, 60))
    summary, _ = run_rule(env, RULES["Equal split"], 9)
    assert 0.0 <= summary["resource_utilization"] <= summary["allocated_fraction"] <= 1.0
    assert summary["allocated_fraction"] == 1.0
    assert summary["resource_utilization"] < 1.0      # equal split leaves URLLC/mMTC RBs idle


# 11 ------------------------------------------------------------------------------
def test_twin_does_not_observe_physical_state_between_synchronizations(config):
    env = MultiSliceEnvironment(config)
    env.reset(11)
    twin = env.twin
    assert not any(isinstance(v, np.random.Generator) for v in vars(twin).values())
    assert not any(isinstance(v, MultiSliceNetwork) for v in vars(twin).values())
    net = env.network
    allocation = SliceAllocation(np.full(net.M, 2, int), np.full(net.M, net.max_power_w))
    snap = net.step(allocation)
    view_a = twin.advance(snap.slot, snap.allocation, None)
    # Perturb hidden physical state; the twin's next prediction must not change.
    twin_b = copy.deepcopy(twin)
    net.queues.backlog[:] += 1e6
    net.channel_gains[:] *= 100.0
    snap2 = net.step(allocation)
    view_1 = twin.advance(snap2.slot, snap2.allocation, None)
    view_2 = twin_b.advance(snap2.slot, snap2.allocation, None)
    np.testing.assert_array_equal(view_1.backlog_bits, view_2.backlog_bits)
    np.testing.assert_array_equal(view_1.gains, view_2.gains)
    assert not view_a.synchronized
    with pytest.raises(ValueError):
        twin.advance(snap2.slot + 1, snap2.allocation, net.measurement_report())   # report off-schedule


def test_reports_contain_only_past_arrivals(config):
    net = MultiSliceNetwork(config)
    net.reset(12)
    net.measurement_report()
    idle = SliceAllocation(np.zeros(net.M, int), np.full(net.M, net.max_power_w))
    offered = np.zeros(net.M)
    for _ in range(10):
        offered += net.step(idle).queue.offered_bits
    report = net.measurement_report()
    np.testing.assert_allclose(report.arrived_bits_since_last, offered)
    assert report.slot == net.slot


def test_twin_prediction_mode_differs_from_hold_last_report(config):
    with_pred = MultiSliceEnvironment(config, twin_prediction=True)
    held = MultiSliceEnvironment(config, twin_prediction=False)
    with_pred.reset(13), held.reset(13)
    for env in (with_pred, held):
        for _ in range(5):
            env.apply(slice_allocation(env.network, env.view, np.full(3, 1 / 3), np.full(3, env.network.max_power_w)))
    assert held.view.slots_since_sync == 5 and with_pred.view.slots_since_sync == 5
    assert np.all(held.view.sync_error_bits_per_slot == 0)
    assert not np.allclose(with_pred.view.gains, held.view.gains, rtol=1e-3, atol=0.0)


# 13-15 ------------------------------------------------------------------------------
def test_all_methods_run_on_identical_exogenous_scenarios(config):
    cfg = small_config(config, 30)
    traces = {}
    for label, factory in LEARNED_METHODS.items():
        env = factory(cfg)
        env.reset(77)
        rng = np.random.default_rng(1)
        arrivals, gains = [], []
        for _ in range(30):
            env.step(rng.uniform(-1, 1, env.action_dim))
            snap = env.env.network.last_snapshot
            arrivals.append(snap.queue.offered_packets.copy())
            gains.append(snap.channel_gains.copy())
        traces[label] = (np.array(arrivals), np.array(gains))
    env = MultiSliceEnvironment(cfg)
    run_rule(env, RULES["Queue-aware priority"], 77)
    reference = next(iter(traces.values()))
    for arrivals, gains in traces.values():
        np.testing.assert_array_equal(arrivals, reference[0])
        np.testing.assert_allclose(gains, reference[1])


def test_training_and_evaluation_execute_and_reproduce(config):
    cfg = small_config(config, 20)
    cfg["training"]["warmup_steps"] = 10
    cfg["rl"]["batch_size"] = 8
    for method in LEARNED_METHODS:
        agent, curve = train_learned(method, cfg, seed=0, episodes=2)
        rows = evaluate_learned(method, agent, cfg, num_episodes=1)
        assert len(curve) == 2 and np.isfinite(curve[-1]["training_reward"])
        assert np.isfinite(rows[0]["throughput_mbps"])
    agent_1, curve_1 = train_learned("B: Multi-slice DT-DDPG", cfg, seed=3, episodes=2)
    agent_2, curve_2 = train_learned("B: Multi-slice DT-DDPG", cfg, seed=3, episodes=2)
    assert curve_1 == curve_2
    r1 = evaluate_rule("D: Queue-aware priority", cfg, 2)
    r2 = evaluate_rule("D: Queue-aware priority", cfg, 2)
    assert r1 == r2


# A-vs-B decomposition diagnostics ------------------------------------------------
def test_reward_selector_returns_the_requested_reward_and_rejects_others(config):
    cfg = small_config(config, 5)
    for wrapper, reward, key in (
        (OriginalAgentEnv(cfg, reward="slice"), "slice", "slice_reward"),
        (OriginalAgentEnv(cfg), "paper", "paper_reward"),
        (SliceAwareAgentEnv(cfg, reward="paper"), "paper", "paper_reward"),
        (SliceAwareAgentEnv(cfg), "slice", "slice_reward"),
    ):
        wrapper.reset(3)
        _, r, _, info = wrapper.step(np.zeros(wrapper.action_dim))
        assert r == info[key], reward
    with pytest.raises(ValueError):
        SliceAwareAgentEnv(cfg, reward="latency")


def test_every_rule_variant_runs_and_twin_ablation_changes_only_the_twin(config):
    from src.experiments.multislice_runner import RULE_METHODS
    cfg = small_config(config, 40)
    rows = {label: evaluate_rule(label, cfg, 1)[0] for label in RULE_METHODS}
    for label, row in rows.items():
        assert np.isfinite(row["throughput_mbps"]), label
        assert 0.0 <= row["resource_utilization"] <= 1.0, label
    # The no-prediction twin holds the last report, so its decision-time backlog error differs.
    assert rows["D: Queue-aware priority"]["twin_backlog_error_kbit"] != \
        rows["D-noDT: Queue-aware priority, no DT prediction"]["twin_backlog_error_kbit"]
