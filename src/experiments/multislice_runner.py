"""Training and paired evaluation for the multi-slice experiments.

Fairness rules implemented here:
  * every method is evaluated on the same held-out scenario seeds
    (``eval_scenario_seed_base + i``), never used in training;
  * training scenarios come from ``training_scenario_seed`` (below). With
    ``training.disjoint_training_scenarios: true`` each training seed gets its
    own block of scenarios, so seed-to-seed spread includes scenario variation
    (v0 shared one set across seeds, which understated that spread). All
    learning methods with the same training seed still see identical scenarios;
  * all learners share the DDPG implementation, hyper-parameters, warm-up and
    transition budget; they differ only in observation/action/reward as
    documented in src/environment/multislice_env.py.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np

from src.environment.multislice_env import (
    RULES, MultiSliceEnvironment, OriginalAgentEnv, SliceAwareAgentEnv, run_fixed_original_action,
    run_proportional_fair, run_rule,
)
from src.rl import DDPGAgent, DDPGConfig

SCENARIO_BLOCK = 100_000   # training scenarios reserved per training seed
TUNED_REWARD = {"reward.lambda_deadline": 0.5, "reward.w_embb": 3.0}   # B: 1.0 and 1.0


def training_scenario_seed(config: dict, seed: int, episode: int) -> int:
    train = config["training"]
    base = int(train["train_scenario_seed_base"])
    if not train.get("disjoint_training_scenarios", False):
        return base + episode                                   # v0: one shared set for all seeds
    if not 0 <= episode < SCENARIO_BLOCK:
        raise ValueError("episode outside the reserved scenario block")
    scenario = base + seed * SCENARIO_BLOCK + episode
    held_out = [int(train["eval_scenario_seed_base"])]
    if "validation_scenario_seed_base" in train:
        held_out.append(int(train["validation_scenario_seed_base"]))
    for start in held_out:
        if base < start <= scenario:
            raise ValueError(f"training scenario {scenario} would reach the held-out range starting at {start}")
    return scenario


def _variant(cfg: dict, **options) -> dict:
    """Config copy with proposal options switched on (changes 2 and 3)."""
    return with_overrides(cfg, {f"proposal.{k}": v for k, v in options.items()})


LEARNED_METHODS = {
    "A: Original DT-DDPG": lambda cfg: OriginalAgentEnv(cfg),
    "S: Standalone DDPG (original agent, no DT prediction)": lambda cfg: OriginalAgentEnv(cfg, twin_prediction=False),
    "B: Multi-slice DT-DDPG": lambda cfg: SliceAwareAgentEnv(cfg, twin_prediction=True),
    "B-S: B + finer lane control": lambda cfg: SliceAwareAgentEnv(_variant(cfg, share_mapping="softmax")),
    "B-N: B + lane-need information": lambda cfg: SliceAwareAgentEnv(_variant(cfg, need_features=True)),
    "B+: B + both changes": lambda cfg: SliceAwareAgentEnv(_variant(cfg, share_mapping="softmax", need_features=True)),
    # Option A (reward balance): B with the reward weights chosen on VALIDATION scenarios by
    # scripts/tune_multislice_reward.py (results/multislice_reward_tuning/selection.json).
    "B-T: B with tuned reward weights": lambda cfg: SliceAwareAgentEnv(with_overrides(cfg, TUNED_REWARD)),
    # Proposal ablations (main scenario): remove one ingredient of B at a time.
    "B-noMob: B without FBS position features": lambda cfg: SliceAwareAgentEnv(_variant(cfg, mobility_features=False)),
    "B-noViol: B without the late-URLLC penalty": lambda cfg: SliceAwareAgentEnv(with_overrides(cfg, {"reward.lambda_deadline": 0.0})),
    "B-noDT: Multi-slice DDPG, no DT prediction": lambda cfg: SliceAwareAgentEnv(cfg, twin_prediction=False),
    # Diagnostics for the A-vs-B gap (2x2: structure x reward). Not proposed methods.
    "A-SR: Original structure, slice reward": lambda cfg: OriginalAgentEnv(cfg, reward="slice"),
    "B-Eq16: Multi-slice structure, Eq. 16 reward": lambda cfg: SliceAwareAgentEnv(cfg, twin_prediction=True, reward="paper"),
}
# label -> (rule name, twin_prediction[, config overrides]). "A-static" uses the original
# decoder instead of a rule; "PF" is per-user Proportional Fairness.
PERFECT_INFORMATION = {"digital_twin.sync_interval_slots": 1, "digital_twin.csi_estimation_error_db": 0.0,
                       "digital_twin.position_measurement_std_m": 0.0}
RULE_METHODS = {
    "PF: Proportional Fairness": ("PF", True),
    "PF2: Proportional Fairness, packet-level activation": ("PF2", True),
    "D-ref: Queue-aware rule with perfect information (reference ceiling, not a competitor)":
        ("Queue-aware priority", True, PERFECT_INFORMATION),
    "C: Equal split": ("Equal split", True),
    "C2: Static load-proportional": ("Static load-proportional", True),
    "D: Queue-aware priority": ("Queue-aware priority", True),
    "C-noDT: Equal split, no DT prediction": ("Equal split", False),
    "D-noDT: Queue-aware priority, no DT prediction": ("Queue-aware priority", False),
    "A-static: Original per-UE decoder, constant equal action": ("A-static", True),
}


def make_agent(env: Any, config: dict, seed: int) -> DDPGAgent:
    rl = config["rl"]
    return DDPGAgent(DDPGConfig(
        state_dim=env.state_dim, action_dim=env.action_dim,
        actor_hidden_layers=tuple(rl["actor_hidden_layers"]), critic_hidden_layers=tuple(rl["critic_hidden_layers"]),
        batch_size=rl["batch_size"], discount_factor=rl["discount_factor"], target_tau=rl["target_tau"],
        actor_learning_rate=rl["actor_learning_rate"], critic_learning_rate=rl["critic_learning_rate"],
        replay_capacity=rl["replay_capacity"], ou_theta=rl["ou_theta"], ou_sigma_start=rl["ou_sigma_start"],
        ou_sigma_end=rl["ou_sigma_end"], ou_decay_episodes=rl["ou_decay_episodes"], seed=seed,
    ))


def _episode_log_summary(log: list[dict]) -> dict[str, float]:
    return {
        "mean_slice_reward": float(np.mean([x["slice_reward"] for x in log])),
        "mean_paper_reward": float(np.mean([x["paper_reward"] for x in log])),
        "twin_gain_error_db": float(np.mean([x["twin_gain_error_db"] for x in log])),
        "twin_backlog_error_kbit": float(np.mean([x["twin_backlog_error_kbit"] for x in log])),
        **{f"mean_share_{n}": float(np.mean([x[f"share_{n}"] for x in log])) for n in ("embb", "urllc", "mmtc")},
    }


def train_learned(method: str, config: dict, seed: int, episodes: int | None = None, verbose: bool = False) -> tuple[DDPGAgent, list[dict]]:
    env = LEARNED_METHODS[method](config)
    agent = make_agent(env, config, seed)
    train = config["training"]
    episodes = int(train["episodes"] if episodes is None else episodes)
    warmup = int(train["warmup_steps"])
    rng = np.random.default_rng(10_000 + seed)
    curve, total_steps, start = [], 0, time.time()
    for episode in range(episodes):
        state = env.reset(training_scenario_seed(config, seed, episode))
        agent.reset_exploration()
        rewards, log = [], []
        while True:
            if total_steps < warmup:
                action = rng.uniform(-1.0, 1.0, env.action_dim).astype(np.float32)
            else:
                action = agent.act(state, episode=episode, explore=True)
            next_state, reward, done, info = env.step(action)
            agent.observe(state, action, reward, next_state, info["terminal"])
            if total_steps >= warmup:
                agent.train_step()
            state = next_state
            rewards.append(reward)
            log.append(info)
            total_steps += 1
            if done:
                break
        curve.append({"method": method, "seed": seed, "episode": episode, "training_reward": float(np.mean(rewards)),
                      **_episode_log_summary(log), **{k: v for k, v in env.env.metrics.summary().items()}})
        if verbose and (episode + 1) % 25 == 0:
            print(f"[{method} | seed {seed}] episode {episode + 1}/{episodes} reward {np.mean(rewards):.4f} "
                  f"slice-reward {curve[-1]['mean_slice_reward']:.3f} ({time.time() - start:.0f}s)", flush=True)
    return agent, curve


def evaluate_learned(method: str, agent: DDPGAgent, config: dict, num_episodes: int | None = None) -> list[dict]:
    env = LEARNED_METHODS[method](config)
    rows = []
    for i in range(int(num_episodes or config["training"]["evaluation_episodes"])):
        scenario = config["training"]["eval_scenario_seed_base"] + i
        state, log = env.reset(scenario), []
        while True:
            state, _, done, info = env.step(agent.act(state, explore=False))
            log.append(info)
            if done:
                break
        rows.append({"scenario": scenario, **env.env.metrics.summary(), **_episode_log_summary(log)})
    return rows


def evaluate_rule(label: str, config: dict, num_episodes: int | None = None) -> list[dict]:
    rule_name, twin_prediction, *extra = RULE_METHODS[label]
    if extra:
        config = with_overrides(config, extra[0])
    if rule_name in ("PF", "PF2"):
        env = MultiSliceEnvironment(config, twin_prediction=twin_prediction)
        run = lambda scenario: run_proportional_fair(env, scenario, packet_activation=rule_name == "PF2")  # noqa: E731
    elif rule_name == "A-static":
        wrapper = OriginalAgentEnv(config)
        run = lambda scenario: run_fixed_original_action(wrapper, scenario)  # noqa: E731
    else:
        env = MultiSliceEnvironment(config, twin_prediction=twin_prediction)
        run = lambda scenario: run_rule(env, RULES[rule_name], scenario)  # noqa: E731
    rows = []
    for i in range(int(num_episodes or config["training"]["evaluation_episodes"])):
        scenario = config["training"]["eval_scenario_seed_base"] + i
        summary, log = run(scenario)
        rows.append({"scenario": scenario, **summary, **_episode_log_summary(log)})
    return rows


def with_overrides(config: dict, overrides: dict[str, Any]) -> dict:
    """Return a copy with dotted-path overrides, e.g. {"slices.mmtc.num_users": 60}."""
    result = copy.deepcopy(config)
    for path, value in overrides.items():
        node = result
        *parents, leaf = path.split(".")
        for key in parents:
            node = node[key]
        node[leaf] = value
    return result
