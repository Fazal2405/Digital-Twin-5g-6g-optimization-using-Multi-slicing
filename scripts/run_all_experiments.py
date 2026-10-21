"""Run the five paper methods plus two no-learning references under identical seeds.

Learning methods are trained once per training seed (``--train-seeds``) and each
trained policy is evaluated on the same held-out evaluation seeds. Reported
std is across training seeds for learned methods and across evaluation episodes
for fixed policies (column ``variability_over``).

The original single-run results in results/comparison/ are left untouched; the
default output directory is results/comparison_corrected/.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.baselines import DiscreteAllocationCatalog, ProportionalFairPolicy, TabularQLearning
from src.baselines.runner import CALIBRATION_EPISODES, METRIC_FIELDS, calibrate_catalog, run_static_equal_split, summarize
from src.config import load_config
from src.environment import DTDDPGEnvironment, DirectNetworkEnvironment
from src.experiments.seeding import EVAL_SEED_BASE, training_episode_seed


def _aggregate(method: str, episode_metrics: list[dict[str, float]], over: str = "evaluation episodes") -> dict:
    result = {"method": method, "variability_over": over, "n": len(episode_metrics)}
    for field in METRIC_FIELDS:
        values = [item[field] for item in episode_metrics]
        result[f"{field}_mean"] = float(np.mean(values))
        result[f"{field}_std"] = float(np.std(values, ddof=0))
    return result


def _seed_means(per_seed: list[list[dict[str, float]]]) -> list[dict[str, float]]:
    """Average each training seed's evaluation episodes -> one row per training seed."""
    return [{field: float(np.mean([m[field] for m in runs])) for field in METRIC_FIELDS} for runs in per_seed]


def _with_seed(config: dict, seed: int) -> dict:
    copied = copy.deepcopy(config)
    copied["simulation"]["seed"] = seed
    return copied


MODEL_DIR: Path | None = None   # set by main(); trained models are saved here


def _step_series(history: list[dict]) -> dict[str, list[float]]:
    """Per-step physical metrics of one evaluation episode (for time-series figures)."""
    return {"latency_s": [row["actual_latency_s"] for row in history],
            "throughput_mbps": [row["actual_throughput_mbps"] for row in history],
            "resource_utilization": [row["resource_utilization"] for row in history],
            "jitter_s": [row["actual_jitter_s"] for row in history]}


def _save_model(label: str, seed: int, payload) -> None:
    if MODEL_DIR is None:
        return
    import torch

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(payload, MODEL_DIR / f"{label.replace(' ', '_')}_seed{seed}.pt")


def _curve_point(history: list[dict]) -> dict[str, float]:
    """Per-episode training diagnostics (exploration on); not used for evaluation."""
    return {"reward": float(np.sum([row["reward"] for row in history])),
            "latency_s": float(np.mean([row["actual_latency_s"] for row in history]))}


def _train_continuous(config: dict, environment_type, label: str) -> tuple[list[dict], list[dict], list[dict]]:
    from src.rl import DDPGAgent, DDPGConfig

    env = environment_type(config)
    rl = config["rl"]
    agent = DDPGAgent(DDPGConfig(
        state_dim=env.state_dim, action_dim=env.action_dim, actor_hidden_layers=tuple(rl["actor_hidden_layers"]),
        critic_hidden_layers=tuple(rl["critic_hidden_layers"]), batch_size=rl["batch_size"],
        discount_factor=rl["discount_factor"], target_tau=rl["target_tau"], actor_learning_rate=rl["actor_learning_rate"],
        critic_learning_rate=rl["critic_learning_rate"], replay_capacity=rl["replay_capacity"], ou_theta=rl["ou_theta"],
        ou_sigma_start=rl["ou_sigma_start"], ou_sigma_end=rl["ou_sigma_end"], ou_decay_episodes=rl["ou_decay_episodes"],
        seed=config["simulation"]["seed"],
    ))
    start = time.time()
    curve = []
    for episode in range(config["training"]["episodes"]):
        if episode % 50 == 0:   # progress only; does not affect training
            print(f"  [{environment_type.__name__} | seed {config['simulation']['seed']}] episode {episode}/"
                  f"{config['training']['episodes']} ({time.time() - start:.0f}s)", flush=True)
        state = env.reset(training_episode_seed(config["simulation"]["seed"], episode))
        agent.reset_exploration()
        while True:
            action = agent.act(state, episode=episode, explore=True)
            next_state, reward, done, info = env.step(action)
            agent.observe(state, action, reward, next_state, info["terminal"])
            agent.train_step()
            state = next_state
            if done:
                break
        curve.append(_curve_point(env.history))
    _save_model(label, config["simulation"]["seed"], {"actor": agent.actor.state_dict(), "critic": agent.critic.state_dict()})
    metrics, steps = [], []
    for offset in range(config["baselines"]["evaluation_episodes"]):
        state = env.reset(EVAL_SEED_BASE + offset)
        while True:
            state, _, done, _ = env.step(agent.act(state, explore=False))
            if done:
                break
        metrics.append(summarize(env.history))
        steps.append(_step_series(env.history))
    return metrics, curve, steps


def _evaluate_static(config: dict, label: str, power_dbm: float | None) -> dict:
    metrics = [
        run_static_equal_split(config, EVAL_SEED_BASE + offset, power_dbm)[0]
        for offset in range(config["baselines"]["evaluation_episodes"])
    ]
    return _aggregate(label, metrics)


def _evaluate_pf(config: dict) -> dict:
    metrics = []
    for offset in range(config["baselines"]["evaluation_episodes"]):
        env = DirectNetworkEnvironment(config)
        env.reset(EVAL_SEED_BASE + offset)
        policy = ProportionalFairPolicy(env.physical)
        while True:
            _, _, done, _ = env.apply_allocation(policy.select(env.snapshot))
            policy.observe(env.snapshot)
            if done:
                break
        metrics.append(summarize(env.history))
    return _aggregate("Proportional Fairness", metrics)


def _train_q_learning(config: dict) -> tuple[list[dict], list[dict], list[dict]]:
    env = DirectNetworkEnvironment(config)
    catalog = DiscreteAllocationCatalog(env.physical, config["baselines"]["discrete_bandwidth_levels"])
    train_seed = config["simulation"]["seed"]
    calibrate_catalog(config, catalog, [training_episode_seed(train_seed, e) for e in range(CALIBRATION_EPISODES)])
    agent = TabularQLearning(27, catalog.levels, config["baselines"]["q_learning_rate"], config["rl"]["discount_factor"], config["baselines"]["q_epsilon"], train_seed)
    curve = []
    for episode in range(config["training"]["episodes"]):
        env.reset(training_episode_seed(train_seed, episode))
        while True:
            state_id = catalog.encode_network_state(env.snapshot)
            action = agent.select(state_id, explore=True)
            _, reward, done, info = env.apply_allocation(catalog.allocation(env.snapshot, action))
            agent.update(state_id, action, reward, catalog.encode_network_state(env.snapshot), info["terminal"])
            if done:
                break
        curve.append(_curve_point(env.history))
    _save_model("Q-learning", train_seed, {"q_values": agent.values.copy(), "edges": dict(catalog.edges)})
    metrics, steps = [], []
    for offset in range(config["baselines"]["evaluation_episodes"]):
        env.reset(EVAL_SEED_BASE + offset)
        while True:
            action = agent.select(catalog.encode_network_state(env.snapshot), explore=False)
            _, _, done, _ = env.apply_allocation(catalog.allocation(env.snapshot, action))
            if done:
                break
        metrics.append(summarize(env.history))
        steps.append(_step_series(env.history))
    return metrics, curve, steps


def _train_dqn(config: dict) -> tuple[list[dict], list[dict], list[dict]]:
    from src.baselines.dqn import DQNAgent

    env = DirectNetworkEnvironment(config)
    catalog = DiscreteAllocationCatalog(env.physical, config["baselines"]["discrete_bandwidth_levels"])
    agent = DQNAgent(env.state_dim, catalog.levels, tuple(config["baselines"]["dqn_hidden_layers"]), batch_size=config["rl"]["batch_size"], seed=config["simulation"]["seed"])
    curve = []
    for episode in range(config["training"]["episodes"]):
        state = env.reset(training_episode_seed(config["simulation"]["seed"], episode))
        while True:
            action = agent.select(state, config["baselines"]["q_epsilon"])
            next_state, reward, done, info = env.apply_allocation(catalog.allocation(env.snapshot, action))
            agent.observe(state, action, reward, next_state, info["terminal"])
            agent.train_step()
            state = next_state
            if done:
                break
        curve.append(_curve_point(env.history))
        if (episode + 1) % 100 == 0:
            agent.update_target()
    _save_model("DQN", config["simulation"]["seed"], {"network": agent.network.state_dict()})
    metrics, steps = [], []
    for offset in range(config["baselines"]["evaluation_episodes"]):
        state = env.reset(EVAL_SEED_BASE + offset)
        while True:
            action = agent.select(state, epsilon=0.0)
            state, _, done, _ = env.apply_allocation(catalog.allocation(env.snapshot, action))
            if done:
                break
        metrics.append(summarize(env.history))
        steps.append(_step_series(env.history))
    return metrics, curve, steps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/paper_config.yaml")
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[42], help="independent training seeds")
    parser.add_argument("--episodes", type=int, default=None, help="override training episodes")
    parser.add_argument("--methods", nargs="+", default=None, help="subset of method labels to run")
    parser.add_argument("--output-dir", default="results/comparison_corrected")
    parser.add_argument("--num-ues", type=int, default=None, help="override network.num_ues (UE-density sweep)")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads (for running jobs side by side)")
    args = parser.parse_args()
    try:
        import torch
    except ModuleNotFoundError as error:
        raise SystemExit("PyTorch is required for the complete five-method comparison. Install requirements.txt; no partial comparison was written.") from error
    config = load_config(args.config)
    if args.episodes is not None:
        config["training"]["episodes"] = args.episodes
    if args.num_ues is not None:
        config["network"]["num_ues"] = args.num_ues
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    output_dir = Path(args.output_dir)
    if (output_dir / "summary.json").exists():
        raise SystemExit(f"{output_dir}/summary.json exists; choose a new --output-dir so completed runs are preserved.")
    global MODEL_DIR
    MODEL_DIR = output_dir / "models"

    learned = {
        "DT-DDPG": lambda c: _train_continuous(c, DTDDPGEnvironment, "DT-DDPG"),
        "Standalone DDPG": lambda c: _train_continuous(c, DirectNetworkEnvironment, "Standalone DDPG"),
        "Q-learning": _train_q_learning,
        "DQN": _train_dqn,
    }
    fixed = {
        "Static equal split (20 dBm)": lambda c: _evaluate_static(c, "Static equal split (20 dBm)", None),
        "Static equal split (23 dBm)": lambda c: _evaluate_static(c, "Static equal split (23 dBm)", c["power"]["max_dbm"]),
        "Proportional Fairness": _evaluate_pf,
    }
    selected = args.methods or [*learned, *fixed]
    results, raw, curves, step_series = [], {}, {}, {}
    for label in selected:
        start = time.time()
        if label in fixed:
            results.append(fixed[label](config))
        else:
            runs = [learned[label](_with_seed(config, seed)) for seed in args.train_seeds]
            per_seed = [metrics for metrics, _, _ in runs]
            raw[label] = per_seed
            curves[label] = {str(seed): curve for seed, (_, curve, _) in zip(args.train_seeds, runs)}
            step_series[label] = {str(seed): steps for seed, (_, _, steps) in zip(args.train_seeds, runs)}
            over = "training seeds" if len(args.train_seeds) > 1 else "evaluation episodes (single training seed)"
            rows = _seed_means(per_seed) if len(args.train_seeds) > 1 else per_seed[0]
            results.append(_aggregate(label, rows, over))
        print(f"{label}: latency {results[-1]['average_latency_s_mean'] * 1e3:.2f} ms ({time.time() - start:.0f}s)", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    meta = {"config": args.config, "train_seeds": args.train_seeds, "episodes": config["training"]["episodes"],
            "num_ues": config["network"]["num_ues"],
            "evaluation_seeds": [EVAL_SEED_BASE + i for i in range(config["baselines"]["evaluation_episodes"])],
            "compatibility": config.get("compatibility", {}),
            "training_scenario_seeds": "training_episode_seed(train_seed, episode) (src/experiments/seeding.py)"}
    (output_dir / "summary.json").write_text(json.dumps({"meta": meta, "results": results, "raw_learned": raw, "training_curves": curves,
                                                 "evaluation_step_series": step_series}, indent=2), encoding="utf-8")
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved comparison to {output_dir}")


if __name__ == "__main__":
    main()
