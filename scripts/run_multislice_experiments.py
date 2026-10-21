"""Train and evaluate every multi-slice method on paired, held-out scenarios.

Methods
  A       original DT-DDPG (corrected), slice-agnostic per-UE formulation
  S       Standalone DDPG: the original agent without DT prediction
  B       proposed multi-slice DT-DDPG
  B-S     B + finer lane control (softmax shares)          [change 2]
  B-N     B + lane-need information (3 extra features)     [change 3]
  B+      B + both changes
  B-T     B with reward weights tuned on validation scenarios (Option A)
  B-noMob ablation: B without the FBS position features
  B-noViol ablation: B without the late-URLLC penalty (lambda_deadline = 0)
  B-noDT  B without DT prediction (holds the last synchronization report)
  C       equal split across slices          (rule)
  C2      static load-proportional split     (rule)
  D       queue-aware priority rule          (rule, uses the same DT view as B)
  PF      per-user Proportional Fairness     (rule)
  D-ref   D with perfect information: a reference ceiling, not a competitor

Outputs (``--output-dir``, default results/multislice/):
  eval_raw.csv          one row per method x training seed x evaluation scenario
  summary.csv / .json   mean and std across training seeds (learned) or scenarios (rules)
  training_curves.csv   per-episode training metrics for every learned run
  run_metadata.json     configuration, seeds, overrides, timings

Example:
  python scripts/run_multislice_experiments.py --workers 2
  python scripts/run_multislice_experiments.py --episodes 50 --seeds 0 --output-dir results/multislice_smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.config import load_config
from src.experiments.multislice_runner import (
    LEARNED_METHODS, RULE_METHODS, evaluate_learned, evaluate_rule, train_learned, with_overrides,
)


def _job_file(output: Path, method: str, seed: int) -> Path:
    return output / "jobs" / f"{method.split(':')[0]}_seed{seed}.json"


def _learned_job(args: tuple) -> dict:
    method, config, seed, episodes, checkpoint_dir = args
    output = Path(checkpoint_dir).parent
    done_file = _job_file(output, method, seed)
    if done_file.exists():                       # resume: job already finished in an earlier invocation
        return json.loads(done_file.read_text(encoding="utf-8"))
    import torch
    torch.set_num_threads(1)
    start = time.time()
    agent, curve = train_learned(method, config, seed, episodes, verbose=True)
    train_seconds = time.time() - start
    rows = evaluate_learned(method, agent, config)
    if checkpoint_dir:
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        tag = method.split(":")[0].replace(" ", "")
        agent.save_checkpoint(Path(checkpoint_dir) / f"{tag}_seed{seed}.pt")
    for row in rows:
        row.update({"method": method, "training_seed": seed})
    result = {"method": method, "seed": seed, "eval": rows, "curve": curve, "train_seconds": train_seconds}
    done_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = done_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    tmp.replace(done_file)                       # each finished job is persisted immediately
    return result


def _rule_job(args: tuple) -> dict:
    method, config = args
    rows = evaluate_rule(method, config)
    for row in rows:
        row.update({"method": method, "training_seed": ""})
    return {"method": method, "seed": None, "eval": rows, "curve": [], "train_seconds": 0.0}


def summarize(results: list[dict]) -> list[dict]:
    summary = []
    for method in dict.fromkeys(r["method"] for r in results):
        runs = [r for r in results if r["method"] == method]
        metric_keys = [k for k, v in runs[0]["eval"][0].items() if isinstance(v, float)]
        learned = runs[0]["seed"] is not None
        if learned:
            # one value per training seed (mean over the held-out scenarios), then mean/std across seeds
            units = [{k: float(np.nanmean([row[k] for row in run["eval"]])) for k in metric_keys} for run in runs]
            over = f"{len(units)} training seeds"
        else:
            units = runs[0]["eval"]
            over = f"{len(units)} evaluation scenarios"
        entry = {"method": method, "variability_over": over}
        for k in metric_keys:
            values = np.array([u[k] for u in units], dtype=float)
            entry[f"{k}_mean"] = float(np.nanmean(values))
            entry[f"{k}_std"] = float(np.nanstd(values))
        summary.append(entry)
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/multislice_config.yaml")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--methods", nargs="+", default=None, help="prefixes, e.g. A B B-noDT C C2 D")
    parser.add_argument("--set", nargs="*", default=[], metavar="PATH=VALUE",
                        help="config overrides, e.g. slices.mmtc.num_users=60 digital_twin.sync_interval_slots=20")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1)))
    parser.add_argument("--output-dir", default="results/multislice")
    args = parser.parse_args()

    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        overrides[key] = json.loads(value) if value[:1] in "-0123456789[{tfn" else value
    config = with_overrides(load_config(args.config), overrides)
    seeds = args.seeds if args.seeds is not None else list(config["training"]["training_seeds"])
    episodes = args.episodes if args.episodes is not None else int(config["training"]["episodes"])
    all_methods = [*LEARNED_METHODS, *RULE_METHODS]
    selected = all_methods if not args.methods else [m for m in all_methods if m.split(":")[0] in args.methods]
    output = Path(args.output_dir)
    if (output / "summary.json").exists():
        raise SystemExit(f"{output}/summary.json exists; choose a new --output-dir so completed runs are preserved.")
    output.mkdir(parents=True, exist_ok=True)

    learned_jobs = [(m, config, s, episodes, str(output / "checkpoints")) for m in selected if m in LEARNED_METHODS for s in seeds]
    # Longest jobs first so the pool stays busy.
    learned_jobs.sort(key=lambda job: job[0][:2] in ("A:", "S:"), reverse=True)
    rule_jobs = [(m, config) for m in selected if m in RULE_METHODS]
    start = time.time()
    results = [_rule_job(job) for job in rule_jobs]
    if learned_jobs:
        with mp.get_context("spawn").Pool(min(args.workers, len(learned_jobs))) as pool:
            results += pool.map(_learned_job, learned_jobs, chunksize=1)
    order = {m: i for i, m in enumerate(all_methods)}
    results.sort(key=lambda r: (order[r["method"]], -1 if r["seed"] is None else r["seed"]))

    summary = summarize(results)
    write_csv(output / "eval_raw.csv", [row for r in results for row in r["eval"]])
    write_csv(output / "training_curves.csv", [row for r in results for row in r["curve"]])
    write_csv(output / "summary.csv", summary)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "run_metadata.json").write_text(json.dumps({
        "config_file": args.config, "overrides": overrides, "training_seeds": seeds, "episodes": episodes,
        "evaluation_scenarios": [config["training"]["eval_scenario_seed_base"] + i for i in range(config["training"]["evaluation_episodes"])],
        "training_scenarios": ("disjoint per seed: base + seed*100000 + episode" if config["training"].get("disjoint_training_scenarios")
                               else "shared: base + episode"),
        "train_seconds": {f"{r['method']} | seed {r['seed']}": r["train_seconds"] for r in results if r["seed"] is not None},
        "wall_seconds": time.time() - start, "config": config,
    }, indent=2), encoding="utf-8")
    keys = ["throughput_mbps", "served_fraction_embb", "urllc_violation_rate", "delivery_ratio_mmtc", "resource_utilization"]
    for entry in summary:
        print(f"{entry['method']:45s} " + " ".join(f"{k}={entry[k + '_mean']:.3f}±{entry[k + '_std']:.3f}" for k in keys))
    print(f"Saved results to {output} ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
