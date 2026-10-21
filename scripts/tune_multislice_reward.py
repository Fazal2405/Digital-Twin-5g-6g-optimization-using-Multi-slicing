"""Reward-weight tuning for the proposed multi-slice DT-DDPG (method B), validation scenarios only.

Only two reward weights change; the agent, state, action, scheduler and training
settings are those of method B.

  lambda_deadline  penalty per lost/late URLLC packet (relative to nominal URLLC packets per slot)
  w_embb           weight of eMBB (video) utility in the weighted utility

Each combination is trained with the configured training scenarios (disjoint per
seed) and evaluated on the VALIDATION scenarios (``training.validation_scenario_seed_base``),
never on the held-out test scenarios used for reported comparisons.

Selection rule, fixed before any tuning result was seen:
  1. keep combinations whose mean validation URLLC violation rate is <= 0.5%;
  2. among them, pick the highest mean eMBB served fraction;
  3. if the best two are within 0.002, pick the lower eMBB p95 delay.
Slice reward is NOT used for selection: changing the weights changes how it is computed.

  python scripts/tune_multislice_reward.py --workers 4
"""

from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from scripts.run_multislice_experiments import _learned_job, write_csv
from src.config import load_config
from src.experiments.multislice_runner import with_overrides

METHOD = "B: Multi-slice DT-DDPG"
URLLC_LIMIT = 0.005
TIE = 0.002


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/multislice_config.yaml")
    parser.add_argument("--lambda-deadline", type=float, nargs="+", default=[1.0, 0.5, 0.25])
    parser.add_argument("--w-embb", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", default="results/multislice_reward_tuning")
    args = parser.parse_args()

    base = load_config(args.config)
    train = base["training"]
    # Evaluate on the validation range: the runner evaluates on eval_scenario_seed_base + i.
    validation = {"training.eval_scenario_seed_base": int(train["validation_scenario_seed_base"]),
                  "training.evaluation_episodes": int(train["validation_episodes"])}
    output = Path(args.output_dir)
    if (output / "selection.json").exists():
        raise SystemExit(f"{output}/selection.json exists; choose a new --output-dir")

    combos = list(itertools.product(args.lambda_deadline, args.w_embb))
    jobs = []
    for lam, w in combos:
        cfg = with_overrides(base, {**validation, "reward.lambda_deadline": lam, "reward.w_embb": w})
        folder = output / f"lambda{lam:g}_w{w:g}"
        jobs += [(METHOD, cfg, seed, int(train["episodes"]), str(folder / "checkpoints")) for seed in args.seeds]
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        results = pool.map(_learned_job, jobs, chunksize=1)

    rows = []
    for (lam, w), start in zip(combos, range(0, len(results), len(args.seeds))):
        runs = results[start:start + len(args.seeds)]
        evals = [row for run in runs for row in run["eval"]]
        assert all(row["scenario"] >= train["validation_scenario_seed_base"] for row in evals)
        seed_means = lambda key: [float(np.mean([r[key] for r in run["eval"]])) for run in runs]  # noqa: E731
        row = {"lambda_deadline": lam, "w_embb": w}
        for key in ("urllc_violation_rate", "served_fraction_embb", "p95_delay_ms_embb", "throughput_mbps",
                    "resource_utilization", "mean_delay_ms_urllc", "p95_delay_ms_urllc", "delivery_ratio_mmtc",
                    "mean_share_urllc", "mean_share_embb"):
            values = seed_means(key)
            row[f"{key}_mean"], row[f"{key}_std"] = float(np.mean(values)), float(np.std(values))
        rows.append(row)

    eligible = [r for r in rows if r["urllc_violation_rate_mean"] <= URLLC_LIMIT]
    chosen = None
    if eligible:
        eligible.sort(key=lambda r: -r["served_fraction_embb_mean"])
        top = [r for r in eligible if r["served_fraction_embb_mean"] >= eligible[0]["served_fraction_embb_mean"] - TIE]
        chosen = min(top, key=lambda r: r["p95_delay_ms_embb_mean"])
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "validation_table.csv", rows)
    (output / "selection.json").write_text(json.dumps({
        "rule": f"URLLC violation <= {URLLC_LIMIT}; max eMBB served; tie within {TIE} -> lower eMBB p95 delay",
        "seeds": args.seeds, "validation_scenarios": [validation["training.eval_scenario_seed_base"] + i
                                                       for i in range(validation["training.evaluation_episodes"])],
        "chosen": chosen, "table": rows,
    }, indent=2), encoding="utf-8")
    for r in rows:
        mark = " <- chosen" if chosen is r else ""
        print(f"lambda_deadline={r['lambda_deadline']:<5g} w_embb={r['w_embb']:<3g} "
              f"URLLC late {r['urllc_violation_rate_mean'] * 100:.2f}%  video served {r['served_fraction_embb_mean']:.3f}  "
              f"video p95 {r['p95_delay_ms_embb_mean']:.1f} ms  URLLC share {r['mean_share_urllc_mean']:.3f}{mark}")
    print("chosen:", None if chosen is None else {k: chosen[k] for k in ("lambda_deadline", "w_embb")})


if __name__ == "__main__":
    main()
