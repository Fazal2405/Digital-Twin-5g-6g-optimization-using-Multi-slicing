"""Proposal stress tests and ablations for the multi-slice DT-DDPG (resumable).

Stage 1 - ablations on the main scenario (5 training seeds, the 30 test scenarios):
  B-noMob   B without the FBS position features
  B-noViol  B without the late-URLLC penalty (lambda_deadline = 0)
  -> results/multislice_v3_ablations/  (paired with B in results/multislice_v1_fair/)

Stage 2 - stress scenarios (3 training seeds each, the same 30 test scenarios):
  methods A, B, B-T (learned) and C, C2, D, PF, D-ref, D-noDT (rules)
  -> results/multislice_stress/<scenario>/
  The main configuration is the default point of every sweep; its results come from
  results/multislice_v1_fair and results/multislice_v2_tuned_test (seeds 0-2 are used
  for that point so every sweep point has the same seeds).

Every scenario changes only the listed configuration values. eMBB burst scenarios
keep the same mean offered load (1.25 packets/slot/user) and only make traffic
burstier: ON fraction 50% (main) -> 25% (high) -> 10% (extreme).

A finished scenario (summary.json present) is skipped; an interrupted one resumes
from its finished jobs (results/.../jobs/*.json).

  python scripts/run_multislice_stress.py               # everything
  python scripts/run_multislice_stress.py --only fbs_40 sync_50
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STRESS_SEEDS = [0, 1, 2]
STRESS_METHODS = ["A", "B", "B-T", "C", "C2", "D", "PF", "D-ref", "D-noDT"]

# name -> (sweep, value shown on the x-axis, config overrides)
SCENARIOS: dict[str, tuple[str, float, dict]] = {
    "mmtc_60": ("mMTC devices", 60, {"slices.mmtc.num_users": 60}),
    "mmtc_120": ("mMTC devices", 120, {"slices.mmtc.num_users": 120}),
    "fbs_5": ("FBS speed (m/s)", 5, {"network.fbs_speed_mps": 5.0}),
    "fbs_20": ("FBS speed (m/s)", 20, {"network.fbs_speed_mps": 20.0}),
    "fbs_40": ("FBS speed (m/s)", 40, {"network.fbs_speed_mps": 40.0}),
    "burst_high": ("eMBB ON fraction (same mean load)", 0.25,
                   {"slices.embb.p_on_to_off": 0.03, "slices.embb.p_off_to_on": 0.01, "slices.embb.packets_per_slot_on": 4.25}),
    "burst_extreme": ("eMBB ON fraction (same mean load)", 0.10,
                      {"slices.embb.p_on_to_off": 0.045, "slices.embb.p_off_to_on": 0.005, "slices.embb.packets_per_slot_on": 10.25}),
    "sync_1": ("DT sync interval (ms)", 1, {"digital_twin.sync_interval_slots": 1}),
    "sync_20": ("DT sync interval (ms)", 20, {"digital_twin.sync_interval_slots": 20}),
    "sync_50": ("DT sync interval (ms)", 50, {"digital_twin.sync_interval_slots": 50}),
    "noise_high": ("DT measurement noise", 1, {"digital_twin.csi_estimation_error_db": 3.0,
                                               "digital_twin.position_measurement_std_m": 5.0}),
}
# Value of each sweep in the main configuration (its default point).
MAIN_POINT = {"mMTC devices": 30, "FBS speed (m/s)": 10, "eMBB ON fraction (same mean load)": 0.5,
              "DT sync interval (ms)": 10, "DT measurement noise": 0}
WORKERS = {"mmtc_120": 3}       # large per-UE states for A: fewer parallel jobs to bound memory


def run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", default=None, help="scenario names (and/or 'ablations')")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    runner = [sys.executable, "-u", "scripts/run_multislice_experiments.py"]
    start = time.time()

    if args.only is None or "ablations" in args.only:
        out = PROJECT_ROOT / "results/multislice_v3_ablations"
        if (out / "summary.json").exists():
            print("ablations: done, skipping", flush=True)
        else:
            run([*runner, "--workers", str(args.workers), "--methods", "B-noMob", "B-noViol", "--output-dir", str(out)])

    for name, (sweep, value, overrides) in SCENARIOS.items():
        if args.only is not None and name not in args.only:
            continue
        out = PROJECT_ROOT / "results/multislice_stress" / name
        if (out / "summary.json").exists():
            print(f"{name}: done, skipping", flush=True)
            continue
        sets = [f"{k}={json.dumps(v)}" for k, v in overrides.items()]
        run([*runner, "--workers", str(WORKERS.get(name, args.workers)), "--seeds", *map(str, STRESS_SEEDS),
             "--methods", *STRESS_METHODS, "--set", *sets, "--output-dir", str(out)])
        (out / "scenario.json").write_text(json.dumps({"name": name, "sweep": sweep, "value": value,
                                                       "overrides": overrides}, indent=2), encoding="utf-8")
    print(f"\nAll requested stages finished in {(time.time() - start) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
