"""Evaluate an extra rule-based method on finished multi-slice runs, without retraining.

Rules are deterministic and need no training, so a rule added after a run can be
evaluated on exactly the same configuration (read from that run's
run_metadata.json, including stress overrides) and the same test scenarios.
Rows go to ``eval_raw_addon.csv`` next to ``eval_raw.csv``; the original files
are never modified. scripts/make_multislice_report.py reads both.

  python scripts/add_rule_to_results.py --rule "PF2: Proportional Fairness, packet-level activation"
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.multislice_runner import RULE_METHODS, evaluate_rule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rule", required=True, choices=list(RULE_METHODS))
    parser.add_argument("--folders", nargs="+",
                        default=["results/multislice_v1_fair", *sorted(str(p.parent.relative_to(PROJECT_ROOT))
                                 for p in (PROJECT_ROOT / "results/multislice_stress").glob("*/run_metadata.json"))])
    args = parser.parse_args()
    for folder in map(lambda f: PROJECT_ROOT / f, args.folders):
        meta = json.loads((folder / "run_metadata.json").read_text(encoding="utf-8"))
        config = meta["config"]                      # the exact configuration of that run
        addon = folder / "eval_raw_addon.csv"
        existing = list(csv.DictReader(addon.open(encoding="utf-8"))) if addon.exists() else []
        if any(r["method"] == args.rule for r in existing):
            print(f"{folder.relative_to(PROJECT_ROOT)}: {args.rule} already present, skipping")
            continue
        rows = evaluate_rule(args.rule, config)
        assert [r["scenario"] for r in rows] == meta["evaluation_scenarios"]
        for row in rows:
            row.update({"method": args.rule, "training_seed": ""})
        all_rows = existing + rows
        fields = list(dict.fromkeys(k for r in all_rows for k in r))
        with addon.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(all_rows)
        served = sum(r["served_fraction_embb"] for r in rows) / len(rows)
        late = sum(r["urllc_violation_rate"] for r in rows) / len(rows)
        print(f"{folder.relative_to(PROJECT_ROOT)}: eMBB served {served * 100:.1f}%, URLLC late {late * 100:.2f}%")


if __name__ == "__main__":
    main()
