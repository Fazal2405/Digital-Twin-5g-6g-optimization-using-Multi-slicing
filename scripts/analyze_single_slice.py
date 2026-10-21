"""Final table, paired statistics and figure for the corrected single-slice comparison.

Inputs (all written by scripts/run_all_experiments.py):
  results/comparison_corrected/*/summary.json   learned methods (per training seed, per evaluation episode)
  results/comparison/summary.csv                original pre-correction single-run numbers (context only)
Fixed policies (static equal split, Proportional Fairness) are deterministic, so
their per-episode values are recomputed here on the same evaluation seeds.

  python scripts/analyze_single_slice.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.baselines import ProportionalFairPolicy
from src.baselines.runner import run_static_equal_split, summarize
from src.config import load_config
from src.environment import DirectNetworkEnvironment
from src.experiments.statistics import bootstrap_ci, holm, paired_comparison, verdict

FOLDER = Path("results/comparison_corrected")
EVAL_SEED_BASE = 42 + 10_000
DIRECTION = {"average_latency_s": -1, "throughput_mbps": +1, "resource_utilization": 0, "jitter_s": -1}
# 0 = reported as context only, not tested (same traffic in less bandwidth-time is not "worse").
LABELS = {"average_latency_s": ("Latency (ms)", 1e3, 1), "throughput_mbps": ("Delivered throughput (Mb/s)", 1, 2),
          "resource_utilization": ("Resource utilization (%)", 100, 1), "jitter_s": ("Jitter (ms)", 1e3, 1)}
ORDER = ["DT-DDPG", "Standalone DDPG", "DQN", "Q-learning", "Proportional Fairness",
         "Static equal split (20 dBm)", "Static equal split (23 dBm)"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"DT-DDPG": "#2a78d6", "Standalone DDPG": "#eb6834", "DQN": "#1baf7a", "Q-learning": "#eda100",
          "Proportional Fairness": "#e87ba4", "Static equal split (20 dBm)": "#008300",
          "Static equal split (23 dBm)": "#6250d6"}


def fixed_policy_values(config: dict) -> dict[str, dict[str, dict[None, dict[int, float]]]]:
    n = config["baselines"]["evaluation_episodes"]
    out: dict[str, dict] = {}
    for label, power in (("Static equal split (20 dBm)", None), ("Static equal split (23 dBm)", config["power"]["max_dbm"])):
        episodes = [run_static_equal_split(config, EVAL_SEED_BASE + i, power)[0] for i in range(n)]
        out[label] = {m: {None: {i: e[m] for i, e in enumerate(episodes)}} for m in DIRECTION}
    episodes = []
    for i in range(n):
        env = DirectNetworkEnvironment(config)
        env.reset(EVAL_SEED_BASE + i)
        policy = ProportionalFairPolicy(env.physical)
        while True:
            _, _, done, _ = env.apply_allocation(policy.select(env.snapshot))
            policy.observe(env.snapshot)
            if done:
                break
        episodes.append(summarize(env.history))
    out["Proportional Fairness"] = {m: {None: {i: e[m] for i, e in enumerate(episodes)}} for m in DIRECTION}
    return out


def learned_values() -> tuple[dict, dict]:
    data, seeds = {}, {}
    for path in sorted(FOLDER.glob("*/summary.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for label, per_seed in payload["raw_learned"].items():
            # A method's seeds may be spread over several runs/folders (e.g. one seed per machine): merge them.
            train_seeds = payload["meta"]["train_seeds"]
            if set(train_seeds) & set(seeds.get(label, [])):
                raise ValueError(f"{label}: training seed(s) {set(train_seeds) & set(seeds[label])} found twice ({path})")
            seeds[label] = sorted([*seeds.get(label, []), *train_seeds])
            entry = data.setdefault(label, {m: {} for m in DIRECTION})
            for m in DIRECTION:
                entry[m].update({s: {i: ep[m] for i, ep in enumerate(eps)} for s, eps in zip(train_seeds, per_seed)})
    return data, seeds


def main() -> None:
    config = load_config("configs/paper_config.yaml")
    data, seeds = learned_values()
    data.update(fixed_policy_values(config))
    methods = [m for m in ORDER if m in data]

    # Final table
    original = {}
    original_path = Path("results/comparison/summary.csv")
    if original_path.exists():
        with original_path.open(encoding="utf-8") as stream:
            original = {r["method"]: r for r in csv.DictReader(stream)}
    lines = ["| Method | " + " | ".join(LABELS[m][0] for m in DIRECTION) + " | Original latency (ms, pre-fix) |",
             "|---|" + "---:|" * (len(DIRECTION) + 1)]
    for method in methods:
        cells = []
        for metric in DIRECTION:
            per = data[method][metric]
            sc = sorted(next(iter(per.values())))
            per_scenario = np.array([[per[s][i] for i in sc] for s in per]).mean(axis=0)
            low, high = bootstrap_ci(per_scenario)
            _, scale, d = LABELS[metric]
            extra = ""
            if None not in per:
                extra = f" (σ_seed {np.std([np.mean(list(v.values())) for v in per.values()]) * scale:.{d}f})"
            cells.append(f"{per_scenario.mean() * scale:.{d}f} [{low * scale:.{d}f}, {high * scale:.{d}f}]{extra}")
        before = original.get(method, {}).get("average_latency_s_mean")
        cells.append(f"{float(before) * 1e3:.1f}" if before else "–")
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    lines += ["", "Mean over the 10 held-out evaluation episodes [95% bootstrap CI]; learned methods averaged over "
              f"training seeds {', '.join(str(s) for s in sorted({x for v in seeds.values() for x in v}))} first (σ_seed = std of "
              "per-seed means). Throughput is delivered traffic and utilization is time-weighted used bandwidth "
              "(docs/baseline_corrections.md, B3), so these columns are not comparable with the pre-fix numbers. "
              "The last column is the original single-run result before the corrections."]
    (FOLDER / "final_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Paired statistics: DT-DDPG against every other method
    rows = []
    for other in [m for m in methods if m != "DT-DDPG"]:
        if "DT-DDPG" not in data:
            break
        group = [{"comparison": f"DT-DDPG vs {other}", "metric": metric,
                  **paired_comparison(data["DT-DDPG"][metric], data[other][metric], DIRECTION[metric])}
                 for metric in DIRECTION if DIRECTION[metric] != 0]
        for row, adjusted in zip(group, holm([r["p_value"] for r in group])):
            row["p_holm"] = adjusted
            row["verdict"] = verdict(row)
        rows += group
    with (FOLDER / "statistics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    md = ["# Corrected single-slice comparison: paired tests (DT-DDPG vs each method)", "",
          "Paired over the 10 held-out evaluation episodes. Improvement > 0 means DT-DDPG is better. "
          "Holm adjustment within each comparison; **verified** needs Holm p < 0.05, CI excluding 0 and "
          "agreement across every training-seed pairing.", ""]
    for comparison in dict.fromkeys(r["comparison"] for r in rows):
        md += [f"## {comparison}", "", "| Metric | DT-DDPG | other | improvement | 95% CI | p (Holm) | seed agreement | verdict |",
               "|---|---:|---:|---:|---|---:|---:|---|"]
        for r in [r for r in rows if r["comparison"] == comparison]:
            label, scale, d = LABELS[r["metric"]]
            f = lambda x: f"{x * scale:.{d}f}"  # noqa: E731
            md.append(f"| {label} | {f(r['first_mean'])} | {f(r['second_mean'])} | {f(r['improvement'])} | "
                      f"[{f(r['ci_low'])}, {f(r['ci_high'])}] | {r['p_holm']:.4f} | {r['seed_agreement']:.2f} | {r['verdict']} |")
        md.append("")
    (FOLDER / "statistics.md").write_text("\n".join(md), encoding="utf-8")

    # Figure
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    y = np.arange(len(methods))[::-1]
    for ax, metric in zip(axes, DIRECTION):
        label, scale, _ = LABELS[metric]
        for yi, method in zip(y, methods):
            per = data[method][metric]
            seed_means = np.array([np.mean(list(v.values())) for v in per.values()]) * scale
            ax.barh(yi, seed_means.mean(), height=0.6, color=COLORS[method])
            if None not in per:
                ax.scatter(seed_means, np.full(seed_means.size, yi), s=12, color=INK, zorder=3)
            ax.text(seed_means.max(), yi, f"  {seed_means.mean():.3g}", va="center", fontsize=7, color=MUTED)
        ax.set_yticks(y, methods if metric == "average_latency_s" else [""] * len(methods))
        ax.set_title(label, fontsize=9, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_axisbelow(True)
    fig.suptitle("Corrected single-slice comparison (original paper setting). Bars: mean over training seeds; "
                 "dots: individual training seeds; held-out evaluation episodes are shared by all methods.",
                 fontsize=9, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FOLDER / "comparison.png", dpi=160)
    plt.close(fig)
    for r in rows:
        print(f"{r['comparison']:40s} {r['metric']:22s} {r['improvement']:+.5f} [{r['ci_low']:+.5f}, {r['ci_high']:+.5f}] "
              f"p_holm={r['p_holm']:.4f} agree={r['seed_agreement']:.2f} {r['verdict']}")
    print(f"Written to {FOLDER}")


if __name__ == "__main__":
    main()
