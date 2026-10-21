"""Figures and a Markdown table from saved multi-slice experiment outputs.

Reads only files written by run_multislice_experiments.py (plus the saved
checkpoints for the queue-evolution figure); nothing here is hand-entered.

  python scripts/plot_multislice.py --input results/multislice
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Reference categorical palette (fixed order, one slot per method, never cycled).
METHOD_COLORS = {
    "A": "#2a78d6", "B": "#eb6834", "B-noDT": "#1baf7a", "C": "#eda100", "C2": "#e87ba4", "D": "#008300",
    "A-SR": "#6250d6", "B-Eq16": "#e34948",
}
# The main comparison shows the compared methods only; diagnostics (A-SR, B-Eq16,
# A-static, *-noDT rules) have their own figures in scripts/analyze_multislice.py.
MAIN_METHODS = ("B", "B-noDT", "A", "C", "C2", "D")
SLICE_COLORS = {"embb": "#2a78d6", "urllc": "#eb6834", "mmtc": "#1baf7a"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def short(method: str) -> str:
    return method.split(":")[0]


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


PANELS = [
    ("served_fraction_embb", "eMBB served fraction", 1.0),
    ("throughput_mbps", "Aggregate throughput (Mb/s)", 1.0),
    ("urllc_violation_rate", "URLLC deadline violation rate (%)", 100.0),
    ("delivery_ratio_mmtc", "mMTC delivery ratio (50 ms budget)", 1.0),
    ("resource_utilization", "Resource utilization (used RB-slots)", 1.0),
    ("p95_delay_ms_embb", "eMBB 95th-percentile delay (ms)", 1.0),
]


def comparison_figure(summary: list[dict], out: Path) -> None:
    summary = [row for row in summary if short(row["method"]) in MAIN_METHODS]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.2))
    labels = [row["method"] for row in summary]
    y = np.arange(len(labels))[::-1]
    for ax, (key, title, scale) in zip(axes.ravel(), PANELS):
        means = np.array([float(r[f"{key}_mean"]) for r in summary]) * scale
        stds = np.array([float(r[f"{key}_std"]) for r in summary]) * scale
        colors = [METHOD_COLORS[short(m)] for m in labels]
        ax.barh(y, means, xerr=stds, color=colors, height=0.6, error_kw={"ecolor": INK, "lw": 1, "capsize": 2})
        ax.set_yticks(y, [short(m) for m in labels])
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        for yi, value, spread in zip(y, means, stds):
            ax.text(value + spread, yi, f"  {value:.3g}", va="center", fontsize=7, color=MUTED)
        ax.set_xlim(0, max(1e-9, float(np.max(means + stds))) * 1.18)
        style(ax)
    legend = "  ".join(f"{short(m)} = {m.split(': ', 1)[1]}" for m in labels)
    fig.text(0.01, 0.005, legend + ".  Bars: mean; whiskers: std across training seeds (learned) or scenarios (rules).",
             fontsize=7, color=MUTED)
    fig.suptitle("Multi-slice comparison on held-out paired scenarios", fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def training_figure(curves: list[dict], out: Path, window: int = 10) -> None:
    keys = [("mean_slice_reward", "Slice-aware reward (per-slot mean)"),
            ("served_fraction_embb", "eMBB served fraction"),
            ("urllc_violation_rate", "URLLC violation rate")]
    methods = list(dict.fromkeys(row["method"] for row in curves))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (key, title) in zip(axes, keys):
        for method in methods:
            seeds = sorted({row["seed"] for row in curves if row["method"] == method})
            series = np.array([[float(r[key]) for r in curves if r["method"] == method and r["seed"] == s] for s in seeds])
            kernel = np.ones(window) / window
            smooth = np.array([np.convolve(s, kernel, mode="valid") for s in series])
            x = np.arange(smooth.shape[1]) + window
            mean, std = smooth.mean(axis=0), smooth.std(axis=0)
            color = METHOD_COLORS[short(method)]
            ax.plot(x, mean, color=color, lw=2, label=short(method))
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15, lw=0)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("training episode", fontsize=8, color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Training curves ({window}-episode moving average; band = std across training seeds)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def queue_figure(input_dir: Path, out: Path) -> None:
    """Per-slice backlog over one held-out scenario, re-run from saved checkpoints."""
    import json
    import torch
    from src.environment.multislice_env import RULES, MultiSliceEnvironment, run_rule
    from src.experiments.multislice_runner import LEARNED_METHODS, make_agent

    meta = json.loads((input_dir / "run_metadata.json").read_text(encoding="utf-8"))
    config = meta["config"]
    scenario = meta["evaluation_scenarios"][0]
    seed = meta["training_seeds"][0]
    traces = {}
    for method, factory in LEARNED_METHODS.items():
        if short(method) not in MAIN_METHODS:
            continue
        checkpoint = input_dir / "checkpoints" / f"{short(method)}_seed{seed}.pt"
        if not checkpoint.exists():
            continue
        env = factory(config)
        agent = make_agent(env, config, seed)
        agent.load_checkpoint(checkpoint)
        state, log = env.reset(scenario), []
        while True:
            state, _, done, info = env.step(agent.act(state, explore=False))
            log.append(info)
            if done:
                break
        traces[short(method)] = log
    env = MultiSliceEnvironment(config)
    for label, rule in (("C", "Equal split"), ("D", "Queue-aware priority")):
        traces[label] = run_rule(env, RULES[rule], scenario)[1]
    names = [("embb", "eMBB backlog (kbit)"), ("urllc", "URLLC backlog (kbit)"), ("mmtc", "mMTC backlog (kbit)")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for ax, (slice_name, title) in zip(axes, names):
        for label, log in traces.items():
            ax.plot([x[f"backlog_kbit_{slice_name}"] for x in log], color=METHOD_COLORS[label], lw=1.6, label=label)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("slot (1 ms)", fontsize=8, color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Queue evolution, held-out scenario {scenario} (learned agents: training seed {seed})",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


TABLE_KEYS = [
    ("throughput_mbps", "Throughput (Mb/s)", 1, 1),
    ("served_fraction_embb", "eMBB served", 1, 3),
    ("p95_delay_ms_embb", "eMBB p95 delay (ms)", 1, 1),
    ("urllc_violation_rate", "URLLC violations (%)", 100, 2),
    ("mean_delay_ms_urllc", "URLLC mean delay (ms)", 1, 2),
    ("delivery_ratio_mmtc", "mMTC delivery", 1, 3),
    ("resource_utilization", "Utilization", 1, 3),
    ("slice_fairness_jain", "Slice fairness (Jain)", 1, 3),
    ("slo_met_embb", "eMBB SLO met", 1, 2),
    ("slo_met_urllc", "URLLC SLO met", 1, 2),
    ("slo_met_mmtc", "mMTC SLO met", 1, 2),
    ("mean_slice_reward", "Slice reward", 1, 3),
]


def markdown_table(summary: list[dict], out: Path) -> None:
    head = "| Method | " + " | ".join(label for _, label, _, _ in TABLE_KEYS) + " |"
    rule = "|---|" + "---:|" * len(TABLE_KEYS)
    lines = [head, rule]
    for row in summary:
        cells = []
        for key, _, scale, digits in TABLE_KEYS:
            mean, std = float(row[f"{key}_mean"]) * scale, float(row[f"{key}_std"]) * scale
            cells.append(f"{mean:.{digits}f} ± {std:.{digits}f}")
        lines.append(f"| {row['method']} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Mean ± std; std is across training seeds for learned methods and across the 10 evaluation "
                 "scenarios for rule-based methods (see `variability_over` in summary.csv).")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/multislice")
    parser.add_argument("--skip-queue", action="store_true")
    args = parser.parse_args()
    folder = Path(args.input)
    summary = read_csv(folder / "summary.csv")
    comparison_figure(summary, folder / "comparison.png")
    markdown_table(summary, folder / "summary_table.md")
    curves_path = folder / "training_curves.csv"
    if curves_path.exists() and curves_path.stat().st_size:
        training_figure(read_csv(curves_path), folder / "training_curves.png")
    if not args.skip_queue:
        queue_figure(folder, folder / "queue_evolution.png")
    print(f"Figures written to {folder}")


if __name__ == "__main__":
    main()
