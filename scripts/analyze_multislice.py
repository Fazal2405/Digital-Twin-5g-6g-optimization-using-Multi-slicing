"""Statistical summary of a finished multi-slice run (reads eval_raw.csv only).

Produces, in the run folder:
  statistics.csv / statistics.md   paired tests for each planned comparison
  final_table.md                   per-method means with scenario-level 95% CIs
  decomposition.png                A-vs-B gap split into reward and structure effects
  twin_effect.png                  paired effect of DT prediction (B, C, D)

Planned comparisons (fixed before the results were inspected):
  proposed vs. others   B vs A, C, C2, D
  twin prediction       B vs B-noDT, C vs C-noDT, D vs D-noDT
  A-vs-B decomposition  A-SR vs A, B vs B-Eq16 (reward effect);
                        B-Eq16 vs A, B vs A-SR (structure effect); A vs A-static

Holm adjustment is applied within each comparison across its metrics.

  python scripts/analyze_multislice.py --input results/multislice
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

from src.experiments.statistics import METRIC_DIRECTION, bootstrap_ci, holm, paired_comparison, verdict

COMPARISONS = [
    ("proposed vs. others", "B", "A"), ("proposed vs. others", "B", "C"),
    ("proposed vs. others", "B", "C2"), ("proposed vs. others", "B", "D"),
    ("twin prediction", "B", "B-noDT"), ("twin prediction", "C", "C-noDT"), ("twin prediction", "D", "D-noDT"),
    ("decomposition: reward", "A-SR", "A"), ("decomposition: reward", "B", "B-Eq16"),
    ("decomposition: structure", "B-Eq16", "A"), ("decomposition: structure", "B", "A-SR"),
    ("decomposition: learning", "A", "A-static"),
]
METRICS = [*METRIC_DIRECTION, "resource_utilization"]   # utilization: context only, not tested
LABELS = {
    "throughput_mbps": ("Throughput (Mb/s)", 1, 1), "served_fraction_embb": ("eMBB served fraction", 1, 3),
    "p95_delay_ms_embb": ("eMBB p95 delay (ms)", 1, 1), "mean_delay_ms_embb": ("eMBB mean delay (ms)", 1, 1),
    "urllc_violation_rate": ("URLLC violations (%)", 100, 2), "mean_delay_ms_urllc": ("URLLC mean delay (ms)", 1, 2),
    "delivery_ratio_mmtc": ("mMTC delivery ratio", 1, 3), "resource_utilization": ("Utilization", 1, 3),
    "slice_fairness_jain": ("Slice fairness (Jain)", 1, 3), "mean_slice_reward": ("Slice reward", 1, 3),
    "mean_paper_reward": ("Eq. 16 reward", 1, 3),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"A": "#2a78d6", "B": "#eb6834", "A-SR": "#6250d6", "B-Eq16": "#e34948"}


def short(method: str) -> str:
    return method.split(":")[0]


def load(path: Path) -> dict[str, dict]:
    """method short name -> {"name": full, "values": {metric: {seed|None: {scenario: value}}}}"""
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    data: dict[str, dict] = {}
    for row in rows:
        key = short(row["method"])
        entry = data.setdefault(key, {"name": row["method"], "values": {m: {} for m in METRICS}})
        seed = int(row["training_seed"]) if row["training_seed"] not in ("", None) else None
        for metric in METRICS:
            if row.get(metric, "") != "":
                entry["values"][metric].setdefault(seed, {})[int(row["scenario"])] = float(row[metric])
    return data


def run_tests(data: dict[str, dict]) -> list[dict]:
    rows = []
    for family, first, second in COMPARISONS:
        if first not in data or second not in data:
            continue
        group = []
        for metric in METRIC_DIRECTION:
            a, b = data[first]["values"][metric], data[second]["values"][metric]
            if not a or not b:
                continue
            result = paired_comparison(a, b, METRIC_DIRECTION[metric])
            group.append({"family": family, "comparison": f"{first} vs {second}", "metric": metric, **result})
        for row, adjusted in zip(group, holm([r["p_value"] for r in group])):
            row["p_holm"] = adjusted
            row["verdict"] = verdict(row)
        rows += group
    return rows


def write_statistics(rows: list[dict], folder: Path) -> None:
    with (folder / "statistics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Paired comparisons on held-out scenarios",
        "",
        "`improvement` is first minus second in the metric's better direction (positive = first is better),",
        "averaged over the shared evaluation scenarios after averaging learned methods over training seeds.",
        "CI: 95% percentile bootstrap over scenarios. p: exact sign-flip test; p (Holm): adjusted within the",
        "comparison across its metrics. Seed agreement: share of training-seed pairings with the same sign.",
        "**verified** requires Holm p < 0.05, a CI excluding 0 and agreement across every seed pairing.",
        "",
    ]
    for comparison in dict.fromkeys(r["comparison"] for r in rows):
        group = [r for r in rows if r["comparison"] == comparison]
        lines += [f"## {comparison}  ({group[0]['family']})", "",
                  "| Metric | first | second | improvement | 95% CI | p | p (Holm) | seed agreement | verdict |",
                  "|---|---:|---:|---:|---|---:|---:|---:|---|"]
        for r in group:
            label, scale, digits = LABELS[r["metric"]]
            f = lambda x: f"{x * scale:.{digits}f}"  # noqa: E731
            lines.append(
                f"| {label} | {f(r['first_mean'])} | {f(r['second_mean'])} | {f(r['improvement'])} | "
                f"[{f(r['ci_low'])}, {f(r['ci_high'])}] | {r['p_value']:.4f} | {r['p_holm']:.4f} | "
                f"{r['seed_agreement']:.2f} ({r['seed_pairs']}) | {r['verdict']} |")
        lines.append("")
    (folder / "statistics.md").write_text("\n".join(lines), encoding="utf-8")


def final_table(data: dict[str, dict], folder: Path) -> None:
    order = ["B", "B-noDT", "A", "C", "C2", "D", "C-noDT", "D-noDT", "A-SR", "B-Eq16", "A-static"]
    keys = ["throughput_mbps", "served_fraction_embb", "p95_delay_ms_embb", "urllc_violation_rate",
            "delivery_ratio_mmtc", "resource_utilization", "slice_fairness_jain", "mean_slice_reward"]
    lines = ["| Method | " + " | ".join(LABELS[k][0] for k in keys) + " |", "|---|" + "---:|" * len(keys)]
    for key in [k for k in order if k in data]:
        cells = []
        for metric in keys:
            per_seed = data[key]["values"][metric]
            scenarios = sorted(next(iter(per_seed.values())))
            per_scenario = np.array([[per_seed[s][sc] for sc in scenarios] for s in per_seed]).mean(axis=0)
            low, high = bootstrap_ci(per_scenario)
            _, scale, digits = LABELS[metric]
            seed_std = ""
            if None not in per_seed:
                seed_std = f" (σ_seed {np.std([np.mean(list(v.values())) for v in per_seed.values()]) * scale:.{digits}f})"
            cells.append(f"{per_scenario.mean() * scale:.{digits}f} [{low * scale:.{digits}f}, {high * scale:.{digits}f}]{seed_std}")
        lines.append(f"| {data[key]['name']} | " + " | ".join(cells) + " |")
    lines += ["", "Mean over the shared held-out scenarios [95% bootstrap CI over scenarios]. Learned methods are "
              "averaged over training seeds first; σ_seed is the standard deviation of the per-seed means. "
              "Rule-based methods have no training seed."]
    (folder / "final_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_axisbelow(True)


def decomposition_figure(data: dict[str, dict], folder: Path) -> None:
    cells = [k for k in ("A", "A-SR", "B-Eq16", "B") if k in data]
    if len(cells) < 4:
        return
    panels = [("served_fraction_embb", 1), ("urllc_violation_rate", 100), ("delivery_ratio_mmtc", 1),
              ("mean_slice_reward", 1)]
    references = [("C", "C: equal split"), ("A-static", "A-static: constant equal action")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (metric, scale) in zip(axes, panels):
        x = np.arange(len(cells))
        for xi, key in zip(x, cells):
            seed_means = np.array([np.mean(list(v.values())) for v in data[key]["values"][metric].values()]) * scale
            ax.bar(xi, seed_means.mean(), width=0.62, color=COLORS[key])
            ax.scatter(np.full(seed_means.size, xi), seed_means, s=14, color=INK, zorder=3)
            ax.text(xi, seed_means.mean(), f"{seed_means.mean():.3g}\n", ha="center", va="bottom", fontsize=7, color=MUTED)
        for (ref, label), dash in zip(references, ("--", ":")):
            if ref in data:
                value = np.mean(list(next(iter(data[ref]["values"][metric].values())).values())) * scale
                ax.axhline(value, color=MUTED, lw=1, ls=dash, label=label)
        ax.set_xticks(x, cells)
        ax.set_title(LABELS[metric][0], fontsize=9, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        style(ax)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle("A-vs-B gap by component. A = original per-UE structure + Eq. 16 reward; A-SR = original structure + "
                 "slice reward;\nB-Eq16 = slice structure + Eq. 16 reward; B = slice structure + slice reward. "
                 "Bars: mean of training seeds; dots: individual seeds.", fontsize=8.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(folder / "decomposition.png", dpi=160)
    plt.close(fig)


def twin_figure(rows: list[dict], folder: Path) -> None:
    pairs = [c for c in ("B vs B-noDT", "C vs C-noDT", "D vs D-noDT") if any(r["comparison"] == c for r in rows)]
    if not pairs:
        return
    panels = ["served_fraction_embb", "urllc_violation_rate", "delivery_ratio_mmtc", "mean_slice_reward"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.8))
    for ax, metric in zip(axes, panels):
        _, scale, _ = LABELS[metric]
        y = np.arange(len(pairs))[::-1]
        for yi, pair in zip(y, pairs):
            r = next(r for r in rows if r["comparison"] == pair and r["metric"] == metric)
            ax.plot([r["ci_low"] * scale, r["ci_high"] * scale], [yi, yi], color=INK, lw=2)
            ax.scatter(r["improvement"] * scale, yi, s=36, color=INK, zorder=3)
        ax.axvline(0, color=MUTED, lw=1, ls="--")
        ax.set_yticks(y, [p.replace(" vs ", " − ") for p in pairs])
        ax.set_title(f"{LABELS[metric][0]}: gain from prediction", fontsize=8.5, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        style(ax)
    fig.suptitle("Effect of Digital-Twin prediction (paired over held-out scenarios; dot = mean gain in the better "
                 "direction, bar = 95% CI). Right of 0 = prediction helps.", fontsize=8.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(folder / "twin_effect.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/multislice")
    args = parser.parse_args()
    folder = Path(args.input)
    data = load(folder / "eval_raw.csv")
    rows = run_tests(data)
    write_statistics(rows, folder)
    final_table(data, folder)
    decomposition_figure(data, folder)
    twin_figure(rows, folder)
    for r in rows:
        if r["metric"] in ("served_fraction_embb", "urllc_violation_rate", "delivery_ratio_mmtc", "mean_slice_reward"):
            print(f"{r['comparison']:16s} {r['metric']:22s} {r['improvement']:+.4f} "
                  f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] p_holm={r['p_holm']:.4f} agree={r['seed_agreement']:.2f} {r['verdict']}")
    print(f"Statistics written to {folder}")


if __name__ == "__main__":
    main()
