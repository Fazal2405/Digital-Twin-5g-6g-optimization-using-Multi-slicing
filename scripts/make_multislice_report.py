"""Final tables, statistics and figures for the multi-slice study (all methods).

Reads only saved experiment outputs; nothing is hand-entered. Missing inputs are
skipped and listed, so the script can run before every stress test is finished.

Inputs (all evaluated on the same 30 held-out test scenarios 900000-900029)
  results/multislice_v1_fair/          A, S, B, B-S, B-N, B+, B-noDT and rules (seeds 0-4)
  results/multislice_v2_tuned_test/    B-T (seeds 0-4)
  results/multislice_v3_ablations/     B-noMob, B-noViol (seeds 0-4)
  results/multislice_stress/<name>/    stress scenarios (seeds 0-2)
  results/multislice_reward_tuning/    validation-only tuning table
  results/multislice_v0_asis/          A-vs-B decomposition (older run: 3 seeds, 10 scenarios)

Outputs: results/final_report/{tables,figures}/

Statistics: every comparison is paired by test scenario (a learned method's
scenario value is its mean over training seeds). Sign-flip permutation test
(Monte Carlo, 200,000 flips, for n = 30), percentile-bootstrap 95% CI, Holm
adjustment across the metrics of one comparison, and seed agreement (the share
of training-seed pairings with the same sign). "verified" requires p_Holm < 0.05,
a CI excluding 0 and seed agreement 1.0.

  python scripts/make_multislice_report.py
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

from scripts.run_multislice_stress import MAIN_POINT, SCENARIOS, STRESS_SEEDS
from src.experiments.statistics import holm, paired_comparison, verdict

R = PROJECT_ROOT / "results"
OUT = R / "final_report"
MAIN_RUNS = ["multislice_v1_fair", "multislice_v2_tuned_test", "multislice_v3_ablations"]

# Short label -> full method name prefix used in eval_raw.csv
SHORT = ["A", "S", "B", "B-T", "B-S", "B-N", "B+", "B-noDT", "B-noMob", "B-noViol",
         "D", "PF", "PF2", "C2", "C", "D-noDT", "C-noDT", "A-static", "D-ref"]
NAMES = {
    "A": "A: original DT-DDPG", "S": "S: standalone DDPG", "B": "B: proposed multi-slice DT-DDPG",
    "B-T": "B-T: B + tuned reward", "B-S": "B-S: B + finer lane control", "B-N": "B-N: B + lane-need info",
    "B+": "B+: B-S + B-N", "B-noDT": "B-noDT: B without DT prediction", "B-noMob": "B-noMob: B without FBS position",
    "B-noViol": "B-noViol: B without URLLC penalty", "D": "D: queue-aware rule", "PF": "PF: proportional fairness (v1, expected-data activation)",
    "PF2": "PF2: proportional fairness (packet activation)",
    "C2": "C2: static load-proportional", "C": "C: equal split", "D-noDT": "D-noDT: rule D without DT prediction",
    "C-noDT": "C-noDT: equal split without DT prediction", "A-static": "A-static: constant per-UE action",
    "D-ref": "D-ref: rule D, perfect information (reference)",
}
# Methods trained with non-default reward weights: their logged slice reward uses other weights.
OTHER_WEIGHTS = {"B-T", "B-noViol"}

# (column, label, scale, better: +1 higher / -1 lower / 0 context only)
METRICS = [
    ("served_fraction_embb", "eMBB served (%)", 100, +1),
    ("throughput_mbps_embb", "eMBB throughput (Mb/s)", 1, +1),
    ("p95_delay_ms_embb", "eMBB p95 delay (ms)", 1, -1),
    ("mean_delay_ms_embb", "eMBB mean delay (ms)", 1, -1),
    ("urllc_violation_rate", "URLLC late/lost (%)", 100, -1),
    ("p95_delay_ms_urllc", "URLLC p95 delay (ms)", 1, -1),
    ("delivery_ratio_mmtc", "mMTC delivered (%)", 100, +1),
    ("slice_fairness_jain", "Slice fairness (Jain)", 1, +1),
    ("resource_utilization", "Resource utilization (%)", 100, 0),
    ("throughput_mbps", "Total throughput (Mb/s)", 1, 0),
    ("slo_met_embb", "eMBB SLO met (% episodes)", 100, 0),
    ("slo_met_urllc", "URLLC SLO met (% episodes)", 100, 0),
    ("slo_met_mmtc", "mMTC SLO met (% episodes)", 100, 0),
    ("mean_slice_reward", "Slice reward (default weights)", 1, 0),
]
TESTED = ["served_fraction_embb", "p95_delay_ms_embb", "urllc_violation_rate", "delivery_ratio_mmtc", "slice_fairness_jain"]
DIRECTION = {m: d for m, _, _, d in METRICS}
LABEL = {m: (lab, s) for m, lab, s, _ in METRICS}

PLANNED = [   # (family, first, second) -- fixed before the results were analysed
    ("Proposed vs original", "B", "A"), ("Proposed vs original", "B", "S"), ("Proposed vs original", "B-T", "A"),
    ("Proposed vs baselines", "B", "D"), ("Proposed vs baselines", "B", "PF"), ("Proposed vs baselines", "B", "C2"),
    ("Proposed vs baselines", "B", "PF2"), ("Proposed vs baselines", "B", "C"), ("Proposed vs baselines", "B-T", "D"),
    ("Proposed vs baselines", "B-T", "PF2"),
    ("Changes to B", "B-T", "B"), ("Changes to B", "B-S", "B"), ("Changes to B", "B-N", "B"), ("Changes to B", "B+", "B"),
    ("Ablations (B vs B without X)", "B", "B-noDT"), ("Ablations (B vs B without X)", "B", "B-noMob"),
    ("Ablations (B vs B without X)", "B", "B-noViol"),
]

# Fixed categorical colours (one per method, never cycled); D-ref is a neutral reference.
COLOR = {"A": "#2a78d6", "B": "#eb6834", "B-T": "#1baf7a", "D": "#eda100", "PF": "#e87ba4", "S": "#008300",
         "C2": "#6250d6", "PF2": "#e34948", "D-ref": "#8a8984"}
# Eight categorical slots are used; C (equal split) and the no-DT rules appear in tables only.
MARK = {"A": "o", "B": "s", "B-T": "D", "D": "^", "PF": "v", "S": "P", "C2": "X", "PF2": "<", "D-ref": "*"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 220,
                     "figure.facecolor": "white"})

missing: list[str] = []


# ------------------------------------------------------------------ loading
def read_eval(folder: Path) -> dict[str, dict[str | None, dict[int, dict[str, float]]]]:
    """{short label: {training seed or None: {scenario: {metric: value}}}}"""
    path = folder / "eval_raw.csv"
    if not path.exists():
        missing.append(str(path.relative_to(PROJECT_ROOT)))
        return {}
    out: dict = {}
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    addon = folder / "eval_raw_addon.csv"            # rules evaluated later by scripts/add_rule_to_results.py
    if addon.exists():
        rows += list(csv.DictReader(addon.open(encoding="utf-8")))
    for row in rows:
        short = row["method"].split(":")[0]
        seed = row["training_seed"] or None
        values = {}
        for metric, *_ in METRICS:
            text = row.get(metric, "")
            values[metric] = float(text) if text not in ("", "nan", None) else np.nan
        out.setdefault(short, {}).setdefault(seed, {})[int(row["scenario"])] = values
    return out


def merge(*parts: dict) -> dict:
    merged: dict = {}
    for part in parts:
        for short, seeds in part.items():
            if short in merged:
                raise ValueError(f"{short} appears in two result folders")
            merged[short] = seeds
    return merged


def per_metric(data: dict, short: str, metric: str) -> dict:
    return {seed: {sc: v[metric] for sc, v in scen.items()} for seed, scen in data[short].items()}


def seed_means(data: dict, short: str, metric: str) -> np.ndarray:
    return np.array([np.nanmean([v[metric] for v in scen.values()]) for scen in data[short].values()])


def read_curves(folder: Path) -> dict[str, dict[str, np.ndarray]]:
    path = folder / "training_curves.csv"
    if not path.exists():
        return {}
    acc: dict = {}
    for row in csv.DictReader(path.open(encoding="utf-8")):
        acc.setdefault(row["method"].split(":")[0], {}).setdefault(row["seed"], []).append(
            (int(row["episode"]), float(row["mean_slice_reward"]), float(row["mean_share_urllc"])))
    return {m: {s: np.array(sorted(v)) for s, v in seeds.items()} for m, seeds in acc.items()}


# ------------------------------------------------------------------ helpers
def write_csv(rows: list[dict], name: str) -> None:
    if not rows:
        return
    path = OUT / "tables" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save(fig, name: str) -> None:
    path = OUT / "figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(PROJECT_ROOT)}")


def fmt(metric: str, mean: float, std: float | None = None) -> str:
    _, scale = LABEL[metric]
    digits = 2 if scale == 100 or abs(mean * scale) < 10 else 1
    if metric == "slice_fairness_jain" or metric == "mean_slice_reward":
        digits = 3
    text = f"{mean * scale:.{digits}f}"
    return text if std is None else f"{text} ± {std * scale:.{digits}f}"


# ------------------------------------------------------------------ tables
def main_table(data: dict) -> list[dict]:
    rows = []
    for short in [s for s in SHORT if s in data]:
        learned = None not in data[short]
        row = {"method": NAMES[short], "short": short,
               "variability": f"{len(data[short])} training seeds" if learned else "30 scenarios (deterministic rule)"}
        for metric, *_ in METRICS:
            if metric == "mean_slice_reward" and short in OTHER_WEIGHTS:
                row[metric] = "n/a (trained/evaluated with other weights)"
                continue
            if learned:
                values = seed_means(data, short, metric)
            else:
                values = np.array([v[metric] for v in data[short][None].values()])
            row[metric] = fmt(metric, float(np.nanmean(values)), float(np.nanstd(values)))
            row[f"{metric}__mean"] = float(np.nanmean(values))
        rows.append(row)
    return rows


def run_tests(data: dict, plan: list[tuple[str, str, str]]) -> list[dict]:
    rows = []
    for family, first, second in plan:
        if first not in data or second not in data:
            continue
        family_rows = []
        for metric in TESTED:
            r = paired_comparison(per_metric(data, first, metric), per_metric(data, second, metric), DIRECTION[metric])
            family_rows.append({"family": family, "comparison": f"{first} vs {second}", "metric": metric, **r})
        for r, p in zip(family_rows, holm([r["p_value"] for r in family_rows])):
            r["p_holm"] = p
            r["verdict"] = verdict(r)
        rows += family_rows
    return rows


def markdown(main_rows, tests, stress_rows, ablation_rows, tuning_rows, convergence_rows, decomposition_rows) -> str:
    keep = ["served_fraction_embb", "p95_delay_ms_embb", "urllc_violation_rate", "p95_delay_ms_urllc",
            "delivery_ratio_mmtc", "resource_utilization", "throughput_mbps", "mean_slice_reward"]
    md = ["# Multi-slice DT-DDPG: final tables", "",
          "Generated by `scripts/make_multislice_report.py` from saved results only. All methods are evaluated on the",
          "same 30 held-out test scenarios (900000-900029). Learned methods: mean ± std over training seeds;",
          "rules: mean ± std over scenarios.", "", "## 1. Main comparison (main scenario, 5 training seeds)", "",
          "| Method | " + " | ".join(LABEL[m][0] for m in keep) + " |", "|---|" + "---:|" * len(keep)]
    md += [f"| {r['method']} | " + " | ".join(str(r[m]) for m in keep) + " |" for r in main_rows]
    md += ["", "SLO attainment (share of test episodes meeting each SLO):", "",
           "| Method | eMBB SLO | URLLC SLO | mMTC SLO |", "|---|---:|---:|---:|"]
    md += [f"| {r['method']} | {r['slo_met_embb']} | {r['slo_met_urllc']} | {r['slo_met_mmtc']} |" for r in main_rows]
    md += ["", "## 2. Paired tests (30 scenarios; Holm within each comparison)", "",
           "Improvement > 0 means the first method is better (higher service / lower delay or loss).", "",
           "| Family | Comparison | Metric | Improvement | 95% CI | p (Holm) | Seed agreement | Verdict |",
           "|---|---|---|---:|---|---:|---:|---|"]
    for t in tests:
        _, scale = LABEL[t["metric"]]
        unit = " pp" if scale == 100 else ""
        md.append(f"| {t['family']} | {t['comparison']} | {LABEL[t['metric']][0]} | {t['improvement'] * scale:+.2f}{unit} | "
                  f"[{t['ci_low'] * scale:+.2f}, {t['ci_high'] * scale:+.2f}] | {t['p_holm']:.4f} | "
                  f"{t['seed_agreement']:.2f} | {t['verdict']} |")
    if ablation_rows:
        md += ["", "## 3. Ablations (what each ingredient of B is worth)", "",
               "| Variant | eMBB served (%) | eMBB p95 delay (ms) | URLLC late/lost (%) | mMTC delivered (%) |",
               "|---|---:|---:|---:|---:|"]
        md += [f"| {r['method']} | {r['served_fraction_embb']} | {r['p95_delay_ms_embb']} | {r['urllc_violation_rate']} | "
               f"{r['delivery_ratio_mmtc']} |" for r in ablation_rows]
    if stress_rows:
        md += ["", "## 4. Stress tests (3 training seeds per scenario, same 30 test scenarios)", "",
               "| Sweep | Value | Method | eMBB served (%) | eMBB p95 delay (ms) | URLLC late/lost (%) | mMTC delivered (%) | B vs this method: eMBB served / URLLC verdict |",
               "|---|---:|---|---:|---:|---:|---:|---|"]
        for r in stress_rows:
            md.append(f"| {r['sweep']} | {r['value']} | {r['method']} | {r['served_fraction_embb']} | {r['p95_delay_ms_embb']} | "
                      f"{r['urllc_violation_rate']} | {r['delivery_ratio_mmtc']} | {r.get('b_vs', '')} |")
    if tuning_rows:
        md += ["", "## 5. Reward-weight tuning (validation scenarios 800000-800019 only, 3 seeds)", "",
               "| lambda_deadline | w_embb | eMBB served (%) | eMBB p95 delay (ms) | URLLC late/lost (%) | Chosen |",
               "|---:|---:|---:|---:|---:|---|"]
        md += [f"| {r['lambda_deadline']:g} | {r['w_embb']:g} | {r['served_fraction_embb_mean'] * 100:.2f} | "
               f"{r['p95_delay_ms_embb_mean']:.1f} | {r['urllc_violation_rate_mean'] * 100:.2f} | {'yes' if r.get('chosen') else ''} |"
               for r in tuning_rows]
    if convergence_rows:
        md += ["", "## 6. Training convergence and cost (main scenario)", "",
               "Converged: mean slice reward of the last 50 episodes within 1% of the previous 50 (training reward of each",
               "method's own weights).", "",
               "| Method | Seeds converged | Episode reaching 98% of best (seed mean) | Training time per seed (s) |",
               "|---|---:|---:|---:|"]
        md += [f"| {r['method']} | {r['converged']} | {r['episode_98pct']} | {r['train_seconds']} |" for r in convergence_rows]
    if decomposition_rows:
        md += ["", "## 7. A-vs-B decomposition (older run v0: 3 seeds sharing training scenarios, 10 test scenarios)", "",
               "| | Eq. 16 reward | Slice reward |", "|---|---:|---:|"]
        d = {r["short"]: r["mean_slice_reward"] for r in decomposition_rows}
        md += [f"| Original structure (per-UE) | A: {d.get('A', '-')} | A-SR: {d.get('A-SR', '-')} |",
               f"| Multi-slice structure | B-Eq16: {d.get('B-Eq16', '-')} | B: {d.get('B', '-')} |",
               "", "Values are slice reward (default weights) on v0's 10 test scenarios."]
    if missing:
        md += ["", "## Missing inputs (not yet run)", ""] + [f"* `{m}`" for m in missing]
    return "\n".join(md) + "\n"


# ------------------------------------------------------------------ figures
def bar_panel(ax, data: dict, methods: list[str], metric: str) -> None:
    label, scale = LABEL[metric]
    for yi, short in enumerate(methods):
        learned = None not in data[short]
        values = seed_means(data, short, metric) if learned else np.array([v[metric] for v in data[short][None].values()])
        mean = float(np.nanmean(values)) * scale
        colour = COLOR.get(short, "#8a8984")
        ax.barh(yi, mean, height=0.62, color=colour, hatch="//" if short == "D-ref" else None,
                edgecolor="white" if short == "D-ref" else None, linewidth=0)
        right = mean
        if learned:
            pts = values * scale
            ax.scatter(pts, np.full(pts.size, yi), s=9, color=INK, zorder=3)
            right = max(right, float(np.nanmax(pts)))
        ax.text(right, yi, f"  {mean:.2f}" if scale == 100 and mean < 10 else f"  {mean:.1f}", va="center", fontsize=7, color=MUTED)
    ax.set_xlabel(label)
    ax.grid(axis="y", visible=False)


def fig_main(data: dict) -> None:
    methods = [m for m in ["A", "S", "B", "B-T", "D", "PF", "PF2", "C2", "D-ref"] if m in data]
    panels = ["served_fraction_embb", "p95_delay_ms_embb", "urllc_violation_rate", "resource_utilization"]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.0), sharey=True)
    for ax, metric in zip(axes, panels):
        bar_panel(ax, data, methods, metric)
    axes[0].set_yticks(range(len(methods)), [NAMES[m] for m in methods])
    axes[0].invert_yaxis()
    fig.suptitle("Main comparison on 30 held-out test scenarios (proposed B and B-T vs original A and baselines)",
                 x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.text(0.01, -0.03, "Bars: mean (learned: over 5 training seeds, dots = individual seeds; rules: over scenarios). "
             "Hatched D-ref uses perfect information and is a reference ceiling, not a competitor.", fontsize=7, color=MUTED)
    save(fig, "fig1_main_comparison.png")


def fig_tradeoff(data: dict) -> None:
    methods = [m for m in ["A", "S", "B", "B-T", "D", "PF", "PF2", "C2", "D-ref"] if m in data]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for short in methods:
        learned = None not in data[short]
        x = seed_means(data, short, "urllc_violation_rate") * 100 if learned else \
            np.array([np.mean([v["urllc_violation_rate"] for v in data[short][None].values()]) * 100])
        y = seed_means(data, short, "served_fraction_embb") * 100 if learned else \
            np.array([np.mean([v["served_fraction_embb"] for v in data[short][None].values()]) * 100])
        ax.scatter(x, y, s=90 if short == "D-ref" else 38, marker=MARK.get(short, "o"), color=COLOR[short],
                   label=NAMES[short], zorder=3, edgecolor="white", linewidth=0.6)
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel("URLLC packets late or lost (%)  [symmetric log scale]")
    ax.set_ylabel("eMBB traffic served (%)")
    ax.set_title("Trade-off: video service vs urgent-message reliability (better = top-left)", loc="left", fontsize=10, color=INK)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.text(0.0, -0.03, "Each learned-method point is one training seed; rules are one point (deterministic).",
             fontsize=7, color=MUTED)
    save(fig, "fig2_tradeoff.png")


def fig_variants(data: dict, groups: list[tuple[str, list[str]]], name: str, title: str) -> None:
    panels = ["served_fraction_embb", "p95_delay_ms_embb", "urllc_violation_rate"]
    for _, members in groups:
        if any(m not in data for m in members):
            return
    methods = [m for _, members in groups for m in members]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 0.42 * len(methods) + 1.4), sharey=True)
    for ax, metric in zip(axes, panels):
        label, scale = LABEL[metric]
        for yi, short in enumerate(methods):
            values = seed_means(data, short, metric) * scale
            colour = COLOR.get(short, "#b9b8b2")
            ax.barh(yi, values.mean(), height=0.6, color=colour, linewidth=0)
            ax.scatter(values, np.full(values.size, yi), s=9, color=INK, zorder=3)
            ax.text(values.max(), yi, f"  {values.mean():.2f}", va="center", fontsize=7, color=MUTED)
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(methods)), [NAMES[m] for m in methods])
    axes[0].invert_yaxis()
    fig.suptitle(title, x=0.01, ha="left", fontsize=10.5, color=INK)
    fig.text(0.01, -0.04, "Bars: mean over 5 training seeds; dots: individual seeds. Same 30 held-out test scenarios.",
             fontsize=7, color=MUTED)
    save(fig, name)


def fig_stress(stress: dict, main_data: dict) -> None:
    sweeps = list(dict.fromkeys(s for s, _, _ in SCENARIOS.values()))
    methods = ["A", "B", "B-T", "D", "PF", "PF2", "D-ref"]
    panels = ["served_fraction_embb", "urllc_violation_rate", "delivery_ratio_mmtc"]
    fig, axes = plt.subplots(len(sweeps), len(panels), figsize=(12.5, 2.6 * len(sweeps)), squeeze=False)
    for row, sweep in enumerate(sweeps):
        points = [(MAIN_POINT[sweep], main_data, True)] + [
            (value, stress[name], False) for name, (s, value, _) in SCENARIOS.items() if s == sweep and name in stress]
        points.sort(key=lambda p: p[0])
        xs = [p[0] for p in points]
        for col, metric in enumerate(panels):
            ax = axes[row][col]
            _, scale = LABEL[metric]
            for short in methods:
                ys, errs = [], []
                for _, data, is_main in points:
                    if short not in data:
                        ys.append(np.nan); errs.append(0.0); continue
                    learned = None not in data[short]
                    if learned:
                        seeds = {s: v for s, v in data[short].items() if (not is_main) or int(s) in STRESS_SEEDS}
                        vals = np.array([np.nanmean([x[metric] for x in sc.values()]) for sc in seeds.values()]) * scale
                        ys.append(vals.mean()); errs.append(vals.std())
                    else:
                        ys.append(np.nanmean([x[metric] for x in data[short][None].values()]) * scale); errs.append(0.0)
                ax.errorbar(range(len(xs)), ys, yerr=errs, color=COLOR[short], marker=MARK[short], markersize=4.5,
                            linewidth=1.5, capsize=2, linestyle="--" if short in ("D-ref",) else "-",
                            label=NAMES[short] if (row, col) == (0, 0) else None)
            ax.set_xticks(range(len(xs)), [("high" if sweep == "DT measurement noise" and x == 1 else
                                            "default" if sweep == "DT measurement noise" else f"{x:g}") for x in xs])
            if row == len(sweeps) - 1 or True:
                ax.set_xlabel(sweep, fontsize=8)
            if col == 0:
                ax.set_ylabel(LABEL[metric][0], fontsize=8)
            else:
                ax.set_ylabel(LABEL[metric][0], fontsize=8)
    fig.legend(loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Stress tests: one setting changed at a time (3 training seeds; error bars = std over seeds)",
                 x=0.01, y=1.035, ha="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    save(fig, "fig3_stress_tests.png")


def fig_curves(curves: dict) -> None:
    show = [m for m in ["A", "S", "B", "B-noDT", "B-S", "B-N", "B+", "B-noMob"] if m in curves]
    colours = {**COLOR, "B-noDT": "#b9b8b2", "B-S": "#f2a07d", "B-N": "#c4501f", "B+": "#7a3410", "B-noMob": "#d9d8d2"}
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for m in show:
        stacked = np.array([v[:, 1] for v in curves[m].values()])
        smooth = np.array([np.convolve(r, np.ones(10) / 10, mode="valid") for r in stacked])
        x = np.arange(smooth.shape[1]) + 10
        ax.plot(x, smooth.mean(0), color=colours[m], linewidth=1.5, label=NAMES[m])
        ax.fill_between(x, smooth.min(0), smooth.max(0), color=colours[m], alpha=0.10, linewidth=0)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Slice reward (default weights), 10-episode average")
    ax.set_title("Training curves (main scenario, 5 seeds; band = min-max over seeds)", loc="left", fontsize=10, color=INK)
    ax.legend(fontsize=7, ncol=2)
    save(fig, "fig5_training_curves.png")


def fig_tuning(rows: list[dict]) -> None:
    lams = sorted({r["lambda_deadline"] for r in rows}, reverse=True)
    ws = sorted({r["w_embb"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4))
    for ax, (key, label, cmap) in zip(axes, [("served_fraction_embb_mean", "eMBB served (%)", "Blues"),
                                            ("urllc_violation_rate_mean", "URLLC late/lost (%)", "Oranges")]):
        grid = np.array([[next(r[key] for r in rows if r["lambda_deadline"] == l and r["w_embb"] == w) * 100
                          for w in ws] for l in lams])
        image = ax.imshow(grid, cmap=cmap, aspect="auto")
        threshold = grid.min() + 0.6 * (grid.max() - grid.min())
        for i in range(len(lams)):
            for j in range(len(ws)):
                chosen = any(r.get("chosen") and r["lambda_deadline"] == lams[i] and r["w_embb"] == ws[j] for r in rows)
                ax.text(j, i, f"{grid[i, j]:.2f}" + ("\n(chosen)" if chosen else ""), ha="center", va="center",
                        fontsize=8, color="white" if grid[i, j] > threshold else INK,
                        fontweight="bold" if chosen else "normal")
        ax.set_xticks(range(len(ws)), [f"{w:g}" for w in ws])
        ax.set_yticks(range(len(lams)), [f"{l:g}" for l in lams])
        ax.set_xlabel("w_embb (weight of video)")
        ax.set_ylabel("lambda_deadline (URLLC penalty)")
        ax.set_title(label, loc="left", fontsize=10, color=INK)
        ax.grid(False)
    fig.suptitle("Reward-weight tuning on validation scenarios only (3 seeds per cell)", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig6_reward_tuning.png")


# ------------------------------------------------------------------ main
def main() -> None:
    main_data = merge(*(read_eval(R / run) for run in MAIN_RUNS))
    if "B" not in main_data:
        raise SystemExit("results/multislice_v1_fair is required")
    stress = {}
    for name in SCENARIOS:
        folder = R / "multislice_stress" / name
        if (folder / "summary.json").exists():
            stress[name] = read_eval(folder)
        else:
            missing.append(f"results/multislice_stress/{name}")

    main_rows = main_table(main_data)
    write_csv([{k: v for k, v in r.items() if "__" not in k} for r in main_rows], "main_comparison.csv")
    tests = run_tests(main_data, PLANNED)
    write_csv(tests, "paired_tests.csv")
    ablation_rows = [r for r in main_rows if r["short"] in ("B", "B-noDT", "B-noMob", "B-noViol")]

    stress_rows = []
    for name, (sweep, value, _) in SCENARIOS.items():
        if name not in stress:
            continue
        data = stress[name]
        rows = main_table(data)
        verdicts = {}
        for other in ("A", "D", "PF", "PF2"):
            if "B" in data and other in data:
                t = run_tests(data, [("stress", "B", other)])
                v = {r["metric"]: r["verdict"] for r in t}
                verdicts[other] = f"{v['served_fraction_embb']} / {v['urllc_violation_rate']}"
        for r in rows:
            if r["short"] in ("A", "B", "B-T", "D", "PF", "PF2", "C2", "D-ref", "D-noDT"):
                stress_rows.append({"scenario": name, "sweep": sweep, "value": value, **{k: v for k, v in r.items() if "__" not in k},
                                    "b_vs": verdicts.get(r["short"], "")})
        write_csv(run_tests(data, [("stress " + name, "B", o) for o in ("A", "D", "PF", "PF2")] +
                            [("stress " + name, "B-T", o) for o in ("B", "D")]), f"stress_tests_{name}.csv")
    write_csv(stress_rows, "stress_summary.csv")

    tuning_rows = []
    selection = R / "multislice_reward_tuning" / "selection.json"
    if selection.exists():
        sel = json.loads(selection.read_text(encoding="utf-8"))
        chosen = sel["chosen"]
        tuning_rows = [{**r, "chosen": chosen is not None and r["lambda_deadline"] == chosen["lambda_deadline"]
                        and r["w_embb"] == chosen["w_embb"]} for r in sel["table"]]
        write_csv(tuning_rows, "reward_tuning_validation.csv")
    else:
        missing.append("results/multislice_reward_tuning")

    curves = {}
    convergence_rows = []
    for run in MAIN_RUNS:
        folder = R / run
        c = read_curves(folder)
        curves.update(c)
        meta = json.loads((folder / "run_metadata.json").read_text()) if (folder / "run_metadata.json").exists() else {}
        times: dict = {}
        for key, sec in meta.get("train_seconds", {}).items():
            times.setdefault(key.split(":")[0], []).append(sec)
        for m, seeds in c.items():
            arr = np.array([v[:, 1] for v in seeds.values()])
            conv = sum(abs(a[-50:].mean() - a[-100:-50].mean()) / abs(a[-100:-50].mean()) <= 0.01 for a in arr)
            r25 = np.convolve(arr.mean(0), np.ones(25) / 25, mode="valid")
            convergence_rows.append({"method": NAMES.get(m, m), "converged": f"{conv}/{len(arr)}",
                                     "episode_98pct": int(np.argmax(r25 >= 0.98 * r25.max())) + 24,
                                     "train_seconds": f"{np.mean(times.get(m, [np.nan])):.0f}"})
    write_csv(convergence_rows, "convergence_and_cost.csv")

    decomposition_rows = []
    v0 = read_eval(R / "multislice_v0_asis")
    for short in ("A", "A-SR", "B-Eq16", "B"):
        if short in v0:
            decomposition_rows.append({"short": short, "mean_slice_reward": f"{seed_means(v0, short, 'mean_slice_reward').mean():.3f}"})
    write_csv(decomposition_rows, "decomposition_v0.csv")

    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "tables" / "final_tables.md").write_text(
        markdown(main_rows, tests, stress_rows, ablation_rows, tuning_rows, convergence_rows, decomposition_rows), encoding="utf-8")
    print(f"wrote {(OUT / 'tables' / 'final_tables.md').relative_to(PROJECT_ROOT)}")

    fig_main(main_data)
    fig_tradeoff(main_data)
    fig_variants(main_data, [("", ["B", "B-T", "B-S", "B-N", "B+"])], "fig4a_changes_to_B.png",
                 "Changes to the proposed method B (tuned reward, finer lane control, lane-need information)")
    fig_variants(main_data, [("", ["B", "B-noDT", "B-noMob", "B-noViol"])], "fig4b_ablations.png",
                 "Ablations: B with one ingredient removed")
    if stress:
        fig_stress(stress, main_data)
    if curves:
        fig_curves(curves)
    if tuning_rows:
        fig_tuning(tuning_rows)
    if missing:
        print("missing (skipped):", *missing, sep="\n  ")


if __name__ == "__main__":
    main()
