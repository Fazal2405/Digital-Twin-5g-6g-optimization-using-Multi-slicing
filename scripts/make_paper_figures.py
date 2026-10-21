"""Paper-style figures and final tables for the audited single-slice baseline.

Every number comes from saved experiment output; nothing is synthesised.

Inputs
  results/comparison_audited/      seeds 42-44, 1000 episodes (summaries, training curves)
  results/seeds_45_49/             seeds 45-49, 1000 episodes (+ per-step evaluation series)
  results/longer_training_2000ep/  seeds 42-44, 2000 episodes, DT-DDPG + standalone DDPG
  results/ue_sweep/M{10,20,30,40}/ seeds 42-44, 1000 episodes at fewer UEs (M=50 = comparison_audited)
Fixed policies (static splits, Proportional Fairness) are deterministic; their
per-step series are recomputed on the same held-out evaluation scenarios.

Outputs: results/figures/*.png and results/figures/*.md / *.csv

  python scripts/make_paper_figures.py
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
from src.experiments.seeding import evaluation_seeds
from src.experiments.statistics import holm, paired_comparison, verdict

RESULTS = PROJECT_ROOT / "results"
OUT = RESULTS / "figures"
LEARNED = ["DT-DDPG", "Standalone DDPG", "DQN", "Q-learning"]
FIXED = ["Proportional Fairness", "Static equal split (20 dBm)", "Static equal split (23 dBm)"]
ORDER = LEARNED + FIXED
# Colour follows the method (fixed categorical order); markers/dashes are the secondary encoding.
STYLE = {
    "DT-DDPG": ("#2a78d6", "o", "-"), "Standalone DDPG": ("#eb6834", "s", "-"), "DQN": ("#1baf7a", "^", "-"),
    "Q-learning": ("#eda100", "D", "-"), "Proportional Fairness": ("#e87ba4", "v", "--"),
    "Static equal split (20 dBm)": ("#008300", "P", "--"), "Static equal split (23 dBm)": ("#6250d6", "X", "--"),
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
METRICS = {"average_latency_s": ("Average latency (ms)", 1e3), "throughput_mbps": ("Delivered throughput (Mb/s)", 1.0),
           "resource_utilization": ("Resource utilization (%)", 100.0), "jitter_s": ("Jitter (ms)", 1e3)}
SERIES_KEY = {"average_latency_s": "latency_s", "throughput_mbps": "throughput_mbps",
              "resource_utilization": "resource_utilization", "jitter_s": "jitter_s"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "savefig.dpi": 200, "figure.facecolor": "white"})


def load(folder: Path) -> dict | None:
    path = folder / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def fixed_policy_runs(config: dict) -> dict[str, list[list[dict]]]:
    """Per-episode step histories of the deterministic policies on the evaluation scenarios."""
    seeds = evaluation_seeds(config["baselines"]["evaluation_episodes"])
    runs = {"Static equal split (20 dBm)": [run_static_equal_split(config, s)[1] for s in seeds],
            "Static equal split (23 dBm)": [run_static_equal_split(config, s, config["power"]["max_dbm"])[1] for s in seeds]}
    pf = []
    for seed in seeds:
        env = DirectNetworkEnvironment(config)
        env.reset(seed)
        policy = ProportionalFairPolicy(env.physical)
        while True:
            _, _, done, _ = env.apply_allocation(policy.select(env.snapshot))
            policy.observe(env.snapshot)
            if done:
                break
        pf.append(list(env.history))
    runs["Proportional Fairness"] = pf
    return runs


def per_seed_episode_values(payloads: list[dict], method: str, metric: str) -> dict[int, dict[int, float]]:
    """{training seed: {evaluation scenario index: value}} merged across result folders."""
    out: dict[int, dict[int, float]] = {}
    for payload in payloads:
        if method not in payload.get("raw_learned", {}):
            continue
        for seed, episodes in zip(payload["meta"]["train_seeds"], payload["raw_learned"][method]):
            if seed in out:
                raise ValueError(f"{method}: training seed {seed} appears in two result folders")
            out[seed] = {i: ep[metric] for i, ep in enumerate(episodes)}
    return out


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}")


def time_series_figures(config: dict, seeds_payload: dict, fixed_runs: dict) -> list[str]:
    """Paper Fig. 3(a), 3(b) and Fig. 4: metric vs time on the held-out evaluation episodes."""
    seeds = seeds_payload["meta"]["train_seeds"]
    steps = np.arange(1, config["training"]["steps_per_episode"] + 1)
    specs = [("average_latency_s", "fig3a_latency_vs_time.png", "Fig. 3(a) analogue: average latency vs time"),
             ("resource_utilization", "fig3b_utilization_vs_time.png", "Fig. 3(b) analogue: resource utilization vs time"),
             ("throughput_mbps", "fig4_throughput_vs_time.png", "Fig. 4 analogue: delivered throughput vs time")]
    rows = []
    for metric, filename, title in specs:
        label, scale = METRICS[metric]
        key = SERIES_KEY[metric]
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        for method in ORDER:
            colour, marker, dash = STYLE[method]
            if method in LEARNED:
                # seeds x episodes x steps -> mean over episodes per seed, then mean/std over seeds
                per_seed = np.array([[ep[key] for ep in seeds_payload["evaluation_step_series"][method][str(s)]] for s in seeds])
                seed_curves = per_seed.mean(axis=1) * scale
                mean, std = seed_curves.mean(axis=0), seed_curves.std(axis=0)
                ax.fill_between(steps, mean - std, mean + std, color=colour, alpha=0.12, linewidth=0)
            else:
                field = {"latency_s": "actual_latency_s", "throughput_mbps": "actual_throughput_mbps",
                         "resource_utilization": "resource_utilization"}[key]
                mean = np.array([[row[field] for row in ep] for ep in fixed_runs[method]]).mean(axis=0) * scale
            ax.plot(steps, mean, color=colour, linestyle=dash, linewidth=1.6, marker=marker, markersize=4.5,
                    markevery=6, label=method)
            rows.append({"figure": filename, "method": method, "metric": metric, "time_mean": float(mean.mean()),
                         "first_step": float(mean[0]), "last_step": float(mean[-1])})
        ax.set_xlabel("Time (s, 1 s steps)")
        ax.set_ylabel(label)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.legend(ncol=2, fontsize=7.5, loc="best")
        fig.text(0.0, -0.04, f"Held-out evaluation scenarios {evaluation_seeds(config['baselines']['evaluation_episodes'])[0]}"
                 f"-{evaluation_seeds(config['baselines']['evaluation_episodes'])[-1]}. Learned methods: training seeds "
                 f"{seeds[0]}-{seeds[-1]} (line = mean, band = ±1 std over seeds). Dashed = non-learning policies.",
                 fontsize=7, color=MUTED)
        save(fig, filename)
    write_csv(rows, "time_series_summary.csv")
    return [s[1] for s in specs]


def jitter_vs_ues_figure(audited: dict) -> list[dict]:
    """Paper Fig. 3(c): jitter vs number of UEs (mean ± std over training seeds)."""
    sweep = {50: audited}
    for m in (10, 20, 30, 40):
        payload = load(RESULTS / "ue_sweep" / f"M{m}")
        if payload is not None:
            sweep[m] = payload
    ues = sorted(sweep)
    rows = []
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for method in ORDER:
        colour, marker, dash = STYLE[method]
        means, stds = [], []
        for m in ues:
            row = next(r for r in sweep[m]["results"] if r["method"] == method)
            means.append(row["jitter_s_mean"] * 1e3)
            stds.append(row["jitter_s_std"] * 1e3)
            rows.append({"num_ues": m, "method": method, "jitter_ms_mean": row["jitter_s_mean"] * 1e3,
                         "jitter_ms_std": row["jitter_s_std"] * 1e3, "latency_ms_mean": row["average_latency_s_mean"] * 1e3,
                         "variability_over": row["variability_over"]})
        ax.errorbar(ues, means, yerr=stds, color=colour, linestyle=dash, linewidth=1.6, marker=marker, markersize=5,
                    capsize=2.5, label=method)
    ax.set_xlabel("Number of UEs (M)")
    ax.set_ylabel("Jitter (ms)")
    ax.set_xticks(ues)
    ax.set_title("Fig. 3(c) analogue: jitter vs number of UEs", loc="left", fontsize=10, color=INK)
    ax.legend(ncol=2, fontsize=7.5)
    fig.text(0.0, -0.04, "Each point: 3 training seeds (42-44) x 10 held-out scenarios, 1000 episodes; "
             "error bars = std over training seeds (learned) or evaluation episodes (fixed).", fontsize=7, color=MUTED)
    save(fig, "fig3c_jitter_vs_ues.png")
    write_csv(rows, "ue_sweep_table.csv")
    return rows


def summary_figure_and_tables(payloads: list[dict], fixed_runs: dict) -> tuple[list[dict], list[dict]]:
    """Final 4-metric table over all 1000-episode training seeds, plus paired tests vs DT-DDPG."""
    fixed_eps = {m: [summarize(ep) for ep in runs] for m, runs in fixed_runs.items()}
    table, values = [], {}
    for method in ORDER:
        row = {"method": method}
        for metric, (label, scale) in METRICS.items():
            if method in LEARNED:
                per = per_seed_episode_values(payloads, method, metric)
                values[(method, metric)] = per
                seed_means = np.array([np.mean(list(v.values())) for v in per.values()]) * scale
                row[f"{metric}_mean"], row[f"{metric}_std"] = float(seed_means.mean()), float(seed_means.std())
                row["n_training_seeds"] = len(per)
                row["training_seeds"] = " ".join(str(s) for s in sorted(per))
            else:
                eps = np.array([e[metric] for e in fixed_eps[method]]) * scale
                values[(method, metric)] = {None: {i: e[metric] for i, e in enumerate(fixed_eps[method])}}
                row[f"{metric}_mean"], row[f"{metric}_std"] = float(eps.mean()), float(eps.std())
                row["n_training_seeds"] = 0
                row["training_seeds"] = "-"
        table.append(row)
    write_csv(table, "final_table_all_seeds.csv")

    tests = []
    for metric, direction in (("average_latency_s", -1), ("jitter_s", -1)):
        family = [{"metric": metric, "versus": other,
                   **paired_comparison(values[("DT-DDPG", metric)], values[(other, metric)], direction)}
                  for other in ORDER if other != "DT-DDPG"]
        for row, p in zip(family, holm([r["p_value"] for r in family])):
            row["p_holm"] = p
            row["verdict"] = verdict(row)
        tests += family
    write_csv(tests, "paired_tests_dt_ddpg.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    for ax, metric in zip(axes, ("average_latency_s", "jitter_s")):
        label, scale = METRICS[metric]
        for yi, method in enumerate(ORDER):
            colour = STYLE[method][0]
            row = table[yi]
            ax.barh(yi, row[f"{metric}_mean"], height=0.62, color=colour)
            label_x = row[f"{metric}_mean"]
            if method in LEARNED:
                seed_means = [np.mean(list(v.values())) * scale for v in values[(method, metric)].values()]
                ax.scatter(seed_means, np.full(len(seed_means), yi), s=10, color=INK, zorder=3)
                label_x = max(label_x, max(seed_means))
            ax.text(label_x, yi, f"  {row[f'{metric}_mean']:.1f}", va="center", fontsize=7.5, color=MUTED)
        ax.set_yticks(range(len(ORDER)), ORDER if metric == "average_latency_s" else [""] * len(ORDER))
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
    n = table[0]["n_training_seeds"]
    fig.suptitle(f"Audited single-slice baseline: {n} training seeds x 1000 episodes, 10 shared held-out scenarios",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.text(0.01, -0.03, "Bar = mean over training seeds (learned) or evaluation episodes (fixed); dots = individual training seeds.",
             fontsize=7, color=MUTED)
    save(fig, "fig_summary_latency_jitter.png")
    return table, tests


def training_curve_figure(payloads: list[dict], longer: dict | None) -> list[dict]:
    """Training reward vs episode (100-episode moving average) and the paper's convergence check."""
    def smooth(values: np.ndarray, window: int = 100) -> np.ndarray:
        return np.convolve(values, np.ones(window) / window, mode="valid")

    rows = []
    panels = [("1000 episodes (all training seeds)", payloads, LEARNED)]
    if longer is not None:
        panels.append(("2000 episodes (seeds 42-44)", [longer], ["DT-DDPG", "Standalone DDPG"]))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.0 * len(panels), 3.8), squeeze=False)
    for ax, (title, sources, methods) in zip(axes[0], panels):
        for method in methods:
            colour, _, dash = STYLE[method]
            curves = {int(s): np.array([p["reward"] for p in c]) for src in sources
                      for s, c in src.get("training_curves", {}).get(method, {}).items()}
            if not curves:
                continue
            stacked = np.array([smooth(c) for c in curves.values()])
            x = np.arange(stacked.shape[1]) + 100
            ax.plot(x, stacked.mean(axis=0), color=colour, linestyle=dash, linewidth=1.6, label=method)
            ax.fill_between(x, stacked.min(axis=0), stacked.max(axis=0), color=colour, alpha=0.12, linewidth=0)
            for seed, curve in curves.items():
                last, prev = curve[-100:].mean(), curve[-200:-100].mean()
                change = abs(last - prev) / abs(prev)
                rows.append({"run": title, "method": method, "seed": seed, "episodes": len(curve),
                             "last100_mean_reward": float(last), "change_vs_previous100_pct": float(change * 100),
                             "converged_1pct": bool(change <= 0.01)})
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Training episode")
        ax.set_ylabel("Episode reward, 100-episode moving average")
        ax.legend(fontsize=7.5)
    fig.text(0.01, -0.04, "Line = mean over training seeds, band = min-max over seeds. Exploration noise is on during training.",
             fontsize=7, color=MUTED)
    save(fig, "fig_training_curves.png")
    write_csv(rows, "convergence_table.csv")
    return rows


def write_csv(rows: list[dict], name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {OUT / name}")


def longer_training_table(audited: dict, longer: dict | None) -> list[dict]:
    if longer is None:
        return []
    rows = []
    for method in ("DT-DDPG", "Standalone DDPG"):
        for label, payload in (("1000 episodes", audited), ("2000 episodes", longer)):
            r = next(x for x in payload["results"] if x["method"] == method)
            rows.append({"method": method, "training": label, "seeds": " ".join(map(str, payload["meta"]["train_seeds"])),
                         "latency_ms_mean": r["average_latency_s_mean"] * 1e3, "latency_ms_std": r["average_latency_s_std"] * 1e3,
                         "jitter_ms_mean": r["jitter_s_mean"] * 1e3, "jitter_ms_std": r["jitter_s_std"] * 1e3})
    write_csv(rows, "longer_training_table.csv")
    return rows


def markdown_report(table, tests, sweep, convergence, longer_rows) -> None:
    f = lambda v, d=2: f"{v:.{d}f}"
    md = ["# Audited single-slice baseline: final tables", "",
          "Generated by `scripts/make_paper_figures.py` from saved results only.", "",
          "## All training seeds (1000 episodes)", "",
          "| Method | seeds | Latency (ms) | Throughput (Mb/s) | Utilization (%) | Jitter (ms) |", "|---|---|---:|---:|---:|---:|"]
    for r in table:
        cells = [f"{f(r[m + '_mean'] )} ± {f(r[m + '_std'])}" for m in METRICS]
        md.append(f"| {r['method']} | {r['training_seeds']} | " + " | ".join(cells) + " |")
    md += ["", "## Paired tests: DT-DDPG vs each method (10 shared scenarios, Holm-adjusted)", "",
           "Improvement > 0 means DT-DDPG is better (lower).", "",
           "| Metric | vs | Improvement | 95% CI | p (Holm) | seed agreement | verdict |", "|---|---|---:|---|---:|---:|---|"]
    for t in tests:
        s = 1e3
        md.append(f"| {t['metric']} | {t['versus']} | {t['improvement'] * s:+.2f} ms | [{t['ci_low'] * s:+.2f}, {t['ci_high'] * s:+.2f}] "
                  f"| {t['p_holm']:.4f} | {t['seed_agreement']:.2f} | {t['verdict']} |")
    if longer_rows:
        md += ["", "## Longer training (seeds 42-44)", "", "| Method | Training | Latency (ms) | Jitter (ms) |", "|---|---|---:|---:|"]
        md += [f"| {r['method']} | {r['training']} | {f(r['latency_ms_mean'])} ± {f(r['latency_ms_std'])} | "
               f"{f(r['jitter_ms_mean'])} ± {f(r['jitter_ms_std'])} |" for r in longer_rows]
    md += ["", "## Convergence (last-100 mean reward within 1% of previous 100)", "",
           "| Run | Method | Seed | Last-100 reward | Change (%) | Converged |", "|---|---|---:|---:|---:|---|"]
    md += [f"| {r['run']} | {r['method']} | {r['seed']} | {f(r['last100_mean_reward'], 1)} | {f(r['change_vs_previous100_pct'])} | "
           f"{'yes' if r['converged_1pct'] else 'no'} |" for r in convergence]
    md += ["", "## Jitter and latency vs number of UEs (seeds 42-44)", "", "| M | Method | Jitter (ms) | Latency (ms) |", "|---:|---|---:|---:|"]
    md += [f"| {r['num_ues']} | {r['method']} | {f(r['jitter_ms_mean'])} ± {f(r['jitter_ms_std'])} | {f(r['latency_ms_mean'])} |"
           for r in sorted(sweep, key=lambda r: (r["num_ues"], ORDER.index(r["method"])))]
    (OUT / "final_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'final_tables.md'}")


def main() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "paper_config.yaml")
    audited = load(RESULTS / "comparison_audited")
    seeds_payload = load(RESULTS / "seeds_45_49")
    longer = load(RESULTS / "longer_training_2000ep")
    if audited is None or seeds_payload is None:
        raise SystemExit("results/comparison_audited and results/seeds_45_49 are required")
    for payload in (audited, seeds_payload):
        if payload["meta"]["episodes"] != 1000 or payload["meta"].get("num_ues", 50) != 50:
            raise SystemExit("main comparison folders must be 1000-episode, 50-UE runs")
    fixed_runs = fixed_policy_runs(config)
    time_series_figures(config, seeds_payload, fixed_runs)
    sweep = jitter_vs_ues_figure(audited)
    table, tests = summary_figure_and_tables([audited, seeds_payload], fixed_runs)
    convergence = training_curve_figure([audited, seeds_payload], longer)
    longer_rows = longer_training_table(audited, longer)
    markdown_report(table, tests, sweep, convergence, longer_rows)


if __name__ == "__main__":
    main()
