"""Paired statistics for method comparisons on shared held-out scenarios.

Every method is evaluated on the same evaluation scenarios, so differences are
paired by scenario. For learned methods a scenario's value is the mean over
training seeds; seed-to-seed variability is checked separately (consistency),
because three training seeds are too few for a seed-level test.

Implemented with NumPy only (no SciPy dependency):
  * percentile bootstrap 95% CI of the mean paired difference (over scenarios);
  * exact two-sided sign-flip permutation test (all 2^n sign patterns);
  * Holm-Bonferroni adjustment across a family of tests;
  * seed consistency: the fraction of training-seed pairings whose scenario-mean
    difference has the same sign as the overall difference.
"""

from __future__ import annotations

from itertools import product

import numpy as np

# +1: larger is better, -1: smaller is better. Resource utilization is deliberately
# absent: it is reported as context, not tested as "higher is better", because
# using fewer resource-slots for the same delivered traffic is not worse
# (the proposal: utilization is "interpreted together with QoS").
METRIC_DIRECTION = {
    "throughput_mbps": +1,
    "served_fraction_embb": +1,
    "p95_delay_ms_embb": -1,
    "mean_delay_ms_embb": -1,
    "urllc_violation_rate": -1,
    "mean_delay_ms_urllc": -1,
    "delivery_ratio_mmtc": +1,
    "slice_fairness_jain": +1,
    "mean_slice_reward": +1,
    "mean_paper_reward": +1,
}


def bootstrap_ci(diffs: np.ndarray, resamples: int = 20_000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    diffs = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(resamples, diffs.size))
    means = diffs[idx].mean(axis=1)
    tail = (1.0 - level) / 2.0
    return float(np.quantile(means, tail)), float(np.quantile(means, 1.0 - tail))


MONTE_CARLO_FLIPS = 200_000


def sign_flip_p(diffs: np.ndarray, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation p-value for H0: mean difference = 0.

    n <= 20: exact (all 2^n sign patterns; unchanged from the original code).
    n > 20 (e.g. the 30 multi-slice test scenarios): Monte Carlo with
    ``MONTE_CARLO_FLIPS`` random sign patterns and the (b + 1) / (B + 1)
    estimator, which never returns 0 and is a valid p-value. With 200,000 flips
    the Monte Carlo standard error is below 0.0005 at p = 0.05.
    """
    diffs = np.asarray(diffs, dtype=float)
    n = diffs.size
    observed = abs(diffs.mean())
    if observed == 0.0:
        return 1.0
    if n <= 20:
        signs = np.array(list(product((-1.0, 1.0), repeat=n)))
        null = np.abs((signs * diffs).mean(axis=1))
        return float(np.mean(null >= observed - 1e-12))
    rng = np.random.default_rng(seed)
    hits = 0
    for start in range(0, MONTE_CARLO_FLIPS, 20_000):          # chunked to bound memory
        signs = rng.choice((-1.0, 1.0), size=(min(20_000, MONTE_CARLO_FLIPS - start), n))
        hits += int(np.sum(np.abs((signs * diffs).mean(axis=1)) >= observed - 1e-12))
    return float((hits + 1) / (MONTE_CARLO_FLIPS + 1))


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    m = len(p_values)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted.tolist()


def paired_comparison(
    first: dict[int | None, dict[int, float]], second: dict[int | None, dict[int, float]], direction: int,
) -> dict[str, float]:
    """Compare two methods on one metric.

    ``first``/``second`` map training seed (None for rules) -> {scenario: value}.
    Returns the mean improvement of ``first`` over ``second`` in the metric's
    "better" direction (positive = first is better).
    """
    scenarios = sorted(set.intersection(*(set(v) for v in (*first.values(), *second.values()))))
    a = np.array([[first[s][sc] for sc in scenarios] for s in first])     # seeds x scenarios
    b = np.array([[second[s][sc] for sc in scenarios] for s in second])
    diffs = direction * (a.mean(axis=0) - b.mean(axis=0))                 # paired by scenario
    low, high = bootstrap_ci(diffs)
    seed_diffs = [direction * (ra.mean() - rb.mean()) for ra in a for rb in b]
    overall = float(diffs.mean())
    agree = float(np.mean([np.sign(d) == np.sign(overall) for d in seed_diffs])) if overall != 0 else 0.0
    return {
        "first_mean": float(a.mean()), "second_mean": float(b.mean()), "improvement": overall,
        "ci_low": low, "ci_high": high, "p_value": sign_flip_p(diffs), "n_scenarios": len(scenarios),
        "seed_pairs": len(seed_diffs), "seed_agreement": agree,
    }


def verdict(row: dict, alpha: float = 0.05) -> str:
    excludes_zero = row["ci_low"] > 0 or row["ci_high"] < 0
    if row["p_holm"] < alpha and excludes_zero and row["seed_agreement"] == 1.0:
        return "verified better" if row["improvement"] > 0 else "verified worse"
    if row["p_holm"] < alpha and excludes_zero:
        return "significant, seed-inconsistent"
    return "no reliable difference"
