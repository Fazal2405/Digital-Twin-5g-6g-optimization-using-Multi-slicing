import numpy as np

from src.experiments.statistics import bootstrap_ci, holm, paired_comparison, sign_flip_p, verdict


def test_sign_flip_p_is_exact_for_small_samples():
    # All ten differences positive: only the all-plus and all-minus patterns are as extreme.
    assert sign_flip_p(np.ones(10)) == 2 / 1024
    assert sign_flip_p(np.zeros(10)) == 1.0
    assert sign_flip_p(np.array([1.0, -1.0, 1.0, -1.0])) == 1.0


def test_holm_is_monotone_and_bounded():
    # sorted: 0.01*4 = 0.04; 0.03*3 = 0.09; 0.04*2 = 0.08 -> raised to 0.09 (monotone); 0.5*1 = 0.5
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.5]), [0.04, 0.09, 0.09, 0.5])


def test_bootstrap_ci_brackets_the_mean():
    low, high = bootstrap_ci(np.arange(10, dtype=float))
    assert low < 4.5 < high


def test_paired_comparison_uses_metric_direction_and_seed_agreement():
    better = {0: {i: 1.0 + i for i in range(10)}, 1: {i: 1.2 + i for i in range(10)}}
    worse = {None: {i: 0.5 + i for i in range(10)}}
    up = paired_comparison(better, worse, +1)
    down = paired_comparison(better, worse, -1)
    assert up["improvement"] > 0 > down["improvement"]
    assert up["seed_agreement"] == 1.0 and up["seed_pairs"] == 2
    up["p_holm"] = up["p_value"]
    assert verdict(up) == "verified better"


def test_sign_flip_monte_carlo_matches_exact_and_handles_30_scenarios():
    import numpy as np
    from src.experiments import statistics as st
    rng = np.random.default_rng(5)
    diffs = rng.normal(0.3, 1.0, 16)
    exact = st.sign_flip_p(diffs)                       # n = 16: exact path, unchanged
    signs = rng.choice((-1.0, 1.0), size=(400_000, diffs.size))
    sampled = (np.sum(np.abs((signs * diffs).mean(1)) >= abs(diffs.mean()) - 1e-12) + 1) / 400_001
    assert abs(exact - sampled) < 0.005
    thirty = rng.normal(0.0, 1.0, 30)
    p_null = st.sign_flip_p(thirty)
    assert 0.0 < p_null <= 1.0 and p_null == st.sign_flip_p(thirty)      # valid and reproducible
    assert st.sign_flip_p(np.full(30, 0.5)) == 1 / (st.MONTE_CARLO_FLIPS + 1)   # all-positive: smallest p
    assert st.sign_flip_p(np.zeros(30)) == 1.0
