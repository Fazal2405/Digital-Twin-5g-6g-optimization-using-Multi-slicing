> **How to read this file:** sections are in chronological order. Early sections (e.g.
> "First completed comparison") report results from code that was later corrected and are kept
> as a record. The final single-slice results are in the last section,
> "Final single-slice results: 8 seeds, longer training, UE sweep".

# Experiment results

## Reproducibility

Run the full comparison and then create its chart from the project root:

```bash
python scripts/run_all_experiments.py
python scripts/plot_comparison.py
```

The raw aggregate measurements are stored in
`results/comparison/summary.csv`. The chart is stored in
`results/comparison/method_comparison.png`.

## First completed comparison

The first completed comparison used the simulation configuration in
`configs/paper_config.yaml`, including 50 UEs, 20 MHz bandwidth, and ten
evaluation episodes per method. Values are mean plus/minus standard deviation.

| Method | Latency (ms) | Throughput (Mbps) | Jitter (ms) | Resource utilization (%) |
|---|---:|---:|---:|---:|
| DT-DDPG | 340.51 +/- 10.01 | 160.38 +/- 3.72 | 146.83 +/- 6.98 | 100.00 +/- 0.00 |
| Standalone DDPG | 248.47 +/- 6.00 | 195.23 +/- 3.36 | 102.40 +/- 3.62 | 100.00 +/- 0.00 |
| Proportional Fairness | 228.49 +/- 3.31 | 199.36 +/- 3.50 | 149.07 +/- 2.61 | 99.08 +/- 0.11 |
| Q-learning | 209.80 +/- 3.93 | 206.10 +/- 3.89 | 89.03 +/- 3.11 | 100.00 +/- 0.00 |
| DQN | 205.97 +/- 4.38 | 205.44 +/- 3.90 | 85.20 +/- 4.35 | 100.00 +/- 0.00 |

## Interpretation

In this run, DQN has the lowest latency and jitter. Q-learning has the highest
throughput. DT-DDPG performs worst on latency and throughput. Therefore, this
experiment does **not** support a claim that DT-DDPG outperforms every
baseline. The correct conclusion is that the current DT-DDPG configuration
requires further tuning and validation.

## Limitations and next research iteration

- The reported standard deviations represent ten evaluation episodes, not
  independent full training runs. Repeat the complete training procedure with
  several random seeds before making a strong statistical claim.
- Q-learning and DQN use the repository's centralized ten-action allocation
  catalog, not an intractable 10^50 per-UE joint action space.
- DT-DDPG should be tuned using a documented experiment plan: learning rates,
  reward weights, synchronization interval, traffic predictor, and exploration
  schedule should be varied one at a time and evaluated using the same seeds.

## Digital-Twin synchronization sensitivity study

`scripts/tune_dt_ddpg.py` begins that tuning process by varying only the
Digital Twin synchronization interval. It keeps the model architecture,
reward, training duration, and evaluation seeds fixed. This isolates the
effect of synchronization frequency and avoids selecting a configuration from
an uncontrolled collection of changes. A three-seed, 300-episode screening
study can be run with:

```bash
python scripts/tune_dt_ddpg.py --episodes 300 --seeds 3
```

It writes both raw seed-level metrics and an aggregate summary below
`results/tuning/`; the filename includes the episode count, seed count, and
tested synchronization intervals so separate studies are never overwritten. A
candidate should only be promoted to a paper-length
1,000-episode run if it improves latency consistently across training seeds.

### Screening result

The completed 300-episode, three-seed screening study produced the following
result. Values are mean plus/minus standard deviation over independent
training seeds.

| Twin synchronization interval | Latency (ms) | Throughput (Mbps) | Jitter (ms) |
|---|---:|---:|---:|
| Every 1 step | **247.88 +/- 10.16** | **201.91 +/- 4.40** | **108.60 +/- 5.50** |
| Every 2 steps | 263.52 +/- 13.23 | 194.52 +/- 2.68 | 116.28 +/- 6.68 |
| Every 5 steps (original configuration) | 255.19 +/- 3.03 | 198.17 +/- 2.55 | 115.93 +/- 1.02 |

Synchronizing the Twin every simulator step was best on all three measured
metrics in this screening study. It should be the candidate taken forward to
a 1,000-episode confirmation run; this screening result alone should not be
compared directly with the earlier 1,000-episode five-method comparison.

The confirmation command runs only the winning setting, without rerunning the
two weaker candidates:

```bash
python scripts/tune_dt_ddpg.py --episodes 1000 --seeds 3 --intervals 1
```

Create the report chart with:

```bash
python scripts/plot_tuning.py
```

### 1,000-episode confirmation

The selected setting (synchronization every one step) was retrained for 1,000
episodes with the same three independent training seeds. Its result was
**272.46 +/- 28.27 ms latency**, **191.76 +/- 13.67 Mbps throughput**, and
**119.42 +/- 8.59 ms jitter**.

This is a valid, more rigorous result for the tuned DT-DDPG configuration. It
does not outperform DQN, Q-learning, or Proportional Fairness in the earlier
five-method comparison, so the report must not claim a universal DT-DDPG
improvement. The tuning result instead shows that synchronization frequency is
an important factor and that further work is needed on the reward design and
traffic/channel prediction before making a performance claim.

Create its separate chart with:

```bash
python scripts/plot_tuning.py \
  --input results/tuning/dt_ddpg_sync_sensitivity_1000ep_3seeds_sync1_summary.csv
```

## Audited single-slice baseline (2026-10-20)

Code after all corrections B1-B9 (`docs/baseline_corrections.md`), paper
configuration, 3 training seeds (42, 43, 44) × 1000 episodes, evaluated on the
same 10 held-out scenarios (10042-10051) for every method. Learned methods:
mean ± std over training seeds. Fixed policies: mean ± std over evaluation
episodes. Raw data is in `results/comparison_audited/`. The three-way table
(original / after B1-B5 / after audit) is in
`results/comparison_audited/run_comparison.md` (`python scripts/compare_baseline_runs.py`).

| Method | Latency (ms) | Delivered throughput (Mb/s) | Utilization (%) | Jitter (ms) |
|---|---:|---:|---:|---:|
| DT-DDPG | 201.71 ± 5.69 | 39.88 ± 0.00 | 18.38 ± 0.26 | 79.98 ± 2.01 |
| Standalone DDPG | 219.33 ± 3.43 | 39.87 ± 0.00 | 18.77 ± 0.56 | 86.06 ± 1.65 |
| DQN | 204.38 ± 3.92 | 39.88 ± 0.00 | 19.92 ± 0.04 | 83.19 ± 4.27 |
| Q-learning | 254.06 ± 1.06 | 39.87 ± 0.00 | 19.40 ± 0.01 | 133.33 ± 0.06 |
| Proportional Fairness | 228.49 ± 3.31 | 39.87 ± 0.23 | 19.81 ± 0.28 | 149.36 ± 2.52 |
| Static equal split (20 dBm) | 200.63 ± 2.92 | 39.88 ± 0.23 | 19.96 ± 0.29 | 78.82 ± 2.04 |
| Static equal split (23 dBm) | 182.17 ± 2.39 | 39.88 ± 0.23 | 18.12 ± 0.24 | 70.98 ± 1.69 |

### Paired latency comparison (verified on this run)

These compare DT-DDPG with each method on the same 10 scenarios. The test is
an exact sign-flip test with Holm correction; with n = 10 the smallest
reachable Holm p is 0.0098. "Seed agreement" is the share of training-seed
pairings that agree in sign.

| DT-DDPG vs | Latency reduction (ms) | 95% CI | p (Holm) | Seed agreement |
|---|---:|---|---:|---:|
| Standalone DDPG | +17.63 | [+16.52, +18.66] | 0.0098 | 1.00 |
| DQN | +2.68 | [+1.91, +3.54] | 0.0098 | 0.78 |
| Q-learning | +52.36 | [+43.94, +60.23] | 0.0098 | 1.00 |
| Static equal split (20 dBm) | -1.07 | [-1.67, -0.48] | 0.0156 | 0.33 |
| Static equal split (23 dBm) | -19.53 | [-20.12, -18.95] | 0.0098 | 1.00 |

### What the evidence supports

> **Superseded in part:** with 8 training seeds (next section) the DT-DDPG vs
> standalone-DDPG gap at 1000 episodes is smaller (9.2 ms) and no longer
> consistent across seeds. The 3-seed conclusion below was not robust.


* DT-DDPG has lower latency than standalone DDPG and Q-learning on every
  training seed. It is slightly lower than DQN, but not on every seed pairing.
* DT-DDPG does **not** beat a static equal split. It is ~1 ms worse than the
  20 dBm split (seed-inconsistent) and ~20 ms worse than the 23 dBm split.
  The paper's "25% lower latency than static methods" is not reproduced.
* Throughput is fixed by demand (every packet is delivered within its 1 s
  step), so it cannot separate the methods. Utilization differs only through
  how fast the same traffic is served (see B3).

### Discrepancies with earlier runs, and their causes

* **Original → after B1-B5 (DT-DDPG 340.5 → 207.6 ms):** caused by B2.
  Training on the twin's predicted reward, which is almost uncorrelated with
  the physical outcome, had kept DT-DDPG from learning. The original
  throughput (~160-206 Mb/s) and 100% utilization were the B3 metric errors.
* **After B1-B5 → after audit, DDPG methods (DT-DDPG 207.6 → 201.7, standalone
  207.9 → 219.3 ms):** the algorithms are unchanged. The difference comes from
  B6, which gives each seed a different set of 1000 training scenarios. Before
  B6 the three seeds shared 999 of their 1000 scenarios, so their std
  (1.7-4.0 ms) understated run-to-run variability. Moving to a new scenario
  set shifted standalone DDPG by 11 ms. Treat DT-DDPG vs standalone
  differences of this size as provisional until more seeds are run.
* **Q-learning (237.2 ± 27.5 → 254.1 ± 1.1 ms):** caused by B7. With the
  original bins, 99.5% of steps were in one state. Q-learning then behaved as
  a bandit, and with luck it settled on catalog action 0, the equal split at
  200.6 ms. The large seed spread is that luck. With the bins fixed, all 27
  states are used, but under the paper's α = 0.01, γ = 0.99 and zero
  initialisation the Q-values do not converge in 60,000 steps (mean learned
  Q ≈ -30 against a true value of ≈ -1400). The greedy action per state is
  therefore close to arbitrary. Fixed catalog actions give 200.6 / 238.7 /
  287.9 / 297.7 ms for actions 0 / 3 / 6 / 9. The 254 ms is an under-trained
  tabular method under the paper's hyperparameters, not a coding error. The
  hyperparameters were left unchanged on purpose.
* **Jitter:** B8 moves every method by < 0.5 ms; it was not a large effect.

### Convergence (paper criterion: reward stable within 1% over 100 episodes)

On the training curves in `summary.json`, DT-DDPG has **not** converged by
episode 1000: the last-100 mean reward still changes by 1.6-2.5%. Standalone
DDPG converged on 2 of 3 seeds, and DQN and Q-learning on all seeds (for
Q-learning, "stable" means its policy stopped changing, not that it is good).
The paper reports convergence after ~800 episodes. Longer training is the
obvious next check, but it was not run because the configuration specifies
1000 episodes.

## Final single-slice results: 8 seeds, longer training, UE sweep (2026-10-20)

All numbers below come from saved runs, regenerated with
`python scripts/make_paper_figures.py`. Figures and tables are in `results/figures/`.

| Run | Folder | Seeds | Episodes |
|---|---|---|---|
| Main comparison, part 1 | `results/comparison_audited/` | 42-44 | 1000 |
| Main comparison, part 2 (+ per-step series, models) | `results/seeds_45_49/` | 45-49 | 1000 |
| Longer-training check (DT-DDPG, standalone DDPG) | `results/longer_training_2000ep/` | 42-44 | 2000 |
| UE-density sweep, M = 10/20/30/40 | `results/ue_sweep/M*/` | 42-44 | 1000 |

| Figure | File | Data |
|---|---|---|
| Fig. 3(a) latency vs time | `fig3a_latency_vs_time.png` | seeds 45-49 (the only runs with saved per-step series) |
| Fig. 3(b) utilization vs time | `fig3b_utilization_vs_time.png` | seeds 45-49 |
| Fig. 3(c) jitter vs number of UEs | `fig3c_jitter_vs_ues.png` | seeds 42-44, M = 10-50 |
| Fig. 4 throughput vs time | `fig4_throughput_vs_time.png` | seeds 45-49 |
| Latency/jitter summary, all 8 seeds | `fig_summary_latency_jitter.png` | seeds 42-49 |
| Training curves + convergence | `fig_training_curves.png` | all runs |

### Verified results (paired tests on the 10 shared scenarios, Holm-adjusted)

**1000 episodes, 8 seeds** (`results/figures/final_tables.md`):

* DT-DDPG 209.3 ± 8.7 ms, standalone DDPG 218.5 ± 14.8, DQN 202.0 ± 3.0,
  Q-learning 248.5 ± 5.4, PF 228.5, static 20 dBm 200.6, static 23 dBm 182.2.
* **Verified (all seeds agree):** DT-DDPG beats Q-learning (+39.1 ms) and PF
  (+19.2 ms), and is worse than static 23 dBm (-27.2 ms).
* **Not consistent across seeds:** DT-DDPG vs standalone DDPG (+9.2 ms, seed
  agreement 0.70), vs DQN (-7.3 ms) and vs static 20 dBm (-8.7 ms). These
  directions are not reliable at 1000 episodes.

**2000 episodes, seeds 42-44:**

* DT-DDPG improves from 201.7 to **185.1 ± 1.7 ms**; standalone DDPG from
  219.3 to 202.0 ± 11.1 ms.
* **Verified (all seeds agree):** DT-DDPG beats standalone DDPG by +16.9 ms
  [CI +16.3, +17.5] and static 20 dBm by +15.5 ms. It is still worse than
  static 23 dBm by -2.9 ms [CI -3.4, -2.5].
* Convergence (paper criterion): DT-DDPG met it on all 3 seeds at 2000
  episodes, against 3 of 8 at 1000. Standalone DDPG met it on 1 of 3 at 2000.

**UE sweep (Fig. 3(c)):** jitter rises roughly linearly with M for every
method. Static 23 dBm has the lowest jitter at every M. DT-DDPG and
standalone DDPG track the static 20 dBm curve within about ±4 ms. PF and
Q-learning are highest. The paper's ordering (DT-DDPG lowest jitter) is not
reproduced.

### Interpretation

* The paper's training budget (1000 episodes) is too short for DT-DDPG in
  this implementation: it is still improving, and the paper's own convergence
  criterion is met on only 3 of 8 seeds.
* With enough training, the Digital Twin variant does learn a better policy
  than standalone DDPG and than the default static split. That is the paper's
  qualitative claim, supported here only at 2000 episodes.
* No learned method beats a static equal split at maximum power. In this
  environment (i.i.d. traffic and fading per 1 s step, no queues, no blockage)
  that simple rule is close to optimal. The paper's "25% lower latency than
  static methods" is not reproduced.
* Throughput is fixed by demand (~39.9 Mb/s for all methods) and cannot
  separate them. The flat throughput-vs-time lines in Fig. 4 are the data,
  not a plotting error.

### Observed instability (not fixed; cause not verified)

Standalone DDPG seed 48 had one training episode (462) with reward -62,519,
against a typical ~ -700. It is a single episode, and the 100-episode moving
average stretches it into the visible dip. The likely cause is one UE with
very low rate (deep fade, one RB, low power), since Eq. 9 latency is unbounded
as the rate approaches zero. That episode was not replayed, so this is
unverified. Eq. 16 has no clipping or reward scaling, so a single outlier can
disturb the critic. It was left unchanged to preserve the paper's reward.

### Remaining gaps

* Time-series figures use seeds 45-49 only. Seeds 42-44 predate per-step
  logging, and they were not retrained.
* The 2000-episode check covers 3 seeds and the two DDPG methods only.
* The UE sweep uses 3 seeds at 1000 episodes, where DDPG is not yet converged.
* Blockage is not modelled (see `docs/baseline_corrections.md`).
