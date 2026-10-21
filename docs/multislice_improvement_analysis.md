> **Note (added after the experiments):** this analysis was written *before* changes 1-3 and
> the reward tuning were tested. Some of its predictions were not supported: finer lane control
> and lane-need information did not reliably help, and reward tuning gave only a small,
> seed-inconsistent gain. For actual results see `docs/multislice.md` (sections 12-14) and
> `results/final_report/`.

# Multi-slice DT-DDPG vs original DT-DDPG: improvement analysis (2026-10-20)

No code was changed for this analysis. Evidence comes from:

* `results/multislice_v0_asis/`: the existing multi-slice code run unchanged
  with `configs/multislice_config.yaml` (3 training seeds × 300 episodes,
  10 held-out evaluation scenarios, 1511 s);
* rule-policy evaluations under configuration overrides (perfect-information
  and stale-twin variants), run on the same evaluation scenarios;
* code reading and per-step timing.

Labels used below: **[verified]** = measured in these runs, with paired tests
(exact sign-flip, Holm-adjusted, all training seeds agreeing) where stated;
**[estimate]** = reasoned from measured quantities but not yet tested;
**[speculative]** = plausible, no direct evidence.

## 1. Measured results (as-is code)

Means over 10 evaluation scenarios (and 3 training seeds for learned methods).
Slice reward is the proposed method's own objective; the other columns are
independent service metrics.

| Method | Slice reward | Throughput (Mb/s) | eMBB served | eMBB p95 delay (ms) | URLLC violation | mMTC delivery |
|---|---:|---:|---:|---:|---:|---:|
| A: original DT-DDPG | 0.389 | 40.8 | 0.246 | 149.2 | 10.6% | 0.985 |
| **B: multi-slice DT-DDPG (proposed)** | **0.906** | 136.0 | 0.919 | 19.8 | **0.1%** | 1.000 |
| B-noDT: B without DT prediction | 0.815 | 131.9 | 0.893 | 24.0 | 2.8% | 0.917 |
| D: queue-aware priority rule | 0.863 | 138.2 | 0.935 | 16.8 | 4.0% | 1.000 |
| C2: static load-proportional | 0.709 | 138.7 | 0.942 | 15.6 | 15.4% | 1.000 |
| C: equal split | 0.674 | 73.7 | 0.478 | 104.0 | 0.0% | 1.000 |
| D with perfect information (sync every slot, no CSI/position error) | 0.942 | 141.2 | 0.955 | 11.9 | 0.0% | 1.000 |
| D with a stale twin (sync every 50 slots) | 0.762 | 129.0 | 0.872 | 32.8 | 8.7% | 1.000 |

Paired tests, B against each method [verified; p_Holm = 0.0078, the smallest
reachable with 10 scenarios, seed agreement 1.00 unless noted]:

| B vs | Slice reward | URLLC violation | eMBB served | eMBB p95 delay |
|---|---|---|---|---|
| A (original DT-DDPG) | +0.517 better | -10.5 pp better | +0.673 better | -129 ms better |
| D (best rule) | +0.043 better | -3.9 pp better | -0.016 **worse** | +3.0 ms **worse** |
| C2 | +0.197 better | -15.3 pp better | -0.023 **worse** | +4.2 ms **worse** |
| B-noDT | +0.090 better | -2.8 pp better | +0.026 better | -4.2 ms better |

## 2. How much better is the proposed method, and why

### 2.1 Over the original DT-DDPG (A): large, verified, but mostly structural

* B beats A on every service metric [verified]: slice reward +133%
  (0.389 → 0.906), throughput 3.3× (40.8 → 136.0 Mb/s), URLLC violations
  10.6% → 0.1%, eMBB p95 delay 149 → 20 ms.
* **Attribution matters.** B and A differ in three ways at once: action
  structure (6 slice-level values + a fixed intra-slice scheduler, vs 100
  per-UE values), state (27 slice-level features vs 500 per-UE features) and
  reward. The existing 2×2 diagnostic separates structure from reward
  [verified, slice reward]:

  | | Eq. 16 reward | Slice reward |
  |---|---:|---:|
  | Original structure (A) | 0.389 (A) | 0.440 (A-SR) |
  | Multi-slice structure (B) | 0.650 (B-Eq16) | 0.906 (B) |

  Structure is the larger effect, and the two interact: the slice reward
  helps much more once the structure is right (+0.26 vs +0.05).
* **The scheduler alone accounts for most of the gap.** Rule D uses the same
  scheduler with no learning and already scores 0.863. So of B's +0.517 over
  A, about +0.474 is reachable without RL. RL's own contribution over the
  best rule is +0.043. A report should present it this way.
* A trains *badly* in this environment: its slice reward peaks at episode ~24
  (0.485) and then declines to 0.383, and its seeds disagree (0.255 / 0.463 /
  0.449). Under the paper's Eq. 16 reward, a 100-dimensional per-UE action
  and no queue state, it cannot represent slice priorities. That is a valid
  finding about the original formulation, not a tuning failure, but A should
  get a longer-training run before the claim is final (§6).

### 2.2 Over the best non-learning rule (D): small, verified, with a trade-off

* B scores +0.043 slice reward (+5.0%) over D and cuts URLLC violations from
  4.0% to 0.1% [verified].
* It pays for that in eMBB: served fraction -1.6 pp and p95 delay +3 ms
  [verified]. B gives URLLC an 11.4% RB share against D's 4.8% (B's training
  log, last 50 episodes), i.e. it over-provisions URLLC.
* B's reward advantage partly reflects that slice reward is B's own training
  objective. On the eMBB metrics the simpler rules are better. Claims should
  be per-slice, as the proposal requires.

### 2.3 Maximum achievable improvement

* **Throughput ceiling** [estimate]: throughput cannot exceed offered load. D
  with perfect information serves 95.5% of eMBB at 141.2 Mb/s, which implies
  ~148 Mb/s offered. B at 136.0 is within ~8% of that hard limit.
* **Practical ceiling for this policy class** [verified as a reference,
  not a strict bound]: D with perfect information scores 0.942. B (0.906) is
  already 0.036 below it, so it has captured ~92% of the gap between the best
  realistic rule (0.863) and this ceiling. A smarter policy than D could in
  principle exceed 0.942, but no evidence here suggests by much: URLLC is
  already at 0.0-0.1%, mMTC at 100%, and eMBB is capacity-limited.
* **Best case for an improved B** [estimate]: slice reward ~0.92-0.94
  (+7-9% over D, +136-142% over A), URLLC violations < 1%, and eMBB served back
  to D's level (~0.93). This would need the fixes in §4 to work; it is not
  measured.
* **Against A, the headline numbers are already near their maximum.** A
  further 1-4% in slice reward will not change the A-vs-B story.

## 3. Other metrics

| Aspect | A | B | Evidence |
|---|---|---|---|
| Convergence (last-50 vs previous-50 episodes within 1%) | no; reward declines after episode ~24 | yes on all seeds by ~episode 170; 300 is enough | [verified] |
| Seed stability (slice reward per seed) | 0.255 / 0.463 / 0.449 | 0.910 / 0.901 / 0.906 | [verified; spread understated, see §5] |
| Training time per seed (300 episodes, 3 parallel jobs) | 353-371 s | 223-235 s (~37% less) | [verified] |
| Training compute per step | 6.4 ms | 3.3 ms | [verified, 2 CPU threads] |
| Actor / critic parameters | 174k / 472k | 41k / 182k | [verified] |
| Inference per decision | 0.22 ms | 0.17 ms (< 1 ms slot: real-time feasible) | [verified] |
| Value of the Digital Twin | – | +0.090 slice reward, URLLC 2.8% → 0.1% (B vs B-noDT) | [verified] |

The Digital Twin is clearly useful here, unlike in the single-slice baseline:
the same rule goes from 36.7% to 4.0% URLLC violations once it gets twin
predictions (D-noDT vs D), and twin staleness costs 0.10 slice reward (sync
every 10 vs every 50 slots).

## 4. Bottlenecks found (prioritised by expected impact)

1. **Action parameterisation is imprecise where good policies operate**
   [verified mechanism, impact estimated]. The best rule allocates ~92 / 5 / 3%
   of RBs (std ~1%). B maps shares as `((a+1)/2 + 1e-6) / sum`, so a 5% URLLC
   share needs the actor output near -0.9, at the edge of tanh's range where
   gradients shrink, and OU noise of ±0.05 moves the share by roughly ±50%.
   The likely result is B's URLLC over-provisioning (11.4% vs 4.8%), which
   costs eMBB throughput and delay.
2. **The most decision-relevant feature is missing** [verified by
   inspection]. Rule D decides from each slice's estimated RB need (backlog +
   expected arrivals, converted via the twin's spectral efficiency). The
   scheduler computes this, but B never sees it, so it must reconstruct it
   from buffer occupancy, demand and spectral efficiency. Meanwhile some
   features hardly vary: FBS x/y (std 0.001 within a 0.2 s episode), spectral
   efficiency per slice (std 0.01-0.03) and eMBB buffer occupancy (95th
   percentile < 0.26, because buffers are large).
3. **Fixed reward weights hard-code the URLLC/eMBB trade-off** [verified
   mechanism]. With `lambda_deadline = 1.0`, each lost URLLC packet costs far
   more than a little eMBB backlog, so B rationally over-provisions URLLC. The
   proposal asks for "sensitivity to reward weights"; there is no sweep yet.
4. **Evaluation weaknesses** that would weaken any claim [verified by reading
   the runner]:
   * all training seeds use the same 300 training scenarios (the B6 problem
     from the baseline), so seed spread is understated;
   * only 10 evaluation scenarios × 0.2 s; the smallest attainable p-value is
     0.0078;
   * mMTC delivery is ~100% for almost every method, so mMTC does not
     discriminate between them;
   * the proposal's Proportional Fairness and Standalone DDPG baselines are
     missing from the multi-slice comparison (B-noDT still uses the twin's
     last report; it is not the standalone method);
   * A gets the same 300-episode budget as B, although the single-slice study
     showed DDPG needing ~2000 episodes.
5. **Power control not examined** [not checked]. The rules transmit at
   23 dBm, and B learns per-slice power with a tiny penalty (β = 0.01). Any
   power below the maximum costs rate. Logging B's learned power is a cheap
   check.

## 5. Modifications within the proposal, prioritised

| # | Change | Proposal basis | Expected effect | Risk / honesty note |
|---|---|---|---|---|
| 1 | **Fix the evaluation first:** disjoint training scenarios per seed, 5 seeds, 30 evaluation scenarios, a separate validation set for any tuning, Proportional Fairness and Standalone DDPG baselines, perfect-information D as a reference ceiling | "matched traffic … seeds, repeated trials"; baselines listed | No performance change; makes every later claim defensible [verified need] | None; do this before anything else |
| 2 | **Better share parameterisation** (e.g. softmax over scaled actor outputs, so small shares get fine resolution) | "DRL policy outputs resource allocations" | Less URLLC over-provisioning → eMBB served up by ~1-2 pp at similar URLLC [estimate] | Small change; report as a variant of B |
| 3 | **Add per-slice RB-need features** from the twin (the quantity the scheduler already computes) | DT state with "queue or packet status" | Faster, more precise learning of D-like behaviour plus adaptivity [estimate] | Keep the old features too, for comparability |
| 4 | **Reward-weight sensitivity sweep** (lambda_deadline, w_embb) → eMBB-vs-URLLC trade-off curve | "sensitivity to reward weights" | Turns the single trade-off point into a Pareto curve; may find a point that dominates D on every metric [speculative] | Pick weights on validation scenarios only |
| 5 | **Longer training for A** (1000-2000 episodes) and the convergence check for all learners | "training convergence" | Removes the "A was under-trained" objection; A unlikely to catch up [estimate] | Compute only |
| 6 | **Rule-guided (residual) action**: B outputs a bounded correction to D's shares | not explicit; a common DRL technique | Most likely way to reach the 0.92-0.94 ceiling [speculative] | Changes the method; must be reported as a separate variant, never silently replacing B |
| 7 | **Harder scenarios**: mMTC density (30 → 60 → 120), eMBB bursts, FBS speed, sync interval and CSI error | the proposal's five scenario types | Shows where B's advantage grows or disappears [unknown] | Run after 1-4 so the method is fixed |

Not recommended: tuning on the evaluation scenarios, changing the SLO
thresholds after seeing results, or dropping the eMBB metrics on which B
loses.

## 6. Experiment design for a fair comparison

* **Environment parity:** every method uses the same `MultiSliceEnvironment`,
  the same scenario seeds and the same SLO thresholds (already true).
  Disjoint training scenarios per seed, as in the baseline's B6 fix.
* **Splits:** training scenarios per seed; a validation set (e.g. 20 scenarios)
  for any weight or design choice; a test set (30 scenarios) used once.
* **Seeds and budget:** 5 training seeds. 300 episodes for B variants (they
  converge by ~170), and 300 and 1000 episodes for A. Every learner reports
  its convergence episode.
* **Methods:** A, B, B-noDT, B + modifications 2/3 (each alone, then
  combined), B-residual (separately labelled), C, C2, D, Proportional
  Fairness, Standalone DDPG, and D with perfect information (reference
  ceiling, not a competitor).
* **Metrics:** per-slice service metrics and SLO attainment first; slice
  reward second; then convergence episode, seed spread, training time and
  inference time.
* **Statistics:** paired by scenario, exact sign-flip test, Holm-adjusted
  within each metric family, and seed agreement reported. A difference counts
  as verified only if the 95% CI excludes 0, p_Holm < 0.05 and all seed
  pairings agree.
* **Ablations (proposal):** no DT prediction (exists), no mobility features,
  no deadline term (lambda_deadline = 0), and the existing structure × reward
  2×2.
* **Robustness (proposal):** user density, bursts, FBS speed
  (5/10/20/40 m/s), sync interval (1/5/10/20/50 slots) and CSI error
  (0/1/3 dB), each with B, D and A.
* **Compute** [estimate from the measured 223-371 s per run]: the main
  comparison is ~1-1.5 h; the scenario sweeps are a few hours on this Mac.

## 7. Bottom line

* **Yes, the proposed method meaningfully outperforms the original DT-DDPG**
  in the multi-slice setting [verified]: +133% slice reward, 3.3× throughput,
  URLLC violations 10.6% → 0.1%, stable across seeds, ~2× cheaper per training
  step. Most of that gain comes from the slice-level structure and scheduler,
  and the report must say so.
* **Against the strongest simple rule, the RL gain is small** (+5% slice
  reward, mainly from URLLC reliability, at a small eMBB cost) [verified].
  The realistic remaining headroom is ~4% slice reward and ~1-2 pp eMBB
  service [estimate].
* **The changes most likely to help** are fixing the evaluation (needed for
  any claim), the share parameterisation, the RB-need features and a
  reward-weight sweep, in that order.
