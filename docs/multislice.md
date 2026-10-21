# Multi-slice extension (eMBB / URLLC / mMTC)

This document describes the **proposed extension**. Bug fixes to the original
method are documented separately in `docs/baseline_corrections.md`. Every
value marked *assumption* in `configs/multislice_config.yaml` is an
experimental assumption, not a paper claim.

## 1. Motivation

In the original single-slice simulator, packets and fading are redrawn
independently every step and there are no queues. A static equal split beats
every learned method there (see docs/experiment_results.md), because the
problem has no memory and little to predict. The proposal asks for slices with
different service objectives sharing one budget; that requires traffic that
persists, queues that carry state between decisions, and a channel that a
Digital Twin can actually predict.

## 2. What is reused from the shared core

| Component | Module | Change |
|---|---|---|
| 3D geometry (Eq. 1) | `src/network/geometry.py` | none |
| Path loss and Rician K factor (Eq. 2) | `src/channel/rician.py` | `path_gain()` factored out, behaviour unchanged |
| Shannon rate (Eq. 8) | `src/metrics/core.py` | none |
| RB projection (Eq. 11) | `src/network/simulator.py` | factored into `project_to_resource_blocks()`, behaviour unchanged |
| FBS / UE mobility | `src/mobility/models.py` | none |
| Kalman filter (Eqs. 3-4) | `src/digital_twin/kalman.py` | none |
| EMA prediction and sync error (Eqs. 12-13) | re-applied in `src/digital_twin/slice_twin.py` | per-user arrival rates |
| DDPG, networks, replay buffer, OU noise | `src/rl/` | none |

New modules: `src/traffic/slice_traffic.py`, `src/traffic/queues.py`,
`src/channel/correlated.py`, `src/network/multislice.py`,
`src/digital_twin/slice_twin.py`, `src/environment/slice_allocation.py`,
`src/environment/slice_reward.py`, `src/environment/multislice_env.py`,
`src/metrics/slice_metrics.py`, `src/experiments/multislice_runner.py`.

## 3. Time, users and traffic

* Slot = 1 ms; episode = 200 slots. The twin synchronizes every 10 slots
  (the paper's own example of a 10 ms DT update).
* M = 50 users as in the paper: 10 eMBB, 10 URLLC and 30 mMTC devices, placed
  uniformly in a 1 km x 1 km area.

| Slice | Arrival process (exogenous) | Packet | Deadline | Buffer |
|---|---|---|---|---|
| eMBB | per-user ON/OFF Markov chain (P(ON->OFF) = P(OFF->ON) = 0.02, mean burst 50 ms); Poisson 2.25 packets/slot when ON, 0.25 when OFF | 12,000 bit | none | 100 packets |
| URLLC | Poisson, 0.3 packets/slot/user | 2,048 bit | 5 slots (5 ms) | 10 packets |
| mMTC | Bernoulli activation, p = 0.05 per device per slot | 800 bit | 50 slots (access-delay budget) | 10 packets |

Mean offered load is about 157 kbit/slot (157 Mb/s), against about 240 Mb/s of
capacity at full power and mean spectral efficiency. eMBB bursts exceed
capacity when many users are ON together, so queues build up.

## 4. Queues

`MultiUserPacketQueues` keeps one FIFO per user with packet arrival times.
In each slot: arrivals join the queue (tail drop if the buffer is full); the
user sends up to `R_i * dt` bits from the head (partial service allowed); a
packet with a deadline that has used its D slots without completing is dropped
and counted as a deadline violation. The accounting identity

    backlog(t) = backlog(t-1) + accepted(t) - served(t) - deadline_dropped(t)
    offered(t) = accepted(t) + overflow_dropped(t)

is checked in `tests/test_multislice.py`. Packet delay is measured in slots,
from arrival to completion (queueing plus transmission).

## 5. Channel

The NLoS part of the Rician channel follows a Gauss-Markov process,
`z(t+1) = rho z(t) + sqrt(1 - rho^2) w(t)`, with `rho = J0(2 pi f_D dt)` and
`f_D = v_FBS / lambda` (117 Hz at 10 m/s and 3.5 GHz, which gives rho ≈ 0.87
per slot). Path loss, K factor and the LoS phase are the original model's. The
unit-mean Rician power marginal is preserved. Assumption: the FBS speed is
taken as the dominant source of Doppler.

## 6. Digital Twin and information boundary

* **Physical network (hidden):** true gains, true arrivals, true queue contents.
* **Measurement report (every 10 slots):** CSI with 1 dB log-normal estimation
  error, per-user backlog, bits arrived since the last report, head-of-line
  ages, and noisy UE/FBS positions.
* **Twin between reports:**
  * FBS position from the Kalman filter;
  * gain = path loss at the predicted distance x a fading factor relaxing
    toward 1 as rho^(2n);
  * backlog = previous + EMA arrivals − predicted service of the applied
    allocation;
  * URLLC head-of-line age advanced by one slot.
* At each sync: Eq. 13 `e_i = k̂_i − D_i` and Eq. 12
  `D_i ← alpha k̂_i + (1 − alpha) D_i`.
* **Ablation (`twin_prediction=False`):** the twin holds the last report
  unchanged, with no EMA and e_i = 0.
* **Tests:** the twin holds no RNG and no reference to the network; perturbing
  the hidden physical state between syncs does not change its prediction; a
  report supplied off-schedule is rejected.

The environment also logs, **for offline evaluation only**, the twin's
decision-time gain error (dB) and backlog error (kbit) against the physical
truth.

## 7. Methods

| | Observation | Action | Reward | Allocation |
|---|---|---|---|---|
| **A** original DT-DDPG (corrected) | paper per-UE state, 10 features x 50 (h, D_i, positions, FBS position, e_i, CSI) from the twin; no slice identity, no queue state | 100 values: 50 bandwidth preferences + 50 powers | Eq. 16 on physical outcomes | original decoder + Eq. 11 RB projection |
| **B** multi-slice DT-DDPG | 27 slice-level features from the twin | 6 values: 3 slice shares + 3 slice power levels | slice-aware (section 8) | slice shares → RBs → intra-slice scheduler |
| **B-noDT** | as B, but the twin holds the last report | as B | as B | as B |
| **C** equal split | none | 1/3 of the RBs per slice, 23 dBm | – | same scheduler |
| **C2** static load-proportional | none | shares ∝ configured mean load per slice | – | same scheduler |
| **D** queue-aware priority | same twin view as B | URLLC, then mMTC, get the RBs needed for estimated backlog + expected arrivals; eMBB gets the rest | – | same scheduler |

**B's state, per slice (7 features):**
* buffer occupancy;
* EMA demand / nominal load;
* mean spectral efficiency of the slice's users at P_max / 15;
* fraction of users with backlog;
* previous share;
* mean |e_i| / nominal per-user load;
* maximum head-of-line age, normalised by the deadline (or 50 slots).

**B's global features (6):** slots since sync / interval, FBS x and y, and the
three previous power levels.

**Inter-slice step:** `share = ((a + 1) / 2 + 1e-6) / sum(...)`, the same
normalisation the original decoder uses for bandwidth, then largest-remainder
rounding to exactly 100 RBs.

**Intra-slice scheduler (shared by B, B-noDT, C, C2 and D):**
* need = ceil(estimated backlog + expected arrivals in RBs);
* URLLC is served earliest-deadline-first;
* other slices get RBs in proportion to need, capped at need;
* leftover RBs are spread in proportion to EMA demand.

**Design decision:** having the agent choose slice shares while a fixed
scheduler handles users within each slice is a choice of this implementation;
the proposal does not prescribe it. Because A and B differ in both action
structure and slice awareness, the A-versus-B comparison cannot separate those
two effects.

All learners use the same DDPG code and the paper's hyper-parameters (actor
256-128, critic 512-256-128, batch 64, τ = 0.001, OU σ 0.2 → 0.05), the same
2,000 uniformly random warm-up steps, the same 300 training episodes
(60,000 transitions) on the same training scenarios, and 3 training seeds.

## 8. Slice-aware reward

Per slot, with every term in [0, 1] or a comparable range
(`src/environment/slice_reward.py`):

* `U_e = served_e / min(available_e, nominal eMBB load per slot)`
* `U_u = URLLC packets delivered / (delivered + lost to deadline or overflow)`
* `U_m` = the same delivery ratio for mMTC (lost = older than 50 ms, or overflow)
* `Q = mean_s backlog_s / buffer_s`
* `D = URLLC packets lost / nominal URLLC packets per slot`
* `F = 1 − Jain(U_e, U_u, U_m)`
* `S = ½ Σ|share_t − share_{t−1}|`
* `P = mean normalised power`

```
r = (w_e U_e + w_u U_u + w_m U_m)/(w_e + w_u + w_m) − 0.5 Q − 1.0 D − 0.5 F − 0.05 S − 0.01 P
```

Each component is logged (`r_*` keys). These are **soft** penalties: the
reward does not guarantee any SLO, and SLO attainment is reported separately.

**Development note (disclosed):** the first version of `U_e`, `U_m` and `Q`
was revised after a sanity check with the *rule-based* baselines, before any
compared agent was trained:
* `U_e` and `U_m` used `served / available`, which tends to 0 once a backlog
  exists;
* `Q` was normalised in a way that saturated for mMTC;
* together these made the equal split score highest despite serving only half
  of the eMBB traffic.

A short exploratory run also showed the agent could starve mMTC at no cost
within a 200 ms episode, so mMTC received the 50 ms access-delay budget that
the proposal's "access delay" indicator calls for. No reward change was made
after looking at the compared methods' results.

## 9. Metrics

These are defined in `src/metrics/slice_metrics.py` and computed from
physical outcomes only:
* throughput, total and per slice;
* spectral efficiency (delivered bits / (B · T));
* utilization (RB-slots that carried traffic / available RB-slots) and the
  allocated fraction;
* mean and p95 delay per slice, and eMBB delay standard deviation;
* URLLC violation rate;
* per-slice delivery ratio, drop rate, mean queue and served fraction;
* fraction of mMTC devices served;
* Jain fairness across slices;
* per-slice SLO attainment, against thresholds fixed in the config before
  testing.

## 10. Commands

```bash
python -m pytest -q
python scripts/run_multislice_experiments.py --workers 2           # full run (config defaults)
python scripts/plot_multislice.py --input results/multislice
# sensitivity / scenarios (any config path can be overridden):
python scripts/run_multislice_experiments.py --set digital_twin.sync_interval_slots=20 --output-dir results/multislice_sync20
python scripts/run_multislice_experiments.py --set slices.mmtc.num_users=60 --output-dir results/multislice_dense
```

## 11. Limitations

* The simulation uses Shannon capacity with no MCS cap, has no HARQ, and uses
  orthogonal RBs with no inter-cell interference. It has a single FBS whose
  trajectory follows the UE centroid, not the agent.
* "URLLC" here means a 5 ms modelled deadline at 1 ms granularity. It is not a
  claim about 3GPP URLLC reliability.
* There are only three training seeds and ten evaluation scenarios, with
  episodes of 0.2 s.

## 12. Proposal changes 1-3 (2026-10-20)

Motivated by `docs/multislice_improvement_analysis.md`. The original B is
unchanged; changes 2 and 3 are **new variants** next to it. Pre-change sources
are in `backups/pre_proposal_changes_2026-10-20/`. No base-code (single-slice)
file was modified.

### Change 1: fair test setup
* **Disjoint training scenarios per seed** (`training.disjoint_training_scenarios`):
  seed s trains on `1000 + s * 100000 + episode`. v0 gave every seed the same
  300 scenarios, which understated seed-to-seed spread. Methods with the same
  seed still see identical scenarios. `false` restores v0.
* **More evidence:** 5 training seeds (was 3) and 30 held-out evaluation
  scenarios (was 10). A validation range (800000+) is reserved for any future
  tuning and is never used for reported results.
* **Missing proposal baselines added:**
  * `S`, Standalone DDPG: the original agent (A) without Digital-Twin
    prediction; it holds the last measurement report.
  * `PF`, per-user Proportional Fairness: each slot, users with data get RBs in
    proportion to (bits one RB carries for them now) / (their average served
    bits), capped at need, at fixed 23 dBm. α = 0.05, as in the base code's PF.
* **Reference ceiling `D-ref`:** rule D with perfect information (sync every
  slot, no CSI or position error). It shows what is realistically reachable
  and is not a competitor.
* The runner refuses to overwrite a folder that already has results.

### Change 2: finer lane control (`B-S`)
`proposal.share_mapping: softmax` sets `shares = softmax(3 · a)` instead of
`((a+1)/2) / sum`. The best rule allocates about 92 / 5 / 3% of RBs. With the
linear mapping, a 5% share needs the actor output near -0.9, the edge of
tanh's range, where ±0.05 exploration noise moves the share by roughly ±50%
and gradients are small. With softmax the same shares sit mid-range and the
same noise moves them by about ±15% (tested in
`test_softmax_is_less_sensitive_to_noise_at_small_shares`). The scale 3.0 was
fixed in advance (largest/smallest share ratio e^6 ≈ 400) and not tuned.

### Change 3: lane-need information (`B-N`)
`proposal.need_features: true` appends three features: each slice's
twin-estimated RB need at P_max as a fraction of all RBs (capped at 2). This
is the same quantity the intra-slice scheduler and rule D already use,
`ceil(min(backlog + D_i, buffer) / bits_per_RB)` summed per slice. The state
grows from 27 to 30; the first 27 features are unchanged.

`B+` combines changes 2 and 3. All variants share the DDPG code,
hyper-parameters, 300 episodes, warm-up and slice-aware reward of B.

Results: `results/multislice_v1_fair/`. Tests: `tests/test_proposal_changes.py`.

### Results of changes 1-3 (`results/multislice_v1_fair/`, 5 seeds × 300 episodes, 30 held-out scenarios)

Paired tests over the 30 scenarios used a sampled sign-flip test (200,000
flips; the exact test is limited to n ≤ 20), with Holm adjustment. "Verified"
means the CI excludes 0, p_Holm < 0.05 and all training-seed pairings agree.

| Method | Slice reward | eMBB served | eMBB p95 delay (ms) | URLLC violation | mMTC delivery | Seeds converged |
|---|---:|---:|---:|---:|---:|---:|
| A: original DT-DDPG | 0.304 | 0.224 | 151.1 | 15.0% | 0.962 | 1/5 |
| S: standalone DDPG | 0.476 | 0.198 | 153.5 | 2.2% | 0.987 | 0/5 |
| **B: proposed** | **0.910** | 0.907 | 21.9 | 0.1% | 1.000 | 5/5 |
| B-S: + finer lane control | 0.918 | 0.908 | 21.7 | 0.1% | 1.000 | 4/5 |
| B-N: + lane-need information | 0.909 | 0.909 | 21.5 | 0.3% | 0.998 | 4/5 |
| B+: both | 0.914 | 0.906 | 22.3 | 0.2% | 1.000 | 5/5 |
| B-noDT | 0.820 | 0.827 | 37.5 | 3.1% | 1.000 | 3/5 |
| PF: Proportional Fairness | 0.803 | 0.686 | 81.6 | 0.0% | 1.000 | – |
| D: queue-aware rule | 0.868 | 0.922 | 19.1 | 4.0% | 1.000 | – |
| C2: static load-proportional | 0.708 | 0.931 | 17.5 | 15.6% | 1.000 | – |
| D-ref (perfect information, reference) | 0.944 | 0.943 | 14.7 | 0.0% | 1.000 | – |

* **B vs the original A and standalone S:** verified better on slice reward,
  eMBB served, eMBB p95 delay and URLLC violations (all seeds agree).
* **B vs PF:** verified better on slice reward, eMBB served and delay. PF is
  better on URLLC (0.0% vs 0.1%).
* **B vs D:** verified better on slice reward (+0.042) and URLLC (4.0% →
  0.1%), and verified worse on eMBB served (-1.6 pp) and p95 delay (+2.8 ms).
  This matches the 3-seed v0 result, now with disjoint training scenarios.
* **Changes 2 and 3 did not deliver the predicted gain.** B-S scores +0.008
  over B, significant but not consistent across seeds. B-N shows no reliable
  difference, and B+ +0.004 (seed-inconsistent). None reduced B's URLLC
  over-provisioning: the URLLC share stays at 10.2-10.8% against D's ~5%. The
  analysis's hypothesis that action precision caused the over-provisioning is
  **not supported**. The more likely cause is the reward weighting
  (lambda_deadline), to be tested with the reward-weight sweep (change 4).
* **Learning speed:** B-S reaches 98% of its best 25-episode score by episode
  ~105 against ~140 for B. That is a modest speed-up, measured on the
  seed-mean curve only.
* **Cost:** about 260-290 s of training per seed for the B variants against
  about 500 s for A and S (4 parallel jobs).
* S (no DT) scores higher than A on slice reward and URLLC. Both are far below
  B, and both optimise Eq. 16, not slice objectives.

## 13. Option A: reward-balance tuning (2026-10-20)

**Why.** Under the default weights, one lost or late URLLC packet costs about
0.44 reward in that slot, while serving 10% less eMBB in the same slot costs
about 0.03, and 1 Mbit of queued eMBB about 0.014 (measured with rule D on
validation scenarios). B therefore over-reserves for URLLC (~10.8% of RBs
against D's ~5%).

**What changed.** Only two reward weights: `lambda_deadline` (penalty per
lost or late URLLC packet) and `w_embb` (weight of eMBB utility). The agent,
state, action, scheduler and training settings are B's. The tuned variant is
`B-T` (`TUNED_REWARD` in `src/experiments/multislice_runner.py`); the default
config and method B are unchanged.

**How it was tuned** (`scripts/tune_multislice_reward.py`): a 3 × 3 grid,
`lambda_deadline` ∈ {1.0, 0.5, 0.25} × `w_embb` ∈ {1, 2, 3}, each with
3 training seeds, judged **only on 20 validation scenarios (800000-800019)**.
The selection rule was fixed before any result was seen:
* keep combinations with URLLC violation ≤ 0.5%;
* among them, pick the highest eMBB served fraction;
* if the top two are within 0.002, pick the lower eMBB p95 delay.

Slice reward was not used, because the weights change how it is computed.
Chosen: **lambda_deadline = 0.5, w_embb = 3** (validation: eMBB served
0.885 → 0.894, URLLC violation 0.16% → 0.34%). Full table:
`results/multislice_reward_tuning/`.

**Final test** (`results/multislice_v2_tuned_test/`, 5 seeds × 300 episodes,
the same 30 held-out test scenarios and training scenarios as
`results/multislice_v1_fair/`, used once):

| Method | eMBB served | eMBB p95 delay (ms) | eMBB mean delay (ms) | URLLC violation | URLLC p95 delay (ms) | Utilization |
|---|---:|---:|---:|---:|---:|---:|
| A: original DT-DDPG | 0.224 | 151.1 | 68.4 | 14.98% | 2.79 | 0.227 |
| B: proposed | 0.907 | 21.9 | 12.7 | 0.12% | 3.25 | 0.840 |
| **B-T: tuned reward** | **0.912** | **20.9** | **12.0** | 0.37% | 3.53 | 0.844 |
| D: queue-aware rule | 0.922 | 19.1 | 11.0 | 3.97% | 4.93 | 0.854 |
| D-ref (perfect information, reference) | 0.943 | 14.7 | 7.5 | 0.00% | 2.00 | 0.896 |

* **B-T vs B:**
  * better: eMBB served +0.5 pp, p95 delay -1.0 ms, mean delay -0.7 ms;
  * worse: URLLC violations +0.25 pp (0.12% → 0.37%) and URLLC p95 delay
    +0.28 ms.
  * All differences are significant on the 30 scenarios but **not consistent
    across every training-seed pairing** (agreement 0.64-0.96). They are
    small, likely-real shifts, not verified improvements. URLLC stays under
    the 1% SLO and the 0.5% tuning limit. B-T's URLLC share fell from about
    10.8% to 9.1%.
* **B-T vs A:** verified better on eMBB served, eMBB delay, URLLC violations
  and utilization (all seeds agree).
* **B-T vs D:** still verified worse on eMBB (-1.05 pp served, +1.8 ms p95)
  and verified better on URLLC (0.37% vs 3.97% violations).
* **Conclusion:** reward balance moves B along its eMBB-URLLC trade-off as
  intended, but the gain is small and the gap to D on eMBB remains.

## 14. Stress tests, ablations, statistics and final report (2026-10-20)

* **Stress tests** (`scripts/run_multislice_stress.py`, `results/multislice_stress/`):
  * mMTC devices 60 / 120;
  * FBS speed 5 / 20 / 40 m/s;
  * eMBB ON fraction 25% / 10% at the same mean load;
  * DT sync 1 / 20 / 50 ms;
  * high measurement noise (3 dB CSI, 5 m position).

  Each changes one setting and runs A, B, B-T and the rules with 3 seeds on
  the 30 test scenarios.
* **Ablations** (`results/multislice_v3_ablations/`, 5 seeds):
  * `B-noMob` drops the two FBS position features
    (`proposal.mobility_features: false`);
  * `B-noViol` sets `lambda_deadline = 0`.
* **Statistics:** `sign_flip_p` now uses a seeded Monte Carlo test (200,000
  flips, (b+1)/(B+1) estimator) for n > 20. For n ≤ 20 it is still exact, so
  earlier results are unchanged (`tests/test_statistics.py`).
* **PF2** (`run_proportional_fair(..., packet_activation=True)`): PF that
  schedules only users holding a whole packet. It was added because PF v1
  gave 98% of RBs to mMTC devices at 120 devices. It was evaluated on each
  finished run's saved configuration by `scripts/add_rule_to_results.py`
  (`eval_raw_addon.csv`).
* **Final report:** `results/final_report/` (README with findings, caveats and
  reproduction commands; figures; tables), built by
  `scripts/make_multislice_report.py`. The older `scripts/plot_multislice.py`
  and `scripts/analyze_multislice.py` remain for the v0 run's method set.
