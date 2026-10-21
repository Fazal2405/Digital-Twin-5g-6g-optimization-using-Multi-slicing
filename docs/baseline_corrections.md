# Baseline corrections to the original DT-DDPG implementation

This note separates **bug fixes** (required for correctness) from the
**multi-slice extension** (docs/multislice.md). Every fix can be switched off
through the `compatibility` section of `configs/paper_config.yaml`;
`configs/paper_config_legacy.yaml` restores the original repository behaviour
so the original numbers can be reproduced.

## Information categories

| Category | Who may use it | Examples |
|---|---|---|
| Observable by the real system | physical network only | true packet sizes, true channel gains each step |
| Available to the Digital Twin | twin, and therefore the agent | measurements at a synchronization, its own predictions, the allocation it issued |
| Offline evaluation only | logs and metrics | actual latency/throughput used to score methods, twin-vs-physical error |

## B1. Digital Twin saw physical traffic between synchronizations

* **Where:** `src/digital_twin/twin.py`, `DigitalTwin.advance()`.
* **Bug:** the synchronization error `e_i = k_i - k̂_i` (paper Eq. 13) was
  computed from the physical packet sizes on *every* step and placed in the
  agent's state. Because `k̂_i` is also in the state, the agent could recover
  the exact physical packet sizes on non-synchronized steps (verified:
  reconstruction error 6e-11 bits). The configured 5-step synchronization
  interval therefore did not limit the twin's information.
* **Fix:** Eq. 13 is evaluated only on synchronization steps; between them the
  twin carries its last *measured* error.
* **Switch:** `compatibility.legacy_twin_error_every_step`.
* **Tests:** `test_twin_does_not_observe_physical_packets_between_synchronizations`,
  `test_legacy_switch_reproduces_original_leak`.

## B2. DT-DDPG was trained on the twin's predicted reward

* **Where:** `src/environment/dt_ddpg_env.py`, `DTDDPGEnvironment.step()`.
* **Paper specification:** Algorithm 1, step 9 simulates `a_t` in the DT to
  *estimate* latency and reward; step 10 applies `a_t` to the physical network
  and observes `s_{t+1}` and the **actual** `r_t`; step 11 stores that
  transition. The original code stored the predicted reward.
* **Consequence:** the agent could be rewarded for actions the twin predicted
  to be good regardless of the physical outcome. Under random actions the
  per-step average of predicted and actual latency was essentially uncorrelated
  (r ≈ -0.02), so the learning signal was largely disconnected from reality.
* **Fix:** the stored reward is Eq. 16 evaluated with the **measured physical
  latencies**; the λ, γ and β terms are unchanged (γ uses the twin's latest
  measured `e_i(t)`, as before). The predicted reward, actual reward and each
  actual Eq. 16 term are logged separately (`predicted_reward`,
  `actual_reward`, `actual_latency_term`, ...).
* **Switch:** `compatibility.dt_reward_source: predicted`.
* **Tests:** `test_dt_ddpg_stores_actual_reward_by_default_and_logs_both`,
  `test_dt_ddpg_predicted_reward_mode_reproduces_original_behaviour`.

## B3. Resource utilization and throughput measured the wrong quantities

* **Where:** `src/metrics/core.py`, `src/network/simulator.py`.
* **Bug:** "resource utilization" was `sum(B_i) / B`, which is always 100%
  because the action decoder always hands out the full 20 MHz. "Throughput"
  was `sum(R_i)`, the achievable rate, not traffic actually delivered.
* **Fix — explicit definitions:**
  * `allocated_bandwidth_fraction = sum_i B_i / B` (allocated, not used);
  * `resource_utilization = sum_i B_i * min(dt, k_i / R_i) / (B * dt)`, the
    fraction of available bandwidth-time actually spent transmitting, in [0, 1];
  * `throughput_mbps = sum_i min(k_i, R_i dt) / dt` (delivered traffic);
  * `capacity_mbps = sum_i R_i` (the old "throughput").
* **Finding:** in the original single-slice setup every packet is delivered
  within the 1 s step for every method, so delivered throughput is fixed by
  demand (~40 Mb/s) and utilization is about 20%. These metrics cannot
  separate the methods in that environment.
* **Tests:** `test_utilization_counts_used_not_allocated_bandwidth`,
  `test_snapshot_separates_capacity_delivered_throughput_and_utilization`.

## B4. Time-limit cut-off stored as a terminal state

* **Where:** all training loops.
* **Bug:** the 60-step episode end is a time limit, not a terminal network
  state, but `done=True` was stored, so the critic did not bootstrap from
  `s_{t+1}` at the cut-off (the state contains no time feature).
* **Fix:** environments expose `info["terminal"]` (always false for a time
  limit) and the training loops store that instead of `done`.
* **Switch:** `compatibility.legacy_time_limit_as_terminal`.
* **Test:** `test_time_limit_is_not_stored_as_terminal_state`.

## B5. Missing no-learning reference

The comparison had no static baseline, although the paper's 25% claim is
relative to static methods. `scripts/run_all_experiments.py` now includes
**static equal split** at the default 20 dBm and at the 23 dBm maximum.

## Second audit (2026-10-20)

A second pass over the single-slice baseline found four further defects. None
changes the DT-DDPG algorithm, the state, the action or the Eq. 16 reward.
The pre-audit sources are kept in `backups/pre_audit_2026-10-20/`. Results go
to `results/comparison_audited/`; `results/comparison/` (original) and
`results/comparison_corrected/` (after B1-B5) are left untouched.

### B6. "Independent" training seeds trained on almost the same scenarios

* **Where:** every training loop (`scripts/run_all_experiments.py`,
  `tune_dt_ddpg.py`, `train_dt_ddpg.py`, `train_ddpg.py`,
  `src/baselines/runner.py`).
* **Bug:** episode `e` of the run with training seed `s` reset the simulator
  with seed `s + e`. With seeds 42/43/44 and 1000 episodes, the runs shared
  999 (42 vs 43) and 998 (42 vs 44) of their 1000 training scenarios. Only the
  network initialisation and exploration noise differed, so the across-seed
  standard deviation understated the true run-to-run variability.
* **Fix:** `src/experiments/seeding.py` gives each training seed its own block
  of scenario seeds (`(s + 1) * 10^6 + e`). Blocks never overlap each other or
  the held-out evaluation scenarios, which are unchanged (10042-10051).
  `tune_dt_ddpg.py` now evaluates on those same held-out scenarios (it used
  10000-10009).
* **Tests:** `test_training_scenarios_are_disjoint_across_seeds_and_from_evaluation`,
  `test_original_seed_scheme_overlapped_almost_completely`.

### B7. Q-learning state encoder collapsed to a single state

* **Where:** `src/baselines/discrete.py`, `encode_network_state()`.
* **Bug:** the 27 states were built from fixed bin edges on three aggregate
  features (mean load, mean channel gain in dB, load variability). Each is an
  average over 50 i.i.d. UEs, so it concentrates in the middle bin: 99.5% of
  steps (1194/1200 measured) fell in state 13. Tabular Q-learning was therefore
  a 10-armed bandit, not the state-based method the code describes.
* **Fix:** the edges are placed at each feature's empirical tertiles, measured
  on 20 *training* scenarios of the run's own seed before training
  (`calibrate_catalog`). The features do not depend on the allocation, so the
  calibration uses no policy and no evaluation data. The catalog's ten actions,
  ε = 0.1 and the learning rate are unchanged. Calibrated, the evaluation
  scenarios visit 15+ states, none holding more than 20% of steps.
* **Switch:** `compatibility.legacy_q_state_bins: true` restores the original
  edges.
* **Tests:** `test_legacy_q_state_bins_collapse_to_one_state`,
  `test_calibrated_q_state_bins_use_many_states_without_evaluation_scenarios`,
  `test_legacy_switch_keeps_original_q_state_bins`.

### B8. Jitter's first sample measured a policy the method did not choose

* **Where:** `src/baselines/runner.py`, `summarize()`.
* **Bug:** `reset()` evaluates a default equal-split allocation to produce the
  initial observation, and jitter at step 1 is `|L(step 1) - L(reset)|`. That
  first sample compared each method with the default allocation, not with its
  own previous step.
* **Fix:** episode jitter is averaged over steps 2..T. Latency, throughput and
  utilization still use all T steps.
* **Test:** `test_jitter_excludes_the_reset_observation`.

### B9. `scripts/train_ddpg.py` ignored the configuration

* **Bug:** the standalone-DDPG script built `DDPGConfig` from its defaults
  instead of `configs/paper_config.yaml`, unlike `run_all_experiments.py`.
  The defaults happen to equal the current YAML values, so results were
  unaffected, but any configuration change would silently not apply.
* **Fix:** it now builds the agent from the configuration, like the other scripts.

### Checked and found correct

These were verified by reading the code and by the existing tests:

* **State:** 10 features × 50 UEs. Eq. 14 plus CSI as in Algorithm 1 (B1 fix holds).
* **Action:** 50 bandwidth weights normalised to B and projected to RB
  multiples with ≥1 RB per UE (Eq. 11), plus 50 powers in [P_min, P_max].
* **Reward (Eq. 16):** terms, signs, λ = 0.1, γ = 0.05 and β are as
  documented. The actual physical latencies are used (B2).
* **DDPG:** Actor (256, 128, tanh) and critic (512, 256, 128) match the paper.
  The critic minimises the TD error using target networks (Eq. 18); the actor
  follows ∇_a Q (Eq. 20); soft updates use τ = 0.001 (Eq. 19).
* **Replay buffer:** uniform sampling without replacement.
* **Exploration:** OU noise with σ decaying from 0.2 to 0.05 over 500 episodes.
* **Termination:** time-limit cut-offs are not stored as terminal (B4).
* **Evaluation:** every method is evaluated with the same physical simulator
  on the same held-out scenarios. The simulator's random draws do not depend
  on the allocation, so all methods see identical traffic, mobility and fading.

### Known limitations (not changed, not bugs)

* The Kalman filter's measurement-noise covariance R assumes a 2 m std, but
  synchronisation measurements of the FBS position are noise-free. Adding
  noise would change the paper setting, so it is left as is.
* The latency term `e_i/c` converts bits to metres with an assumed 1e-6 m/bit,
  which makes it nanoseconds, i.e. negligible. The physical simulator uses
  `sync_error_m = 0`.
* The sync-error term γ Σ|e_i| in DT-DDPG's reward does not depend on the
  action (≈ 0.84 ± 0.27 per step against a latency term of ≈ 13). It adds
  reward noise that standalone DDPG, which has no twin, does not see. This is
  how Eq. 16 is specified, so it is kept.
* The two DDPG methods also control power (up to 23 dBm). Q-learning, DQN and
  PF use a fixed 20 dBm, as in the paper's discrete baselines. The static
  23 dBm reference shows how much of a gap power alone explains.

### Blockage: not implemented (documented limitation)

The paper lists "blockage handling" as a contribution. Its only technical
statement is that the DT "models NTN conditions, such as channel variations and
blockages using real-time CSI". It gives no blockage process: no LoS/NLoS
probability, no blockage attenuation, no blockage duration or correlation, no
blocker density, and no result that isolates the effect of blockage. Its
channel (Eq. 2) is a single Rician link, and its simulation section has no
blockage parameter.

A defensible model exists, the Al-Hourani et al. (2014) air-to-ground LoS
probability `P_LoS(θ) = 1 / (1 + a·exp(-b(θ - a)))` with extra NLoS loss.
But every choice it needs (environment type, a, b, the LoS/NLoS excess loss,
whether blockage persists across steps, and how the Rician K changes under
NLoS) would come from us, not from the paper. It would also change every
baseline number, so the reproduction would no longer test the paper's setting.
The baseline therefore keeps the paper's unblocked Rician channel (K = 6), and
blockage is recorded as a reproduction gap. If it is added later, it should be
an opt-in switch whose default is off, with its parameters cited and its
results reported separately from the baseline.

## Not changed (documented deviations, preserved for fidelity)

* Proportional Fairness uses `packet size / average rate` rather than the
  textbook `instantaneous achievable rate / average rate`.
* Rewards are not rescaled; the duplicate CSI feature in the 10-feature state
  is kept because Algorithm 1 lists both `h_i` and `CSI_i`.
* Packet sizes and Rician fading are drawn independently every step and there
  are no queues. This is why a static equal split is hard to beat in the
  single-slice environment; it is addressed by the multi-slice environment, not
  by changing the original one.

## Validation results

See the "Corrected single-slice results" section of
`docs/experiment_results.md` (filled from `results/comparison_corrected/`).
