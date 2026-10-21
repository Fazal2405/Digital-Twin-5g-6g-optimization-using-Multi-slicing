# Multi-Slice NTN Digital Twin

A research project extending AI-driven Digital Twin (DT) resource allocation
for 5G/6G Non-Terrestrial Networks (NTN) from one eMBB slice to three slices
(eMBB, URLLC, mMTC).

> **Branch `verified-implementation`** replaces the earlier implementation on
> the `feature/*` branches, which was found to be incorrect or incomplete. That
> earlier work stays in git history and on its branches but is **not** part of
> this branch. Every result here was produced by the code on this branch, and
> the tests and report scripts reproduce it (see "Reproduce" below).

## Research problem

The reference paper (Ali & Arslan, *AI-Driven Digital Twins: Optimizing
5G/6G Network Slicing With NTNs*, IEEE WCL, 2026) uses a Digital Twin and
DDPG (deep deterministic policy gradient) to allocate bandwidth and power for
a single eMBB slice served by a UAV flying base station (FBS). This project:

1. reproduces and audits that DT-DDPG baseline;
2. builds a multi-slice NTN simulation with eMBB (bursty video), URLLC
   (5 ms deadline) and mMTC (intermittent devices);
3. proposes a slice-aware DT-DDPG (method **B**): slice-level DT state,
   slice-share and power actions, a fixed intra-slice scheduler, and a
   service-aware reward;
4. compares it fairly with the original DT-DDPG (method **A**) and with
   standard baselines, and tests robustness and ablations as the proposal
   requires.

## Main verified results

> **Generated outputs are not stored in this repository.** `results/`
> (tables, figures, raw CSVs) and `logs/` are kept locally and excluded by
> `.gitignore`. Regenerate them with the commands under "Reproduce", or ask the
> authors for the archived copy.

All numbers below are reproduced by `scripts/make_multislice_report.py`, which
writes `results/final_report/`. Every method is evaluated on the same 30
held-out test scenarios; learned methods use 5 training seeds.

| Method | eMBB served | eMBB p95 delay | URLLC late/lost | mMTC delivered | Total throughput |
|---|---:|---:|---:|---:|---:|
| A: original DT-DDPG | 22.4% | 151.1 ms | 15.0% | 96.2% | 39.3 Mb/s |
| **B: proposed multi-slice DT-DDPG** | **90.7%** | **21.9 ms** | **0.12%** | **100%** | **141.9 Mb/s** |
| B-T: B with tuned reward weights | 91.2% | 20.9 ms | 0.37% | 100% | 142.7 Mb/s |
| D: queue-aware rule (no learning) | 92.2% | 19.1 ms | 3.97% | 100% | 144.2 Mb/s |

* **B vs A:** verified better on every metric. A difference counts as
  verified only if the paired test gives p_Holm < 0.05, the 95% CI excludes
  0, and every training-seed pairing agrees. The same holds in all 11 stress
  scenarios: mMTC density, FBS speed, eMBB burstiness, DT sync interval and
  measurement noise.
* **B vs the best rule (D):** B loses 1.6 pp of eMBB service but has about
  30× fewer late or lost URLLC packets. Both differences are verified.
* **Ablations:** the Digital Twin's prediction is the most valuable single
  ingredient. Removing it costs 8.0 pp of eMBB service and 2.9 pp of URLLC
  loss (verified).
* **Changes that did not reliably help:** reward tuning (B-T), finer
  lane-share control (B-S), lane-need features (B-N) and removing the FBS
  position features gave small or seed-inconsistent differences.
* **Reproduction of the single-slice paper:**
  * the method is reproduced;
  * the paper's "25% lower latency than static methods" is **not**
    reproduced: a static equal split at maximum power stays best;
  * with 2000 training episodes, DT-DDPG does beat standalone DDPG.

  See `docs/experiment_results.md`.

**Caveats:**
* An early PF baseline was flawed at high device density. It was fixed as PF2,
  and both versions are reported.
* One B seed was unstable under high measurement noise.
* The stress tests use 3 seeds.
* The results rest on simulation assumptions (see `docs/multislice.md`).

## Where things are

| Path | Contents |
|---|---|
| `results/final_report/` | *Generated locally, not committed.* Final multi-slice results: findings, figures, tables with paired statistics |
| `docs/multislice.md` | Multi-slice design, methods, every change made, and results (sections 12-14) |
| `docs/baseline_corrections.md` | Bugs found and fixed in the single-slice baseline (B1-B9), and the blockage decision |
| `docs/experiment_results.md` | Single-slice baseline results, in chronological order (the last section is final) |
| `docs/multislice_improvement_analysis.md` | Pre-experiment analysis and predictions (some were later disproved; see the note at its top) |
| `docs/phase1.md` - `docs/phase5.md` | Step-by-step reproduction of the paper's method |
| `docs/history/original_design.md` | The project's original design plan, kept for reference (superseded) |
| `configs/` | `paper_config.yaml` (baseline), `paper_config_legacy.yaml` (original buggy behaviour), `multislice_config.yaml`; assumptions are tagged |
| `src/` | Simulator, channel, traffic, Digital Twins, environments, DDPG, baselines, metrics, statistics |
| `scripts/` | Experiment runners, tuning, stress tests, report and figure generators |
| `tests/` | 70 automated tests |

## Setup

```bash
python3 -m pip install -r requirements.txt     # numpy, matplotlib, PyYAML, pytest, torch, streamlit
python3 -m pytest -q                           # 70 tests
```

The experiments were run with Python 3.12, PyTorch 2.14, numpy 2.5 and
matplotlib 3.11 on a MacBook Air (8 cores, CPU only).

## Reproduce

Trained models (~1.1 GB) are not committed; the commands below recreate them.
Each runner refuses to overwrite a finished results folder and resumes
interrupted runs.

**Single-slice baseline** (paper reproduction, about 4 h in total):

```bash
python3 scripts/run_all_experiments.py --train-seeds 42 43 44 --output-dir results/comparison_audited
python3 scripts/run_all_experiments.py --train-seeds 45 46 47 48 49 --threads 2 --output-dir results/seeds_45_49
python3 scripts/run_all_experiments.py --train-seeds 42 43 44 --episodes 2000 --methods DT-DDPG "Standalone DDPG" --threads 2 --output-dir results/longer_training_2000ep
for M in 10 20 30 40; do python3 scripts/run_all_experiments.py --train-seeds 42 43 44 --num-ues $M --threads 2 --output-dir results/ue_sweep/M$M; done
python3 scripts/make_paper_figures.py
```

**Multi-slice study** (about 5 h in total):

```bash
python3 scripts/run_multislice_experiments.py --workers 4 --methods A S B B-S B-N B+ B-noDT C C2 D PF D-ref C-noDT D-noDT A-static --output-dir results/multislice_v1_fair
python3 scripts/tune_multislice_reward.py --workers 4
python3 scripts/run_multislice_experiments.py --workers 5 --methods B-T --output-dir results/multislice_v2_tuned_test
python3 scripts/run_multislice_stress.py --workers 5
python3 scripts/add_rule_to_results.py --rule "PF2: Proportional Fairness, packet-level activation"
python3 scripts/make_multislice_report.py
```

Re-running the DT-DDPG baseline (seed 42) and method B (seed 0) from scratch
reproduced the archived results bit-for-bit.

## Dashboard

The repository also includes a small inference-only dashboard for demonstrating
the multi-slice allocation decision without retraining a model:

```bash
python3 -m pip install -r requirements.txt
streamlit run frontend/app.py
```

It can display the queue-aware Digital-Twin reference, equal split, and static
load-proportional policies immediately. After a local multi-slice run creates a
`results/**/checkpoints/B_seed*.pt` file, the trained multi-slice DT-DDPG policy
can be selected from the dashboard. Generated results and model checkpoints
remain local and are excluded from Git.

## Team history

The earlier implementation lives on `feature/digital-twin-rl`,
`feature/environment`, `feature/evaluation` and `feature/shared-interfaces`.
`main` holds the original project definition. This branch starts from `main`,
so that history is preserved.
