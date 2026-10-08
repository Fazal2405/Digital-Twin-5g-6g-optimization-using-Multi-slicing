# Results and Reporting Record

## Smoke-Test Result: Not a Research Claim

The first end-to-end comparison used a deliberately short run:

- DDPG training: 5 episodes of 20 steps;
- evaluation: 2 held-out seeds (`101`, `102`);
- environment: initial fixed-channel queue simulator.

| Method | eMBB delivery ratio | URLLC delivery ratio | mMTC delivery ratio |
|---|---:|---:|---:|
| Static 40/40/20 | 0.235 | 1.000 | 1.000 |
| DT-DDPG multi-slice | 0.293 | 0.250 | 0.417 |

This run confirms that the pipeline works. It does **not** show that DDPG is
better: five training episodes are insufficient, and the learned policy harms
URLLC and mMTC in this smoke test. Report this only as an implementation
check, never as a final project result.

## Required Final Experiment

Run a longer training session and evaluate both methods on the same held-out
seeds:

```bash
python scripts/train_ddpg.py --episodes 50 --steps 50 --checkpoint models/ddpg.pt
python scripts/run_comparison.py --checkpoint models/ddpg.pt --seeds 101 102 103 --steps 50
python scripts/summarize_results.py
python scripts/plot_comparison.py
```

Record the Git commit, configuration, training seed, evaluation seeds, and all
raw CSV files for every result included in the report.

## Interpretation Rules

- Compare means across the same evaluation seeds; do not compare single runs.
- Treat a lower URLLC deadline-violation rate and higher reliability as more
  important than a small eMBB throughput gain.
- State that these results use the fixed-channel environment until user
  mobility, UAV/FBS mobility, and channel fading are integrated.
