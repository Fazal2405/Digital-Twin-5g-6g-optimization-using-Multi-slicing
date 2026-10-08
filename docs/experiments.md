# Reproducible Experiments

Each method must run under exactly the same experiment configuration. The
framework creates a new environment with the same seed for every method, so
the users, slice assignment, and random traffic trace are identical.

## Raw Results

One row is saved for each combination of:

- method;
- random seed; and
- slice (eMBB, URLLC, mMTC).

Raw repeated-seed rows are retained instead of saving only an average. This
lets us report means, variation, and statistically defensible comparisons.

Run the static baseline for three seeds:

```bash
python scripts/run_static_experiment.py --seeds 42 43 44
```

The output is `results/static_results.csv`. Do not compare methods that use a
different seed list, environment configuration, or traffic configuration.

## DDPG Comparison Workflow

Train and save the DDPG checkpoint first:

```bash
python scripts/train_ddpg.py --episodes 50 --steps 50
```

Then evaluate both methods on the same held-out seeds and produce raw results,
a mean table, and a plot:

```bash
python scripts/run_comparison.py --seeds 101 102 103 --steps 50
python scripts/summarize_results.py
python scripts/plot_comparison.py
```

Use different evaluation seeds from the initial training seed. These outputs
are valid only for the current fixed-channel environment; they must not be
presented as final mobile-NTN results until the mobility/channel component is
integrated.
