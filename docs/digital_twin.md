# Slice-Aware Digital Twin

The Digital Twin is a separate software copy of the physical multi-slice
environment. It does not replace the physical simulator; it receives periodic
state synchronization and is used to estimate the current state between them.

## Current Capabilities

- stores the last synchronized 16-value state observation;
- predicts the next generated packet count for each slice using exponential
  smoothing;
- synchronizes every configurable number of steps; and
- measures synchronization error as the mean difference between the physical
  and twin queue features.

The initial predictor is intentionally simple and transparent. A later study
can replace it with a learned predictor while retaining exactly the same input,
output, synchronization interval, and error metric.

Run the ten-step demonstration from the repository root:

```bash
python scripts/run_digital_twin_demo.py
```

Try changing `sync_interval_steps` in the script. A larger interval means
fewer synchronization messages but a potentially older, less accurate twin
state. This is one of the planned robustness experiments.
