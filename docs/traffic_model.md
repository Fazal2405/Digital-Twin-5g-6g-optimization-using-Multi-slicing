# Slice-Specific Traffic Model

Traffic is generated once for every assigned user at each simulation step. A
seeded pseudo-random generator makes each trace reproducible; comparison
experiments must reuse the exact same trace for every method.

| Slice | Model | Default behaviour |
|---|---|---|
| eMBB | Bursty persistent traffic | Three packets per step, with a 20% chance of a three-times burst |
| URLLC | Periodic low-latency traffic | One 256-byte packet per step |
| mMTC | Intermittent device activity | A 100-byte packet with a 10% activity probability per step |

The eMBB packet size is 12,000 bytes. URLLC and mMTC packet sizes are 256 and
100 bytes respectively, as specified in `src/multislice/slices.py`.

Inactive mMTC devices remain present in a generated step with zero packets.
This retains their device state for future connectivity and access-delay
evaluation.

## Reproducibility

Create one `TrafficGenerator` with a fixed seed, generate the complete trace
once, and provide that saved trace to every algorithm. Calling `reset()`
restores its initial seeded random stream.
