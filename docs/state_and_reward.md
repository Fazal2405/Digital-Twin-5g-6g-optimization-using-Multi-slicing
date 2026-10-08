# State and Reward Design

The future DDPG agent needs two things: an observation (what it can see) and a
reward (how it knows whether its decision was helpful).

## State: What the Agent Sees

The state vector has 16 values:

1. episode progress; and, for eMBB, URLLC, and mMTC in that order:
   - queued-packet fraction;
   - queued-byte fraction;
   - fraction of users in the slice;
   - previous bandwidth fraction;
   - previous power fraction.

All values are normalized to the range from zero to one. Keeping a fixed order
and scale is important because neural networks learn from numerical inputs.

## Reward: What the Agent Tries to Improve

The reward combines:

- eMBB delivered throughput, with a small latency penalty;
- URLLC packets delivered on time, with a strong late-packet penalty;
- mMTC successful connections;
- Jain fairness and resource utilization; and
- a penalty for large allocation changes between adjacent steps.

The URLLC reward is multiplied by the fraction of its currently generated
packets that were delivered. This prevents the agent from receiving a false
high reliability score merely by serving no URLLC packets.

The weights in `RewardConfig` are initial research assumptions. We will vary
them later as an ablation experiment rather than treating them as final values.
