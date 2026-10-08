# Initial Multi-Slice Environment

`MultiSliceEnvironment` is the first working simulator for the proposed
system. It is deterministic and queue based so we can validate multi-slice
logic before adding mobile users, fading channels, a Digital Twin, or DDPG.

## Per-Step Flow

1. The traffic generator creates one demand record for every assigned user.
2. Generated packets enter their slice queue.
3. An action allocates bandwidth and power to eMBB, URLLC, and mMTC.
4. The environment validates that allocations are non-negative and remain
   within the total bandwidth and power budgets.
5. Packets are served first-in, first-out within each slice.
6. It returns per-slice traffic, queue, throughput, latency, and QoS results.

## Current Channel Abstraction

For this initial version, service capacity is derived from the allocated
bandwidth, allocated power, simulation-step duration, and a fixed reference
SNR. This is deliberately a temporary abstraction. The future channel model
will replace the fixed reference SNR with per-user channel gain, mobility, and
Digital-Twin predictions without changing the environment's external action
or metric interface.

## Action

Each step supplies exactly one `SliceAllocation` for each slice:

```text
eMBB:  bandwidth (MHz), power (W)
URLLC: bandwidth (MHz), power (W)
mMTC:  bandwidth (MHz), power (W)
```

The sum of all slice bandwidth allocations cannot exceed the configured total
bandwidth; the equivalent rule applies to power.
