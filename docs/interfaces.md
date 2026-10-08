# Shared Interfaces

This document defines how the environment, Digital Twin, reinforcement-learning
agent, and evaluation code communicate.

All team members must follow these interfaces unless the team agrees to update
this document first.

## 1. Environment Reset

```python
observation, info = environment.reset(seed=42)
```

Return values:

- `observation`: NumPy array with shape `(22,)` and dtype `float32`;
- `info`: dictionary containing initial metrics and state information.

## 2. Environment Step

```python
next_observation, reward, terminated, truncated, info = (
    environment.step(action)
)
```

Return values:

- `next_observation`: NumPy array with shape `(22,)`;
- `reward`: one Python float;
- `terminated`: Boolean indicating a natural episode ending;
- `truncated`: Boolean indicating a time-limit ending;
- `info`: dictionary containing detailed metrics.

## 3. Action Format

The action is a NumPy array with shape `(6,)`.

```text
action[0] = eMBB bandwidth share
action[1] = URLLC bandwidth share
action[2] = mMTC bandwidth share
action[3] = eMBB power share
action[4] = URLLC power share
action[5] = mMTC power share
```

All action values must initially be in the range `[0.0, 1.0]`.

The environment is responsible for:

- clipping invalid values;
- enforcing non-negative allocations;
- ensuring total bandwidth allocation does not exceed available bandwidth;
- ensuring total power allocation does not exceed available power.

If requested shares exceed the available resource, the environment may scale
them down proportionally.

## 4. Observation Format

The observation is a fixed-length NumPy array with shape `(22,)`.

For each slice, the observation contains six values:

```text
1. normalized traffic demand
2. average channel quality
3. average queue length
4. previous bandwidth share
5. previous power share
6. active-user count
```

The order is:

```text
eMBB:
  indices 0-5

URLLC:
  indices 6-11

mMTC:
  indices 12-17
```

The final four values are global network values:

```text
index 18 = normalized FBS x-position
index 19 = normalized FBS y-position
index 20 = normalized FBS speed
index 21 = Digital Twin synchronization error
```

All observation values must be finite and normalized where possible.

## 5. Metrics Format

The `info` dictionary must contain the following structure:

```python
info = {
    "embb": {
        "throughput_mbps": 0.0,
        "latency_ms": 0.0,
        "jitter_ms": 0.0,
    },
    "urllc": {
        "latency_ms": 0.0,
        "deadline_violation_rate": 0.0,
        "reliability": 0.0,
    },
    "mmtc": {
        "connectivity": 0.0,
        "access_delay_ms": 0.0,
        "packet_delivery_rate": 0.0,
    },
    "network": {
        "bandwidth_utilization": 0.0,
        "power_utilization": 0.0,
        "fairness": 0.0,
    },
}
```

The environment may include additional diagnostic fields, but these fields
must remain available.

## 6. Reward Interface

```python
reward = reward_function.compute(
    metrics=info,
    action=action,
    previous_action=previous_action,
)
```

The reward must be a single finite Python float.

The reward should consider:

- throughput;
- latency;
- URLLC deadline violations;
- URLLC reliability;
- mMTC connectivity;
- resource utilization;
- fairness;
- allocation instability.

Reward weights must come from configuration files rather than being hard-coded.

## 7. Digital Twin Interface

The Digital Twin receives physical-network observations:

```python
twin_state = digital_twin.observe(physical_state)
```

It produces the agent-facing state:

```python
observation = digital_twin.build_observation(twin_state)
```

A synchronization step must be supported:

```python
digital_twin.synchronize(physical_state)
```

The Digital Twin should track:

- latest physical state;
- predicted traffic demand;
- synchronization error;
- previous state;
- synchronization interval.

## 8. Agent Interface

The reinforcement-learning agent must support:

```python
action = agent.select_action(observation, training=True)
```

Training:

```python
agent.store_transition(
    observation,
    action,
    reward,
    next_observation,
    terminated,
)

agent.train_step()
```

Saving and loading:

```python
agent.save("results/multislice/model.pt")
agent.load("results/multislice/model.pt")
```

The agent must receive an observation of shape `(22,)` and produce an action
of shape `(6,)`.

## 9. Determinism

Experiments must record:

- random seed;
- number of users;
- slice proportions;
- bandwidth;
- power budget;
- episode length;
- training episodes;
- Digital Twin synchronization interval;
- reward weights.

Using the same seed and configuration should produce repeatable results within
the expected limits of the learning algorithm.

## 10. Version

Current interface version:

```text
v1
```

Any change to the observation shape, action shape, or required metric fields
must update this document and be reviewed by all three team members.