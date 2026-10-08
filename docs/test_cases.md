# Initial Test Cases

## Deterministic Smoke Test

Run a fixed scenario before any DDPG training:

- random seed: `42`
- users: `6`
- slice mix: `2` eMBB, `2` URLLC, `2` mMTC
- simulation steps: `10`
- total bandwidth: `20 MHz`
- identical channel, mobility, and traffic traces for every tested method

The test passes only if all of the following conditions hold:

1. Every user belongs to exactly one slice.
2. Every slice generates traffic.
3. Allocated bandwidth and power never exceed their corresponding budgets.
4. URLLC packets at or below the deadline are on time; only later packets are
   deadline violations.
5. mMTC connectivity and packet delivery use valid numerators and denominators.
6. Every metric is finite and slice-level results are available separately.

## Automated Test Coverage

| Component | Required tests |
|---|---|
| Slice definitions | fractions sum to one, types are unique, counts sum to the requested population |
| Traffic generation | deterministic seed, non-negative demand, correct slice-specific behavior |
| Metrics | known-value calculations, empty observations, invalid inputs |
| Environment | resource budget, exclusive slice assignment, deterministic reset |
| Reward | correct sign and relative effect of deadline violations, fairness, utilization, and allocation changes |

## Reproducibility Record

For every full experiment, save the Git commit, configuration file, random
seeds, number of episodes, and output CSV beside the generated plot.
