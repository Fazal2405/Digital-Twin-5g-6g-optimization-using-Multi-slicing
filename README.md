# Multi-Slice NTN Digital Twin

A research project extending AI-driven Digital Twin resource allocation for
5G/6G Non-Terrestrial Networks.

## Research Problem

The reference system focuses mainly on dynamic resource allocation for an
eMBB slice using a Digital Twin and Deep Deterministic Policy Gradient (DDPG).

This project extends the system to support multiple network slices:

- eMBB: enhanced Mobile Broadband
- URLLC: Ultra-Reliable Low-Latency Communications
- mMTC: massive Machine-Type Communications

The proposed system evaluates whether slice-aware Digital Twin and
reinforcement-learning decisions improve latency, reliability, throughput,
fairness, and resource utilization under changing traffic, mobility, and
channel conditions.

## Main Objectives

1. Reproduce the reference baseline.
2. Build a multi-slice NTN simulation environment.
3. Model eMBB, URLLC, and mMTC traffic separately.
4. Design a slice-aware Digital Twin state.
5. Design a service-aware reinforcement-learning reward.
6. Compare the proposed model with the baseline methods.
7. Evaluate robustness under traffic bursts, mobility, user-density changes,
   and imperfect Digital Twin synchronization.

## Repository Structure

```text
baseline/       Reference implementation and baseline materials
configs/        Experiment configuration files
docs/           Design and experiment documentation
results/        Generated experiment results and plots
scripts/        Experiment and training entry points
src/multislice/ Multi-slice implementation
tests/          Automated tests