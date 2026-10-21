> **Superseded design plan (kept for reference).** This was the project's original design
> on `main`. The verified implementation on this branch differs in several places:
> * users are split 10 eMBB / 10 URLLC / 30 mMTC (configurable), not 40/30/30%;
> * power is a per-slice level in [P_min, P_max], not a share of a total power budget;
> * a fixed intra-slice scheduler divides each slice's RBs among its users.
>
> See `docs/multislice.md` for the design actually implemented.

# Multi-Slice NTN Digital Twin Design

## 1. Purpose

This project extends an eMBB-focused Digital Twin and DDPG resource-allocation
system to support three network slices:

- eMBB
- URLLC
- mMTC

The baseline and proposed model must use the same physical network, users,
mobility, channel conditions, bandwidth, power budget, simulation duration,
and random seeds.

## 2. Baseline

The baseline represents a single eMBB slice with:

- 50 user equipments
- One ground base station
- One UAV-based flying base station
- FBS mobility
- Rician channel fading
- Dynamic traffic demand
- Digital Twin synchronization
- DDPG resource allocation

The baseline is preserved separately and will not be modified by the proposed
implementation.

## 3. Proposed Multi-Slice Model

Users are assigned to one of three slices:

| Slice | Main requirement | Main metric |
|---|---|---|
| eMBB | High data rate | Throughput |
| URLLC | Low latency and high reliability | Deadline violations |
| mMTC | Large device population | Connectivity |

Initial user distribution:

- eMBB: 40% of users
- URLLC: 30% of users
- mMTC: 30% of users

## 4. Slice Traffic Models

### eMBB

eMBB users generate sustained or bursty high-volume traffic.

Parameters:

- large packet sizes;
- high throughput demand;
- moderate latency tolerance;
- traffic bursts during selected time steps.

### URLLC

URLLC users generate small, latency-sensitive packets.

Parameters:

- small packet sizes;
- strict packet deadline;
- high reliability target;
- high scheduling priority.

### mMTC

mMTC users generate intermittent low-rate traffic.

Parameters:

- many devices;
- low activity probability;
- small packets;
- connectivity and access-delay requirements.

## 5. Digital Twin State

The proposed Digital Twin state contains:

- channel gain for each user;
- user position;
- FBS position;
- FBS mobility;
- predicted traffic demand;
- current queue or packet status;
- slice identity;
- synchronization error;
- previous allocation;
- current slice-level resource usage.

The state must be normalized before being passed to the learning agent.

## 6. Action Design

Version 1 uses slice-level resource allocation.

The agent selects:

- bandwidth share for eMBB;
- bandwidth share for URLLC;
- bandwidth share for mMTC;
- power share for eMBB;
- power share for URLLC;
- power share for mMTC.

The allocation must satisfy:

```text
sum(slice bandwidth allocations) <= total bandwidth
sum(slice power allocations) <= total power
all allocations >= 0