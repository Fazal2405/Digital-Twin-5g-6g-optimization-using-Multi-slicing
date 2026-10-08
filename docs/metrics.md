# Metric Definitions

This document defines the metrics used for every baseline and proposed-model
experiment. A comparison is valid only when all methods run on the same users,
channel and mobility traces, traffic trace, resource budgets, episode length,
and random seeds.

## eMBB

| Metric | Definition | Unit |
|---|---|---|
| Throughput | Successfully delivered data divided by elapsed simulation time | Mbps |
| Mean latency | Mean latency of successfully delivered packets | ms |
| Jitter | Mean absolute difference between consecutive delivered-packet latencies | ms |

## URLLC

| Metric | Definition | Unit |
|---|---|---|
| Deadline-violation rate | Packets with latency strictly greater than their configured deadline divided by delivered packets | fraction |
| Reliability | Packets delivered on or before their deadline divided by delivered packets | fraction |
| Tail latency | 95th and 99th percentile latency, reported once enough samples exist | ms |

A packet whose latency equals its deadline is counted as on time. For a step
with no URLLC deliveries, the violation rate is `0.0` and reliability is
`1.0`; the experiment result must still report its generated-packet count.

## mMTC

| Metric | Definition | Unit |
|---|---|---|
| Connectivity success rate | Successfully connected devices divided by connection attempts | fraction |
| Packet delivery rate | Delivered packets divided by generated packets | fraction |
| Access delay | Delay from access attempt to successful connection | ms |

## Network-wide

| Metric | Definition | Unit |
|---|---|---|
| Bandwidth utilization | Allocated bandwidth divided by total available bandwidth | fraction |
| Power utilization | Allocated power divided by total available power | fraction |
| Jain fairness | `(sum(x) ^ 2) / (n * sum(x ^ 2))`, where `x` is a user's throughput or allocation | fraction |
| Allocation stability | Mean absolute change in each allocation component between consecutive steps | allocation unit |

All utilization values must be between `0.0` and `1.0`. Values above `1.0`
are constraint violations, not valid experimental results.

## Empty Observations

Metrics with no observations are reported as `0.0`, except URLLC reliability,
which is `1.0` when no delivered packet is late. Every result table must also
include the denominator (packets, devices, or duration) to keep empty periods
visible during analysis.
