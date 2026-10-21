"""Packet-level FIFO queues with explicit accounting, deadlines and drops.

Timing convention (one slot = ``slot_seconds``):
  1. arrivals of slot t join the tail of each user's queue (buffer permitting);
  2. the user transmits up to ``capacity_bits`` = R_i * dt from the head (FIFO,
     partial service allowed: a partly sent packet stays at the head);
  3. at the end of slot t, a deadline packet that arrived in slot a and is still
     incomplete is dropped once it has used its D slots (t - a + 1 >= D).

Delay of a completed packet = (completion slot - arrival slot + 1) slots, i.e.
queueing plus transmission time measured at slot granularity.

Accounting identity enforced per user and per slot (tested):
  backlog(t) = backlog(t-1) + accepted(t) - served(t) - deadline_dropped(t)
  offered(t) = accepted(t) + overflow_dropped(t)
Queue lengths can never become negative because service is capped by backlog.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass
class SlotQueueStats:
    """Per-user quantities for one slot (bits unless stated)."""

    offered_bits: np.ndarray
    accepted_bits: np.ndarray
    overflow_dropped_bits: np.ndarray
    served_bits: np.ndarray
    deadline_dropped_bits: np.ndarray
    backlog_start_bits: np.ndarray       # before arrivals of this slot
    available_bits: np.ndarray           # backlog_start + accepted: what could have been sent
    backlog_bits: np.ndarray             # end of slot
    offered_packets: np.ndarray
    overflow_dropped_packets: np.ndarray
    completed_packets: np.ndarray
    deadline_violations: np.ndarray      # packets dropped for missing their deadline
    completed_delay_slots: list[np.ndarray]   # per user: delays of packets completed this slot
    hol_age_slots: np.ndarray            # age of head-of-line packet after the slot (0 if empty)


class MultiUserPacketQueues:
    def __init__(self, packet_bits: np.ndarray, deadline_slots: np.ndarray, buffer_bits: np.ndarray):
        """deadline_slots[i] <= 0 means user i's packets have no deadline."""
        self.packet_bits = np.asarray(packet_bits, dtype=float)
        self.deadline_slots = np.asarray(deadline_slots, dtype=int)
        self.buffer_bits = np.asarray(buffer_bits, dtype=float)
        self.M = self.packet_bits.size
        self.reset()

    def reset(self) -> None:
        # Each packet is [arrival_slot, remaining_bits].
        self.queues: list[deque] = [deque() for _ in range(self.M)]
        self.backlog = np.zeros(self.M)

    def step(self, slot: int, packet_counts: np.ndarray, capacity_bits: np.ndarray) -> SlotQueueStats:
        counts = np.asarray(packet_counts, dtype=int)
        capacity = np.maximum(np.asarray(capacity_bits, dtype=float), 0.0)
        if counts.shape != (self.M,) or capacity.shape != (self.M,) or np.any(counts < 0):
            raise ValueError("packet_counts and capacity_bits must be non-negative arrays of shape (M,)")
        start = self.backlog.copy()
        z = lambda dtype=float: np.zeros(self.M, dtype=dtype)  # noqa: E731
        accepted, overflow_bits, served, deadline_bits = z(), z(), z(), z()
        overflow_pk, completed, violations, hol = z(int), z(int), z(int), z(int)
        delays: list[np.ndarray] = []
        for i in range(self.M):
            q, size = self.queues[i], self.packet_bits[i]
            # 1. arrivals (tail drop when the buffer is full)
            for _ in range(counts[i]):
                if self.backlog[i] + size <= self.buffer_bits[i] + 1e-9:
                    q.append([slot, size])
                    self.backlog[i] += size
                    accepted[i] += size
                else:
                    overflow_bits[i] += size
                    overflow_pk[i] += 1
            # 2. FIFO service
            budget = capacity[i]
            user_delays = []
            while q and budget > 0.0:
                head = q[0]
                sent = min(budget, head[1])
                head[1] -= sent
                budget -= sent
                served[i] += sent
                if head[1] <= 1e-9:
                    user_delays.append(slot - head[0] + 1)
                    q.popleft()
                    completed[i] += 1
            self.backlog[i] -= served[i]
            # 3. deadline expiry
            deadline = self.deadline_slots[i]
            if deadline > 0:
                while q and slot - q[0][0] + 1 >= deadline:
                    expired = q.popleft()
                    deadline_bits[i] += expired[1]
                    violations[i] += 1
                self.backlog[i] -= deadline_bits[i]
            if self.backlog[i] < 1e-6:          # guard against float residue
                self.backlog[i] = 0.0
            hol[i] = slot - q[0][0] + 1 if q else 0
            delays.append(np.asarray(user_delays, dtype=int))
        return SlotQueueStats(
            offered_bits=counts * self.packet_bits, accepted_bits=accepted, overflow_dropped_bits=overflow_bits,
            served_bits=served, deadline_dropped_bits=deadline_bits, backlog_start_bits=start,
            available_bits=start + accepted, backlog_bits=self.backlog.copy(), offered_packets=counts.copy(),
            overflow_dropped_packets=overflow_pk, completed_packets=completed, deadline_violations=violations,
            completed_delay_slots=delays, hol_age_slots=hol,
        )
