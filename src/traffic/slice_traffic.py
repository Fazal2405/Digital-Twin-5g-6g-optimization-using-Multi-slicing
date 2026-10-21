"""Per-slice packet arrival processes that persist across slots.

All three generators are exogenous: they consume only their own RNG stream and
never depend on allocations, so every method can be evaluated on identical
arrival realizations (paired experiments).

eMBB  : per-user two-state Markov-modulated Poisson process (ON/OFF bursts).
URLLC : per-user Poisson arrivals of small packets, each carrying a deadline.
mMTC  : per-device Bernoulli activation; an active device sends one small packet.

Every numeric parameter comes from the configuration; none is hard-coded here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SLICES = ("embb", "urllc", "mmtc")


@dataclass(frozen=True)
class SliceSpec:
    name: str
    num_users: int
    packet_bits: float
    deadline_slots: int | None      # None = no deadline (packets wait in the buffer)
    buffer_bits: float              # per-user buffer; arrivals that do not fit are dropped

    @staticmethod
    def from_config(name: str, cfg: dict) -> "SliceSpec":
        deadline = cfg.get("deadline_slots")
        return SliceSpec(
            name=name, num_users=int(cfg["num_users"]), packet_bits=float(cfg["packet_bits"]),
            deadline_slots=None if deadline is None else int(deadline), buffer_bits=float(cfg["buffer_bits"]),
        )


class EMBBTraffic:
    """ON/OFF Markov-modulated Poisson packets; the ON/OFF state persists across slots."""

    def __init__(self, cfg: dict, num_users: int, rng: np.random.Generator):
        self.rng = rng
        self.p_on_to_off = float(cfg["p_on_to_off"])
        self.p_off_to_on = float(cfg["p_off_to_on"])
        self.rate_on = float(cfg["packets_per_slot_on"])
        self.rate_off = float(cfg["packets_per_slot_off"])
        stationary_on = self.p_off_to_on / (self.p_off_to_on + self.p_on_to_off)
        self.on = rng.random(num_users) < stationary_on
        self.load_multiplier = 1.0      # used by the traffic-burst scenario

    def mean_packets_per_slot(self) -> float:
        p_on = self.p_off_to_on / (self.p_off_to_on + self.p_on_to_off)
        return p_on * self.rate_on + (1.0 - p_on) * self.rate_off

    def sample(self) -> np.ndarray:
        flip = self.rng.random(self.on.size)
        self.on = np.where(self.on, flip >= self.p_on_to_off, flip < self.p_off_to_on)
        rates = np.where(self.on, self.rate_on, self.rate_off) * self.load_multiplier
        return self.rng.poisson(rates)


class URLLCTraffic:
    def __init__(self, cfg: dict, num_users: int, rng: np.random.Generator):
        self.rng = rng
        self.rate = float(cfg["packets_per_slot"])
        self.num_users = num_users

    def mean_packets_per_slot(self) -> float:
        return self.rate

    def sample(self) -> np.ndarray:
        return self.rng.poisson(self.rate, size=self.num_users)


class MMTCTraffic:
    def __init__(self, cfg: dict, num_users: int, rng: np.random.Generator):
        self.rng = rng
        self.p_active = float(cfg["activation_probability"])
        self.num_users = num_users

    def mean_packets_per_slot(self) -> float:
        return self.p_active

    def sample(self) -> np.ndarray:
        return (self.rng.random(self.num_users) < self.p_active).astype(int)


GENERATORS = {"embb": EMBBTraffic, "urllc": URLLCTraffic, "mmtc": MMTCTraffic}


class MultiSliceTraffic:
    """Combines the slice generators; user indices are contiguous per slice."""

    def __init__(self, slices_cfg: dict, rngs: dict[str, np.random.Generator]):
        self.specs = {name: SliceSpec.from_config(name, slices_cfg[name]) for name in SLICES}
        self.generators = {name: GENERATORS[name](slices_cfg[name], self.specs[name].num_users, rngs[name]) for name in SLICES}
        self.num_users = sum(spec.num_users for spec in self.specs.values())
        self.slice_of_user = np.concatenate([np.full(self.specs[n].num_users, i) for i, n in enumerate(SLICES)])
        self.packet_bits = np.concatenate([np.full(self.specs[n].num_users, self.specs[n].packet_bits) for n in SLICES])

    def sample(self) -> np.ndarray:
        """Packet counts per user for one slot."""
        return np.concatenate([self.generators[name].sample() for name in SLICES])

    def mean_bits_per_slot(self) -> dict[str, float]:
        """Nominal offered load per slice (from configuration, not realizations)."""
        return {n: self.generators[n].mean_packets_per_slot() * self.specs[n].packet_bits * self.specs[n].num_users for n in SLICES}
