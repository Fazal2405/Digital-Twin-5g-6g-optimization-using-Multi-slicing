"""Scenario seeds shared by every single-slice training and evaluation loop.

Each episode resets the physical simulator with an integer seed, which fixes the
UE layout, mobility, fading and traffic of that episode (the "scenario").

The original loops used ``training_seed + episode``. With training seeds 42, 43
and 44 and 1000 episodes, those runs shared 998-999 of their 1000 training
scenarios, so the "independent" seeds were nearly identical and the reported
seed-to-seed spread was understated. Training scenarios are now drawn from a
block reserved for each training seed; the held-out evaluation scenarios are
unchanged and never overlap a training block.
"""

from __future__ import annotations

EVAL_SEED_BASE = 42 + 10_000          # held-out evaluation scenarios: 10042, 10043, ...
TRAINING_BLOCK = 1_000_000            # scenarios reserved per training seed


def training_episode_seed(training_seed: int, episode: int) -> int:
    """Scenario seed of ``episode`` in the run trained with ``training_seed``."""
    if not 0 <= episode < TRAINING_BLOCK:
        raise ValueError(f"episode must be in [0, {TRAINING_BLOCK})")
    if training_seed < 0:
        raise ValueError("training_seed must be non-negative")
    return (training_seed + 1) * TRAINING_BLOCK + episode


def evaluation_seeds(count: int) -> list[int]:
    if count > TRAINING_BLOCK - EVAL_SEED_BASE:
        raise ValueError("too many evaluation episodes for the reserved seed range")
    return [EVAL_SEED_BASE + offset for offset in range(count)]
