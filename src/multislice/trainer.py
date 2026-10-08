from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from .agent import DDPGAgent


@dataclass
class EpisodeResult:
    """Summary of one training or evaluation episode."""

    total_reward: float
    steps: int
    mean_actor_loss: Optional[float]
    mean_critic_loss: Optional[float]
    last_info: Dict[str, Any]


class AgentTrainer:
    """
    Runs an agent against any environment following the shared interface.
    """

    def __init__(self, agent: DDPGAgent) -> None:
        self.agent = agent

    def train_episode(
        self,
        environment: Any,
        seed: Optional[int] = None,
        max_steps: Optional[int] = None,
    ) -> EpisodeResult:
        observation, _ = environment.reset(seed=seed)

        total_reward = 0.0
        actor_losses = []
        critic_losses = []
        last_info: Dict[str, Any] = {}
        steps = 0

        while True:
            action = self.agent.select_action(
                np.asarray(observation, dtype=np.float32),
                training=True,
            )

            (
                next_observation,
                reward,
                terminated,
                truncated,
                info,
            ) = environment.step(action)

            self.agent.store_transition(
                observation,
                action,
                reward,
                next_observation,
                terminated,
            )

            losses = self.agent.train_step()

            if losses is not None:
                actor_losses.append(losses["actor_loss"])
                critic_losses.append(losses["critic_loss"])

            total_reward += float(reward)
            steps += 1
            last_info = dict(info)
            observation = next_observation

            reached_limit = (
                max_steps is not None and steps >= max_steps
            )

            if terminated or truncated or reached_limit:
                break

        return EpisodeResult(
            total_reward=total_reward,
            steps=steps,
            mean_actor_loss=self._mean_or_none(actor_losses),
            mean_critic_loss=self._mean_or_none(critic_losses),
            last_info=last_info,
        )

    def evaluate_episode(
        self,
        environment: Any,
        seed: Optional[int] = None,
        max_steps: Optional[int] = None,
    ) -> EpisodeResult:
        """
        Run an episode without exploration or learning.
        """

        observation, _ = environment.reset(seed=seed)

        total_reward = 0.0
        last_info: Dict[str, Any] = {}
        steps = 0

        while True:
            action = self.agent.select_action(
                np.asarray(observation, dtype=np.float32),
                training=False,
            )

            (
                next_observation,
                reward,
                terminated,
                truncated,
                info,
            ) = environment.step(action)

            total_reward += float(reward)
            steps += 1
            last_info = dict(info)
            observation = next_observation

            reached_limit = (
                max_steps is not None and steps >= max_steps
            )

            if terminated or truncated or reached_limit:
                break

        return EpisodeResult(
            total_reward=total_reward,
            steps=steps,
            mean_actor_loss=None,
            mean_critic_loss=None,
            last_info=last_info,
        )

    @staticmethod
    def _mean_or_none(values):
        if not values:
            return None

        return float(sum(values) / len(values))