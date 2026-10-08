from collections import deque
from dataclasses import dataclass
from pathlib import Path
from random import sample
from typing import Deque, Dict, Optional, Tuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import Adam


class Actor(nn.Module):
    """Maps a 22-value observation to a 6-value action."""

    def __init__(self, observation_dim: int, action_dim: int) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(observation_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Sigmoid(),
        )

    def forward(self, observation: Tensor) -> Tensor:
        return self.network(observation)


class Critic(nn.Module):
    """Estimates the value of an observation-action pair."""

    def __init__(self, observation_dim: int, action_dim: int) -> None:
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(observation_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, observation: Tensor, action: Tensor) -> Tensor:
        combined = torch.cat([observation, action], dim=1)
        return self.network(combined)


@dataclass(frozen=True)
class DDPGConfig:
    observation_dim: int = 22
    action_dim: int = 6
    gamma: float = 0.99
    tau: float = 0.005
    actor_learning_rate: float = 1e-4
    critic_learning_rate: float = 1e-3
    buffer_size: int = 100_000
    batch_size: int = 64
    exploration_noise: float = 0.1
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.observation_dim <= 0:
            raise ValueError("observation_dim must be positive.")

        if self.action_dim <= 0:
            raise ValueError("action_dim must be positive.")

        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1.")

        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau must be between 0 and 1.")

        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")


class ReplayBuffer:
    """Stores experience tuples for off-policy learning."""

    def __init__(self, capacity: int) -> None:
        self.storage: Deque[
            Tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]
        ] = deque(maxlen=capacity)

    def add(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
    ) -> None:
        self.storage.append(
            (
                np.asarray(observation, dtype=np.float32),
                np.asarray(action, dtype=np.float32),
                float(reward),
                np.asarray(next_observation, dtype=np.float32),
                bool(terminated),
            )
        )

    def sample(
        self,
        batch_size: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if len(self.storage) < batch_size:
            raise ValueError("Not enough transitions in replay buffer.")

        batch = sample(list(self.storage), batch_size)

        observations, actions, rewards, next_observations, terminated = zip(
            *batch
        )

        return (
            np.stack(observations),
            np.stack(actions),
            np.asarray(rewards, dtype=np.float32).reshape(-1, 1),
            np.stack(next_observations),
            np.asarray(terminated, dtype=np.float32).reshape(-1, 1),
        )

    def __len__(self) -> int:
        return len(self.storage)


class DDPGAgent:
    """Minimal PyTorch DDPG agent for the multi-slice environment."""

    def __init__(self, config: Optional[DDPGConfig] = None) -> None:
        self.config = config or DDPGConfig()
        self.device = torch.device(self.config.device)

        self.actor = Actor(
            self.config.observation_dim,
            self.config.action_dim,
        ).to(self.device)

        self.actor_target = Actor(
            self.config.observation_dim,
            self.config.action_dim,
        ).to(self.device)

        self.critic = Critic(
            self.config.observation_dim,
            self.config.action_dim,
        ).to(self.device)

        self.critic_target = Critic(
            self.config.observation_dim,
            self.config.action_dim,
        ).to(self.device)

        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = Adam(
            self.actor.parameters(),
            lr=self.config.actor_learning_rate,
        )

        self.critic_optimizer = Adam(
            self.critic.parameters(),
            lr=self.config.critic_learning_rate,
        )

        self.replay_buffer = ReplayBuffer(self.config.buffer_size)

    def select_action(
        self,
        observation: np.ndarray,
        training: bool = True,
    ) -> np.ndarray:
        """Return a six-value resource-allocation action."""

        observation_array = self._validate_observation(observation)
        observation_tensor = torch.as_tensor(
            observation_array,
            dtype=torch.float32,
            device=self.device,
        ).unsqueeze(0)

        self.actor.eval()

        with torch.no_grad():
            action = self.actor(observation_tensor).cpu().numpy()[0]

        self.actor.train()

        if training and self.config.exploration_noise > 0.0:
            noise = np.random.normal(
                0.0,
                self.config.exploration_noise,
                size=self.config.action_dim,
            )
            action = action + noise

        return np.clip(action, 0.0, 1.0).astype(np.float32)

    def store_transition(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_observation: np.ndarray,
        terminated: bool,
    ) -> None:
        observation_array = self._validate_observation(observation)
        next_observation_array = self._validate_observation(next_observation)
        action_array = self._validate_action(action)

        self.replay_buffer.add(
            observation_array,
            action_array,
            reward,
            next_observation_array,
            terminated,
        )

    def train_step(self) -> Optional[Dict[str, float]]:
        """Perform one actor-critic update when enough data is available."""

        if len(self.replay_buffer) < self.config.batch_size:
            return None

        (
            observations,
            actions,
            rewards,
            next_observations,
            terminated,
        ) = self.replay_buffer.sample(self.config.batch_size)

        observations_tensor = torch.as_tensor(
            observations,
            dtype=torch.float32,
            device=self.device,
        )

        actions_tensor = torch.as_tensor(
            actions,
            dtype=torch.float32,
            device=self.device,
        )

        rewards_tensor = torch.as_tensor(
            rewards,
            dtype=torch.float32,
            device=self.device,
        )

        next_observations_tensor = torch.as_tensor(
            next_observations,
            dtype=torch.float32,
            device=self.device,
        )

        terminated_tensor = torch.as_tensor(
            terminated,
            dtype=torch.float32,
            device=self.device,
        )

        with torch.no_grad():
            next_actions = self.actor_target(next_observations_tensor)
            target_values = self.critic_target(
                next_observations_tensor,
                next_actions,
            )

            target_values = rewards_tensor + (
                self.config.gamma
                * (1.0 - terminated_tensor)
                * target_values
            )

        current_values = self.critic(observations_tensor, actions_tensor)
        critic_loss = nn.functional.mse_loss(current_values, target_values)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        predicted_actions = self.actor(observations_tensor)
        actor_loss = -self.critic(
            observations_tensor,
            predicted_actions,
        ).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self._soft_update(self.actor_target, self.actor)
        self._soft_update(self.critic_target, self.critic)

        return {
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
        }

    def save(self, path: str) -> None:
        """Save the actor, critic, and optimizer states."""

        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "actor": self.actor.state_dict(),
                "actor_target": self.actor_target.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
            },
            output_path,
        )

    def load(self, path: str) -> None:
        """Load a previously saved agent."""

        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=False,
        )

        self.actor.load_state_dict(checkpoint["actor"])
        self.actor_target.load_state_dict(checkpoint["actor_target"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.critic_target.load_state_dict(checkpoint["critic_target"])
        self.actor_optimizer.load_state_dict(
            checkpoint["actor_optimizer"]
        )
        self.critic_optimizer.load_state_dict(
            checkpoint["critic_optimizer"]
        )

    def _soft_update(
        self,
        target_network: nn.Module,
        source_network: nn.Module,
    ) -> None:
        for target_parameter, source_parameter in zip(
            target_network.parameters(),
            source_network.parameters(),
        ):
            target_parameter.data.copy_(
                self.config.tau * source_parameter.data
                + (1.0 - self.config.tau) * target_parameter.data
            )

    def _validate_observation(
        self,
        observation: np.ndarray,
    ) -> np.ndarray:
        observation_array = np.asarray(observation, dtype=np.float32)

        if observation_array.shape != (self.config.observation_dim,):
            raise ValueError(
                "Observation must have shape "
                f"({self.config.observation_dim},)."
            )

        if not np.all(np.isfinite(observation_array)):
            raise ValueError("Observation must contain finite values.")

        return observation_array

    def _validate_action(self, action: np.ndarray) -> np.ndarray:
        action_array = np.asarray(action, dtype=np.float32)

        if action_array.shape != (self.config.action_dim,):
            raise ValueError(
                f"Action must have shape ({self.config.action_dim},)."
            )

        if not np.all(np.isfinite(action_array)):
            raise ValueError("Action must contain finite values.")

        return np.clip(action_array, 0.0, 1.0)