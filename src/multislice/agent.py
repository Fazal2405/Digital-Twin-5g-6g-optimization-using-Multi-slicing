"""DDPG actor, critic, replay buffer, and constrained resource actions.

This module requires PyTorch. Install the project's dependencies before using
it: ``python -m pip install -r requirements.txt``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random

try:
    import torch
    from torch import Tensor, nn
except ModuleNotFoundError as error:  # pragma: no cover - depends on local setup
    raise ModuleNotFoundError(
        "DDPG requires PyTorch. Run: python -m pip install -r requirements.txt"
    ) from error

from src.multislice.environment import EnvironmentConfig, SliceAllocation
from src.multislice.slices import SliceType


@dataclass(frozen=True)
class DDPGConfig:
    """Hyperparameters for the first multi-slice DDPG implementation."""

    state_dim: int = 16
    action_dim: int = 6
    hidden_dim: int = 64
    gamma: float = 0.99
    tau: float = 0.005
    actor_learning_rate: float = 1e-3
    critic_learning_rate: float = 1e-3
    replay_capacity: int = 20_000
    batch_size: int = 64
    exploration_noise_std: float = 0.15
    seed: int = 42

    def __post_init__(self) -> None:
        if self.state_dim <= 0 or self.action_dim != 6 or self.hidden_dim <= 0:
            raise ValueError("state_dim and hidden_dim must be positive; action_dim is 6.")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1.")
        if not 0.0 < self.tau <= 1.0:
            raise ValueError("tau must be in the interval (0, 1].")
        if self.actor_learning_rate <= 0.0 or self.critic_learning_rate <= 0.0:
            raise ValueError("learning rates must be positive.")
        if self.replay_capacity <= 0 or self.batch_size <= 0:
            raise ValueError("replay_capacity and batch_size must be positive.")
        if self.exploration_noise_std < 0.0:
            raise ValueError("exploration_noise_std must be non-negative.")


@dataclass(frozen=True)
class Transition:
    """One experience used by DDPG to learn from an environment interaction."""

    state: tuple[float, ...]
    action: tuple[float, ...]
    reward: float
    next_state: tuple[float, ...]
    done: bool


class ReplayBuffer:
    """Bounded, uniformly sampled experience memory."""

    def __init__(self, capacity: int, seed: int = 42):
        if capacity <= 0:
            raise ValueError("capacity must be positive.")
        self._items: deque[Transition] = deque(maxlen=capacity)
        self._random = Random(seed)

    def __len__(self) -> int:
        return len(self._items)

    def add(self, transition: Transition) -> None:
        self._items.append(transition)

    def sample(self, batch_size: int) -> list[Transition]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if batch_size > len(self._items):
            raise ValueError("Cannot sample more transitions than are stored.")
        return self._random.sample(list(self._items), batch_size)


class Actor(nn.Module):
    """Map state to six allocation logits: three bandwidth and three power."""

    def __init__(self, state_dim: int, hidden_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 6),
        )

    def forward(self, state: Tensor) -> Tensor:
        logits = self.network(state)
        bandwidth_shares = torch.softmax(logits[..., :3], dim=-1)
        power_shares = torch.softmax(logits[..., 3:], dim=-1)
        return torch.cat((bandwidth_shares, power_shares), dim=-1)


class Critic(nn.Module):
    """Estimate the value of choosing an allocation action in a state."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: Tensor, action: Tensor) -> Tensor:
        return self.network(torch.cat((state, action), dim=-1))


class DDPGAgent:
    """DDPG agent that always produces budget-valid slice share actions."""

    def __init__(self, config: DDPGConfig = DDPGConfig()):
        self.config = config
        torch.manual_seed(config.seed)
        self._random = Random(config.seed)
        self.actor = Actor(config.state_dim, config.hidden_dim)
        self.critic = Critic(config.state_dim, config.action_dim, config.hidden_dim)
        self.target_actor = Actor(config.state_dim, config.hidden_dim)
        self.target_critic = Critic(
            config.state_dim, config.action_dim, config.hidden_dim
        )
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_learning_rate
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_learning_rate
        )
        self.memory = ReplayBuffer(config.replay_capacity, seed=config.seed)

    def select_action(
        self, state: Sequence[float], explore: bool = True
    ) -> tuple[float, ...]:
        """Return valid bandwidth and power shares for eMBB, URLLC, and mMTC."""

        if len(state) != self.config.state_dim:
            raise ValueError(f"state must contain {self.config.state_dim} values.")
        with torch.no_grad():
            state_tensor = torch.tensor([state], dtype=torch.float32)
            action = self.actor(state_tensor).squeeze(0).tolist()

        if explore and self.config.exploration_noise_std:
            logits = [
                self._safe_logit(value)
                + self._random.gauss(0.0, self.config.exploration_noise_std)
                for value in action
            ]
            action = self._softmax(logits[:3]) + self._softmax(logits[3:])
        return tuple(action)

    def remember(
        self,
        state: Sequence[float],
        action: Sequence[float],
        reward: float,
        next_state: Sequence[float],
        done: bool,
    ) -> None:
        """Store one agent-environment interaction for later replay."""

        if len(state) != self.config.state_dim or len(next_state) != self.config.state_dim:
            raise ValueError(f"state vectors must contain {self.config.state_dim} values.")
        if len(action) != self.config.action_dim:
            raise ValueError(f"action must contain {self.config.action_dim} values.")
        self.memory.add(
            Transition(
                tuple(float(value) for value in state),
                tuple(float(value) for value in action),
                float(reward),
                tuple(float(value) for value in next_state),
                bool(done),
            )
        )

    def learn(self) -> dict[str, float] | None:
        """Perform one DDPG update once enough replay experiences exist."""

        if len(self.memory) < self.config.batch_size:
            return None
        batch = self.memory.sample(self.config.batch_size)
        states = torch.tensor([item.state for item in batch], dtype=torch.float32)
        actions = torch.tensor([item.action for item in batch], dtype=torch.float32)
        rewards = torch.tensor(
            [item.reward for item in batch], dtype=torch.float32
        ).unsqueeze(1)
        next_states = torch.tensor(
            [item.next_state for item in batch], dtype=torch.float32
        )
        dones = torch.tensor(
            [item.done for item in batch], dtype=torch.float32
        ).unsqueeze(1)

        with torch.no_grad():
            target_actions = self.target_actor(next_states)
            target_values = self.target_critic(next_states, target_actions)
            expected_values = rewards + self.config.gamma * (1.0 - dones) * target_values

        critic_loss = nn.functional.mse_loss(self.critic(states, actions), expected_values)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss = -self.critic(states, self.actor(states)).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        self._soft_update_targets()
        return {
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
        }

    def action_to_allocations(
        self, action: Sequence[float], environment_config: EnvironmentConfig
    ) -> dict[SliceType, SliceAllocation]:
        """Convert six normalized shares into safe environment allocations."""

        if len(action) != self.config.action_dim:
            raise ValueError(f"action must contain {self.config.action_dim} values.")
        bandwidth_shares = self._normalize_shares(action[:3])
        power_shares = self._normalize_shares(action[3:])
        return {
            slice_type: SliceAllocation(
                bandwidth_mhz=environment_config.total_bandwidth_mhz * bandwidth_share,
                power_watts=environment_config.total_power_watts * power_share,
            )
            for slice_type, bandwidth_share, power_share in zip(
                SliceType, bandwidth_shares, power_shares
            )
        }

    def save(self, checkpoint_path: Path) -> None:
        """Save model and optimizer state for reproducible evaluation."""

        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": asdict(self.config),
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "target_actor": self.target_actor.state_dict(),
                "target_critic": self.target_critic.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
            },
            checkpoint_path,
        )

    @classmethod
    def load(cls, checkpoint_path: Path) -> "DDPGAgent":
        """Load a CPU checkpoint for evaluation or resumed training."""

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        agent = cls(DDPGConfig(**checkpoint["config"]))
        agent.actor.load_state_dict(checkpoint["actor"])
        agent.critic.load_state_dict(checkpoint["critic"])
        agent.target_actor.load_state_dict(checkpoint["target_actor"])
        agent.target_critic.load_state_dict(checkpoint["target_critic"])
        agent.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        agent.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        return agent

    def _soft_update_targets(self) -> None:
        for target, source in zip(
            self.target_actor.parameters(), self.actor.parameters()
        ):
            target.data.mul_(1.0 - self.config.tau).add_(source.data * self.config.tau)
        for target, source in zip(
            self.target_critic.parameters(), self.critic.parameters()
        ):
            target.data.mul_(1.0 - self.config.tau).add_(source.data * self.config.tau)

    @staticmethod
    def _normalize_shares(values: Sequence[float]) -> list[float]:
        if any(value < 0.0 for value in values):
            raise ValueError("allocation shares must be non-negative.")
        total = sum(values)
        if total <= 0.0:
            raise ValueError("at least one allocation share must be positive.")
        return [value / total for value in values]

    @staticmethod
    def _safe_logit(value: float) -> float:
        return torch.log(torch.tensor(max(value, 1e-8))).item()

    @staticmethod
    def _softmax(logits: Sequence[float]) -> list[float]:
        maximum = max(logits)
        exponentials = [torch.exp(torch.tensor(value - maximum)).item() for value in logits]
        total = sum(exponentials)
        return [value / total for value in exponentials]
