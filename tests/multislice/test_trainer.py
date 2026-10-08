import numpy as np

from src.multislice.agent import DDPGAgent, DDPGConfig
from src.multislice.trainer import AgentTrainer


class FakeEnvironment:
    """
    Small test environment used before the real multi-slice environment exists.
    """

    def __init__(self, episode_length=3):
        self.episode_length = episode_length
        self.current_step = 0

    def reset(self, seed=None):
        self.current_step = 0

        observation = np.zeros(22, dtype=np.float32)
        info = {"reset_seed": seed}

        return observation, info

    def step(self, action):
        assert action.shape == (6,)
        assert np.all(action >= 0.0)
        assert np.all(action <= 1.0)

        self.current_step += 1

        next_observation = np.full(
            22,
            self.current_step / 10.0,
            dtype=np.float32,
        )

        reward = 1.0
        terminated = self.current_step >= self.episode_length
        truncated = False

        info = {
            "step": self.current_step,
            "action_sum": float(action.sum()),
        }

        return (
            next_observation,
            reward,
            terminated,
            truncated,
            info,
        )


def make_trainer():
    agent = DDPGAgent(
        DDPGConfig(
            batch_size=2,
            buffer_size=20,
            exploration_noise=0.0,
        )
    )

    return AgentTrainer(agent)


def test_training_episode_runs():
    trainer = make_trainer()
    environment = FakeEnvironment(episode_length=3)

    result = trainer.train_episode(
        environment,
        seed=42,
    )

    assert result.steps == 3
    assert result.total_reward == 3.0
    assert result.last_info["step"] == 3


def test_training_produces_losses_after_buffer_fills():
    trainer = make_trainer()
    environment = FakeEnvironment(episode_length=3)

    result = trainer.train_episode(environment)

    assert result.mean_actor_loss is not None
    assert result.mean_critic_loss is not None


def test_evaluation_does_not_train():
    trainer = make_trainer()
    environment = FakeEnvironment(episode_length=2)

    result = trainer.evaluate_episode(environment)

    assert result.steps == 2
    assert result.total_reward == 2.0
    assert result.mean_actor_loss is None
    assert result.mean_critic_loss is None