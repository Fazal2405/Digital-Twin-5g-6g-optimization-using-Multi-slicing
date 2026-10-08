import numpy as np
import torch

from src.multislice.agent import DDPGAgent, DDPGConfig


def make_agent():
    return DDPGAgent(
        DDPGConfig(
            batch_size=4,
            buffer_size=20,
            exploration_noise=0.0,
        )
    )


def make_transition():
    observation = np.random.rand(22).astype(np.float32)
    action = np.random.rand(6).astype(np.float32)
    reward = 1.0
    next_observation = np.random.rand(22).astype(np.float32)
    terminated = False

    return observation, action, reward, next_observation, terminated


def test_agent_produces_six_value_action():
    agent = make_agent()
    observation = np.random.rand(22).astype(np.float32)

    action = agent.select_action(observation, training=False)

    assert action.shape == (6,)
    assert action.dtype == np.float32
    assert np.all(action >= 0.0)
    assert np.all(action <= 1.0)


def test_training_waits_for_enough_samples():
    agent = make_agent()

    result = agent.train_step()

    assert result is None


def test_agent_can_train_one_step():
    agent = make_agent()

    for _ in range(4):
        agent.store_transition(*make_transition())

    result = agent.train_step()

    assert result is not None
    assert "actor_loss" in result
    assert "critic_loss" in result


def test_agent_can_save_and_load(tmp_path):
    agent = make_agent()
    model_path = tmp_path / "agent.pt"

    agent.save(str(model_path))

    loaded_agent = make_agent()
    loaded_agent.load(str(model_path))

    assert model_path.exists()


def test_reproducible_network_shapes():
    agent = make_agent()

    assert agent.actor.network[-2].out_features == 6
    assert agent.critic.network[-1].out_features == 1


def test_torch_is_available():
    assert torch.__version__ is not None