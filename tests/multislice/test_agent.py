import pytest


torch = pytest.importorskip("torch")

from src.multislice.agent import DDPGAgent, DDPGConfig
from src.multislice.environment import EnvironmentConfig


def test_actor_action_contains_two_valid_share_groups():
    agent = DDPGAgent(DDPGConfig(exploration_noise_std=0.0))

    action = agent.select_action([0.0] * 16, explore=False)

    assert len(action) == 6
    assert sum(action[:3]) == pytest.approx(1.0)
    assert sum(action[3:]) == pytest.approx(1.0)
    assert all(value >= 0.0 for value in action)


def test_action_conversion_respects_environment_budgets():
    agent = DDPGAgent()

    allocations = agent.action_to_allocations(
        (0.2, 0.3, 0.5, 0.4, 0.4, 0.2),
        EnvironmentConfig(total_bandwidth_mhz=20.0, total_power_watts=100.0),
    )

    assert sum(item.bandwidth_mhz for item in allocations.values()) == pytest.approx(20.0)
    assert sum(item.power_watts for item in allocations.values()) == pytest.approx(100.0)


def test_agent_learns_after_replay_buffer_reaches_batch_size():
    agent = DDPGAgent(DDPGConfig(batch_size=2, hidden_dim=8))
    state = [0.0] * 16
    action = (1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3, 1 / 3)
    agent.remember(state, action, reward=1.0, next_state=state, done=False)
    assert agent.learn() is None

    agent.remember(state, action, reward=1.0, next_state=state, done=True)
    losses = agent.learn()

    assert losses is not None
    assert set(losses) == {"actor_loss", "critic_loss"}


def test_agent_checkpoint_round_trip_preserves_evaluation_action(tmp_path):
    agent = DDPGAgent(DDPGConfig(exploration_noise_std=0.0))
    state = [0.0] * 16
    checkpoint = tmp_path / "models" / "ddpg.pt"

    agent.save(checkpoint)
    loaded = DDPGAgent.load(checkpoint)

    assert checkpoint.exists()
    assert loaded.select_action(state, explore=False) == pytest.approx(
        agent.select_action(state, explore=False)
    )
