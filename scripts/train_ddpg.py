"""Train the slice-aware DDPG agent against the synchronized Digital Twin."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.multislice.agent import DDPGAgent, DDPGConfig
from src.multislice.digital_twin import DigitalTwinConfig, SliceAwareDigitalTwin
from src.multislice.environment import EnvironmentConfig, MultiSliceEnvironment
from src.multislice.reward import ServiceAwareReward


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sync-interval", type=int, default=5)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/ddpg.pt"))
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if arguments.episodes <= 0 or arguments.steps <= 0:
        raise ValueError("episodes and steps must be positive.")

    environment = MultiSliceEnvironment(
        config=EnvironmentConfig(num_users=6, episode_steps=arguments.steps),
        seed=arguments.seed,
    )
    agent = DDPGAgent(
        DDPGConfig(batch_size=32, seed=arguments.seed)
    )
    reward_function = ServiceAwareReward()

    for episode in range(1, arguments.episodes + 1):
        environment.reset(seed=arguments.seed + episode)
        twin = SliceAwareDigitalTwin(
            DigitalTwinConfig(sync_interval_steps=arguments.sync_interval)
        )
        twin.reset(environment.observation())
        state = twin.last_synchronized_observation.vector
        previous_allocations = None
        episode_reward = 0.0
        latest_losses = None

        while not environment.done:
            action = agent.select_action(state, explore=True)
            allocations = agent.action_to_allocations(action, environment.config)
            result = environment.step(allocations)
            reward = reward_function.calculate(
                result,
                total_bandwidth_mhz=environment.config.total_bandwidth_mhz,
                total_power_watts=environment.config.total_power_watts,
                previous_allocations=previous_allocations,
                current_allocations=allocations,
            )
            generated_packets = {
                slice_type: slice_result.generated_packets
                for slice_type, slice_result in result.slice_results.items()
            }
            twin.update(
                physical_observation=environment.observation(),
                generated_packets=generated_packets,
                step=environment.current_step,
            )
            next_state = twin.last_synchronized_observation.vector
            agent.remember(state, action, reward.total, next_state, result.done)
            latest_losses = agent.learn() or latest_losses
            state = next_state
            previous_allocations = allocations
            episode_reward += reward.total

        loss_text = "not enough replay samples"
        if latest_losses is not None:
            loss_text = (
                f"actor_loss={latest_losses['actor_loss']:.4f}, "
                f"critic_loss={latest_losses['critic_loss']:.4f}"
            )
        print(
            f"episode={episode:>3} reward={episode_reward:>8.3f} "
            f"memory={len(agent.memory):>4} {loss_text}"
        )

    agent.save(arguments.checkpoint)
    print(f"Saved trained agent to {arguments.checkpoint}")


if __name__ == "__main__":
    main()
