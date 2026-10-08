import json
from pathlib import Path

from multislice.agent import DDPGAgent, DDPGConfig
from multislice.digital_twin import DigitalTwin
from multislice.dt_environment import DigitalTwinEnvironment
from multislice.environment import EnvironmentConfig, MultiSliceEnvironment
from multislice.reward import ServiceAwareReward
from multislice.trainer import AgentTrainer


def main():
    environment_config = EnvironmentConfig(
        num_users=6,
        episode_steps=20,
    )

    physical_environment = MultiSliceEnvironment(
        config=environment_config,
        reward_function=ServiceAwareReward(),
    )

    environment = DigitalTwinEnvironment(
        physical_environment,
        digital_twin=DigitalTwin(),
    )

    agent = DDPGAgent(
        DDPGConfig(
            batch_size=4,
            buffer_size=1000,
            exploration_noise=0.1,
        )
    )

    trainer = AgentTrainer(agent)
    history = []

    for episode in range(10):
        result = trainer.train_episode(
            environment=environment,
            seed=42 + episode,
        )

        record = {
            "episode": episode + 1,
            "steps": result.steps,
            "total_reward": result.total_reward,
            "mean_actor_loss": result.mean_actor_loss,
            "mean_critic_loss": result.mean_critic_loss,
        }

        history.append(record)

        print(
            f"Episode {episode + 1}/10 | "
            f"Reward: {result.total_reward:.4f} | "
            f"Steps: {result.steps}"
        )

    output_directory = Path("results/digital_twin")
    output_directory.mkdir(parents=True, exist_ok=True)

    output_file = output_directory / "training_history.json"
    output_file.write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )

    print(f"\nTraining history saved to: {output_file}")


if __name__ == "__main__":
    main()
    