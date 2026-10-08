from multislice.dt_environment import DigitalTwinEnvironment
from src.multislice.agent import DDPGAgent, DDPGConfig
from src.multislice.environment import (
    EnvironmentConfig,
    MultiSliceEnvironment,
)
from src.multislice.reward import ServiceAwareReward
from src.multislice.trainer import AgentTrainer


def main():
    environment_config = EnvironmentConfig(
        num_users=6,
        episode_steps=10,
    )

    reward_function = ServiceAwareReward()

    physical_environment = MultiSliceEnvironment(

        config=environment_config,
        reward_function=reward_function,
    )

    environment = DigitalTwinEnvironment(
        physical_environment
    )

    agent = DDPGAgent(
        DDPGConfig(
            batch_size=4,
            buffer_size=1000,
            exploration_noise=0.1,
        )
    )

    trainer = AgentTrainer(agent)

    result = trainer.train_episode(
        environment=environment,
        seed=42,
    )

    print("Real environment integration completed.")
    print(f"Steps: {result.steps}")
    print(f"Total reward: {result.total_reward:.4f}")
    print(f"Mean actor loss: {result.mean_actor_loss}")
    print(f"Mean critic loss: {result.mean_critic_loss}")
    print("Final metrics:")
    print(result.last_info)


if __name__ == "__main__":
    main()