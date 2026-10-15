from pathlib import Path

import numpy as np

from baseline.direct_observation import DirectObservationEnvironment
from multislice.agent import DDPGAgent, DDPGConfig
from multislice.dt_environment import DigitalTwinEnvironment
from multislice.environment import EnvironmentConfig, MultiSliceEnvironment
from multislice.reward import ServiceAwareReward
from multislice.traffic import TrafficConfig


ROOT = Path(__file__).resolve().parents[1]


def load_agent(model_path: Path) -> DDPGAgent:
    agent = DDPGAgent(
        DDPGConfig(
            batch_size=4,
            buffer_size=1000,
            exploration_noise=0.1,
        )
    )
    agent.load(str(model_path))
    return agent


def make_baseline_environment():
    physical_environment = MultiSliceEnvironment(
        config=EnvironmentConfig(
            num_users=50,
            episode_steps=40,
            fbs_speed_mps=20.0,
            traffic_config=TrafficConfig(
                embb_burst_probability=0.50,
                embb_burst_multiplier=3.0,
            ),
        ),
        reward_function=ServiceAwareReward(),
    )

    return DirectObservationEnvironment(physical_environment)


def make_digital_twin_environment():
    physical_environment = MultiSliceEnvironment(
        config=EnvironmentConfig(
            num_users=50,
            episode_steps=40,
            fbs_speed_mps=20.0,
            traffic_config=TrafficConfig(
                embb_burst_probability=0.50,
                embb_burst_multiplier=3.0,
            ),
        ),
        reward_function=ServiceAwareReward(),
    )

    return DigitalTwinEnvironment(physical_environment)


def evaluate(agent, environment, seed):
    observation, _ = environment.reset(seed=seed)

    total_reward = 0.0
    action_differences = []
    steps = 0

    while True:
        action = agent.select_action(
            observation,
            training=False,
        )

        observation, reward, terminated, truncated, info = (
            environment.step(action)
        )

        total_reward += float(reward)
        steps += 1

        if terminated or truncated:
            break

    return total_reward, steps


def main():
    baseline_model = ROOT / "results" / "baseline" / "model.pt"
    digital_twin_model = ROOT / "results" / "digital_twin" / "model.pt"

    if not baseline_model.exists():
        raise FileNotFoundError(
            f"Missing baseline model: {baseline_model}"
        )

    if not digital_twin_model.exists():
        raise FileNotFoundError(
            f"Missing Digital Twin model: {digital_twin_model}"
        )

    baseline_agent = load_agent(baseline_model)
    digital_twin_agent = load_agent(digital_twin_model)

    baseline_rewards = []
    digital_twin_rewards = []

    for episode in range(10):
        seed = 2000 + episode

        baseline_environment = make_baseline_environment()
        digital_twin_environment = make_digital_twin_environment()

        baseline_reward, baseline_steps = evaluate(
            baseline_agent,
            baseline_environment,
            seed,
        )

        digital_twin_reward, digital_twin_steps = evaluate(
            digital_twin_agent,
            digital_twin_environment,
            seed,
        )

        baseline_rewards.append(baseline_reward)
        digital_twin_rewards.append(digital_twin_reward)

        print(
            f"Episode {episode + 1}/10 | "
            f"Baseline: {baseline_reward:.4f} | "
            f"Digital Twin: {digital_twin_reward:.4f} | "
            f"Steps: {baseline_steps}/{digital_twin_steps}"
        )

    baseline_mean = float(np.mean(baseline_rewards))
    digital_twin_mean = float(np.mean(digital_twin_rewards))

    baseline_std = float(np.std(baseline_rewards))
    digital_twin_std = float(np.std(digital_twin_rewards))

    print("\nStress-test summary")
    print(
        f"Baseline mean reward:     {baseline_mean:.4f}"
    )
    print(
        f"Digital Twin mean reward: {digital_twin_mean:.4f}"
    )
    print(
        f"Baseline std deviation:   {baseline_std:.4f}"
    )
    print(
        f"Digital Twin std deviation: {digital_twin_std:.4f}"
    )
    print(
        f"Digital Twin improvement: "
        f"{digital_twin_mean - baseline_mean:.4f}"
    )


if __name__ == "__main__":
    main()
