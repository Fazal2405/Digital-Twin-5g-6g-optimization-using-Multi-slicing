import json
from pathlib import Path

import numpy as np

from multislice.agent import DDPGAgent, DDPGConfig
from multislice.dt_environment import (
    DigitalTwinEnvironment,
)
from multislice.environment import (
    EnvironmentConfig,
    MultiSliceEnvironment,
)
from multislice.reward import ServiceAwareReward
from multislice.trainer import AgentTrainer
from multislice.traffic import TrafficConfig


def make_json_safe(value):
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, dict):
        return {
            key: make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_safe(item)
            for item in value
        ]

    return value


def main():
    model_file = Path(
        "results/digital_twin/model.pt"
    )

    if not model_file.exists():
        raise FileNotFoundError(
            "Digital Twin model not found. "
            "Run train_digital_twin.py first."
        )

    physical_environment = MultiSliceEnvironment(
        config=EnvironmentConfig(
            num_users=6,
            episode_steps=20,
            traffic_config=TrafficConfig(
                embb_burst_probability=0.50,
                embb_burst_multiplier=3.0,
            ),
        ),
        reward_function=ServiceAwareReward(),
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

    agent.load(str(model_file))

    trainer = AgentTrainer(agent)
    evaluation_records = []

    for episode in range(10):
        result = trainer.evaluate_episode(
            environment=environment,
            seed=1000 + episode,
        )

        record = {
            "episode": episode + 1,
            "steps": result.steps,
            "total_reward": result.total_reward,
            "last_info": make_json_safe(
                result.last_info
            ),
        }

        evaluation_records.append(record)

        print(
            f"Digital Twin evaluation episode "
            f"{episode + 1}/10 | "
            f"Reward: {result.total_reward:.4f} | "
            f"Steps: {result.steps}"
        )

    output_directory = Path(
        "results/digital_twin"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        output_directory / "evaluation.json"
    )

    output_file.write_text(
        json.dumps(
            evaluation_records,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\nDigital Twin evaluation results saved to: "
        f"{output_file}"
    )


if __name__ == "__main__":
    main()
