import numpy as np

from src.multislice.agent import DDPGAgent, DDPGConfig
from src.multislice.digital_twin import (
    DigitalTwin,
    PhysicalState,
    SlicePhysicalState,
)
from src.multislice.reward import ServiceAwareReward
from src.multislice.slices import SliceType


def make_physical_state(step: int) -> PhysicalState:
    return PhysicalState(
        slices={
            SliceType.EMBB: SlicePhysicalState(
                traffic_demand=100.0 + step * 10.0,
                channel_quality=0.8,
                queue_length=100.0,
                active_users=20.0,
                previous_bandwidth_share=0.4,
                previous_power_share=0.4,
            ),
            SliceType.URLLC: SlicePhysicalState(
                traffic_demand=20.0 + step * 2.0,
                channel_quality=0.9,
                queue_length=20.0,
                active_users=15.0,
                previous_bandwidth_share=0.35,
                previous_power_share=0.35,
            ),
            SliceType.MMTC: SlicePhysicalState(
                traffic_demand=5.0 + step,
                channel_quality=0.7,
                queue_length=10.0,
                active_users=15.0,
                previous_bandwidth_share=0.25,
                previous_power_share=0.25,
            ),
        },
        fbs_x=500.0,
        fbs_y=200.0,
        fbs_speed=10.0,
        synchronization_error=0.05,
    )


def make_metrics():
    return {
        "embb": {
            "throughput_mbps": 20.0,
            "latency_ms": 50.0,
            "jitter_ms": 5.0,
        },
        "urllc": {
            "latency_ms": 5.0,
            "deadline_violation_rate": 0.0,
            "reliability": 1.0,
        },
        "mmtc": {
            "connectivity": 1.0,
            "access_delay_ms": 20.0,
            "packet_delivery_rate": 1.0,
        },
        "network": {
            "bandwidth_utilization": 0.9,
            "power_utilization": 0.8,
            "fairness": 0.9,
        },
    }


def main():
    twin = DigitalTwin()
    reward_function = ServiceAwareReward()

    agent = DDPGAgent(
        DDPGConfig(
            batch_size=4,
            buffer_size=20,
            exploration_noise=0.0,
        )
    )

    previous_action = np.zeros(6, dtype=np.float32)

    for step in range(5):
        physical_state = make_physical_state(step)

        twin_state = twin.observe(physical_state)
        observation = twin.build_observation(twin_state)

        action = agent.select_action(
            observation,
            training=True,
        )

        reward = reward_function.compute(
            metrics=make_metrics(),
            action=action,
            previous_action=previous_action,
        )

        agent.store_transition(
            observation=observation,
            action=action,
            reward=reward,
            next_observation=observation,
            terminated=(step == 4),
        )

        losses = agent.train_step()

        print(f"Step: {step + 1}")
        print(f"Observation shape: {observation.shape}")
        print(f"Action shape: {action.shape}")
        print(f"Reward: {reward:.4f}")

        if losses is not None:
            print(f"Actor loss: {losses['actor_loss']:.4f}")
            print(f"Critic loss: {losses['critic_loss']:.4f}")

        print("-" * 40)

        previous_action = action

    print("Member 2 smoke test completed successfully.")


if __name__ == "__main__":
    main()