"""Demonstrate periodic Digital Twin synchronization during an episode."""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.multislice.baselines import StaticSliceAllocator
from src.multislice.digital_twin import DigitalTwinConfig, SliceAwareDigitalTwin
from src.multislice.environment import EnvironmentConfig, MultiSliceEnvironment
from src.multislice.slices import SliceType


def main() -> None:
    environment = MultiSliceEnvironment(
        config=EnvironmentConfig(num_users=6, episode_steps=10), seed=42
    )
    twin = SliceAwareDigitalTwin(DigitalTwinConfig(sync_interval_steps=3))
    twin.reset(environment.observation())
    allocator = StaticSliceAllocator()

    print("step  synchronized  sync_error  predicted eMBB/URLLC/mMTC packets")
    while not environment.done:
        result = environment.step(allocator.allocate(environment.config))
        generated = {
            slice_type: slice_result.generated_packets
            for slice_type, slice_result in result.slice_results.items()
        }
        update = twin.update(environment.observation(), generated, environment.current_step)
        prediction = update.predicted_demand_packets
        print(
            f"{update.step:>4}  {str(update.synchronized):>12}  "
            f"{update.synchronization_error:>10.4f}  "
            f"{prediction[SliceType.EMBB]:.2f}/"
            f"{prediction[SliceType.URLLC]:.2f}/"
            f"{prediction[SliceType.MMTC]:.2f}"
        )


if __name__ == "__main__":
    main()
