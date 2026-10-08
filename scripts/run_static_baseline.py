"""Run one reproducible episode using the non-learning static baseline."""

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.multislice.baselines import StaticSliceAllocator
from src.multislice.environment import MultiSliceEnvironment
from src.multislice.slices import SliceType


def main() -> None:
    environment = MultiSliceEnvironment(seed=42)
    allocator = StaticSliceAllocator()
    totals = {
        slice_type: {"generated": 0, "delivered": 0, "bytes": 0}
        for slice_type in SliceType
    }

    while not environment.done:
        result = environment.step(allocator.allocate(environment.config))
        for slice_type, slice_result in result.slice_results.items():
            totals[slice_type]["generated"] += slice_result.generated_packets
            totals[slice_type]["delivered"] += slice_result.delivered_packets
            totals[slice_type]["bytes"] += slice_result.delivered_bytes

    print("Static allocation baseline completed")
    print(f"Simulation steps: {environment.current_step}")
    for slice_type in SliceType:
        total = totals[slice_type]
        print(
            f"{slice_type.value}: generated={total['generated']}, "
            f"delivered={total['delivered']}, delivered_bytes={total['bytes']}"
        )


if __name__ == "__main__":
    main()
