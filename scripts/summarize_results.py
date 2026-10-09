import argparse
import json
from pathlib import Path
from statistics import fmean, pstdev


METRICS = {
    "embb": [
        "throughput_mbps",
        "latency_ms",
        "jitter_ms",
    ],
    "urllc": [
        "latency_ms",
        "deadline_violation_rate",
        "reliability",
    ],
    "mmtc": [
        "connectivity",
        "access_delay_ms",
        "packet_delivery_rate",
    ],
    "network": [
        "bandwidth_utilization",
        "power_utilization",
        "fairness",
    ],
}


def calculate_statistics(values):
    return {
        "mean": fmean(values),
        "std": pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Summarize evaluation results."
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=["baseline", "digital_twin"],
        help="Model results to summarize.",
    )

    args = parser.parse_args()
    model_name = args.model

    input_file = Path(
        f"results/{model_name}/evaluation.json"
    )

    if not input_file.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {input_file}"
        )

    records = json.loads(
        input_file.read_text(encoding="utf-8")
    )

    rewards = [
        float(record["total_reward"])
        for record in records
    ]

    summary = {
        "model": model_name,
        "episodes": len(records),
        "reward": calculate_statistics(rewards),
        "metrics": {},
    }

    for group_name, metric_names in METRICS.items():
        summary["metrics"][group_name] = {}

        for metric_name in metric_names:
            values = [
                float(
                    record["last_info"][group_name][metric_name]
                )
                for record in records
            ]

            summary["metrics"][group_name][metric_name] = (
                calculate_statistics(values)
            )

    output_file = Path(
        f"results/{model_name}/evaluation_summary.json"
    )

    output_file.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"Model: {model_name}")
    print(f"Episodes: {summary['episodes']}")
    print(
        f"Average reward: "
        f"{summary['reward']['mean']:.4f}"
    )
    print(
        f"Reward standard deviation: "
        f"{summary['reward']['std']:.4f}"
    )
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    main()