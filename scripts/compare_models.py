import csv
import json
from pathlib import Path


MODELS = [
    "baseline",
    "digital_twin",
]


METRICS = {
    "reward": None,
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


def load_summary(model_name):
    file_path = Path(
        f"results/{model_name}/evaluation_summary.json"
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing summary file: {file_path}"
        )

    return json.loads(
        file_path.read_text(encoding="utf-8")
    )


def main():
    summaries = {
        model: load_summary(model)
        for model in MODELS
    }

    comparison = {
        "baseline": {},
        "digital_twin": {},
        "delta_digital_twin_minus_baseline": {},
    }

    rows = []

    reward_baseline = summaries["baseline"]["reward"]
    reward_digital_twin = summaries["digital_twin"]["reward"]

    comparison["baseline"]["reward"] = reward_baseline
    comparison["digital_twin"]["reward"] = reward_digital_twin
    comparison["delta_digital_twin_minus_baseline"]["reward"] = (
        reward_digital_twin["mean"]
        - reward_baseline["mean"]
    )

    rows.append(
        {
            "group": "overall",
            "metric": "reward",
            "baseline_mean": reward_baseline["mean"],
            "digital_twin_mean": reward_digital_twin["mean"],
            "delta": (
                reward_digital_twin["mean"]
                - reward_baseline["mean"]
            ),
        }
    )

    for group_name, metric_names in METRICS.items():
        if group_name == "reward":
            continue

        comparison["baseline"][group_name] = {}
        comparison["digital_twin"][group_name] = {}
        comparison["delta_digital_twin_minus_baseline"][
            group_name
        ] = {}

        for metric_name in metric_names:
            baseline_stats = summaries["baseline"][
                "metrics"
            ][group_name][metric_name]

            digital_twin_stats = summaries["digital_twin"][
                "metrics"
            ][group_name][metric_name]

            delta = (
                digital_twin_stats["mean"]
                - baseline_stats["mean"]
            )

            comparison["baseline"][group_name][
                metric_name
            ] = baseline_stats

            comparison["digital_twin"][group_name][
                metric_name
            ] = digital_twin_stats

            comparison["delta_digital_twin_minus_baseline"][
                group_name
            ][metric_name] = delta

            rows.append(
                {
                    "group": group_name,
                    "metric": metric_name,
                    "baseline_mean": baseline_stats["mean"],
                    "digital_twin_mean": digital_twin_stats[
                        "mean"
                    ],
                    "delta": delta,
                }
            )

    output_directory = Path("results/comparison")
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_file = output_directory / "summary.json"
    json_file.write_text(
        json.dumps(comparison, indent=2),
        encoding="utf-8",
    )

    csv_file = output_directory / "summary.csv"

    with csv_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "group",
                "metric",
                "baseline_mean",
                "digital_twin_mean",
                "delta",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print("Comparison report created.")
    print(
        "Baseline average reward: "
        f"{reward_baseline['mean']:.4f}"
    )
    print(
        "Digital Twin average reward: "
        f"{reward_digital_twin['mean']:.4f}"
    )
    print(
        "Reward difference: "
        f"{reward_digital_twin['mean'] - reward_baseline['mean']:.4f}"
    )
    print(f"Saved to: {json_file}")
    print(f"Saved to: {csv_file}")


if __name__ == "__main__":
    main()