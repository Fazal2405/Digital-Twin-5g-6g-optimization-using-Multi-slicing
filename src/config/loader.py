"""Configuration loading and early validation for reproducible experiments."""

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML experiment configuration and validate Phase 1 invariants."""
    with Path(path).open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if "slices" in config:
        return _validate_multislice(config)
    required = ("simulation", "network", "channel", "power", "traffic", "digital_twin", "reward")
    missing = [section for section in required if section not in config]
    if missing:
        raise ValueError(f"Missing configuration sections: {', '.join(missing)}")

    network = config["network"]
    if network["num_ues"] <= 0 or network["total_bandwidth_hz"] <= 0:
        raise ValueError("num_ues and total_bandwidth_hz must be positive")
    if network["num_resource_blocks"] <= 0:
        raise ValueError("num_resource_blocks must be positive")
    if config["power"]["min_dbm"] > config["power"]["max_dbm"]:
        raise ValueError("min_dbm cannot exceed max_dbm")
    return config


def _validate_multislice(config: dict[str, Any]) -> dict[str, Any]:
    required = ("simulation", "network", "channel", "power", "slices", "digital_twin", "reward", "rl", "training", "slo")
    missing = [section for section in required if section not in config]
    if missing:
        raise ValueError(f"Missing configuration sections: {', '.join(missing)}")
    for name in ("embb", "urllc", "mmtc"):
        if name not in config["slices"] or int(config["slices"][name]["num_users"]) <= 0:
            raise ValueError(f"slice '{name}' must be configured with num_users > 0")
    if config["simulation"]["slot_seconds"] <= 0 or config["simulation"]["slots_per_episode"] <= 0:
        raise ValueError("slot_seconds and slots_per_episode must be positive")
    if int(config["digital_twin"]["sync_interval_slots"]) <= 0:
        raise ValueError("sync_interval_slots must be positive")
    if config["power"]["min_dbm"] > config["power"]["max_dbm"]:
        raise ValueError("min_dbm cannot exceed max_dbm")
    return config
