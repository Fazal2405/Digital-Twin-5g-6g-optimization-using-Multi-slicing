import numpy as np

from src.config import load_config
from src.environment import DTDDPGEnvironment


def test_dt_ddpg_environment_executes_a_dt_mediated_step(tmp_path):
    environment = DTDDPGEnvironment(load_config("configs/paper_config.yaml"))
    state = environment.reset(seed=3)
    next_state, reward, done, info = environment.step(np.zeros(environment.action_dim, dtype=np.float32))
    assert state.shape == (environment.state_dim,)
    assert next_state.shape == (environment.state_dim,)
    assert np.isfinite(reward)
    assert not done
    assert info["bandwidth_sum_hz"] <= environment.physical.network["total_bandwidth_hz"]
    assert info["actual_latency_s"] > 0
    saved = environment.save_history(tmp_path / "episode.csv")
    assert saved.exists()
    assert "actual_throughput_mbps" in saved.read_text(encoding="utf-8")


def test_dt_ddpg_stores_actual_reward_by_default_and_logs_both():
    config = load_config("configs/paper_config.yaml")
    environment = DTDDPGEnvironment(config)
    environment.reset(seed=3)
    _, reward, _, info = environment.step(np.zeros(environment.action_dim, dtype=np.float32))
    assert reward == info["actual_reward"]
    assert np.isfinite(info["predicted_reward"])
    components = sum(info[f"actual_{k}"] for k in ("latency_term", "bandwidth_change_term", "sync_error_term", "power_term"))
    assert np.isclose(reward, -components)
    # Latency term must equal the physical network's measured latencies.
    assert np.isclose(info["actual_latency_term"], info["actual_latency_s"] * environment.M)


def test_dt_ddpg_predicted_reward_mode_reproduces_original_behaviour():
    config = load_config("configs/paper_config.yaml")
    config["compatibility"]["dt_reward_source"] = "predicted"
    environment = DTDDPGEnvironment(config)
    environment.reset(seed=3)
    _, reward, _, info = environment.step(np.zeros(environment.action_dim, dtype=np.float32))
    assert reward == info["predicted_reward"]


def test_time_limit_is_not_stored_as_terminal_state():
    environment = DTDDPGEnvironment(load_config("configs/paper_config.yaml"))
    environment.reset(seed=3)
    done, info = False, {}
    while not done:
        _, _, done, info = environment.step(np.zeros(environment.action_dim, dtype=np.float32))
    assert done and info["terminal"] is False
