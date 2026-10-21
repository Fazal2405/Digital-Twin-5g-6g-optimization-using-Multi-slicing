"""Interactive, inference-only dashboard for the multi-slice Digital Twin.

Run from the repository root with::

    streamlit run frontend/app.py

The dashboard never trains a model.  If a B (multi-slice DT-DDPG) checkpoint is
available under ``results/**/checkpoints/``, it can be selected and evaluated.
Without a checkpoint, the queue-aware Digital-Twin reference and two simple
allocation references remain available.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.environment.multislice_env import (  # noqa: E402
    RULES,
    MultiSliceEnvironment,
    SliceAwareAgentEnv,
)
from src.environment.slice_allocation import slice_allocation  # noqa: E402
from src.experiments.multislice_runner import make_agent  # noqa: E402
from src.metrics.slice_metrics import SLICE_NAMES  # noqa: E402


DISPLAY_NAMES = {"embb": "eMBB", "urllc": "URLLC", "mmtc": "mMTC"}


def discover_checkpoints() -> list[Path]:
    """Find generated checkpoints and the deployable Git-LFS model."""
    generated = ROOT.glob("results/**/checkpoints/B_seed*.pt")
    deployable = ROOT.glob("models/B_seed*.pt")
    return sorted(set(generated) | set(deployable))


def _slot_record(env: MultiSliceEnvironment, info: dict, reward: float) -> dict[str, float]:
    snapshot = env.network.last_snapshot
    shares = env.realized_shares(snapshot.allocation.rbs)
    served_mbps = snapshot.queue.served_bits.sum() / env.network.dt_s / 1e6
    return {
        "slot": float(snapshot.slot),
        "eMBB share": float(shares[0]),
        "URLLC share": float(shares[1]),
        "mMTC share": float(shares[2]),
        "throughput Mbps": float(served_mbps),
        "reward": float(reward),
        "eMBB backlog kbit": float(info["backlog_kbit_embb"]),
        "URLLC backlog kbit": float(info["backlog_kbit_urllc"]),
        "mMTC backlog kbit": float(info["backlog_kbit_mmtc"]),
        "twin gain error dB": float(info.get("twin_gain_error_db", np.nan)),
        "twin backlog error kbit": float(info.get("twin_backlog_error_kbit", np.nan)),
        "synchronized": float(bool(info.get("synchronized", False))),
    }


def _finalize_summary(summary: dict[str, float], records: list[dict[str, float]]) -> dict[str, float]:
    """Add dashboard-only aggregates without changing the experiment metrics API."""
    result = dict(summary)
    result["mean_reward_per_slot"] = float(np.mean([row["reward"] for row in records]))
    result["mean_twin_gain_error_db"] = float(np.nanmean([row["twin gain error dB"] for row in records]))
    result["mean_twin_backlog_error_kbit"] = float(
        np.nanmean([row["twin backlog error kbit"] for row in records])
    )
    result["sync_slots"] = float(sum(row["synchronized"] for row in records))
    return result


def run_simulation(
    config: dict,
    policy_name: str,
    scenario_seed: int,
    slots: int,
    checkpoint: Path | None = None,
) -> tuple[dict[str, float], list[dict[str, float]], str]:
    """Run one short physical episode and return physical metrics and traces."""
    if policy_name == "DT-DDPG checkpoint":
        if checkpoint is None:
            raise ValueError("Select a B checkpoint for DT-DDPG checkpoint mode.")
        wrapper = SliceAwareAgentEnv(config, twin_prediction=True)
        state = wrapper.reset(scenario_seed)
        agent = make_agent(wrapper, config, seed=0)
        agent.load_checkpoint(checkpoint)
        env = wrapper.env
        description = "Learned multi-slice DT-DDPG policy"
        records = []
        while len(records) < slots:
            action = agent.act(state, explore=False)
            state, reward, done, info = wrapper.step(action)
            records.append(_slot_record(env, info, reward))
            if done:
                break
        return _finalize_summary(env.metrics.summary(), records), records, description

    env = MultiSliceEnvironment(config, twin_prediction=True)
    env.reset(scenario_seed)
    records = []
    if policy_name == "Equal split":
        rule = RULES["Equal split"]
        description = "Equal bandwidth share with fixed configured power"
    elif policy_name == "Static load-proportional":
        rule = RULES["Static load-proportional"]
        description = "Static share proportional to configured offered load"
    else:
        rule = RULES["Queue-aware priority"]
        description = "Digital-Twin queue-aware reference policy"

    while len(records) < slots:
        shares, power = rule(env)
        allocation = slice_allocation(env.network, env.view, shares, power)
        _, done, info = env.apply(allocation)
        records.append(_slot_record(env, info, info["slice_reward"]))
        if done:
            break
    return _finalize_summary(env.metrics.summary(), records), records, description


def _fmt(value: float, suffix: str = "") -> str:
    if not np.isfinite(value):
        return "—"
    return f"{value:.3f}{suffix}"


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="NTN Digital Twin", page_icon="📡", layout="wide")
    st.title("Multi-slice NTN Digital Twin")
    st.caption("Feasible resource allocation across eMBB, URLLC, and mMTC")

    config = load_config(ROOT / "configs" / "multislice_config.yaml")
    checkpoints = discover_checkpoints()
    checkpoint_labels = {str(path): path.relative_to(ROOT).as_posix() for path in checkpoints}

    with st.sidebar:
        st.header("Scenario")
        policy_options = [
            "DT-DDPG checkpoint",
            "Queue-aware DT reference",
            "Equal split",
            "Static load-proportional",
        ]
        policy_name = st.selectbox("Allocation policy", policy_options)
        seed = st.number_input("Scenario seed", min_value=0, value=900000, step=1)
        slots = st.slider(
            "Slots to simulate",
            min_value=10,
            max_value=int(config["simulation"]["slots_per_episode"]),
            value=min(60, int(config["simulation"]["slots_per_episode"])),
            step=10,
        )
        checkpoint = None
        if policy_name == "DT-DDPG checkpoint":
            if checkpoints:
                selected = st.selectbox("Checkpoint", list(checkpoint_labels), format_func=checkpoint_labels.get)
                checkpoint = Path(selected)
            else:
                entered = st.text_input(
                    "Checkpoint path",
                    placeholder="results/dashboard_checkpoint/checkpoints/B_seed0.pt",
                ).strip()
                checkpoint = Path(entered).expanduser() if entered else None
        run = st.button("Run allocation", type="primary", width="stretch")
        st.divider()
        st.caption("The dashboard runs inference/simulation only. It does not retrain the policy.")

    if policy_name == "DT-DDPG checkpoint" and not checkpoints:
        st.info("No checkpoint was found inside this worktree. Enter a local B_seed*.pt path in the sidebar, or run the experiment first.")

    if run:
        try:
            summary, records, description = run_simulation(
                config, policy_name, int(seed), int(slots), checkpoint
            )
            st.session_state["dashboard_result"] = (summary, records, description, policy_name, int(seed))
        except Exception as exc:  # Streamlit should show an actionable error instead of a traceback wall.
            st.error(f"Simulation failed: {exc}")

    result = st.session_state.get("dashboard_result")
    if result is None:
        st.info("Choose a policy and scenario seed, then click Run allocation.")
        st.markdown(
            "**What this demonstrates:** the selected policy projects every action onto the available resource blocks "
            "and power limits, then the physical simulator reports throughput, delay, delivery, fairness, and SLO status."
        )
        return

    summary, records, description, selected_policy, selected_seed = result
    st.success(f"{description} • seed {selected_seed} • {len(records)} slots")

    top = st.columns(4)
    top[0].metric("Total throughput", _fmt(summary["throughput_mbps"], " Mbps"))
    top[1].metric("Resource utilization", _fmt(summary["resource_utilization"] * 100, "%"))
    top[2].metric("Allocated fraction", _fmt(summary["allocated_fraction"] * 100, "%"))
    top[3].metric("Slice fairness", _fmt(summary["slice_fairness_jain"]))

    detail = st.columns(4)
    detail[0].metric("eMBB p95 delay", _fmt(summary["p95_delay_ms_embb"], " ms"))
    detail[1].metric("URLLC violation", _fmt(summary["urllc_violation_rate"] * 100, "%"))
    detail[2].metric("Mean reward / slot", _fmt(summary["mean_reward_per_slot"]))
    slo_count = sum(int(summary[f"slo_met_{name}"]) for name in SLICE_NAMES)
    detail[3].metric("SLOs met", f"{slo_count}/3")

    st.subheader("Average realized slice allocation")
    st.caption(
        "This is the average share of the available resource blocks assigned to each slice over the simulated slots. "
        "The allocation is feasible and optimized by the selected policy. "
        "Call it learned near-optimal allocation unless it is also compared with a mathematical global optimizer."
    )
    chart_rows = [
        {
            "slice": DISPLAY_NAMES[name],
            "share": float(np.mean([row[f"{DISPLAY_NAMES[name]} share"] for row in records])),
        }
        for name in SLICE_NAMES
    ]
    st.bar_chart(chart_rows, x="slice", y="share", y_label="average RB share", x_label="slice")

    table = []
    for name in SLICE_NAMES:
        table.append(
            {
                "Slice": DISPLAY_NAMES[name],
                "Throughput (Mbps)": summary[f"throughput_mbps_{name}"],
                "Served fraction": summary[f"served_fraction_{name}"],
                "Delivery ratio": summary[f"delivery_ratio_{name}"],
                "Mean delay (ms)": summary[f"mean_delay_ms_{name}"],
                "P95 delay (ms)": summary[f"p95_delay_ms_{name}"],
                "SLO met": "yes" if summary[f"slo_met_{name}"] else "no",
            }
        )
    st.dataframe(table, width="stretch", hide_index=True)

    st.subheader("Digital Twin fidelity")
    fidelity = st.columns(3)
    fidelity[0].metric("Mean channel error", _fmt(summary["mean_twin_gain_error_db"], " dB"))
    fidelity[1].metric("Mean backlog error", _fmt(summary["mean_twin_backlog_error_kbit"], " kbit"))
    fidelity[2].metric("Synchronization slots", str(int(summary["sync_slots"])))
    st.caption(
        "These errors compare the Twin's decision-time estimate with the simulated physical network. "
        "They are not measurements from real NTN hardware."
    )

    st.subheader("Allocation over time")
    st.line_chart(
        records,
        x="slot",
        y=["eMBB share", "URLLC share", "mMTC share"],
        y_label="realized RB share",
        x_label="slot",
    )
    st.caption(
        "SLO targets: eMBB served ≥ "
        f"{config['slo']['embb_min_served_fraction']:.0%}, URLLC violation ≤ "
        f"{config['slo']['urllc_max_violation_rate']:.0%}, mMTC delivery ≥ "
        f"{config['slo']['mmtc_min_delivery_ratio']:.0%}."
    )


if __name__ == "__main__":
    main()
