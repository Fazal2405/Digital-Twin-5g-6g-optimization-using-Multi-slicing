"""Train the standalone, physical-only DDPG baseline. Requires PyTorch."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.environment import DirectNetworkEnvironment
from src.experiments.seeding import training_episode_seed
from src.rl import DDPGAgent, DDPGConfig


if __name__ == "__main__":
    config = load_config("configs/paper_config.yaml")
    env = DirectNetworkEnvironment(config)
    rl = config["rl"]
    # Built from the configuration (previously DDPGConfig defaults), matching
    # run_all_experiments.py so this script trains the same agent.
    agent = DDPGAgent(DDPGConfig(
        state_dim=env.state_dim, action_dim=env.action_dim, actor_hidden_layers=tuple(rl["actor_hidden_layers"]),
        critic_hidden_layers=tuple(rl["critic_hidden_layers"]), batch_size=rl["batch_size"],
        discount_factor=rl["discount_factor"], target_tau=rl["target_tau"], actor_learning_rate=rl["actor_learning_rate"],
        critic_learning_rate=rl["critic_learning_rate"], replay_capacity=rl["replay_capacity"], ou_theta=rl["ou_theta"],
        ou_sigma_start=rl["ou_sigma_start"], ou_sigma_end=rl["ou_sigma_end"], ou_decay_episodes=rl["ou_decay_episodes"],
        seed=config["simulation"]["seed"],
    ))
    for episode in range(config["training"]["episodes"]):
        state = env.reset(training_episode_seed(config["simulation"]["seed"], episode))
        agent.reset_exploration()
        for _ in range(env.max_steps):
            action = agent.act(state, episode=episode)
            next_state, reward, done, info = env.step(action)
            agent.observe(state, action, reward, next_state, info["terminal"])
            agent.train_step()
            state = next_state
            if done:
                break
    env.save_history("results/standalone_ddpg_last_episode.csv")
