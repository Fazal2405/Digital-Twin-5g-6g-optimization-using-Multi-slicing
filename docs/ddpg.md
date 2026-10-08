# Multi-Slice DDPG Agent

DDPG is the learning part of this project. It learns by repeatedly choosing
slice resource allocations, seeing the reward, and adjusting its neural
networks so future choices become better.

## Networks

- **Actor:** reads the 16-value state and produces six resource shares:
  bandwidth shares for eMBB, URLLC, mMTC, then power shares in the same order.
- **Critic:** scores how good an actor decision is for the current state.
- **Target networks:** slower copies of actor and critic that make learning
  more stable.
- **Replay buffer:** stores old experiences so the agent can learn from a
  mixture of situations instead of only the latest one.

Softmax is applied separately to bandwidth and power outputs. Therefore each
group always sums to one, and converted actions always respect resource
budgets.

## Training Cycle

1. Read the state from the synchronized Digital Twin.
2. Actor chooses six resource shares, with temporary exploration noise.
3. Convert shares to MHz and watts, then step the physical environment.
4. Calculate the service-aware reward.
5. Store `(state, action, reward, next state, done)` in replay memory.
6. Sample experiences, train actor and critic, and slowly update targets.

## Dependency

The agent needs CPU PyTorch. Install it with:

```bash
python -m pip install -r requirements.txt
```

## Training Command

After PyTorch is installed, run a short training smoke test:

```bash
python scripts/train_ddpg.py --episodes 5 --steps 20
```

The runner prints each episode's total reward, replay-memory size, and the
latest actor/critic losses once the replay buffer contains enough samples.
