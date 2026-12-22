# Deep RL Traffic Signal Control (DQN & PPO)

[![tests](https://github.com/Katherine-Deborah/traffic-signal-rl/actions/workflows/tests.yml/badge.svg)](https://github.com/Katherine-Deborah/traffic-signal-rl/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-informational.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11-informational)

DQN and PPO, implemented from scratch in PyTorch, learn to run a 4-way traffic
signal in [SUMO](https://sumo.dlr.de/). On normal traffic they cut average delay
per vehicle 47% versus an equal-split fixed-time schedule, level with
**Max-Pressure**, a strong non-learned baseline used throughout the
traffic-signal-RL literature.

**[→ Read the case study](https://claude.ai/code/artifact/1450e324-cde9-4644-a414-7607c999f9f5)**
for the intersection mechanics and the correctness bugs found along the way. Its
result numbers predate the per-vehicle measurement below.

## Results at a glance

**Delay per vehicle** is the time lost to driving below desired speed plus the
time spent queued before the vehicle could enter the road, averaged over every
vehicle, including those unfinished when the hour ends. Mean ± std over 5
held-out traffic seeds, in seconds:

| Controller | Normal traffic | Heavy traffic (oversaturated) |
|---|:---:|:---:|
| Fixed-time (equal split) | 29.8 ± 0.5 | 672 ± 15 |
| Max-Pressure | 15.9 ± 0.2 | 220 ± 25 |
| DQN | 15.9 ± 0.2 | 173 ± 21 |
| PPO | 15.9 ± 0.2 | 419 ± 84 |

Read the heavy-traffic column with care:

- Both agents were trained on normal traffic, and each result is from **one
  training run**.
- DQN's lead is fragile: its last-episode model scores 629 s there, against 173 s
  for the model picked on validation traffic (normal demand).
- Averages hide stuck vehicles: the worst delay under DQN is 2142 s, longer than
  under fixed-time (1520 s).

![Controller comparison](results/plots/comparison.png)

**See it running** — same traffic for all four controllers (recorded with an
earlier DQN and PPO training run):

<table>
<tr>
<td align="center"><b>Fixed-time</b><br><img src="results/gifs/fixed_time.gif" width="220"></td>
<td align="center"><b>Max-Pressure</b><br><img src="results/gifs/max_pressure.gif" width="220"></td>
</tr>
<tr>
<td align="center"><b>DQN</b><br><img src="results/gifs/dqn.gif" width="220"></td>
<td align="center"><b>PPO</b><br><img src="results/gifs/ppo.gif" width="220"></td>
</tr>
</table>

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests/                     # 26 unit tests, no SUMO needed
python network/generate_network.py          # generate the SUMO network + routes
python training/train.py --algo dqn         # ~1 hr
python training/train.py --algo ppo         # ~45 min
python training/evaluate.py                 # compare vs. Fixed-time + Max-Pressure
python training/plot_curves.py
```

Or run the whole pipeline (network → both agents → evaluation → ablations),
resumable if interrupted:

```bash
python scripts/run_pipeline.py --core-only   # ~2 hrs, skips ablations
```

## How it works

**Environment** (`env/traffic_env.py`) wraps SUMO in the [Gymnasium](https://gymnasium.farama.org/)
API: every 5 seconds the agent sees a 17-value state (queue length, density,
waiting time, and current phase per approach) and picks one of 4 signal phases —
including two **protected left-turn phases**, made possible by giving each
approach a dedicated left-turn lane. Action space and state size are
auto-discovered from the network, not hardcoded.

**Agents** — DQN (`agents/dqn_agent.py`), an off-policy value-based method with
a replay buffer and target network, and PPO (`agents/ppo_agent.py`), an
on-policy actor-critic method with GAE and a clipped surrogate objective — are
both implemented from scratch and trained independently on the same environment.

**Baselines** — a naive fixed-time schedule and **Max-Pressure**
(`baselines/max_pressure.py`), a static non-learned controller that's the
standard strong comparison point in the traffic-signal-RL literature.

Full technical reference — hyperparameters, reward/state options, config
reference, correctness notes, and the roadmap — lives in
**[docs/DETAILS.md](docs/DETAILS.md)**.

## Project structure

```
traffic/
├── configs/config.yaml       # All hyperparameters and paths
├── env/traffic_env.py        # Gymnasium environment wrapping SUMO via traci
├── agents/                   # DQN and PPO, implemented from scratch
├── baselines/                # Fixed-time and Max-Pressure controllers
├── network/                  # SUMO network/route generation
├── training/                 # train.py, evaluate.py, plot_curves.py
├── experiments/               # Reward and state-feature ablations
├── scripts/run_pipeline.py   # Full pipeline, resumable via --start-from
├── tests/                    # 26 unit tests, no SUMO needed
└── results/                  # Checkpoints, metrics, plots
```

## Testing

```bash
python -m pytest tests/
```

26 unit tests cover the pieces that fail silently: replay-buffer shapes, the
epsilon schedule, hand-verified GAE computations, and Max-Pressure's
phase-pressure arithmetic, and the per-vehicle metrics — all runnable without a SUMO installation.

## License

MIT — see [LICENSE](LICENSE).
