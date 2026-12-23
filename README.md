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
vehicle, including those unfinished when the hour ends. Seconds, 20 held-out
traffic seeds:

| Controller | Normal traffic | Heavy traffic (oversaturated) |
|---|:---:|:---:|
| Random phase | 56.2 ± 2.4 | 728 ± 20 |
| Fixed-time, equal 15 s split | 29.8 ± 0.3 | 663 ± 22 |
| Fixed-time, tuned per traffic level | 29.8 ± 0.3 | **86 ± 17** |
| Max-Pressure | 15.9 ± 0.3 | 206 ± 35 |
| DQN (5 training seeds) | 15.8 ± 0.04 | 274 ± 136 |
| PPO (5 training seeds) | 15.9 ± 0.03 | 290 ± 39 |

For baselines, ± is the spread across traffic seeds. For DQN and PPO it is the
spread across independently trained models.

- **Normal traffic:** all five training seeds of both agents match Max-Pressure.
- **Heavy traffic:** the agents, trained only on normal traffic, lose to
  Max-Pressure, and both lose badly to a fixed-time plan retimed for heavy demand
  (35 s main, 15 s left). That plan was tuned on heavy validation traffic, which
  the agents never saw.
- **One training run is not enough:** DQN's heavy-traffic delay ranges from 185 s
  to 544 s across seeds.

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
python -m pytest tests/                     # 29 unit tests, no SUMO needed
python network/generate_network.py          # generate the SUMO network + routes
python training/train.py --algo dqn         # one model, ~1 hr on a laptop CPU
python training/train.py --algo ppo         # ~45 min
python training/evaluate.py                 # compare against all baselines
```

To reproduce the table above (5 seeds each, two at a time, about 4-6 hours on a
4-core laptop, safe to rerun after an interruption):

```bash
python scripts/train_seeds.py --seeds 0,1,2,3,4 --jobs 2
python training/evaluate.py --seeds 0,1,2,3,4 --scenarios normal,high
python training/plot_curves.py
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

**Baselines** — random phases, fixed-time (equal split, and green times tuned on
validation traffic) and **Max-Pressure** (`baselines/max_pressure.py`), a
non-learned controller that is a standard strong comparison point in the
traffic-signal-RL literature.

Full technical reference — hyperparameters, reward/state options, config
reference, correctness notes, and the roadmap — lives in
**[docs/DETAILS.md](docs/DETAILS.md)**.

## Project structure

```
traffic/
├── configs/config.yaml       # All hyperparameters and paths
├── env/traffic_env.py        # Gymnasium environment wrapping SUMO via traci
├── agents/                   # DQN and PPO, implemented from scratch
├── baselines/                # Random, fixed-time and Max-Pressure controllers
├── network/                  # SUMO network/route generation
├── training/                 # train.py, evaluate.py, plot_curves.py
├── experiments/               # Reward and state-feature ablations
├── scripts/                  # Multi-seed training, pipeline, GIF recording
├── tests/                    # 29 unit tests, no SUMO needed
└── results/                  # Checkpoints, metrics, plots
```

## Testing

```bash
python -m pytest tests/
```

29 unit tests cover the pieces that fail silently: replay-buffer shapes, the
epsilon schedule, hand-verified GAE computations, and Max-Pressure's
phase-pressure arithmetic, and the per-vehicle metrics — all runnable without a SUMO installation.

## License

MIT — see [LICENSE](LICENSE).
