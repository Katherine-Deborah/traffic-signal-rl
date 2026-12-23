# Deep RL Traffic Signal Control (DQN & PPO)

[![tests](https://github.com/Katherine-Deborah/traffic-signal-rl/actions/workflows/tests.yml/badge.svg)](https://github.com/Katherine-Deborah/traffic-signal-rl/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-informational.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11-informational)

DQN and PPO, implemented from scratch in PyTorch, learn to run a 4-way traffic
signal in [SUMO](https://sumo.dlr.de/). The first agents matched the strongest
baseline on normal traffic and failed badly in heavy traffic. Tracing that
failure led to a DQN that cuts heavy-traffic delay by 69% (274 s to 85 s per
vehicle), level with the best non-ML controllers, and exposed a bug in the
baseline itself.

**[→ Read the case study](https://claude.ai/code/artifact/1450e324-cde9-4644-a414-7607c999f9f5)**
for the intersection mechanics and the correctness bugs found along the way. Its
result numbers predate the per-vehicle measurement below.

## Results

**Delay per vehicle** is the time lost to driving below desired speed plus the
time spent queued before the vehicle could enter the road, averaged over every
vehicle, including those unfinished when the hour ends. Seconds, 20 held-out
traffic seeds; "1.8x" and "heavy" are 1.8 and 2.4 times normal volume.

| Controller | Normal | 1.8x | Heavy |
|---|:---:|:---:|:---:|
| Random phase | 56.2 | 373 | 728 |
| Fixed-time, equal 15 s split | 29.8 | 206 | 663 |
| Fixed-time, tuned per traffic level | 29.8 | 40.5 | 86 |
| Max-Pressure, counting yielding left turns | 15.9 | 46.0 | 206 |
| **Max-Pressure, protected movements only** | 16.3 | **28.5** | **82** |
| DQN, trained on normal traffic | 15.8 | 45.9 | 274 |
| PPO, trained on normal traffic | 15.9 | 45.5 | 290 |
| **DQN, final** | 16.9 ± 1.0 | 30.0 ± 1.2 | 85 ± 5 |
| PPO, final settings | 15.8 ± 0.0 | 45.6 ± 0.0 | 169 ± 23 |

Agent rows are means over 5 independently trained models; ± is the spread across
them.

- **DQN now holds up under load**, and its heavy-traffic spread across training
  seeds fell from ± 136 s to ± 5 s. It ties the best baselines; it does not beat
  them, and it gives up about 1 s on normal traffic.
- **PPO is not fixed.** It still rarely uses the left-turn arrows.

![Controller comparison, heavy traffic](results/plots/comparison_mixed_lanes_queue_high.png)

## Why the first agents failed

Each signal has a main green, where left turns may go if there is a gap in
oncoming traffic, and a separate left-turn arrow. In light traffic the gaps are
enough, so agents trained there almost never used the arrow. In heavy traffic the
gaps vanish and left-turning cars are stranded: at 2.4x volume they waited
about three times longer than everyone else.

Three changes, tested on validation seeds:

1. **Train on mixed demand** (each episode draws 1.0x to 2.4x).
2. **Observe each lane, not each road**, so left-turn queues are visible.
3. **Reward short queues, not low total waiting time.** Total waiting grows
   without bound in a jam and made some PPO runs collapse.

For DQN, the first two were each much weaker alone than together. The third mattered
mainly for training stability.

The same blind spot was in the Max-Pressure baseline: it counted yielding
left-turn lanes toward the main green, so it never chose the arrow. Earlier
versions of this README compared against that weaker version on heavy traffic.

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
python -m pytest tests/                     # 30 unit tests, no SUMO needed
python network/generate_network.py          # generate the SUMO network + routes
python training/train.py --algo dqn         # one model, ~1 hr on a laptop CPU
python training/train.py --algo ppo         # ~45 min
python training/evaluate.py                 # compare against all baselines
```

To reproduce the table above (run times are for a 4-core laptop; training is safe
to rerun after an interruption):

```bash
python scripts/train_seeds.py --jobs 2                                  # agents trained on normal traffic, ~4 h
python scripts/train_seeds.py --variants mixed_lanes_queue --jobs 2     # final agents, ~6 h
python training/evaluate.py --seeds 0,1,2,3,4 --scenarios normal,normal@1.8,high
python training/evaluate.py --seeds 0,1,2,3,4 --scenarios normal,normal@1.8,high --variant mixed_lanes_queue
```

## How it works

**Environment** (`env/traffic_env.py`) wraps SUMO in the [Gymnasium](https://gymnasium.farama.org/)
API: every 5 seconds the agent sees the queue length, density and waiting time
(per road, or per lane in the final version) plus the current phase, and picks one of 4 signal phases —
including two **protected left-turn phases**, made possible by giving each
approach a dedicated left-turn lane. Action space and state size are
auto-discovered from the network, not hardcoded.

**Agents** — DQN (`agents/dqn_agent.py`), an off-policy value-based method with
a replay buffer and target network, and PPO (`agents/ppo_agent.py`), an
on-policy actor-critic method with GAE and a clipped surrogate objective — are
both implemented from scratch and trained independently on the same environment.

**Baselines** — random phases, fixed-time (equal split, and green times tuned on
validation traffic) and **Max-Pressure** (`baselines/max_pressure.py`, in both
forms above), a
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
├── tests/                    # 30 unit tests, no SUMO needed
└── results/                  # Checkpoints, metrics, plots
```

## Testing

```bash
python -m pytest tests/
```

30 unit tests cover the pieces that fail silently: replay-buffer shapes, the
epsilon schedule, hand-verified GAE computations, and Max-Pressure's
phase-pressure arithmetic, and the per-vehicle metrics — all runnable without a SUMO installation.

## License

MIT — see [LICENSE](LICENSE).
