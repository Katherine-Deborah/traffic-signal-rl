"""
Phase 3 diagnosis: why do the trained agents fall behind as demand rises?

Runs the existing models and two baselines at several demand levels and records,
per episode: delay (all, left-turn, other), phase switches, and how often the
queue / waiting-time inputs sit at their cap. Uses validation seeds only.

    python experiments/diagnose_heavy.py
    python experiments/diagnose_heavy.py --screen mixed,lanes,mixed_lanes --seeds 0,1
"""

import argparse
import csv
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.base_agent import get_device
from agents.dqn_agent import DQNAgent
from agents.ppo_agent import PPOAgent
from baselines.max_pressure import MaxPressureController
from training.evaluate import apply_variant, fixed_time_from_greens, load_config, make_env

# (label, route scenario, SUMO --scale). "high" is 2.4x the vehicles of "normal".
LEVELS = [("1.0x", "normal", 1.0), ("1.4x", "normal", 1.4),
          ("1.8x", "normal", 1.8), ("high", "high", 1.0)]
# "protected" counts only movements with right of way (G), not yielding ones (g);
# "minNN" raises the minimum green, to test whether switching too often costs capacity.
CONTROLLERS = (["Fixed-tuned", "Max-Pressure", "Max-Pressure min20", "Max-Pressure protected",
                "Max-Pressure protected min20"]
               + [f"{a}-{s}" for a in ("DQN", "PPO") for s in range(5)])
LEFT_TURNS = ("flow_N2E", "flow_S2W", "flow_E2S", "flow_W2N")
OUT = "results/metrics/diagnosis_heavy.csv"


def run(task):
    controller_name, (level, scenario, scale), seed = task
    variant, _, agent_name = controller_name.rpartition(":")
    config = apply_variant(load_config("configs/config.yaml"), variant)
    env = make_env(config, f"{scenario}@{scale}")
    if "min20" in controller_name:
        env.min_green = 20

    with tempfile.TemporaryDirectory() as tmp:
        env.tripinfo_path = os.path.join(tmp, "tripinfo.xml")
        state, _ = env.reset(seed=seed)

        kind, _, train_seed = agent_name.partition("-")
        is_ppo = kind == "PPO"
        if controller_name == "Fixed-tuned":
            # the plan tuned on heavy validation traffic in Phase 2
            controller = fixed_time_from_greens(35, 15, env.delta_time)
            controller.reset()
        elif controller_name.startswith("Max-Pressure"):
            controller = MaxPressureController(env, protected_only="protected" in controller_name)
        else:
            cls = PPOAgent if is_ppo else DQNAgent
            controller = cls(len(state), env.action_space.n, config, get_device(config))
            controller.load(f"{config['training']['checkpoint_dir']}/seed{train_seed}/{kind.lower()}_best.pt")

        states, phases, switches, done = [state], [], 0, False
        while not done:
            action = controller.select_action(state, explore=False)
            if is_ppo:
                action = action[0]
            before = env.current_phase_idx
            state, _, terminated, truncated, _ = env.step(action)
            switches += env.current_phase_idx != before
            done = terminated or truncated
            states.append(state)
            phases.append(env.current_phase_idx)
            if hasattr(controller, "step"):
                controller.step()
        env.close()

        left, other = [], []
        for trip in ET.parse(env.tripinfo_path).getroot().iter("tripinfo"):
            delay = float(trip.get("timeLoss")) + float(trip.get("departDelay"))
            (left if trip.get("id").startswith(LEFT_TURNS) else other).append(delay)

    s = np.array(states)
    return {
        "controller": controller_name, "level": level, "seed": seed,
        "delay": np.mean(left + other), "delay_left": np.mean(left), "delay_other": np.mean(other),
        "switches": switches,
        # phases 1 and 3 are the protected left-turn arrows
        "left_arrow_share": np.mean(np.isin(phases, [1, 3])),
        # state layout: [queue, density, waiting] per road or lane, then phase info
        "queue_capped": np.mean(s[:, :-5:3] >= 1.0),
        "waiting_capped": np.mean(s[:, 2:-5:3] >= 1.0),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--screen", help="Score these variants instead of the diagnosis set")
    p.add_argument("--seeds", default="0,1", help="Training seeds to screen")
    args = p.parse_args()
    if args.screen:
        OUT = "results/metrics/screen_heavy.csv"
        CONTROLLERS = [f"{v}:{a}-{s}" for v in args.screen.split(",")
                       for a in ("DQN", "PPO") for s in args.seeds.split(",")]
    seeds = load_config("configs/config.yaml")["training"]["val_seeds"]
    tasks = [(c, lv, s) for lv in LEVELS for c in CONTROLLERS for s in seeds]
    with Pool(3) as pool, open(OUT, "w", newline="") as f:
        writer = None
        for i, row in enumerate(pool.imap_unordered(run, tasks), 1):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(f"{i}/{len(tasks)} {row['level']} {row['controller']} delay={row['delay']:.1f}", flush=True)
    print("DONE")
