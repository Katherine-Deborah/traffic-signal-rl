"""
Plot training curves (episode reward + mean waiting time) for the most recent
DQN and PPO training runs, read from MLflow.

Usage
-----
    python training/plot_curves.py
    python training/plot_curves.py --output results/plots/training_curves.png
"""

import argparse
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — see training/evaluate.py
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import yaml
from mlflow.tracking import MlflowClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _merged_history(
    client: MlflowClient, experiment_name: str, algo: str, metric_key: str,
    seed: "int | None" = None,
) -> "tuple[List[int], List[float]]":
    """
    Merge a metric's history across *every* MLflow run for this algorithm,
    not just the latest one. --resume (see training/train.py) starts a fresh
    MLflow run each time training is resumed, so a single interrupted-and-
    resumed training session ends up split across many runs — using only the
    most recent one would show just the last short segment (e.g. episodes
    480-500) instead of the full curve. Episode numbers are logged as the
    absolute `step` in every run regardless of where that run started, so
    merging by step and keeping the chronologically-latest write for any
    step (duplicates only happen right at a resume boundary, where the
    value is the same anyway) reconstructs the complete curve.
    """
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        return [], []
    runs = client.search_runs(
        [exp.experiment_id],
        filter_string=f"params.algorithm = '{algo}'",
        order_by=["attributes.start_time ASC"],
        max_results=1000,
    )
    merged: Dict[int, float] = {}
    for run in runs:
        if seed is not None and run.data.params.get("training.seed") != str(seed):
            continue
        for m in client.get_metric_history(run.info.run_id, metric_key):
            merged[m.step] = m.value
    steps = sorted(merged.keys())
    return steps, [merged[s] for s in steps]


def _smooth(values: List[float], window: int = 10) -> np.ndarray:
    if len(values) < window:
        return np.array(values)
    return np.convolve(values, np.ones(window) / window, mode="valid")


def plot_training_curves(config: dict, output: str) -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.3)
    client = MlflowClient(tracking_uri=config["mlflow"]["tracking_uri"])
    experiment = config["mlflow"]["experiment_name"]

    curves: Dict[str, Dict[str, List]] = {}
    for algo in ["dqn", "ppo"]:
        per_seed = []
        for seed in range(5):
            steps, rewards = _merged_history(client, experiment, algo, "episode_reward", seed)
            _,     waits   = _merged_history(client, experiment, algo, "mean_summed_wait", seed)
            if steps:
                per_seed.append((steps, rewards, waits))
        if not per_seed:
            print(f"  No MLflow runs found for '{algo}' — skipping.")
            continue
        n = min(len(p[0]) for p in per_seed)
        curves[algo.upper()] = {
            "steps": per_seed[0][0][:n],
            "reward": np.array([p[1][:n] for p in per_seed]),
            "waiting": np.array([p[2][:n] for p in per_seed]),
        }

    if not curves:
        print("No training runs found in MLflow. Train first: python training/train.py")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = dict(zip(curves.keys(), sns.color_palette("Set2", len(curves))))

    for name, data in curves.items():
        steps = data["steps"]
        for ax, key, label in [
            (axes[0], "reward", "Episode Reward"),
            (axes[1], "waiting", "Summed Wait of Queued Vehicles (s)"),
        ]:
            runs = data[key]
            # median and min-max across seeds: one gridlocked episode cannot dominate
            mid, lo, hi = (_smooth(f(runs, axis=0)) for f in (np.median, np.min, np.max))
            x = steps[len(steps) - len(mid):]
            ax.fill_between(x, lo, hi, color=colors[name], alpha=0.2)
            ax.plot(x, mid, label=name, color=colors[name], linewidth=2)
            ax.set_xlabel("Episode")
            ax.set_ylabel(label)
            ax.set_title(label)

    axes[0].set_yscale("symlog")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.legend()

    fig.suptitle("Training Curves — median and range over training seeds", fontsize=14, fontweight="bold")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    fig.savefig(output, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Training curves saved: {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Plot training curves from MLflow")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--output", default="results/plots/training_curves.png")
    args = p.parse_args()

    plot_training_curves(load_config(args.config), args.output)
