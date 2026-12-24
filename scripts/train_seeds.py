"""Train every (algorithm, seed) pair, a few at a time.

    python scripts/train_seeds.py --seeds 0,1,2,3,4 --jobs 2

Safe to rerun after an interruption: each run resumes from its last checkpoint,
and finished runs exit at once. Logs go to results/logs/.
"""

import argparse
import ctypes
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(job, attempts=3):
    variant, algo, seed = job
    cmd = [sys.executable, "training/train.py", "--algo", algo, "--seed", str(seed), "--resume"]
    if variant:
        cmd += ["--variant", variant]
    name = f"{variant}_{algo}_seed{seed}" if variant else f"{algo}_seed{seed}"
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    log = os.path.join(ROOT, "results", "logs", f"{name}.log")
    for attempt in range(1, attempts + 1):
        with open(log, "a", encoding="utf-8") as f:
            code = subprocess.call(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        print(f"{time.strftime('%H:%M:%S')} {name} attempt {attempt} exit {code}", flush=True)
        if code == 0:
            return True
    return False


def main():
    p = argparse.ArgumentParser(description="Train several seeds")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--algos", default="dqn,ppo")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--variants", default="", help="Comma-separated config variants; default: none")
    args = p.parse_args()

    os.makedirs(os.path.join(ROOT, "results", "logs"), exist_ok=True)
    if os.name == "nt":  # keep Windows from idle-sleeping while this runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    jobs = [(v, a, int(s)) for s in args.seeds.split(",") for v in args.variants.split(",")
            for a in args.algos.split(",")]
    with ThreadPoolExecutor(args.jobs) as pool:
        ok = list(pool.map(run, jobs))
    print(f"DONE {sum(ok)}/{len(jobs)} succeeded", flush=True)
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
