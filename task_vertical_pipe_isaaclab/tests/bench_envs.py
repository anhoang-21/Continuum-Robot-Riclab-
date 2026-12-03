"""
bench_envs.py - env-steps/s of the vertical-pipe env for several env counts (random actions, headless)
    python tests/bench_envs.py --counts 64 128 256 --steps 200
"""

import argparse
import os
import sys
import time

sys.stdout.reconfigure(line_buffering=True)
import numpy as np
import torch
import tensordict  # noqa: F401  (Windows: load DLLs before Kit)

TASK_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, TASK_DIR)

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--counts", type=int, nargs="+", default=[64, 128, 256])
parser.add_argument("--steps", type=int, default=200)
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cuda:0")
if not any(a.startswith("--/app/vulkan") for a in sys.argv):
    sys.argv.append("--/app/vulkan=false")
args, _ = parser.parse_known_args()
args.headless = True
app = AppLauncher(args).app

from vertical_pipe_env import VerticalPipeEnv, VerticalPipeEnvCfg  # noqa: E402


def bench(n):
    cfg = VerticalPipeEnvCfg()
    cfg.scene.num_envs = n
    cfg.assist_prob = 0.4
    cfg.sim.device = args.device
    env = VerticalPipeEnv(cfg)
    env.reset()
    rng = np.random.default_rng(0)
    for _ in range(10):
        env.step(torch.zeros(n, 7, device=env.device))
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(args.steps):
        env.step(torch.as_tensor(rng.uniform(-1, 1, (n, 7)), dtype=torch.float32, device=env.device))
    torch.cuda.synchronize()
    dt = time.time() - t0
    mem = torch.cuda.max_memory_allocated() / 2**30
    print(f"BENCH {n:4d} envs: {args.steps * n / dt:7.0f} env-steps/s  ({dt / args.steps * 1000:.1f} ms per step, "
          f"torch peak {mem:.2f} GB)")
    env.close()


for n in args.counts:
    bench(n)
app.close()
