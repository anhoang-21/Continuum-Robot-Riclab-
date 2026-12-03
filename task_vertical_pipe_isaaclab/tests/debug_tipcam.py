"""Save tip-camera frames of a VisionPipeEnv (and the overview camera of MultiPipeEnv) to check the port."""
import argparse, os, sys
sys.stdout.reconfigure(line_buffering=True)
import numpy as np, torch, tensordict  # noqa
TASK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TASK_DIR)
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser(); p.add_argument("--multi", action="store_true"); p.add_argument("--out", default=os.path.join(TASK_DIR, "tests", "out"))
AppLauncher.add_app_launcher_args(p); p.set_defaults(device="cuda:0")
if not any(a.startswith("--/app/vulkan") for a in sys.argv): sys.argv.append("--/app/vulkan=false")
args, _ = p.parse_known_args(); args.headless, args.enable_cameras = True, True
ns = argparse.Namespace(**{**vars(args), "video": False}); app = AppLauncher(ns).app
import cv2
os.makedirs(args.out, exist_ok=True)
if args.multi:
    from multi_pipe_env import MultiPipeEnv as E, MultiPipeEnvCfg as Cfg
else:
    from vision_env import VisionPipeEnv as E, VisionPipeEnvCfg as Cfg
cfg = Cfg(); cfg.scene.num_envs = 2; cfg.sim.device = args.device
env = E(cfg); env.reset()
for k in range(5):
    env.step(torch.zeros(2, 7, device=env.device))
rgb, depth, K, pos, rot = env.tip_camera()
for i in range(2):
    im = (rgb[i].cpu().numpy() * 255).astype(np.uint8)
    d = depth[i].cpu().numpy()
    print(f"env {i}: rgb mean {im.mean():.1f}  depth>0 {np.mean(d > 0):.2f} min {d[d>0].min() if (d>0).any() else 0:.3f} max {d.max():.3f}  "
          f"cam_pos {np.round(pos[i].cpu().numpy(), 3)}  axis(z) {np.round(rot[i][:, 2].cpu().numpy(), 3)}  pipe {np.round(env.pipe_xy[i].cpu().numpy(), 3)} z_top {float(env.z_top[i]):.3f}")
    cv2.imwrite(os.path.join(args.out, f"tip_{i}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(args.out, f"tip_depth_{i}.png"), (np.clip(d / 0.6, 0, 1) * 255).astype(np.uint8))
if args.multi:
    rgb, depth, K, eye, R = env.overview_camera()
    for i in range(2):
        im = (rgb[i].cpu().numpy() * 255).astype(np.uint8)
        print(f"overview {i}: mean {im.mean():.1f} depth>0 {np.mean(depth[i].cpu().numpy() > 0):.2f}")
        cv2.imwrite(os.path.join(args.out, f"overview_{i}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
env.close(); app.close()
