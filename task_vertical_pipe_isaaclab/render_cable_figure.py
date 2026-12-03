"""
==============================================================================
render_cable_figure.py - still images of the cable-driven robot (CAD meshes + 12 cables) in Isaac Sim
==============================================================================
The robot is driven through its six lead-screw motors to an S-shaped bend (bend vectors of the three
sections), held until the cables settle, then rendered from two cameras without HUD:
    figures/cable_robot_overview.png   whole rig (frame, elevator, robot, pipe)
    figures/cable_robot_closeup.png    the three sections with the cables (colour = section,
                                       brightness = tension)

    run.bat render_cable_figure.py [--width 1920 --height 1080] [--bend 0.45 -0.7 0.35]
==============================================================================
"""

import argparse
import os
import sys

sys.stdout.reconfigure(line_buffering=True)
import numpy as np
import torch
import tensordict  # noqa: F401  (Windows: load DLLs before Kit)

TASK_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TASK_DIR)

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--width", type=int, default=1920)
parser.add_argument("--height", type=int, default=1080)
parser.add_argument("--bend", type=float, nargs=3, default=[0.45, -0.7, 0.35],
                    help="total bend (rad) of section 1, 2, 3 in the robot's x-z plane")
parser.add_argument("--elevator", type=float, default=0.0, help="elevator position (m)")
parser.add_argument("--steps", type=int, default=250, help="env steps to reach and hold the pose")
parser.add_argument("--cable-width", type=float, default=0.003, help="drawn cable width (m)")
parser.add_argument("--closeup-az", type=int, nargs="+", default=[-90, -45, 0, 45, 90, 135, 180],
                    help="azimuths (deg, world frame) of the close-up cameras")
parser.add_argument("--closeup-dist", type=float, default=0.42, help="close-up camera distance from the robot (m)")
parser.add_argument("--closeup-elev", type=float, default=0.15, help="close-up camera height / horizontal distance")
parser.add_argument("--vfov", type=float, default=45.0, help="vertical field of view (deg)")
parser.add_argument("--out-dir", default=os.path.join(TASK_DIR, "figures"))
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(device="cuda:0")
if not any(a.startswith("--/app/vulkan") for a in sys.argv):
    sys.argv.append("--/app/vulkan=false")
args, _ = parser.parse_known_args()
args.headless, args.enable_cameras = True, True
_ns = argparse.Namespace(**{**vars(args), "video": False})
app = AppLauncher(_ns).app

import cv2  # noqa: E402
from cable_env import CableVerticalPipeEnv, CableVerticalPipeEnvCfg  # noqa: E402
from isaac3_compat import RgbCamera  # noqa: E402


def main():
    cfg = CableVerticalPipeEnvCfg()
    cfg.scene.num_envs = 1
    cfg.pipe_modes = ("rig",)
    cfg.assist_prob = 0.0
    cfg.visual = True
    cfg.draw_cables = True
    cfg.max_episode_steps = 10_000
    cfg.sim.device = args.device
    env = CableVerticalPipeEnv(cfg)
    env.reset()
    dev = env.device

    target_bend = torch.zeros(1, 3, 2, dtype=torch.float64, device=dev)
    target_bend[0, :, 0] = torch.as_tensor(args.bend, dtype=torch.float64)
    target_motor = env._motor_from_bend(target_bend)
    for _ in range(args.steps):
        a = torch.zeros(1, 7, device=dev)
        a[:, :6] = torch.clamp((target_motor - env.motor_cmd) / env._rate, -1.0, 1.0).float()
        a[:, 6] = float(np.clip((args.elevator - float(env.elev_cmd[0])) / 0.0015, -1.0, 1.0))
        env.step(a)

    # widen the drawn cables for print
    from pxr import UsdGeom, Vt
    for row in env._viz["curves"]:
        for points_attr, _, _ in row:
            UsdGeom.BasisCurves(points_attr.GetPrim()).GetWidthsAttr().Set(Vt.FloatArray([args.cable_width]))

    origin = env.scene.env_origins[0].cpu().numpy()
    seg = env.robot.data.body_link_pos_w.torch[0, env._seg_ids].cpu().numpy()
    centre = seg.mean(axis=0)
    eye0, look0 = origin + np.asarray(cfg.viewer.eye), origin + np.asarray(cfg.viewer.lookat)
    view_dir = (eye0 - look0) / np.linalg.norm(eye0 - look0)
    span = float(np.ptp(seg[:, 2])) + 0.1

    os.makedirs(args.out_dir, exist_ok=True)
    cam = RgbCamera("/World/FigureCamera", args.width, args.height, vfov_deg=args.vfov)
    shots = {
        "cable_robot_overview": (look0 + view_dir * np.linalg.norm(eye0 - look0) * 1.9 + np.array([0, 0, 0.25]),
                                 0.5 * (look0 + centre) + np.array([0, 0, 0.12])),
    }
    # close-ups from inside the frame, horizontal, at several azimuths around the robot
    for az in args.closeup_az:
        d = np.array([np.cos(np.deg2rad(az)), np.sin(np.deg2rad(az)), args.closeup_elev])
        shots[f"cable_robot_closeup_az{az:03d}"] = (centre + d / np.linalg.norm(d) * args.closeup_dist, centre)
    for name, (eye, look) in shots.items():
        cam.look(eye, look)
        for _ in range(6):                      # let the RTX accumulation settle
            img = cam.image(env.sim)
        path = os.path.join(args.out_dir, f"{name}.png")
        cv2.imwrite(path, img)
        print(f"[FIG] {path}  {img.shape[1]}x{img.shape[0]}  mean {img.mean():.1f}")
    t = env.tension[0].cpu().numpy()
    print(f"bend cmd {np.round(env.bend_cmd[0].cpu().numpy(), 3).tolist()}  tension N min {t.min():.1f} max {t.max():.1f}")
    env.close()


main()
app.close()
