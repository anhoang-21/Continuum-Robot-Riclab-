"""
==============================================================================
isaac3_compat.py - small helpers for Isaac Sim 6 / Isaac Lab 3.0
==============================================================================
Isaac Lab 3.0 removed a few things the play / video scripts used:
  * env.viewport_camera_controller (ViewportCameraController)  -> focus_env / look_at_world
  * env.render() with render_mode="rgb_array" (returns None now) -> RgbCamera (USD camera + replicator)
  * isaacsim.core.utils.viewports.set_camera_view (deprecated)   -> set_camera_view (pure USD)
Import this module only after the Kit app has started (AppLauncher).
==============================================================================
"""

from __future__ import annotations

import numpy as np


def set_camera_view(eye, target, camera_prim_path="/OmniverseKit_Persp", up=(0.0, 0.0, 1.0)):
    """Place a USD camera at `eye` looking at `target` (world frame, Z up)."""
    import omni.usd
    from pxr import Gf, UsdGeom

    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(camera_prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"camera prim {camera_prim_path} not found")
    eye, target = Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target))
    view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(*map(float, up)))   # world -> camera
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(view.GetInverse())


def env_view(env, k):
    """eye / lookat of cfg.viewer (relative to env k's origin) in the world frame."""
    origin = env.scene.env_origins[k].cpu().numpy()
    return origin + np.asarray(env.cfg.viewer.eye), origin + np.asarray(env.cfg.viewer.lookat)


def look_at_world(env, eye, lookat):
    """Move the GUI viewport camera (no-op without visualizers)."""
    env.sim.set_camera_view(tuple(map(float, eye)), tuple(map(float, lookat)))


def focus_env(env, k):
    """Viewport camera on env k, with the eye / lookat offsets of cfg.viewer (replaces set_view_env_index)."""
    look_at_world(env, *env_view(env, k))


class Mp4Writer:
    """cv2.VideoWriter replacement: the Isaac Sim 6 env ships opencv without ffmpeg (cv2 writes nothing),
    so the MP4 is written with imageio-ffmpeg when cv2 cannot open the file. write() takes BGR frames."""

    def __init__(self, path, fps, size):
        import cv2

        self.size = tuple(int(v) for v in size)
        self._cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps), self.size)
        self._io = None
        if not self._cv.isOpened():
            import imageio.v2 as imageio

            self._cv = None
            self._io = imageio.get_writer(path, fps=float(fps), codec="libx264", quality=8, macro_block_size=1,
                                          ffmpeg_log_level="error")

    def write(self, frame_bgr):
        if self._cv is not None:
            self._cv.write(frame_bgr)
        else:
            self._io.append_data(np.ascontiguousarray(frame_bgr[:, :, ::-1]))

    def release(self):
        if self._cv is not None:
            self._cv.release()
        else:
            self._io.close()


class RgbCamera:
    """USD camera + replicator RGB annotator; image() returns a BGR uint8 frame for cv2."""

    def __init__(self, path, width, height, vfov_deg=45.0):
        import omni.replicator.core as rep
        import omni.usd
        from pxr import Gf, UsdGeom

        stage = omni.usd.get_context().get_stage()
        cam = UsdGeom.Camera.Define(stage, path)
        focal = 24.0
        v_ap = 2.0 * focal * np.tan(np.deg2rad(vfov_deg) / 2.0)
        cam.CreateFocalLengthAttr(focal)
        cam.CreateVerticalApertureAttr(v_ap)
        cam.CreateHorizontalApertureAttr(v_ap * width / height)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        self.path, self.width, self.height = path, width, height
        self.product = rep.create.render_product(path, (width, height))
        self.annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self.annotator.attach([self.product])

    def look(self, eye, target):
        set_camera_view(eye, target, self.path)

    def capture(self, sim, updates=2):
        """Render a fresh frame now. Isaac Lab 3.0 does not pump the Kit app loop in headless runs without
        GUI / RTX sensors / visualizers, and it writes physics poses to Fabric only on demand, so render
        products would stay black: publish the poses, then run the Kit loop."""
        import omni.kit.app

        sim.physics_manager.forward()
        for _ in range(updates):
            omni.kit.app.get_app().update()

    def image(self, sim=None):
        import cv2

        if sim is not None:
            self.capture(sim)
        data = self.annotator.get_data()
        if data is None or data.size == 0:
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)
        return cv2.cvtColor(np.ascontiguousarray(data[:, :, :3]), cv2.COLOR_RGB2BGR)
