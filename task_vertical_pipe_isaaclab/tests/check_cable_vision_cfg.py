import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from isaaclab.app import AppLauncher
app = AppLauncher(headless=True).app
from cable_vision import CableMultiPipeEnvCfg, CableVisionPipeEnvCfg
from multi_pipe_env import MultiPipeEnvCfg
for C in (CableVisionPipeEnvCfg, CableMultiPipeEnvCfg):
    c = C()
    print(C.__name__, type(c.scene).__name__, "max_steps", c.max_episode_steps, "pipe_modes", c.pipe_modes,
          "command", c.command, "obs", c.obs_source, "k", c.cable_stiffness, "overview" , getattr(c.scene, "overview_cam", None) is not None)
    c.sync()
    print("   bend actuator k", c.scene.robot.actuators["bend"].stiffness, "obs dim", c.observation_space)
app.close()
