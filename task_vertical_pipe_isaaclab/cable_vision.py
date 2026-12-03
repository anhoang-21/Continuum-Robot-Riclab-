"""
==============================================================================
cable_vision.py - The tip-camera and multi-pipe (language) envs on the tendon-driven robot
==============================================================================
CableVerticalPipeEnv (12 cables, 6 lead screws, passive joints) combined with VisionPipeEnv
(tip camera) and MultiPipeEnv (3 pipes + overview camera). Both use the cable env's "bend"
command mode by default: the actions are the bend-vector rates of the joint env and the
screws follow the cable compensation law, so the PPO policy, the image-based student and the
search / VLM pipelines drive the tendon model unchanged (play_vision.py / play_language.py
--actuation cable).
==============================================================================
"""

from __future__ import annotations

from isaaclab.utils import configclass

from cable_env import CableVerticalPipeEnv, CableVerticalPipeEnvCfg
from multi_pipe_env import MultiPipeEnv, MultiPipeEnvCfg
from vision_env import VisionPipeEnv, VisionPipeEnvCfg


@configclass
class CableVisionPipeEnvCfg(VisionPipeEnvCfg, CableVerticalPipeEnvCfg):   # vision fields win (scene, ...)
    command: str = "bend"


class CableVisionPipeEnv(CableVerticalPipeEnv, VisionPipeEnv):
    cfg: CableVisionPipeEnvCfg


@configclass
class CableMultiPipeEnvCfg(MultiPipeEnvCfg, CableVerticalPipeEnvCfg):     # multi-pipe fields win
    command: str = "bend"


class CableMultiPipeEnv(CableVerticalPipeEnv, MultiPipeEnv):
    cfg: CableMultiPipeEnvCfg
