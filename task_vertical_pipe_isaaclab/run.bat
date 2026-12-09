@echo off
rem Run a script of this task with the Isaac Sim 6.2 / Isaac Lab 3.0 Python of this machine.
rem   run.bat train_vertical_pipe.py --fast
rem   run.bat play_vertical_pipe.py --checkpoint models\ppo_vpipe\best_model.pt
set OMNI_KIT_ACCEPT_EULA=YES
rem Use the cached Hugging Face models only (no HEAD requests: HF 429 rate limits made the VLM load take minutes).
rem To download a new model, first run: set HF_HUB_OFFLINE=0
if not defined HF_HUB_OFFLINE set HF_HUB_OFFLINE=1
set ISAAC_PY=C:\IsaacLab\env_isaaclab\Scripts\python.exe
cd /d %~dp0
"%ISAAC_PY%" %*
