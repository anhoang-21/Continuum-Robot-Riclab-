"""Download the VLM(s) of the language pipeline into $HF_HOME/hub at the commit pinned in vlm.REVISIONS.

    run.bat download_models.py            :: 4b (default, ~8.3 GB)
    run.bat download_models.py 4b 2b      :: several
"""
import os
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "0"  # run.bat sets 1; must be changed before huggingface_hub is imported

from huggingface_hub import snapshot_download  # noqa: E402

from vlm import CACHE_DIR, MODELS, REVISIONS  # noqa: E402

PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model", "*.tiktoken"]

for name in sys.argv[1:] or ["4b"]:
    repo_id = MODELS.get(name, name)
    revision = REVISIONS.get(repo_id)
    t0 = time.time()
    path = snapshot_download(repo_id, revision=revision, cache_dir=CACHE_DIR, allow_patterns=PATTERNS)
    print(f"{repo_id} @ {revision or 'main'} -> {path} ({time.time() - t0:.0f} s)", flush=True)
