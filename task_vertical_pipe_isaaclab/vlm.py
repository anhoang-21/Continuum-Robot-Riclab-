"""
==============================================================================
vlm.py - Language grounding with a local vision-language model (Qwen3-VL)
==============================================================================
The instruction ("go through the red pipe", "the pipe on the far left", ...) and the
overview camera image go to Qwen3-VL-2B-Instruct (or 4B; Apache-2.0, runs locally through
transformers, no API / tokens); it answers with a bounding box of the pipe it means.
The box is turned into a 3D pipe estimate with the overview depth image: the collar
pixels inside the box -> perception.PipeDetector (same circle fit as the tip camera).

  QwenGrounder         the model (GPU or CPU), ground(image, instruction) -> box
  parse_boxes()        JSON / number parsing of the answer (Qwen3-VL: 0-1000 coordinates)
  select_in_box()      box -> which of the located pipe mouths it points at
  locate_in_box()      box + RGB-D overview frame -> Detection of the pipe mouth inside it
  serve()              the model behind a small HTTP server (python vlm.py --serve), so a
                       simulation process can ask it without holding the model itself
  ground_http()        client of that server

Two grounding methods:
  "box"  the VLM draws a box around the pipe it means (Qwen3-VL grounding output); the box is
         matched with the pipe mouths located in the overview RGB-D image
  "som"  set-of-mark: the pipe mouths are located first (overview RGB-D, perception.detect_all),
         numbered in the image, and their measured geometry (left-to-right order, distance to the
         camera) is given in the prompt; the VLM answers with a number. Spatial relations are then
         read from the depth measurement instead of being guessed from one image, and the VLM only has
         to understand the instruction and see the colours (choose_som()).
==============================================================================
"""

from __future__ import annotations

import base64
import io
import json
import re
import os
import time

import numpy as np

MODELS = {"2b": "Qwen/Qwen3-VL-2B-Instruct", "4b": "Qwen/Qwen3-VL-4B-Instruct"}
MODEL_ID = MODELS["4b"]
# exact Hugging Face commits the results in the README were measured with (download: run.bat download_models.py);
# None = latest. A pinned commit also loads offline (run.bat sets HF_HUB_OFFLINE=1).
REVISIONS = {"Qwen/Qwen3-VL-4B-Instruct": "ebb281ec70b05090aa6165b016eac8ec08e71b17"}
# downloaded models live under $HF_HOME/hub (default C:/IsaacLab/hf_models, see README)
CACHE_DIR = os.path.join(os.environ.get("HF_HOME", "C:/IsaacLab/hf_models"), "hub")
PROMPTS = {
    "v1": ("You see several pipes standing on a table; each has a yellow rim at its top opening. "
           "Instruction: \"{instruction}\"\n"
           "Which pipe does the instruction refer to? Output the bounding box of that one pipe as JSON: "
           "[{{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"target pipe\"}}]"),
    "v2": ("The image shows three pipes on a table, seen from a camera in front of them; each pipe has a "
           "yellow rim at its top opening and a coloured body. Left and right mean left and right in this "
           "image. The pipe closest to the camera (the front pipe) is the one lowest in the image; the pipe "
           "farthest from the camera (at the back) is the one highest in the image.\n"
           "Instruction: \"{instruction}\"\n"
           "Output the bounding box of the one pipe the instruction refers to as JSON: "
           "[{{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"target pipe\"}}]"),
}
PROMPT = PROMPTS["v1"]


SOM_PROMPT = ("The image shows {n} pipes standing on a table. Each pipe has a yellow rim at its top opening and is "
              "marked with a white number in a black circle just above that rim. Measured with the depth camera: "
              "{facts}. Left and right mean left and right in this image.\n"
              "Instruction: \"{instruction}\"\n"
              "Which pipe does the instruction refer to? Answer with the number of that pipe only.")


def parse_boxes(text, width, height):
    """All [x1, y1, x2, y2] boxes in the answer, in pixels (Qwen3-VL gives 0-1000 relative coordinates)."""
    boxes = []
    for m in re.finditer(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
                         text):
        b = np.array([float(v) for v in m.groups()])
        if b.max() <= 1000.0:
            b = b / 1000.0 * np.array([width, height, width, height])
        x1, x2 = sorted((b[0], b[2]))
        y1, y2 = sorted((b[1], b[3]))
        boxes.append(np.array([x1, y1, x2, y2]))
    return boxes


class QwenGrounder:
    def __init__(self, model_id=MODEL_ID, device="cuda", dtype="bfloat16", prompt=PROMPT):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        t0 = time.time()
        self.device, self.prompt = device, prompt
        model_id = MODELS.get(model_id, model_id)
        self.model_id = model_id
        revision = REVISIONS.get(model_id)
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=CACHE_DIR, revision=revision)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype=getattr(torch, dtype),
                                                                     cache_dir=CACHE_DIR, revision=revision)
        self.model.to(device).eval()
        self.load_s = time.time() - t0

    def ask(self, image, prompt, max_new_tokens=16):
        """Free prompt about an image -> (answer text, seconds)."""
        import torch
        from PIL import Image

        t0 = time.time()
        messages = [{"role": "user", "content": [{"type": "image", "image": Image.fromarray(image)},
                                                 {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return text, time.time() - t0

    def ground(self, image, instruction, max_new_tokens=96):
        """image: (H, W, 3) uint8 RGB -> (box in pixels or None, raw answer, seconds)."""
        import torch
        from PIL import Image

        t0 = time.time()
        pil = Image.fromarray(image)
        messages = [{"role": "user", "content": [{"type": "image", "image": pil},
                                                 {"type": "text", "text": self.prompt.format(instruction=instruction)}]}]
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt").to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        boxes = parse_boxes(text, pil.width, pil.height)
        return (boxes[0] if boxes else None), text, time.time() - t0


def select_in_box(pipes, box, project):
    """
    The pipe the box points at, out of all pipes located in the image (perception.detect_all):
    the one whose mouth projects inside the box and nearest to its centre (else nearest to the centre).
    project: env-frame point (3,) -> pixel (2,). Returns (index or None).
    """
    if not pipes:
        return None
    c = np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0])
    pix = [project(np.array([d.pipe_xy[0], d.pipe_xy[1], d.z_top])) for d in pipes]
    inside = [k for k, p in enumerate(pix) if box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]]
    cand = inside or range(len(pipes))
    return min(cand, key=lambda k: np.linalg.norm(pix[k] - c))


ORDINALS = ("1st", "2nd", "3rd", "4th", "5th", "6th")


def mark_pipes(image, pix):
    """Numbered marks (1..n) just above every pipe mouth pixel; image (H, W, 3) uint8 RGB -> marked copy."""
    import cv2

    img = image.copy()
    h, w = img.shape[:2]
    r = max(12, int(0.028 * w))
    for k, (u, v) in enumerate(pix):
        cx = int(np.clip(u, r + 2, w - r - 3))
        cy = int(np.clip(v - 2.6 * r, r + 2, h - r - 3))
        cv2.circle(img, (cx, cy), r, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, (255, 255, 255), 2, cv2.LINE_AA)
        txt = str(k + 1)
        scale = r / 14.0
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(img, txt, (cx - tw // 2, cy + th // 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2,
                    cv2.LINE_AA)
    return img


def color_name(rgb):
    """Plain colour word for a mean RGB in [0, 1] (HSV bins; not tied to the simulation palette)."""
    import colorsys

    h, s, v = colorsys.rgb_to_hsv(*[float(c) for c in rgb])
    if v < 0.22 or (s < 0.3 and v < 0.5):          # rendered / lit black reads dark grey
        return "black"
    if s < 0.2:
        return "white" if v >= 0.6 else "grey"
    deg = h * 360.0
    for hi, name in ((15, "red"), (45, "orange"), (70, "yellow"), (165, "green"), (255, "blue"), (330, "purple"), (361, "red")):
        if deg < hi:
            return name
    return "red"


def tube_colors(rgb_u8, pipes, project, cam_pos, depth=None, cam_rot=None, radius=0.035,
                depths=(0.015, 0.025, 0.035, 0.045), half=3):
    """
    Colour word of every pipe body: median of small patches on the tube surface facing the camera.
    With the depth image (distance to the image plane) and cam_rot (camera -> env, ROS axes), patches
    hidden behind something nearer (e.g. the robot) are skipped; a pipe with no visible patch is "hidden".
    """
    h, w = rgb_u8.shape[:2]
    names = []
    for d in pipes:
        to_cam = np.asarray(cam_pos[:2]) - d.pipe_xy
        to_cam = to_cam / max(np.linalg.norm(to_cam), 1e-9)
        samples = []
        for dz in depths:
            p = np.array([*(d.pipe_xy + radius * to_cam), d.z_top - dz])
            u, v = project(p)
            u, v = int(round(u)), int(round(v))
            if not (half <= u < w - half and half <= v < h - half):
                continue
            if depth is not None and cam_rot is not None:
                expect = float((p - np.asarray(cam_pos)) @ np.asarray(cam_rot)[:, 2])
                if np.median(depth[v - half:v + half + 1, u - half:u + half + 1]) < expect - 0.015:
                    continue                                # something in front of the tube
            samples.append(rgb_u8[v - half:v + half + 1, u - half:u + half + 1].reshape(-1, 3))
        names.append(color_name(np.median(np.concatenate(samples), axis=0) / 255.0) if samples else "hidden")
    return names


def som_facts(pipes, pix, cam_pos, colors=None):
    """Measured geometry (and optionally the measured body colour) of the numbered pipes, as prompt text."""
    n = len(pipes)
    order = np.argsort(np.argsort([p[0] for p in pix]))          # rank from the left in the image
    dist = np.array([np.linalg.norm(np.array([d.pipe_xy[0], d.pipe_xy[1], d.z_top]) - np.asarray(cam_pos))
                     for d in pipes])
    near, far = int(np.argmin(dist)), int(np.argmax(dist))
    facts = []
    for k in range(n):
        side = "leftmost" if order[k] == 0 else ("rightmost" if order[k] == n - 1 else f"{ORDINALS[order[k]]} from the left")
        extra = " (closest to the camera: the front pipe)" if k == near else             (" (farthest from the camera: the pipe at the back)" if k == far else "")
        col = "" if colors is None else (", body partly hidden" if colors[k] == "hidden" else f", {colors[k]} body")
        facts.append(f"pipe {k + 1} is the {side}{col}, {dist[k]:.2f} m from the camera{extra}")
    return "; ".join(facts)


def parse_choice(text, n):
    """First pipe number 1..n in the answer -> index 0..n-1, or None."""
    for m in re.finditer(r"\d+", text or ""):
        k = int(m.group())
        if 1 <= k <= n:
            return k - 1
    return None


def choose_som(ask, rgb_u8, pipes, project, cam_pos, instruction, color_hints=False, depth=None, cam_rot=None):
    """
    Set-of-mark grounding. ask(image, prompt) -> (text, seconds) (QwenGrounder.ask or ask_http);
    pipes: perception detections in the overview image; project: env point (3,) -> pixel (2,).
    color_hints: also state the body colour measured in the image (tube_colors) for every pipe.
    Returns (index into pipes or None, answer text, seconds, marked image).
    """
    if not pipes:
        return None, "", 0.0, rgb_u8
    pix = [project(np.array([d.pipe_xy[0], d.pipe_xy[1], d.z_top])) for d in pipes]
    marked = mark_pipes(rgb_u8, pix)
    colors = tube_colors(rgb_u8, pipes, project, cam_pos, depth, cam_rot) if color_hints else None
    prompt = SOM_PROMPT.format(n=len(pipes), facts=som_facts(pipes, pix, cam_pos, colors), instruction=instruction)
    text, sec = ask(marked, prompt)
    return parse_choice(text, len(pipes)), text, sec, marked


def box_around(pix, half=45.0):
    """Display box around a mouth pixel (the som method has no box of its own)."""
    u, v = pix
    return np.array([u - half, v - half * 0.8, u + half, v + half * 1.6])


def locate_in_box(detector, rgb, depth, K, cam_pos, cam_rot, box, grow=0.15):
    """Pipe mouth inside the (slightly enlarged) box of the overview image -> perception.Detection."""
    h, w = depth.shape
    x1, y1, x2, y2 = box
    dx, dy = grow * (x2 - x1), grow * (y2 - y1)
    roi = np.zeros((h, w), dtype=bool)
    roi[max(int(y1 - dy), 0):min(int(y2 + dy) + 1, h), max(int(x1 - dx), 0):min(int(x2 + dx) + 1, w)] = True
    return detector.detect(rgb, np.where(roi, depth, 0.0), K, cam_pos, cam_rot)


# ---------------------------------------------------------------------------
# HTTP server / client (the simulation and the model run in separate processes)
# ---------------------------------------------------------------------------
def _encode(image):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def ask_http(image, prompt, url="http://127.0.0.1:8765/ground", timeout=300):
    """Client of the server's /ask endpoint (free prompt -> text)."""
    import urllib.request

    url = url.rsplit("/", 1)[0] + "/ask"
    body = json.dumps({"image": _encode(image), "prompt": prompt}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ans = json.loads(r.read())
    return ans["text"], ans["seconds"]


def ground_http(image, instruction, url="http://127.0.0.1:8765/ground", timeout=300):
    import urllib.request

    body = json.dumps({"image": _encode(image), "instruction": instruction}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ans = json.loads(r.read())
    box = np.array(ans["box"]) if ans["box"] is not None else None
    return box, ans["text"], ans["seconds"]


def serve(port=8765, device="cuda", model=MODEL_ID):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from PIL import Image

    grounder = QwenGrounder(model, device=device)
    print(f"{grounder.model_id} on {device}, loaded in {grounder.load_s:.1f} s; http://127.0.0.1:{port}/ground", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            image = np.array(Image.open(io.BytesIO(base64.b64decode(req["image"]))).convert("RGB"))
            if self.path.endswith("/ask"):
                text, sec = grounder.ask(image, req["prompt"])
                print(f"[{sec:4.1f} s] ask -> {text.strip()!r}", flush=True)
                data = json.dumps({"text": text, "seconds": sec}).encode()
            else:
                box, text, sec = grounder.ground(image, req["instruction"])
                print(f"[{sec:4.1f} s] {req['instruction']!r} -> {text.strip()!r}", flush=True)
                data = json.dumps({"box": None if box is None else box.tolist(), "text": text, "seconds": sec}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Local VLM grounding server (Qwen3-VL)")
    p.add_argument("--serve", action="store_true")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--device", default="cuda")
    p.add_argument("--model", default="4b", help="4b (default) | 2b | a Hugging Face id")
    a = p.parse_args()
    if a.serve:
        serve(a.port, a.device, a.model)
