#!/usr/bin/env python3
"""n4-studio: headless ComfyUI client (proof of concept). stdlib only.

  n4studio.py image "prompt" [-W 1024 -H 1024 --seed N --steps 8 -o out.png]
  n4studio.py video "prompt" [--image start.png] [-W 704 -H 704 --frames 49 --steps 20 -o out.mp4]

image = Z-Image-Turbo (8 steps). video = Wan2.2-TI2V-5B GGUF (text or image to video).
Env: N4_COMFY (default http://127.0.0.1:8188), N4_MODELD (default http://127.0.0.1:8795),
N4_STUDIO_OUT (default ~/Studio/out). Prints the output path(s)."""
import argparse, json, os, random, shutil, sys, time, urllib.parse, urllib.request, uuid

URL = os.environ.get("N4_COMFY", "http://127.0.0.1:8188")
OUT = os.path.expanduser(os.environ.get("N4_STUDIO_OUT", "~/Studio/out"))


def post(path, obj):
    r = urllib.request.Request(URL + path, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=60))


def get(path):
    return json.load(urllib.request.urlopen(URL + path, timeout=60))


def upload(path):
    """multipart upload to /upload/image, returns the stored name"""
    b = uuid.uuid4().hex
    data = open(path, "rb").read()
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{os.path.basename(path)}\"\r\n"
            f"Content-Type: application/octet-stream\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    r = urllib.request.Request(URL + "/upload/image", body, {"Content-Type": f"multipart/form-data; boundary={b}"})
    return json.load(urllib.request.urlopen(r, timeout=120))["name"]


def image_graph(a):
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_int8_convrot.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b_fp8_mixed.safetensors", "type": "lumina2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": a.prompt, "clip": ["2", 0]}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "6": {"class_type": "EmptySD3LatentImage", "inputs": {"width": a.W, "height": a.H, "batch_size": 1}},
        "7": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["7", 0], "seed": a.seed, "steps": a.steps or 8, "cfg": 1,
              "sampler_name": "res_multistep", "scheduler": "simple", "positive": ["4", 0], "negative": ["5", 0],
              "latent_image": ["6", 0], "denoise": 1}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "n4studio/img"}},
    }


def video_graph(a, start=None):
    g = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "Wan2.2-TI2V-5B-Q8_0.gguf"}},
        "2": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": "umt5-xxl-encoder-Q5_K_M.gguf", "type": "wan"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "Wan2.2_VAE.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": a.prompt, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": a.negative, "clip": ["2", 0]}},
        "6": {"class_type": "Wan22ImageToVideoLatent", "inputs": {"vae": ["3", 0], "width": a.W, "height": a.H,
              "length": a.frames, "batch_size": 1}},
        "7": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 8}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["7", 0], "seed": a.seed, "steps": a.steps or 20, "cfg": 5,
              "sampler_name": "uni_pc", "scheduler": "simple", "positive": ["4", 0], "negative": ["5", 0],
              "latent_image": ["6", 0], "denoise": 1}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "CreateVideo", "inputs": {"images": ["9", 0], "fps": 24}},
        "11": {"class_type": "SaveVideo", "inputs": {"video": ["10", 0], "filename_prefix": "n4studio/vid",
               "format": "mp4", "codec": "h264"}},
    }
    if start:
        g["12"] = {"class_type": "LoadImage", "inputs": {"image": start}}
        g["6"]["inputs"]["start_image"] = ["12", 0]
    return g


MODELD = os.environ.get("N4_MODELD", "http://127.0.0.1:8795")


def claim_gpu(timeout=120):
    """Ask n4-modeld to unload its models so ComfyUI gets the VRAM; wait while one is busy."""
    end = time.time() + timeout
    while True:
        try:
            r = urllib.request.Request(MODELD + "/unload", json.dumps({"model": "all"}).encode(),
                                       {"Content-Type": "application/json"})
            busy = json.load(urllib.request.urlopen(r, timeout=60)).get("busy", [])
        except OSError:
            return                                  # modeld not running: nothing to free
        if not busy or time.time() > end:
            return
        print(f"waiting for n4-modeld: {busy} busy", file=sys.stderr)
        time.sleep(3)


def run(graph, out):
    claim_gpu()
    cid = uuid.uuid4().hex
    pid = post("/prompt", {"prompt": graph, "client_id": cid})["prompt_id"]
    t0 = time.time()
    while True:
        h = get(f"/history/{pid}")
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                msgs = [m for m in st.get("messages", []) if m[0] == "execution_error"]
                sys.exit(f"comfy error: {json.dumps(msgs)[:800]}")
            if st.get("completed"):
                break
        time.sleep(1)
    paths = []
    for node in h[pid]["outputs"].values():
        for key in ("images", "videos", "gifs"):
            for f in node.get(key, []):
                q = urllib.parse.urlencode({"filename": f["filename"], "subfolder": f.get("subfolder", ""), "type": f.get("type", "output")})
                os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
                dst = out if not paths else f"{os.path.splitext(out)[0]}_{len(paths)}{os.path.splitext(out)[1]}"
                with urllib.request.urlopen(f"{URL}/view?{q}", timeout=300) as r, open(dst, "wb") as w:
                    shutil.copyfileobj(r, w)
                paths.append(dst)
    print(f"{time.time() - t0:.1f}s", *paths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["image", "video"])
    ap.add_argument("prompt")
    ap.add_argument("-W", type=int)
    ap.add_argument("-H", type=int)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--frames", type=int, default=49)
    ap.add_argument("--image")
    ap.add_argument("--negative", default="blurry, low quality, distorted, watermark, text artifacts, static")
    ap.add_argument("-o")
    a = ap.parse_args()
    a.seed = a.seed if a.seed is not None else random.randrange(2**31)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if a.mode == "image":
        a.W, a.H = a.W or 1024, a.H or 1024
        run(image_graph(a), a.o or f"{OUT}/img-{stamp}.png")
    else:
        a.W, a.H = a.W or 704, a.H or 704
        start = upload(a.image) if a.image else None
        run(video_graph(a, start), a.o or f"{OUT}/vid-{stamp}.mp4")


if __name__ == "__main__":
    main()
