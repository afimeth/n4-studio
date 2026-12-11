# n4-studio

**Status: proof of concept.**

A tiny, dependency-free (Python stdlib only) command-line client that drives a headless
[ComfyUI](https://github.com/comfyanonymous/ComfyUI) server to generate images and short videos.

## What it demonstrates

- Building ComfyUI API graphs in code (no exported workflow JSON needed).
- Text-to-image with Z-Image-Turbo (8 steps).
- Text-to-video and image-to-video with Wan2.2-TI2V-5B (GGUF), including uploading a start frame.
- Sharing one GPU between ComfyUI and a separate local LLM daemon: before each job the client
  asks that daemon (`POST /unload {"model": "all"}`) to release VRAM, waiting while it is busy.
  If the daemon is not running, this step is skipped.

## How it works

1. Build the node graph for the chosen mode.
2. Optionally free the GPU via the model daemon.
3. `POST /prompt`, poll `/history/<id>` until done (or exit on an execution error).
4. Download every output via `/view` into the output directory and print the paths and elapsed time.

## Requirements

- Python 3.8+
- A running ComfyUI server with the ComfyUI-GGUF custom nodes and these models installed:
  `z_image_turbo_int8_convrot.safetensors`, `qwen_3_4b_fp8_mixed.safetensors`, `ae.safetensors`,
  `Wan2.2-TI2V-5B-Q8_0.gguf`, `umt5-xxl-encoder-Q5_K_M.gguf`, `Wan2.2_VAE.safetensors`.

## Configuration

Copy `.env.example` and export the values (all optional):

| Variable        | Default                  | Meaning                                  |
|-----------------|--------------------------|------------------------------------------|
| `N4_COMFY`      | `http://127.0.0.1:8188`  | ComfyUI base URL                         |
| `N4_MODELD`     | `http://127.0.0.1:8795`  | Model daemon asked to free the GPU       |
| `N4_STUDIO_OUT` | `~/Studio/out`           | Output directory                         |

## Usage

```sh
set -a; . ./.env.example; set +a     # or export the variables yourself
./n4studio.py image "a lighthouse at dusk, oil painting"
./n4studio.py image "a red fox" -W 768 -H 1024 --seed 42 -o fox.png
./n4studio.py video "waves rolling onto a beach" --frames 49
./n4studio.py video "the fox turns its head" --image fox.png -o fox.mp4
```

On an 8 GB consumer GPU, a 1024x1024 image took roughly 16-25 s and a 49-frame (2 s at 24 fps)
video roughly 3 minutes in testing. Low-RAM hosts may need ComfyUI flags such as
`--disable-pinned-memory --mmap-torch-files`.
