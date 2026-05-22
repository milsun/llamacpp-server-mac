# AGENTS.md — llama.cpp server on Apple M4

## Hardware

- Apple M4 (10-core: 4P + 6E), 32GB RAM, Metal GPU
- macOS arm64

## Repository layout

```
run.sh              # convenience launcher (the entrypoint)
models/             # GGUF model files
llama.cpp/          # upstream repo (git clone)
llama.cpp/build/    # CMake build output (Release, Metal + BLAS + ARM opts)
scripts/            # video analysis pipeline and utilities
```

## Build

Built once with Metal GPU acceleration. If `build/bin/llama-server` is missing or stale:

```bash
cd llama.cpp && cmake -B build \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DGGML_NATIVE=ON \
  -DCMAKE_BUILD_TYPE=Release && \
cmake --build build --config Release -j8
```

`-DGGML_NATIVE=ON` enables ARM dotprod, i8mm, and SME at compile time. Do not omit on M4.

## Running the server

```bash
./run.sh models/<model>.gguf
```

Defaults are tuned for this machine (override via env vars):

| Env var | Default | Notes |
|---|---|---|
| `HOST` | `0.0.0.0` | |
| `PORT` | `8080` | |
| `N_GPU_LAYERS` | `99` | Offload all layers to Metal |
| `THREADS` | `4` | Matches M4 P-cores; more threads = slower on M4 |
| `CTX_SIZE` | `65536` | Full 64K context for video frames |
| `BATCH_SIZE` | `2048` | Sweet spot for prompt eval |
| `UBATCH_SIZE` | `512` | Physical batch; higher doesn't help on Metal |
| `FLASH_ATTN` | `1` | |
| `KV_CACHE_TYPE` | `q8_0` | Saves VRAM vs f16 |

## API

llama-server exposes an **OpenAI-compatible API** at `http://localhost:8080/v1/`.

Key endpoints:
- `POST /v1/chat/completions` — chat
- `POST /v1/completions` — text completion
- `GET /v1/models` — list loaded models
- `POST /v1/embeddings` — embeddings

## Models

| Model | Type | Size | mmproj | Notes |
|---|---|---|---|---|
| `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` | **Vision + Text** | 16GB | `mmproj-gemma4-26B-F16.gguf` (1.1GB) | MoE (3.8B active), 256K ctx |
| `Qwen3.5-9B-UD-Q8_K_XL.gguf` | Text-only | 12GB | none | Dense, fast loading |

Download: `curl -L -C - -o models/<name>.gguf "https://huggingface.co/<user>/<repo>/resolve/main/<file>.gguf"`

## Video analysis

Two modes available:

### A. Metadata-only (works with both models)

Extracts scene cuts, frame types, bitrate, resolution — sends as text.

```bash
./run.sh models/Qwen3.5-9B-UD-Q8_K_XL.gguf                    # Terminal 1
python3 scripts/video_analyze.py <video.mp4> --model Qwen3.5-9B-UD-Q8_K_XL.gguf  # Terminal 2
```

### B. Vision (Gemma 4 only — sends actual frames)

Gemma 4 26B is multimodal (Image-Text-to-Text). Requires the mmproj file.

```bash
# Terminal 1 — start with vision projector
CTX_SIZE=8192 MMPROJ=models/mmproj-gemma4-26B-F16.gguf \
  ./run.sh models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf

# Terminal 2 — send frames
python3 scripts/video_analyze_vision.py <video.mp4> \
  --model gemma-4-26B-A4B-it-UD-Q4_K_M.gguf \
  --width 768 --frames 10 --max-tokens 2048
```

Options: `--frames N` (default 6), `--max-tokens 2048`, `--raw` (JSON output).

Gemma 4 supports up to **60 frames** (1 fps for 60s video). At 4K resolution, frames
are downscaled to max 1024px wide to keep payloads manageable.

## Updating llama.cpp

```bash
cd llama.cpp && git pull && cmake --build build --config Release -j8
```
