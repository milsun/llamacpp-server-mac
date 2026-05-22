#!/bin/bash
# llama.cpp server runner — optimized for Apple M4 (10-core, 32GB RAM, Metal GPU)
# Usage: ./run.sh <model.gguf> [extra_args...]

set -euo pipefail

LLAMA_DIR="$(cd "$(dirname "$0")/llama.cpp" && pwd)"
SERVER="$LLAMA_DIR/build/bin/llama-server"

if [ ! -x "$SERVER" ]; then
    echo "Error: llama-server not found. Build it first with: cd llama.cpp && cmake -B build -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build --config Release -j8"
    exit 1
fi

MODEL="${1:-}"
if [ -z "$MODEL" ]; then
    echo "Usage: $0 <model.gguf> [extra_args...]"
    echo ""
    echo "Examples:"
    echo "  $0 models/Qwen3.5-9B-UD-Q8_K_XL.gguf"
    echo "  CTX_SIZE=4096 MMPROJ=models/mmproj-gemma4-26B-F16.gguf \\"
    echo "    $0 models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"
    echo ""
    echo "Video analysis (requires running server):"
    echo "  # Metadata only (both models)"
    echo "  python3 scripts/video_analyze.py <video.mp4> --model <name>"
    echo ""
    echo "  # Vision with frame extraction (Gemma 4 only)"
    echo "  python3 scripts/video_analyze_vision.py <video.mp4> --frames 10"
    echo ""
    echo "Environment variables (with defaults):"
    echo "  HOST=${HOST:-0.0.0.0}"
    echo "  PORT=${PORT:-8080}"
    echo "  N_GPU_LAYERS=${N_GPU_LAYERS:-99}"
    echo "  THREADS=${THREADS:-4}"
    echo "  CTX_SIZE=${CTX_SIZE:-65536}"
    echo "  BATCH_SIZE=${BATCH_SIZE:-2048}"
    echo "  UBATCH_SIZE=${UBATCH_SIZE:-512}"
    echo "  FLASH_ATTN=${FLASH_ATTN:-1}"
    echo "  KV_CACHE_TYPE=${KV_CACHE_TYPE:-q8_0}"
    exit 1
fi

if [ ! -f "$MODEL" ]; then
    echo "Error: model not found: $MODEL"
    exit 1
fi

# Sensible defaults for Apple M4 with 32GB
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
N_GPU_LAYERS="${N_GPU_LAYERS:-99}"
THREADS="${THREADS:-4}"
CTX_SIZE="${CTX_SIZE:-32768}"
BATCH_SIZE="${BATCH_SIZE:-2048}"
UBATCH_SIZE="${UBATCH_SIZE:-512}"
FLASH_ATTN="${FLASH_ATTN:-1}"
KV_CACHE_TYPE="${KV_CACHE_TYPE:-q8_0}"
MMPROJ="${MMPROJ:-}"
shift || true  # consume model arg from $@

exec "$SERVER" \
    -m "$MODEL" \
    --host "$HOST" \
    --port "$PORT" \
    -ngl "$N_GPU_LAYERS" \
    -t "$THREADS" \
    -c "$CTX_SIZE" \
    -b "$BATCH_SIZE" \
    -ub "$UBATCH_SIZE" \
    -fa "$FLASH_ATTN" \
    -ctk "$KV_CACHE_TYPE" \
    -ctv "$KV_CACHE_TYPE" \
    ${MMPROJ:+-mm "$MMPROJ"} \
    "$@"
