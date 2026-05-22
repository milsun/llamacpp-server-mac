#!/bin/bash
# Analyze video with Gemma 4 E4B (vision, ~3min for 100 frames)
# Usage: ./scripts/gemma4_e4b_analyze.sh <video.mp4> [--frames N] [--width W]
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${1:-}" ]; then
    echo "Usage: $0 <video.mp4> [--frames N] [--width W]"
    echo "  Default: 100 frames (5fps for 20s), 768px"
    exit 1
fi

exec python3 scripts/video_analyze_vision.py "$@" \
  --model gemma-4-E4B-it-Q4_K_M.gguf \
  --server http://localhost:8080 \
  --frames 100 --width 768 --max-tokens 2048
