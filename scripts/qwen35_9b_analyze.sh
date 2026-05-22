#!/bin/bash
# Analyze video with Qwen3.5 9B (text/metadata only)
# Usage: ./scripts/qwen35_9b_analyze.sh <video.mp4>
set -euo pipefail
cd "$(dirname "$0")/.."

if [ -z "${1:-}" ]; then
    echo "Usage: $0 <video.mp4> [--max-tokens N]"
    exit 1
fi

exec python3 scripts/video_analyze.py "$@" \
  --model Qwen3.5-9B-UD-Q8_K_XL.gguf \
  --server http://localhost:8080 \
  --max-tokens 2048
