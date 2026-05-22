#!/bin/bash
# Start Gemma 4 E4B server (vision, fast) — all params baked in
set -euo pipefail
cd "$(dirname "$0")/.."

MMPROJ="models/mmproj-gemma4-E4B-F16.gguf" \
exec ./run.sh models/gemma-4-E4B-it-Q4_K_M.gguf
