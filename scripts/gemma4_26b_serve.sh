#!/bin/bash
# Start Gemma 4 26B server (vision) — all params baked in
set -euo pipefail
cd "$(dirname "$0")/.."

MMPROJ="models/mmproj-gemma4-26B-F16.gguf" \
exec ./run.sh models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf
