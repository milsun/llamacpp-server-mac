#!/bin/bash
# Start Qwen3.5 9B server (text-only) — all params baked in
set -euo pipefail
cd "$(dirname "$0")/.."

exec ./run.sh models/Qwen3.5-9B-UD-Q8_K_XL.gguf
