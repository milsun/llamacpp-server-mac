#!/bin/bash
# setup.sh — one-shot llama.cpp server setup for Apple Silicon
# Usage: ./setup.sh

set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

log()  { echo -e "${GREEN}[ OK ]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $*"; }
err()  { echo -e "${RED}[ERR ]${NC} $*"; }
info() { echo -e "${CYAN}[INFO]${NC} $*"; }

echo ""
echo "  llama.cpp server setup for Apple Silicon"
echo "  ========================================="
echo ""

# ─── 1. Check platform ──────────────────────────────────────────────
ARCH="$(uname -m)"
OS="$(uname -s)"
if [ "$OS" != "Darwin" ] || [ "$ARCH" != "arm64" ]; then
    err "This script is for Apple Silicon (arm64) macOS only."
    err "Detected: $OS / $ARCH"
    exit 1
fi

RAM_GB=$(($(sysctl -n hw.memsize) / 1073741824))
log "macOS arm64 — $(sysctl -n machdep.cpu.brand_string) — ${RAM_GB}GB RAM"

# ─── 2. Install Homebrew (if missing) ───────────────────────────────
if ! command -v brew &>/dev/null; then
    warn "Homebrew not found. Installing..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

    if [ -f "/opt/homebrew/bin/brew" ]; then
        eval "$(/opt/homebrew/bin/brew shellenv)"
    fi
else
    log "Homebrew found: $(brew --version | head -1)"
fi

# ─── 3. Install build deps ──────────────────────────────────────────
BREW_PKGS=(cmake git curl)
MISSING=()
for pkg in "${BREW_PKGS[@]}"; do
    if ! command -v "$pkg" &>/dev/null; then
        MISSING+=("$pkg")
    fi
done
if [ ${#MISSING[@]} -gt 0 ]; then
    warn "Installing missing: ${MISSING[*]}"
    brew install "${MISSING[@]}"
else
    log "Build deps already installed (cmake, git, curl)"
fi

# ─── 4. Clone / update llama.cpp ────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
LLAMA_DIR="$SCRIPT_DIR/llama.cpp"

if [ -d "$LLAMA_DIR/.git" ]; then
    log "llama.cpp repo exists — pulling latest..."
    git -C "$LLAMA_DIR" pull --ff-only
else
    log "Cloning llama.cpp..."
    git clone https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi

# ─── 5. Build with Metal ────────────────────────────────────────────
log "Configuring CMake (Metal + ARM optimizations)..."
cmake -B "$LLAMA_DIR/build" -S "$LLAMA_DIR" \
    -DGGML_METAL=ON \
    -DGGML_METAL_EMBED_LIBRARY=ON \
    -DGGML_NATIVE=ON \
    -DCMAKE_BUILD_TYPE=Release

log "Building (this takes a few minutes)..."
cmake --build "$LLAMA_DIR/build" --config Release -j"$(sysctl -n hw.perflevel0.logicalcpu)"

log "Build complete: $LLAMA_DIR/build/bin/llama-server"

# ─── 6. Create models directory ─────────────────────────────────────
mkdir -p "$SCRIPT_DIR/models"
log "Models directory: $SCRIPT_DIR/models/"

# ─── 7. Create run.sh launcher ──────────────────────────────────────
cat > "$SCRIPT_DIR/run.sh" << 'RUNSH'
#!/bin/bash
# llama.cpp server runner — optimized for Apple Silicon
# Usage: ./run.sh <model.gguf> [extra_args...]

set -euo pipefail

LLAMA_DIR="$(cd "$(dirname "$0")/llama.cpp" && pwd)"
SERVER="$LLAMA_DIR/build/bin/llama-server"

if [ ! -x "$SERVER" ]; then
    echo "Error: llama-server not found. Run ./setup.sh first."
    exit 1
fi

MODEL="${1:-}"
if [ -z "$MODEL" ]; then
    echo "Usage: $0 <model.gguf> [extra_args...]"
    echo "Examples:"
    echo "  $0 models/my-model.gguf"
    echo "  MMPROJ=models/mmproj.gguf $0 models/vision-model.gguf"
    echo ""
    echo "Env overrides (defaults for Apple Silicon):"
    echo "  PORT=${PORT:-8080}"
    echo "  CTX_SIZE=${CTX_SIZE:-32768}"
    echo "  N_GPU_LAYERS=${N_GPU_LAYERS:-99}"
    echo "  THREADS=${THREADS:-4}"
    echo "  FLASH_ATTN=${FLASH_ATTN:-1}"
    echo "  KV_CACHE_TYPE=${KV_CACHE_TYPE:-q8_0}"
    exit 1
fi

if [ ! -f "$MODEL" ]; then
    echo "Error: model not found: $MODEL"
    exit 1
fi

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
shift || true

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
RUNSH

chmod +x "$SCRIPT_DIR/run.sh"
log "Created run.sh"

# ─── 8. Download Gemma 4 E4B model (default) ─────────────────────────
GFX_HF_REPO="ggml-org/gemma-4-E4B-it-GGUF"
GFX_HF_BASE="https://huggingface.co/$GFX_HF_REPO/resolve/main"
GFX_MODEL="gemma-4-E4B-it-Q4_K_M.gguf"
GFX_MMPROJ="mmproj-gemma-4-E4B-it-bf16.gguf"
GFX_MODEL_PATH="$SCRIPT_DIR/models/$GFX_MODEL"
GFX_MMPROJ_PATH="$SCRIPT_DIR/models/$GFX_MMPROJ"

download_with_resume() {
    local url="$1"
    local dest="$2"
    local label="$3"
    if [ -f "$dest" ]; then
        local size
        size=$(stat -f%z "$dest" 2>/dev/null || echo 0)
        log "$label already exists (${size} bytes) — resuming if incomplete..."
    else
        info "Downloading $label..."
    fi
    curl -L -C - --progress-bar -o "$dest" "$url"
    log "$label downloaded to $dest"
}

download_with_resume "$GFX_HF_BASE/$GFX_MODEL" "$GFX_MODEL_PATH" "Gemma 4 E4B model (~5GB)"
download_with_resume "$GFX_HF_BASE/$GFX_MMPROJ" "$GFX_MMPROJ_PATH" "Gemma 4 E4B vision projector (~1GB)"

# ─── 9. Start the server ────────────────────────────────────────────
log "Starting llama-server with 32K context + vision..."
MMPROJ="$GFX_MMPROJ_PATH" nohup "$SCRIPT_DIR/run.sh" "$GFX_MODEL_PATH" \
    > "$SCRIPT_DIR/server.log" 2>&1 &
SERVER_PID=$!
info "Server PID: $SERVER_PID"

log "Waiting for server to be ready..."
for i in $(seq 1 30); do
    if curl -s http://localhost:8080/health 2>/dev/null | grep -q '"status":"ok"'; then
        log "Server is live!"
        break
    fi
    if [ $i -eq 30 ]; then
        warn "Server may still be loading — check server.log"
    fi
    sleep 2
done

# ─── 10. Print summary ───────────────────────────────────────────────
echo ""
echo "  ┌─────────────────────────────────────────────────────────────┐"
echo "  │                     SETUP COMPLETE                          │"
echo "  └─────────────────────────────────────────────────────────────┘"
echo ""
echo "  Server is running with Gemma 4 E4B (32K context + vision):"
echo ""
echo "    PID:      $SERVER_PID"
echo "    Log:      server.log"
echo "    Stop:     kill $SERVER_PID"
echo ""
echo "  Quick test:"
echo "    curl http://localhost:8080/v1/models"
echo ""
info "  API available at http://localhost:8080/v1/"
echo ""
