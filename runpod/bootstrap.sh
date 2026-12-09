#!/usr/bin/env bash
# Set up (or refresh) a RunPod pod for SuperMimic. Idempotent: safe to rerun on a
# network volume that already holds the checkouts, the uv cache and the data.
#
#   WS=/workspace bash runpod/bootstrap.sh
#
# Env (all optional except R2_* for sync): SUPERMIMIC_URL, SUPERMIMIC_REF,
# MJLAB_URL, MJLAB_REF, R2_ACCOUNT_ID, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET.
set -euo pipefail

WS=${WS:-/workspace}
SUPERMIMIC_URL=${SUPERMIMIC_URL:-https://github.com/bwscampus/supermimic.git}
SUPERMIMIC_REF=${SUPERMIMIC_REF:-main}
MJLAB_URL=${MJLAB_URL:-https://github.com/bwscampus/mjlab_research.git}
MJLAB_REF=${MJLAB_REF:-main}

export UV_CACHE_DIR=${UV_CACHE_DIR:-$WS/.cache/uv}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$WS/.cache/uv-python}
export UV_LINK_MODE=copy
export PATH="$HOME/.local/bin:$PATH"
mkdir -p "$WS" "$UV_CACHE_DIR"

checkout() {
  local url=$1 ref=$2 dir=$3
  if [ ! -d "$dir/.git" ]; then
    git clone "$url" "$dir"
  fi
  git -C "$dir" remote set-url origin "$url"
  git -C "$dir" fetch --quiet origin
  if git -C "$dir" rev-parse --verify --quiet "origin/$ref" >/dev/null; then
    git -C "$dir" checkout --quiet -B "$ref" "origin/$ref"
  else
    git -C "$dir" checkout --quiet --detach "$ref"
  fi
  echo "[bootstrap] $(basename "$dir") at $(git -C "$dir" rev-parse --short HEAD)"
}

for tool in git curl; do
  command -v $tool >/dev/null || { apt-get update -qq && apt-get install -y -qq git curl ca-certificates; break; }
done
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
command -v rclone >/dev/null || { command -v unzip >/dev/null || apt-get install -y -qq unzip; curl -fsSL https://rclone.org/install.sh | bash; }
# mujoco's renderer and warp need these on a bare CUDA image.
dpkg -s libgl1 libegl1 >/dev/null 2>&1 || { apt-get update -qq && apt-get install -y -qq libgl1 libegl1 libglib2.0-0; }

checkout "$SUPERMIMIC_URL" "$SUPERMIMIC_REF" "$WS/supermimic"
checkout "$MJLAB_URL" "$MJLAB_REF" "$WS/mjlab_research"

(cd "$WS/supermimic" && uv sync --locked)

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "[bootstrap] no GPU visible"
"$WS/supermimic/.venv/bin/python" -c "import torch; print('[bootstrap] torch', torch.__version__, 'cuda', torch.cuda.is_available())"

if [ -n "${R2_ACCESS_KEY_ID:-}" ]; then
  source "$WS/supermimic/runpod/r2env.sh"
  rclone lsd "r2:$R2_BUCKET" >/dev/null && echo "[bootstrap] R2 reachable: $R2_BUCKET"
fi
echo "[bootstrap] done"
