#!/usr/bin/env bash
# Milestone 0 on one GPU pod: upstream train.py on Unitree's LAFAN1 retarget.
#
#   bash runpod/m0.sh test     # upstream pytest
#   bash runpod/m0.sh prep     # LAFAN1 -> /workspace/data/lafan1 (+ the one-clip smoke set), pushed to R2
#   bash runpod/m0.sh smoke    # stock train.py on run1_subject5, 15 min
#   bash runpod/m0.sh full     # all 40 clips with the paper's deployable actor, 2 h
#   bash runpod/m0.sh all      # the four in order, then terminate the pod
#
# Every run lives in /workspace/runs/<name>/ (train.py's logs/ and the offline
# wandb/ dir, plus train.log) and is pushed to r2:$R2_BUCKET/supermimic/runs/<name>/
# every SYNC_EVERY_S and once more at the end, whatever the exit.
set -uo pipefail

WS=${WS:-/workspace}
SM=$WS/supermimic
DATA=$WS/data
TASK=SuperMimic-GenCoord-G1
SMOKE_S=${SMOKE_S:-900}
FULL_S=${FULL_S:-7200}
SYNC_EVERY_S=${SYNC_EVERY_S:-600}
export WANDB_MODE=${WANDB_MODE:-offline}
export UV_CACHE_DIR=${UV_CACHE_DIR:-$WS/.cache/uv}
export UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$WS/.cache/uv-python}
export PATH="$HOME/.local/bin:$PATH"
SYNC="$SM/runpod/sync.sh"
have_r2() { [ -n "${R2_ACCESS_KEY_ID:-}" ]; }

train() {  # name seconds train.py-args...
  local name=$1 secs=$2; shift 2
  local dir=$WS/runs/$name
  mkdir -p "$dir"
  (cd "$SM" && git rev-parse HEAD) > "$dir/supermimic.sha"
  (cd "$WS/mjlab_research" && git rev-parse HEAD) > "$dir/mjlab_research.sha"
  nvidia-smi > "$dir/nvidia-smi.txt" 2>&1 || true
  echo "uv run src/supermimic/scripts/train.py $TASK $*" > "$dir/command.txt"
  local syncer=""
  if have_r2; then
    ( while sleep "$SYNC_EVERY_S"; do "$SYNC" push "$dir" "supermimic/runs/$name" >/dev/null 2>&1; done ) &
    syncer=$!
  fi
  date -u +%FT%TZ > "$dir/started"
  # SIGINT at the limit: train.py has saved a checkpoint every save_interval iterations.
  (cd "$dir" && timeout --signal=INT --kill-after=120 "$secs" \
    uv run --project "$SM" python "$SM/src/supermimic/scripts/train.py" "$TASK" "$@") \
    > "$dir/train.log" 2>&1
  local rc=$?
  date -u +%FT%TZ > "$dir/finished"
  echo "$rc" > "$dir/exit_code"
  uv run --project "$SM" python "$SM/runpod/curve.py" "$dir" > "$dir/curve.txt" 2>&1 || true
  [ -n "$syncer" ] && kill "$syncer" 2>/dev/null
  if have_r2; then "$SYNC" push "$dir" "supermimic/runs/$name"; fi
  echo "[m0] $name exit $rc (124 = stopped at the time limit)"; tail -3 "$dir/curve.txt"
  [ "$rc" -eq 0 ] || [ "$rc" -eq 124 ]
}

stamp=$(date -u +%Y%m%d-%H%M)
case "${1:?test|prep|smoke|full|all}" in
  test) (cd "$SM" && uv run pytest -q) ;;
  prep)
    (cd "$SM" && uv run python runpod/prep_lafan.py --out "$DATA/lafan1") || exit 1
    (cd "$SM" && uv run python runpod/prep_lafan.py --out "$DATA/lafan1_run1_subject5" --clips run1_subject5) || exit 1
    if have_r2; then
      "$SYNC" push "$DATA/lafan1" supermimic/data/lafan1 && "$SYNC" push "$DATA/lafan1_run1_subject5" supermimic/data/lafan1_run1_subject5
    fi
    ;;
  smoke)
    # Stock train.py: upstream's defaults and upstream's default clip, read from disk
    # instead of the authors' wandb registry.
    train "m0-smoke-$stamp" "$SMOKE_S" --motion-file "$DATA/lafan1_run1_subject5/packed" ;;
  full)
    # The paper's deployable actor (proprioception + 10-step history, Table A.1 / App. A)
    # and its iteration budget (Table A.5); everything else as released.
    train "m0-full-$stamp" "$FULL_S" --motion-file "$DATA/lafan1/packed" \
      --runner.actor-obs proprio --runner.history-length 10 --runner.max-iterations 320000 ;;
  all)
    bash "$0" test && bash "$0" prep && bash "$0" smoke && bash "$0" full
    rc=$?
    if [ -n "${RUNPOD_API_KEY:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
      echo "[m0] terminating pod $RUNPOD_POD_ID"
      curl -fsS -X POST -H "Authorization: Bearer $RUNPOD_API_KEY" -H 'Content-Type: application/json' \
        -d '{"action":"terminate"}' "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action"
    fi
    exit $rc ;;
  *) echo "usage: $0 test|prep|smoke|full|all" >&2; exit 2 ;;
esac
