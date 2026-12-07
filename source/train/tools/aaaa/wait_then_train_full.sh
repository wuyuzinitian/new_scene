#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
PIPELINE_PIDFILE="$PROJECT_ROOT/data/google_drive_download/scripts/full_pipeline/full_pipeline.pid"
TRAIN_DIR="$PROJECT_ROOT/train/tools/aaaa"
TRAIN_FILE="$TRAIN_DIR/train.py"
DATASET_DIR="$PROJECT_ROOT/data/h5_dataset_change_full/train"
TRAIN_LOG="$TRAIN_DIR/train_full_$(date +%Y%m%d_%H%M%S).log"
STATUS_FILE="$TRAIN_DIR/auto_train_full.status"
EXPECTED_H5="${EXPECTED_H5:-1500}"

log_status() { echo "$(date '+%F %T') $*" | tee -a "$STATUS_FILE"; }

: > "$STATUS_FILE"
log_status "auto train watcher started"

if [ -f "$PIPELINE_PIDFILE" ]; then
  PIPELINE_PID=$(cat "$PIPELINE_PIDFILE")
  log_status "waiting pipeline pid=$PIPELINE_PID"
  while kill -0 "$PIPELINE_PID" 2>/dev/null; do
    H5_COUNT=$(find "$DATASET_DIR" -name '*.h5' 2>/dev/null | wc -l)
    log_status "pipeline running, h5_count=$H5_COUNT"
    sleep 600
  done
  log_status "pipeline pid finished"
else
  log_status "pipeline pidfile not found, continue with dataset checks"
fi

while true; do
  H5_COUNT=$(find "$DATASET_DIR" -name '*.h5' 2>/dev/null | wc -l)
  log_status "checking generated h5_count=$H5_COUNT expected=$EXPECTED_H5"
  if [ "$H5_COUNT" -ge "$EXPECTED_H5" ]; then
    break
  fi
  log_status "not enough H5 yet; wait 10 minutes"
  sleep 600
  if [ -f "$PIPELINE_PIDFILE" ]; then
    PIPELINE_PID=$(cat "$PIPELINE_PIDFILE")
    if ! kill -0 "$PIPELINE_PID" 2>/dev/null; then
      H5_COUNT=$(find "$DATASET_DIR" -name '*.h5' 2>/dev/null | wc -l)
      if [ "$H5_COUNT" -lt "$EXPECTED_H5" ]; then
        log_status "pipeline stopped but H5 incomplete; not starting train"
        exit 1
      fi
    fi
  fi
done

python3 - <<PY
from pathlib import Path
p = Path('$TRAIN_FILE')
s = p.read_text()
lines = []
changed = False
for line in s.splitlines():
    if line.startswith('DATASET_DIR = '):
        lines.append("DATASET_DIR = '$DATASET_DIR'")
        changed = True
    else:
        lines.append(line)
if not changed:
    raise SystemExit('DATASET_DIR line not found')
p.write_text('\n'.join(lines) + '\n')
PY

CONDA_SH="${CONDA_SH:-$HOME/anaconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-diffusion_suction}"
source "$CONDA_SH"
conda activate "$CONDA_ENV"
export PYTHONNOUSERSITE=1
export OPENCV_IO_ENABLE_OPENEXR=1
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}"
cd "$TRAIN_DIR"
log_status "starting training, log=$TRAIN_LOG"
python train.py > "$TRAIN_LOG" 2>&1
log_status "training finished exit=$?"
