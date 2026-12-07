#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ -n "${P1_ENV_FILE:-}" ]]; then
    # The operator controls this optional local Bash environment file.
    source "$P1_ENV_FILE"
fi
mode="${1:---headless}"
seed="${2:-42}"
case "$mode" in
    --headless) display_args=(--headless) ;;
    --gui) display_args=() ;;
    --check) ;;
    *) printf 'Usage: %s --check | [--headless|--gui] [seed] [new-output-dir]\n' "$0" >&2; exit 2 ;;
esac
[[ "$seed" =~ ^[0-9]+$ ]] || { printf 'Invalid seed: %s\n' "$seed" >&2; exit 2; }
for name in P1_ISAAC_PYTHON P1_GRASPGEN_PYTHON P1_DYNAMICS_PYTHON SAM3_PYTHON; do
    executable="${!name:-}"
    if [[ "$executable" != /* || ! -x "$executable" ]]; then
        printf 'Set %s to the absolute path of its Python interpreter.\n' "$name" >&2
        exit 2
    fi
    export "$name"
done
export P1_GRASPGEN_REPO="$root/third_party/GraspGen"
export SAM3_WORKER_SCRIPT="$root/sam3/worker/sam3_trt_worker.py"
export SAM3_TRT_ENGINE="$(realpath -e -- "${SAM3_TRT_ENGINE:-$root/sam3/sam3_fp16_scores.plan}")"
test -r "$(dirname -- "$SAM3_TRT_ENGINE")/manifest.json"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1
export P1_ARM_ACCELERATION_RAD_S2=30 GRASP_PERCEPTION_BACKEND=graspgen
cd -- "$root/source"
export PYTHONPATH="$PWD"

if [[ "$mode" == --check ]]; then
    "$P1_ISAAC_PYTHON" -c 'from importlib.metadata import version; from isaaclab.app import AppLauncher; print("Isaac Sim", version("isaacsim"), "| Isaac Lab", version("isaaclab"))'
    PYTHONPATH="$P1_GRASPGEN_REPO:$PYTHONPATH" "$P1_GRASPGEN_PYTHON" -c 'import torch, pointnet2_ops.pointnet2_utils; from grasp_gen.grasp_server import GraspGenSampler; assert torch.cuda.is_available(); print("GraspGen CUDA", torch.__version__, torch.cuda.get_device_name(0))'
    "$P1_DYNAMICS_PYTHON" -c 'import pinocchio; print("Pinocchio", pinocchio.__version__)'
    PYTHONPATH="$root/sam3/worker" "$SAM3_PYTHON" -c 'import os, tensorrt; from sam3_trt_runtime import TensorRTDetector; from sam3_trt_worker import main; TensorRTDetector(os.environ["SAM3_TRT_ENGINE"]); print("TensorRT engine OK:", tensorrt.__version__)'
    exit 0
fi
if [[ "$mode" == --gui && -z "${DISPLAY:-}" ]]; then
    printf 'GUI requires an active X11 display (DISPLAY). Use --headless on a remote server.\n' >&2
    exit 2
fi
out="${3:-$root/runs/seed${seed}_$(date +%Y%m%d_%H%M%S_%N)}"
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
out="$(cd -- "$out" && pwd -P)"
cache="$out/runtime_cache"
cp -a -- "$root/cache" "$cache"
"$P1_ISAAC_PYTHON" "$root/tools/prepare_cache.py" "$cache"
exec env -u HEADLESS -u LIVESTREAM P1_TEST_SEED="$seed" "$P1_ISAAC_PYTHON" "$root/tools/launch.py" \
    "${display_args[@]}" --enable_cameras --collected --robotiq --steps 240 \
    --cache "$cache" --capture-rgbd "$out" --test-parcel-assets 32 91 20 25 31 32 25 91 \
    --online-delivery --online-lookahead --adaptive-lift --centered-contact \
    --feed-rubber-belt --overlap-row-feed --recover-low-slip
