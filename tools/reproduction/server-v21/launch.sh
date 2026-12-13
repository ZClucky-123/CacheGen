#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=/root/bayes-tmp/CacheGen-wire-series-6141277
root=/root/bayes-tmp/course-v21-results
session=cg-course-v21
mode=${1:-status}
stage=main
[[ "$mode" == smoke ]] && stage=smoke
mkdir -p "$root"

if [[ "$mode" == status ]]; then
    for side in smoke main; do
        if [[ -f "$root/$side/status.json" ]]; then
            python3 - "$root/$side/status.json" <<'PY'
import json,sys
from pathlib import Path
s=json.loads(Path(sys.argv[1]).read_text())
print(Path(sys.argv[1]).parent.name,{k:v for k,v in s.items() if k not in ('plan','package')})
PY
        fi
        if [[ -s "$root/$side.log" ]]; then tail -n 5 "$root/$side.log"; fi
        if [[ -s "$root/$side.exit" ]]; then echo "$side exit $(cat "$root/$side.exit")"; fi
    done
    if tmux has-session -t "$session" 2>/dev/null; then echo 'tmux active'; fi
    exit 0
fi

case "$mode" in
    smoke|run|resume) ;;
    *) echo 'Usage: bash launch.sh smoke|run|resume|status'; exit 2 ;;
esac
if [[ ${2:-} != worker ]]; then
    if tmux has-session -t "$session" 2>/dev/null; then
        echo 'Already running. Use bash launch.sh status.'
        exit 1
    fi
    [[ $(git -C "$repo" rev-parse HEAD) == 9c33697195c79370d7d2985fc6e6ab33cd7287c0 ]] || {
        echo "Expected clean 9c33697 at $repo"; exit 1; }
    [[ -z $(git -C "$repo" status --porcelain) ]] || { echo 'Working tree differs'; exit 1; }
    if [[ "$mode" != smoke ]]; then
        [[ -f "$root/smoke.exit" && $(cat "$root/smoke.exit") == 0 && -s "$root/smoke.tgz" ]] || {
            echo 'Smoke must finish successfully first.'; exit 1; }
    fi
    if [[ "$mode" == resume ]]; then
        [[ -f "$root/main/checkpoint.sqlite" ]] || { echo 'No checkpoint'; exit 1; }
    elif [[ -e "$root/$stage" ]]; then
        echo "$stage already exists. Preserve it and inspect status before retrying."
        exit 1
    fi
    gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$gpu_pids" ]] || { echo "GPU busy: $gpu_pids"; exit 1; }
    [[ $(cat /sys/fs/cgroup/cpu.max) == '1000000 100000' && $(cat /sys/fs/cgroup/memory.max) == 32212254720 ]] || {
        echo 'CPU or memory limit differs'; exit 1; }
    [[ $(df -B1 --output=avail "$root" | tail -1) -ge 3221225472 ]] || { echo 'Need 3 GiB free'; exit 1; }
    printf 'running\n' >"$root/$stage.exit"
    tmux new-session -d -s "$session" -c "$here" bash "$here/launch.sh" "$mode" worker
    echo "Started $mode. Log: $root/$stage.log"
    exit 0
fi

exec >>"$root/$stage.log" 2>&1
trap 'printf "%s\n" "$?" >"$root/$stage.exit"' EXIT
cd "$repo"
export CACHEGEN_REPO_ROOT="$repo"
export CACHEGEN_PYTHON=/home/aaa/CacheGen/.venv/bin/python
export HF_HOME=/home/aaa/CacheGen/.venv/huggingface
export HF_HUB_CACHE="$HF_HOME/hub"
export CUDA_HOME=/home/aaa/CacheGen/.cuda-12.1
export CACHEGEN_LOCAL_DIR=/home/aaa/CacheGen/.local
export TORCH_EXTENSIONS_DIR="$CACHEGEN_LOCAL_DIR/torch_extensions"
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONPATH
source scripts/experiment-env.sh
cachegen_lock_gpu
cd "$here"
sha256sum -c SHA256SUMS
"$CACHEGEN_PYTHON" -u run.py "$mode" --output "$root/$stage" --minutes 480
