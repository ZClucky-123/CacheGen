#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
here=$(pwd -P)
base=$(dirname "$here")
py=/home/aaa/CacheGen/.venv/bin/python
session=cg-combined-ec
mode=${1:-status}
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
if [[ "$mode" == status ]]; then
    if [[ -x "$py" ]]; then "$py" -B run.py status; fi
    if [[ -f "$base/combined.log" ]]; then tail -n 9 "$base/combined.log"; fi
    if [[ -f "$base/combined.exit" ]]; then echo "combined exit $(cat "$base/combined.exit")"; fi
    if tmux has-session -t "=$session" 2>/dev/null; then echo 'tmux active'; fi
    exit 0
fi
[[ "$mode" == start || "$mode" == resume ]] || { echo 'usage: bash launch.sh start|status|resume'; exit 2; }
if [[ ${2:-} != worker ]]; then
    command -v tmux >/dev/null
    if tmux has-session -t "=$session" 2>/dev/null; then bash launch.sh status; exit 0; fi
    [[ -x "$py" ]] || { echo "Missing $py"; exit 1; }
    [[ $(cat /sys/fs/cgroup/cpu.max) == '1000000 100000' && $(cat /sys/fs/cgroup/memory.max) == 32212254720 ]] || { echo 'Quota differs'; exit 1; }
    [[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == 'NVIDIA GeForce RTX 4090 D' ]] || { echo 'GPU differs'; exit 1; }
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$pids" ]] || { echo "GPU busy: $pids"; exit 1; }
    [[ $(df -B1 --output=avail "$base" | tail -1) -gt 5368709120 ]] || { echo 'Need 5 GiB free'; exit 1; }
    sha256sum --quiet -c SHA256SUMS
    if [[ "$mode" == start && -f "$base/combined-results/status.json" ]]; then echo 'Existing run. Use status or resume.'; exit 1; fi
    if [[ "$mode" == resume && ! -f "$base/combined-results/status.json" ]]; then echo 'No checkpoint. Use start.'; exit 1; fi
    echo running > "$base/combined.exit"
    tmux new-session -d -s "$session" -c "$here" bash "$here/launch.sh" "$mode" worker
    echo "tmux started: $session"
    sleep 3
    bash launch.sh status
    exit 0
fi
exec >>"$base/combined.log" 2>&1
trap 'printf "%s\n" "$?" >"$base/combined.exit"' EXIT
export CACHEGEN_PYTHON="$py" CACHEGEN_REPO_ROOT="$here/joint"
export HF_HOME=/home/aaa/CacheGen/.venv/huggingface CUDA_HOME=/home/aaa/CacheGen/.cuda-12.1
export HF_HUB_CACHE="$HF_HOME/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CACHEGEN_LOCAL_DIR=/home/aaa/CacheGen/.local TORCH_EXTENSIONS_DIR=/home/aaa/CacheGen/.local/torch_extensions
export OMP_NUM_THREADS=8 MAX_JOBS=2
source "$here/joint/scripts/experiment-env.sh"
unset PYTHONPATH
"$py" -u "$here/run.py" "$mode"
