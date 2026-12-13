#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=/root/bayes-tmp/CacheGen-wire-series-6141277
out=/root/bayes-tmp/quality-night-9c33697
session=cg-quality-night
mode=${1:-status}
if [[ "$mode" == status ]]; then
    for f in "$out/status.json" "$out/progress.json" "$out.exit"; do
        if [[ -f "$f" ]]; then echo "$f"; cat "$f"; fi
    done
    if [[ -f "$out.log" ]]; then tail -n 8 "$out.log"; fi
    if tmux has-session -t "$session" 2>/dev/null; then echo 'tmux active'; fi
    exit 0
fi
[[ "$mode" == start || "$mode" == resume ]] || exit 2
cd "$here"
sha256sum -c SHA256SUMS
if [[ ${2:-} != worker ]]; then
    if tmux has-session -t "$session" 2>/dev/null; then
        echo 'Already running'
        bash "$here/launch.sh" status
        exit 0
    fi
    if [[ "$mode" == start && -e "$out" ]]; then
        echo 'Existing run detected, inspect status before resume'
        bash "$here/launch.sh" status
        exit 1
    fi
    [[ -d "$repo" && -x /home/aaa/CacheGen/.venv/bin/python ]] || { echo 'Missing repo or Python'; exit 1; }
    [[ -z $(git -C "$repo" status --porcelain) ]] || { echo 'Working tree differs'; exit 1; }
    [[ $(cat /sys/fs/cgroup/cpu.max) == '1000000 100000' && $(cat /sys/fs/cgroup/memory.max) == 32212254720 ]] || {
        echo 'Container quota differs'; exit 1; }
    gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$gpu_pids" ]] || { echo "GPU busy: $gpu_pids"; exit 1; }
    [[ $(df -B1 --output=avail /root/bayes-tmp | tail -1) -gt 2147483648 ]] || {
        echo 'Need 2 GiB available'; exit 1; }
    printf 'running\n' > "$out.exit"
    tmux new-session -d -s "$session" -c "$here" bash "$here/launch.sh" "$mode" worker
    echo "tmux started: $session"
    echo "Results: $out.tgz"
    sleep 3
    bash "$here/launch.sh" status
    exit 0
fi
exec >>"$out.log" 2>&1
trap 'printf "%s\n" "$?" >"$out.exit"' EXIT
export CACHEGEN_REPO_ROOT="$repo"
export CACHEGEN_PYTHON=/home/aaa/CacheGen/.venv/bin/python
export HF_HOME=/home/aaa/CacheGen/.venv/huggingface
export HF_HUB_CACHE="$HF_HOME/hub"
export CUDA_HOME=/home/aaa/CacheGen/.cuda-12.1
export CACHEGEN_LOCAL_DIR=/home/aaa/CacheGen/.local
export TORCH_EXTENSIONS_DIR="$CACHEGEN_LOCAL_DIR/torch_extensions"
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONPATH
source "$repo/scripts/experiment-env.sh"
cachegen_lock_gpu
args=()
if [[ "$mode" == resume ]]; then args+=(--resume); fi
"$CACHEGEN_PYTHON" -u "$here/night.py" --out "$out" --hours 8 "${args[@]}"
