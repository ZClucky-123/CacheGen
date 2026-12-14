#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd "$here"
out="$(dirname "$here")/phase1-results"
session=cg-phase1
mode=${1:-status}
hours=${2:-8}
py=/home/aaa/CacheGen/.venv/bin/python
if [[ "$mode" == status ]]; then
    for part in smoke main; do
        if [[ -r "$out/$part/status.json" ]]; then
            "$py" - "$out/$part" <<'PY'
import json,sqlite3,sys,time
from pathlib import Path
d=Path(sys.argv[1])
s=json.loads((d/'status.json').read_text())
db=sqlite3.connect((d/'progress.sqlite').as_uri()+'?mode=ro',uri=True)
counts=dict(db.execute('select phase,count(*) from jobs group by phase'))
db.close()
print(d.name,s['status'],str(sum(counts.values()))+'/'+str(s['total']),counts)
if s['status']=='running':
    rem=max(0,s['deadline']-time.time())
    print('time budget left %.1f min (not ETA)'%(rem/60))
    p=d/'progress.json'
    j=json.loads(p.read_text()) if p.exists() else {}
    if j.get('completed',-1)>=s['last_count']:print('current',j['current'])
    else: print('loading',s.get('side',''),s.get('first_job',''))
else:print(s.get('reason',''))
PY
        fi
        if [[ -r "$out/$part.log" ]]; then tail -n 5 "$out/$part.log"; fi
        if [[ -r "$out/$part.exit" ]]; then echo "$part exit $(cat "$out/$part.exit")"; fi
    done
    if tmux has-session -t "=$session" 2>/dev/null; then echo 'tmux active'; fi
    exit 0
fi
case "$mode" in
    smoke) tag=smoke; hours=1 ;;
    start|resume) tag=main ;;
    *) echo 'usage: bash launch.sh smoke|start|resume|status [hours]'; exit 2 ;;
esac
[[ "$hours" =~ ^[0-9]+([.][0-9]+)?$ ]] || exit 2
if [[ ${3:-} != worker ]]; then
    command -v tmux >/dev/null
    if tmux has-session -t "=$session" 2>/dev/null; then
        echo 'Already running'; bash "$here/launch.sh" status; exit 0
    fi
    [[ -x "$py" ]] || { echo "Missing $py"; exit 1; }
    [[ $(cat /sys/fs/cgroup/cpu.max) == '1000000 100000' && $(cat /sys/fs/cgroup/memory.max) == 32212254720 ]] || {
        echo 'Container quota changed'; exit 1; }
    nvidia-smi --query-gpu=name,memory.free --format=csv
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    [[ -z "$pids" ]] || { echo "GPU already used: $pids"; exit 1; }
    [[ $(df -B1 --output=avail "$here" | tail -1) -gt 3221225472 ]] || { echo 'Need 3 GiB available'; exit 1; }
    sha256sum --quiet -c SHA256SUMS
    mkdir -p "$out"
    if [[ "$mode" == smoke && -f "$out/smoke/progress.sqlite" ]]; then
        if [[ -e "$out/main/progress.sqlite" ]]; then echo 'Main exists. Use status or resume.'; exit 1; fi
        stamp=$(date -u +%Y%m%dT%H%M%SZ)
        mkdir "$out/previous-$stamp"
        for old in "$out/smoke" "$out/smoke.log" "$out/smoke.exit" "$out/smoke.tgz"; do
            if [[ -e "$old" ]]; then mv -- "$old" "$out/previous-$stamp/"; fi
        done
    fi
    if [[ "$mode" == start && -e "$out/main/progress.sqlite" ]]; then echo 'Existing main. Use status or resume.'; exit 1; fi
    if [[ "$mode" != smoke ]]; then
        [[ -s "$out/smoke.tgz" && $(cat "$out/smoke.exit") == 0 ]] || { echo 'Run smoke first.'; exit 1; }
        if [[ "$mode" == resume ]]; then
            [[ -f "$out/main/progress.sqlite" ]] || { echo 'Missing checkpoint'; exit 1; }
            if grep -q '"status":"completed"' "$out/main/status.json"; then echo 'Main already complete'; exit 0; fi
        fi
    fi
    echo running > "$out/$tag.exit"
    tmux new-session -d -s "$session" -c "$here" bash "$here/launch.sh" "$mode" "$hours" worker
    echo "tmux started: $session; logs: $out/$tag.log"
    sleep 2
    bash "$here/launch.sh" status
    exit 0
fi
exec >>"$out/$tag.log" 2>&1
trap 'printf "%s\n" "$?" >"$out/$tag.exit"' EXIT
export CACHEGEN_PYTHON="$py" CACHEGEN_REPO_ROOT="$here/new"
export HF_HOME=/home/aaa/CacheGen/.venv/huggingface CUDA_HOME=/home/aaa/CacheGen/.cuda-12.1
export HF_HUB_CACHE="$HF_HOME/hub" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CACHEGEN_LOCAL_DIR=/home/aaa/CacheGen/.local TORCH_EXTENSIONS_DIR=/home/aaa/CacheGen/.local/torch_extensions
export OMP_NUM_THREADS=8 MAX_JOBS=2 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
source "$here/new/scripts/experiment-env.sh"
cachegen_lock_gpu
"$py" -u "$here/runner.py" "$mode" "$hours"
