#!/usr/bin/env bash
set -uo pipefail
cd /home/aaa/CacheGen
source scripts/experiment-env.sh
if ! cachegen_lock_gpu; then
 echo 75 > .local/wikitext-full-20261130-1h-launch/exitcode
 exit 75
fi
"$CACHEGEN_PYTHON" -u tools/wikitext_full.py run --cases .local/wikitext-full-20261130-inputs/cases.jsonl --output .local/wikitext-full-20261130-1h --limit 180 --resume
run_status=$?
echo "$run_status" > .local/wikitext-full-20261130-1h-launch/exitcode
exit "$run_status"
