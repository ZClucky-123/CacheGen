"""Verify archived measurements without importing torch or connecting to a GPU."""
import gzip
import json
import math
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parents[2] / 'reports/mistral/20261214-joint'
DATA = REPORT / 'evidence'
sys.path.insert(0, str(HERE / 'combined-ec'))
from audit import pair, check_dynamic, SIDES
from measure import prior
from protocol import load, require
sys.path.insert(0, str(HERE / 'phase1'))
from check import verify


def read(path):
    with path.open(encoding='utf8') as fp:
        return list(map(json.loads, fp))


def check_first():
    # The phase1 and combined-ec drivers use the same frozen protocol module.
    require((HERE/'phase1/protocol.py').read_bytes() == (HERE/'combined-ec/protocol.py').read_bytes(),
            'protocols differ')
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder)
        with gzip.open(DATA/'phase1.jsonl.gz', 'rb') as fp:
            (dest/'records.jsonl').write_bytes(fp.read())
        (dest/'run.json').write_text(json.dumps({'versions':load(HERE/'phase1/versions.json')}))
        checks = verify(dest, False)
        require(checks == load(DATA/'phase1-checks.json'), 'phase 1 counts')
    print('phase1', checks['jobs'], 'jobs and', checks['quality_pairs'], 'quality pairs')


def verify_full():
    dynamic = {}
    quality = []
    ttft = defaultdict(list)
    for side in SIDES:
        seen = set()
        dynamic[side] = {}
        with gzip.open(DATA/(side+'.jsonl.gz'), 'rt', encoding='utf8') as fp:
            for row in map(json.loads, fp):
                key = row['record_id']
                require(key not in seen, key)
                seen.add(key)
                if row['kind'] == 'adaptive':
                    check_dynamic(row, side)
                    dynamic[side][key] = row
                elif row['task'] == 'quality':
                    quality.append(row)
                elif row['task'] == 'ttft':
                    require(row['byte_identity_checked'], key)
                    cell = row['context_tokens'], row['bandwidth_gbps'], row['mode'], row['method']
                    ttft[cell].append(1000*row['ttft_wall_seconds'])
        require(len(seen) == (12594 if side == 'joint' else 2100), side)
        require(len(dynamic[side]) == 2100, side)
    require(pair(dynamic) == read(DATA/'comparison.jsonl'), 'three-way pairing')
    require(len(quality) == 1020 and prior(quality) == 680, 'quality references')
    timings = read(REPORT/'final/ttft.jsonl')
    require(len(ttft) == len(timings) == 189, 'timing coverage')
    for r in timings:
        cell = r['tokens'], r['gbps'], r['mode'], r['method']
        v = ttft[cell]
        require(len(v) == 50 and math.isclose(statistics.median(v),r['ttft_ms']), str(cell))
    raw = {r['case_id']:r for r in quality if r['method']=='raw'}
    gates = []
    for r in read(REPORT/'final/quality.jsonl'):
        rows = [x for x in quality if x['context_tokens']==r['tokens'] and x['method']==r['method']]
        delta = statistics.mean(x['nll'] - raw[x['case_id']]['nll'] for x in rows if x['kind']=='quality')
        retention = statistics.mean(x['em'] for x in rows if x['kind']=='controlled' and raw[x['case_id']]['em'])
        passed = retention >= .9 and delta <= .02
        require(math.isclose(delta,r['joint_delta'],abs_tol=1e-12) and
                math.isclose(retention,r['retention']) and passed == (r['pass_gate']=='pass'), 'quality gate')
        if r['method'].startswith('cachegen'):
            gates.append(passed)
    require(len(gates)==9 and all(gates), 'CacheGen gate coverage')
    print('E/C1/C2: 16794 records, 189 timing cells, 9 CacheGen gates, 2100 dynamic triplets verified')


if __name__ == '__main__':
    check_first()
    verify_full()
