"""Verify archived experiment inputs and selected published results without CUDA."""
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parents[1] / 'reports' / 'mistral'
QUALITY = REPORTS / '20261213-energy-softk' / 'evidence'
SUPPLEMENT = REPORTS / '20261212-shared-cdf' / '03-数据与依据' / '05-补充实验'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_driver(folder, suffixes, expected):
    for line in (folder / 'SHA256SUMS').read_text(encoding='utf8').splitlines():
        digest, name = line.split('  ', 1)
        check(sha(folder / name) == digest, f'Checksum mismatch: {name}')
    files = {p.name: sha(p) for p in folder.iterdir() if p.suffix in suffixes}
    encoded = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    check(hashlib.sha256(encoded).hexdigest() == expected, f'Driver mismatch: {folder}')


def main():
    audit = read(QUALITY / 'audit.json')
    study = read(SUPPLEMENT / 'audit.json')['main']
    verify_driver(HERE / 'quality-night', {'.py', '.sh'}, audit['driver_identity'])
    verify_driver(HERE / 'server-v21', {'.py', '.sh', '.jsonl'}, study['driver'])
    table = QUALITY / 'centers.pt'
    meta = read(QUALITY / 'tables.json')
    check(table.stat().st_size == meta['bytes'] and sha(table) == meta['sha256'], 'Calibration mismatch')
    selected = read(QUALITY / 'selection-locked.json')['primary']
    check(selected == audit['status']['primary'] == 'energy_softK', 'Unexpected selection')
    with gzip.open(QUALITY / 'records.jsonl.gz', 'rt', encoding='utf8') as stream:
        records = [json.loads(line) for line in stream]
    check(len(records) == audit['raw_records'], 'Incomplete quality records')
    for length, expected in audit['status']['delta_nll'].items():
        values = [r['delta_nll'] for r in records if r['split'] == 'frozen'
                  and r['method'] == selected and r['tokens'] == int(length)]
        check(len(values) == 20 and abs(mean(values) - expected) < 1e-12, f'NLL mismatch: {length}')
    with gzip.open(SUPPLEMENT / 'records.jsonl.gz', 'rt', encoding='utf8') as stream:
        counts = {}
        paired = {}
        for line in stream:
            r = json.loads(line)
            if r.get('phase') != 'measure':
                continue
            block = r['block']
            counts[block] = counts.get(block, 0) + 1
            if block.startswith('Y'):
                key = (r['gbps'], r['tokens'], r['method'])
                paired.setdefault(key, {}).setdefault(r['policy'], []).append(r['ttft_seconds'])
    check(counts == study['ttft_measured'], 'Supplement coverage mismatch')
    changes = []
    for key, group in paired.items():
        check(len(group['context']) == len(group['independent']) == 50, f'Incomplete pair: {key}')
        changes.append(100 * (1 - median(group['context']) / median(group['independent'])))
    check(len(changes) == 60 and round(median(changes), 2) == 31.26, 'CDF ablation mismatch')
    print('Verified both drivers, calibration, frozen NLL, TTFT coverage and 60 CDF comparisons.')


if __name__ == '__main__':
    main()
