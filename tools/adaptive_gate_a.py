"""Run and record Gate A only, using a clean 274ecfa worktree for the baseline."""
import argparse
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

from codec_roundtrip import BASE, CONFIG, ROOT, SELECTION, capture_decode, tensor_identity

FROZEN_CONFIG = 'bed02eb23a62264611695cc555bdb579f92872ed09b8e60a92eddc6ad51e5768'
PREVIOUS_DRIVER = '71389cddf519bdf8b65ecb669fa7b5bca6f1d60a'
CONDITIONS = ((1, 'chunk_serial'), (10, 'chunk_serial'), (10, 'chunk_pipeline'))
FIXED = {'fixed1', 'fixed2', 'fixed3', 'text'}
TENSORS = ('symbols', 'kv', 'max_tensors_key', 'max_tensors_value')


def require(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def jsonl(path):
    with path.open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf8')


def whole_key(row):
    return '/'.join(row[field] for field in ('kind', 'case_id', 'method'))


def frozen_identity(actual, expected):
    require(actual['config'] == expected['config'] == FROZEN_CONFIG, 'Frozen config fingerprint differs')
    differing = [path for path, sha in expected['code'].items() if actual['code'].get(path) != sha]
    require(not differing, f'Baseline source hashes differ from the frozen manifest: {differing}')
    require(actual['data'] == expected['data'], 'Baseline data hashes differ from the frozen manifest')
    return len(expected['code'])


def verify_variants(case_id, chunks, path):
    import torch
    from experiments.chunks import DecodeContext, unframe
    from lmcache.storage_backend.serde import cachegen_decoder as decoder

    def decode(packet, context, first):
        _, payload = unframe(packet.wire)
        with capture_decode(decoder) as (frames, scales):
            kv = packet.restore(payload, context=context, first=first)
        require(len(frames) == len(scales) == 1, 'Expected one adaptive frame and pair of scales')
        return dict(zip(TENSORS, (frames[0][-1], kv, *scales[0])))

    with path.open('x', encoding='utf8') as stream:
        for i, chunk in enumerate(chunks):
            for level in (1, 2, 3):
                inline, reference = chunk['prepared'][level]
                context = DecodeContext()
                # Both variants use one decoder. Its symbols can be overwritten
                # on the next call, so snapshot the first result on the host now.
                before = {name: value.cpu() for name, value in decode(inline, context, True).items()}
                after = decode(reference, context, False)
                matches = {}
                reference_id = {}
                inline_id = {}
                for name, value in after.items():
                    expected = before[name]
                    value = value.cpu()
                    matches[name] = (expected.shape == value.shape and expected.dtype == value.dtype and
                                     torch.equal(expected.contiguous().view(torch.uint8),
                                                 value.contiguous().view(torch.uint8)))
                    inline_id[name] = tensor_identity(expected)
                    reference_id[name] = tensor_identity(value)
                cost = chunk['levels'][level]
                row = dict(case_id=case_id, chunk=i, level=level, bitwise_equal=all(matches.values()),
                           compared=matches, inline=inline_id, reference=reference_id,
                           inline_bytes=len(inline.wire), reference_bytes=len(reference.wire),
                           cdf_bytes=cost['cdf_bytes'])
                print(json.dumps(row), file=stream, flush=True)
                require(row['bitwise_equal'], f'Inline/reference decode differs: chunk {i}, level {level}')


def measure_side(source, out, side):
    sys.path[:0] = [str(source), str(source / 'LMCache')]
    import torch
    from experiments import tasks
    from experiments.artifacts import code_data_identity
    from experiments.config import jobs, load_config
    from experiments.engine import Engine
    from experiments.records import Journal, expected_keys, validate_task_records

    require(Path(tasks.__file__).resolve().is_relative_to(source),
            f'{side} adaptive task imported outside its checkout')
    cfg = load_config(source / CONFIG.relative_to(ROOT))
    identity = code_data_identity(source, cfg)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip()
    if side == 'baseline':
        require(commit == BASE, 'Baseline workspace is not 274ecfa')
        expected = read(SELECTION.with_name('manifest.json'))['identity']['inputs']
        checks = frozen_identity(identity, expected)
    else:
        checks = None
    # Preserve the full frozen config identity. This separately recorded plan
    # selects a subset; the production task sees one repeat and one trace.
    job = next(job for job in jobs(cfg) if job['name'] == 'adaptive-scale-1-slo-0.2')
    archived = read(SELECTION)
    selected = {'adaptive': archived['adaptive'][:1], 'traces': archived['traces'][:1]}
    smoke = deepcopy(cfg)
    smoke['adaptive'].update(cases=1, traces=1, repeats=1)
    run_id = out.name
    out.mkdir()
    manifest = dict(run_id=run_id, status='running', side=side, git_head=commit, plan='adaptive-gate-a',
                    identity={'inputs': identity}, configuration=cfg, smoke_settings=smoke['adaptive'],
                    jobs=[job], selection=selected, archived_code_hashes_matched=checks)
    write(out / 'manifest.json', manifest)
    torch.set_num_threads(cfg['cpu_threads'])
    torch.manual_seed(cfg['seed'])
    random.seed(cfg['seed'])
    engine = Engine(cfg['model'], execution=cfg['execution'])
    expected_keys_for_job = expected_keys(smoke, selected, [job])[job['name']]
    prepared = []
    prepare = tasks.prepare_chunks

    def remember(*args, **kwargs):
        chunks = prepare(*args, **kwargs)
        prepared.extend(chunks)
        return chunks

    journal = Journal(out / 'records.sqlite3', {'inputs': identity, 'plan': selected}, attempt=1)
    try:
        with torch.inference_mode():
            with patch.object(tasks, 'prepare_chunks', remember if side == 'candidate' else prepare):
                tasks.adaptive(engine, smoke, selected, out, journal, job,
                               lambda task, key: print(f'{side} {key}', flush=True))
            observations = validate_task_records(journal, job, expected_keys_for_job)
            journal.export(out / 'records.jsonl')
            if side == 'candidate':
                verify_variants(selected['adaptive'][0]['case_id'], prepared, out / 'inline-reference.jsonl')
        require(code_data_identity(source, cfg) == identity, f'{side} source changed during smoke')
        manifest.update(status='completed', observations=observations)
    except BaseException:
        manifest['status'] = 'failed'
        journal.export(out / 'partial-records.jsonl')
        raise
    finally:
        journal.close()
        write(out / 'manifest.json', manifest)


def total(row):
    return sum(d['bytes'] for d in row['decisions'])


def check_smoke(baseline, candidate, variants):
    a, b = ({r['strategy']: r for r in rows} for rows in (baseline, candidate))
    require(len(a) == len(baseline) == len(b) == len(candidate) == 7 and a.keys() == b.keys(),
            'Unexpected smoke strategy coverage')
    require(all(a[k]['record_id'] == b[k]['record_id'] and
                a[k]['bandwidth_trace_gbps'] == b[k]['bandwidth_trace_gbps'] for k in a),
            'Smoke observations do not use the same case, trace and strategy')
    require(all(d['byte_identity_checked'] is True for r in baseline + candidate for d in r['decisions']),
            'Gate A.1 failed: received byte identity')
    require(all(a[k]['levels'] == b[k]['levels'] for k in FIXED),
            'Gate A.2 failed: fixed strategy sequence differs')
    from check_adaptive_cdf import check_replay
    for replay in candidate:
        check_replay(replay)
    expected = {(i, level) for i in range(4) for level in (1, 2, 3)}
    require(len(variants) == len(expected) and {(r['chunk'], r['level']) for r in variants} == expected and
            all(r['bitwise_equal'] is True and set(r['compared']) == set(TENSORS) and
                all(r['compared'].values()) and r['inline'] == r['reference'] and
                r['inline_bytes'] - r['reference_bytes'] == r['cdf_bytes'] for r in variants),
            'Gate A.4 failed: real inline/reference decode')
    metrics = [{
        'strategy': key, 'baseline_bytes': total(a[key]), 'actual_bytes': total(b[key]),
        'predicted_bytes': sum(d['predicted_bytes'] for d in b[key]['decisions']),
        'baseline_levels': a[key]['levels'], 'candidate_levels': b[key]['levels'],
        'baseline_text_fallback_chunks': a[key]['text_fallback_chunks'],
        'candidate_text_fallback_chunks': b[key]['text_fallback_chunks'],
    } for key in a]
    for row in metrics:
        row['reduction'] = 1 - row['actual_bytes'] / row['baseline_bytes']
    return metrics


def extract_log(command, name, out):
    stderr = out / f'{name}.stderr.log'
    with (out / f'{name}.stdout.log').open('x', encoding='utf8') as raw, stderr.open('x', encoding='utf8') as errors:
        result = subprocess.run([sys.executable, *command], cwd=ROOT, stdout=raw, stderr=errors)
    if result.returncode:
        print('\n'.join(stderr.read_text(encoding='utf8', errors='replace').splitlines()[-20:]), file=sys.stderr)
        raise subprocess.CalledProcessError(result.returncode, result.args)
    records = out / f'{name}.jsonl'
    with (out / f'{name}.stdout.log').open(encoding='utf8') as raw, records.open('x', encoding='utf8') as result:
        for line in raw:
            if line.startswith('{"'):
                result.write(line)
    return jsonl(records)


def validate_spots(ttft, whole, prior_ttft, prior_whole):
    require(len(ttft) == len(CONDITIONS) and {(r['bandwidth'], r['mode']) for r in ttft} == set(CONDITIONS),
            'Gate A.7 failed: incomplete TTFT spot matrix')
    for row in ttft:
        before = prior_ttft[row['bandwidth'], row['mode']]
        require(row['bitwise_equal'] is True and row['wire_bytes'] == before['wire_bytes'] and
                row['wire_format'] == before['wire_format'] and
                set(row['compared']) == set(before['compared']), 'Gate A.7 failed: TTFT regression')
    require(len(whole) == len(prior_whole) and {whole_key(r) for r in whole} == set(prior_whole),
            'Gate A.7 failed: incomplete whole spot matrix')
    for row in whole:
        before = prior_whole[whole_key(row)]
        require(row['bitwise_equal'] is True and row['wire_bytes'] == before['wire_bytes'] and
                row['baseline_wire_bytes'] == before['baseline_wire_bytes'] and
                row['tensors'] == before['tensors'] == row['baseline_tensors'],
                'Gate A.7 failed: whole regression')


def run(out, sweep, prior_whole):
    import fcntl

    require(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True) == '',
            'Gate A requires a clean candidate worktree')
    require(Path('/sys/fs/cgroup/cpu.max').read_text().strip() == '1000000 100000' and
            Path('/sys/fs/cgroup/memory.max').read_text().strip() == '32212254720',
            'Container CPU or memory quota differs')
    require(subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                                    text=True).strip() == 'NVIDIA GeForce RTX 4090 D', 'GPU differs')
    old_sweep = {(r['bandwidth'], r['mode']): r for r in jsonl(sweep) if r['step'] == 'HEAD'}
    require(len(old_sweep) == 6 and all(row['bitwise_equal'] is True and row['driver_sha'] == PREVIOUS_DRIVER
                                      and row['commit'] == PREVIOUS_DRIVER for row in old_sweep.values()),
            'Previous sweep evidence is incomplete')
    previous = jsonl(prior_whole)
    require(len(previous) == 450 and all(r['bitwise_equal'] for r in previous),
            'Previous whole evidence is incomplete')
    spots = {whole_key(previous[i * len(previous) // 20]): previous[i * len(previous) // 20] for i in range(20)}
    require(len(spots) == 20, 'Previous whole evidence contains duplicate selected keys')
    lock_dir = Path(os.environ.get('CACHEGEN_LOCAL_DIR', ROOT / '.local'))
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / 'gpu.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
            text=True).strip(), 'GPU already has an active compute process')
        out.mkdir()
        base_source = out / 'baseline-source'
        subprocess.run(['git', 'worktree', 'add', '--detach', str(base_source), BASE], cwd=ROOT, check=True)
        for side, source in (('baseline', base_source), ('candidate', ROOT)):
            extract_log([__file__, '--side', side, '--source', str(source),
                         '--output', str(out / side)], f'{side}-driver', out)
        values = check_smoke(jsonl(out / 'baseline/records.jsonl'), jsonl(out / 'candidate/records.jsonl'),
                             jsonl(out / 'candidate/inline-reference.jsonl'))
        subprocess.run([sys.executable, str(ROOT / 'tools/check_adaptive_cdf.py'), '--records',
                        str(out / 'candidate/records.jsonl')], check=True)
        with (out / 'adaptive-bytes.csv').open('x', encoding='utf8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
        fixed2 = next(row for row in values if row['strategy'] == 'fixed2')
        require(all(row['reduction'] > 0 for row in values if row['strategy'] in FIXED - {'text'}) and
                .25 <= fixed2['reduction'] <= .50,
                'Gate A.5 failed: fixed codec bytes must fall and fixed2 must save 25–50%; see adaptive-bytes.csv')
        hashes = frozen_identity(read(out / 'baseline/manifest.json')['identity']['inputs'],
                                 read(SELECTION.with_name('manifest.json'))['identity']['inputs'])
        write(out / 'spot-whole-keys.json', list(spots))
        codec = str(ROOT / 'tools/codec_roundtrip.py')
        pairs = [arg for bw, mode in CONDITIONS for arg in ('--condition', str(bw), mode)]
        ttft = extract_log([codec, '--mistral', '--expect-shared-cdf', *pairs], 'spot-ttft', out)
        whole = extract_log([codec, '--whole', '--whole-keys', str(out / 'spot-whole-keys.json')],
                            'spot-whole', out)
        validate_spots(ttft, whole, old_sweep, spots)
        write(out / 'gate-a.json', dict(status='passed', checks={str(i): 'pass' for i in range(1, 8)},
                                       fixed2_reduction=fixed2['reduction'], fixed2_acceptance=[.25, .50],
                                       source_hashes_matched=hashes, observations_per_side=len(values),
                                       variant_pairs=len(jsonl(out / 'candidate/inline-reference.jsonl')),
                                       ttft_conditions=len(ttft), whole_records=len(whole)))
        print(f'Gate A passed: {out / "gate-a.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prior-sweep', type=Path)
    parser.add_argument('--prior-whole', type=Path)
    parser.add_argument('--side', choices=('baseline', 'candidate'), help=argparse.SUPPRESS)
    parser.add_argument('--source', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.side:
        measure_side(args.source.resolve(), out, args.side)
    else:
        if not args.prior_sweep or not args.prior_whole:
            parser.error('--prior-sweep and --prior-whole are required')
        run(out, args.prior_sweep.resolve(), args.prior_whole.resolve())


if __name__ == '__main__':
    main()
