"""Expanded, fixed-parameter WikiText KV quality study. Run only on the server."""
import argparse
from collections import defaultdict
from dataclasses import replace
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.wikitext_quality import METHODS, articles, sha


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def evaluation_bucket(title):
    return int(hashlib.sha256(title.strip().casefold().encode()).hexdigest(), 16) % 10


def window_positions(tokens):
    # Identical target positions across context lengths; target blocks never overlap.
    if tokens < 4096 + 3*512:
        return []
    return [4096, (4096 + tokens-512)//2, tokens-512]


def export_reserved(args):
    import pyarrow.parquet as pq
    source = Path(args.source)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((source/'source-manifest.json').read_text())
    paths = []
    for entry in manifest['files']:
        path = source/entry['path']
        if sha(path) != entry['sha256']:
            raise ValueError(f'Source hash mismatch: {path}')
        paths.append(path)

    def lines(files):
        for path in sorted(files):
            for batch in pq.ParquetFile(path).iter_batches(columns=['text']):
                yield from batch.column(0).to_pylist()

    excluded = {title.strip().casefold() for title, _ in articles(lines(
        [p for p in paths if p.name.startswith(('test-', 'validation-'))]))}
    seen, counts = set(), defaultdict(int)
    with (output/'reserved-articles.jsonl').open('x') as stream:
        for index, (title, text) in enumerate(articles(lines([p for p in paths if p.name.startswith('train-')]))):
            counts['train_articles'] += 1
            normalized = title.strip().casefold()
            if normalized in excluded or normalized in seen:
                counts['excluded_duplicate_or_other_split_title'] += 1
                continue
            seen.add(normalized)
            if evaluation_bucket(title) != 0:
                continue
            counts['reserved_articles'] += 1
            stream.write(json.dumps({'article_id': index, 'title': title, 'text': text,
                                     'text_sha256': hashlib.sha256(text.encode()).hexdigest()})+'\n')
    save(output/'source.json', {'dataset_source': manifest, 'source_split': 'train',
         'role': 'reserved evaluation only; never calibration or parameter selection',
         'partition': 'sha256(title.strip().casefold()) as integer modulo 10 equals 0',
         'excluded_splits': ['test', 'validation'], 'counts': dict(counts)})
    print(dict(counts), flush=True)


def select(args):
    from experiments.engine import Engine
    study = json.loads((ROOT/'paper_compression/configs/core-study.json').read_text())
    engine = Engine(study['model'], load=False, execution=study['execution'])
    source = Path(args.source)
    count = 0
    selected = []
    with (source/'reserved-articles.jsonl').open() as stream, Path(args.cases).open('x') as output:
        for line in stream:
            article = json.loads(line)
            ids = engine.tokenizer.encode(article['text'], add_special_tokens=False)
            positions = window_positions(len(ids))
            if not positions:
                continue
            case = {k: article[k] for k in ('article_id', 'title', 'text_sha256')}
            case['article_tokens'] = len(ids)
            case['windows'] = [{'target_start': pos, 'ids': ids[pos-4096:pos+512]} for pos in positions]
            output.write(json.dumps(case)+'\n')
            selected.append({k: v for k, v in case.items() if k != 'windows'})
            count += 1
            if count == args.documents:
                break
    if count != args.documents:
        raise ValueError(f'Only {count} eligible reserved articles; requested {args.documents}')
    save(str(args.cases)+'.manifest.json', {'source': json.loads((source/'source.json').read_text()),
         'selection': 'first 500 eligible reserved articles in source order', 'selected_articles': selected,
         'model': study['model'], 'target_tokens': 512, 'windows_per_article': 3,
         'context_lengths': [1024, 4096], 'cases_sha256': sha(args.cases)})
    print('SELECTED_ARTICLES', count, flush=True)


def quantile(values, fraction):
    values = sorted(values)
    position = (len(values)-1)*fraction
    low, high = math.floor(position), math.ceil(position)
    return values[low]*(high-position)+values[high]*(position-low) if low != high else values[low]


def aggregate(rows, bootstrap=1000):
    groups = defaultdict(list)
    for row in rows:
        groups[row['context_tokens'], row['method']].append(row)
    result = []
    for (length, method), group in sorted(groups.items()):
        documents = defaultdict(lambda: [0., 0])
        losses, deltas = [], []
        for row in group:
            losses.extend(row['token_nll']); deltas.extend(row['token_delta_nll'])
            documents[row['article_id']][0] += sum(row['token_delta_nll'])
            documents[row['article_id']][1] += len(row['token_delta_nll'])
        pairs = list(documents.values())
        rng = random.Random(20261130)
        draws = []
        for _ in range(bootstrap):
            sample = rng.choices(pairs, k=len(pairs))
            draws.append(sum(p[0] for p in sample)/sum(p[1] for p in sample))
        nll, delta = sum(losses)/len(losses), sum(deltas)/len(deltas)
        result.append({'context_tokens': length, 'method': method, 'articles': len(pairs),
                       'windows': len(group), 'target_tokens': len(losses), 'nll': nll,
                       'ppl': math.exp(nll), 'delta_nll': delta, 'ppl_ratio_to_raw': math.exp(delta),
                       'delta_nll_article_bootstrap_ci95': [quantile(draws, .025), quantile(draws, .975)],
                       'article_delta_nll_p95': quantile([a/b for a,b in pairs], .95),
                       'token_delta_nll_p95': quantile(deltas, .95),
                       'token_delta_nll_p99': quantile(deltas, .99),
                       'token_delta_nll_positive_fraction': sum(x>0 for x in deltas)/len(deltas)})
    return result


def row_key(row):
    return row['article_id'], row['window'], row['context_tokens'], row['method']


def read_rows(path, recover=False):
    if not path.exists():
        return []
    if recover:
        with path.open('rb+') as stream:
            data = stream.read()
            if data and not data.endswith(b'\n'):
                end = data.rfind(b'\n')+1
                path.with_suffix('.interrupted-tail').write_bytes(data[end:])
                stream.truncate(end)
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def run(args):
    import torch
    from experiments.engine import Engine
    from paper_compression.config import CodecConfig
    from paper_compression.quantization import quantize, reconstruct
    torch.set_num_threads(8); torch.manual_seed(0)
    source = Path(args.cases)
    cases = [json.loads(line) for line in source.read_text().splitlines()]
    if args.limit:
        cases = cases[:args.limit]
    methods = ['raw', 'uniform8', 'cachegen3', 'paper-r8-original'] if args.smoke else METHODS
    lengths = [4096] if args.smoke else [1024, 4096]
    expected = {(c['article_id'], w, n, m) for c in cases for w in range(3) for n in lengths for m in methods}
    study = json.loads((ROOT/'paper_compression/configs/core-study.json').read_text())
    protocol = {'study': 'wikitext-reserved-500-multiwindow-v1', 'cases_sha256': sha(source),
                'input_manifest_sha256': sha(str(source)+'.manifest.json'), 'script_sha256': sha(__file__),
                'helper_sha256': sha(ROOT/'tools/wikitext_quality.py'), 'model': study['model'],
                'execution': study['execution'], 'article_ids': [c['article_id'] for c in cases],
                'methods': methods, 'context_lengths': lengths, 'target_tokens': 512,
                'windows_per_article': 3, 'expected_rows': len(expected),
                'parameters': {'paper-r8-original': CodecConfig(layers=32, vector_range=8).to_dict(),
                               'no-delta-r10': CodecConfig(layers=32, vector_range=10, use_delta=False).to_dict()},
                'scoring': 'same target blocks across context lengths; last context token replayed',
                'scope': 'fixed-parameter reserved-article KV quality, not complete-corpus LM PPL',
                'caveat': 'paper paths quantize/reconstruct only; no CDF fitting or rate matching',
                'source_sha256': {str(p.relative_to(ROOT)): sha(p) for folder in
                    ('experiments', 'paper_compression', 'mini_repro', 'LMCache/lmcache/storage_backend/serde')
                    for p in sorted((ROOT/folder).glob('*.py'))}}
    output = Path(args.output)
    if args.resume:
        if json.loads((output/'protocol.json').read_text()) != protocol:
            raise ValueError('Resume protocol/source/data mismatch')
    else:
        output.mkdir(parents=True, exist_ok=False)
        save(output/'protocol.json', protocol)
        save(output/'input-manifest.json', json.loads(Path(str(source)+'.manifest.json').read_text()))
    rows = read_rows(output/'rows.jsonl', recover=args.resume)
    done = {row_key(row) for row in rows}
    if len(done) != len(rows) or not done.issubset(expected):
        raise ValueError('Duplicate or unexpected rows')
    if any(len(r['token_nll']) != 512 or len(r['token_delta_nll']) != 512 for r in rows):
        raise ValueError('Invalid resumed token count')
    engine = Engine(study['model'], execution=study['execution'])
    started = time.monotonic()
    initial_done = len(done)
    with torch.inference_mode(), (output/'rows.jsonl').open('a') as stream:
        for case in cases:
            for w, window in enumerate(case['windows']):
                for length in lengths:
                    if all((case['article_id'], w, length, m) in done for m in methods):
                        continue
                    context = window['ids'][4096-length:4096]
                    target = window['ids'][4096:]
                    if len(context) != length or len(target) != 512:
                        raise ValueError('Window token geometry mismatch')
                    raw = engine.prefill(context)
                    baseline = engine.nll(raw, context, target)
                    if case == cases[0] and w == 0:
                        logits, cache = engine.forward(context+target[:-1], last_only=False)
                        full = torch.nn.functional.cross_entropy(logits[0, length-1:].float(),
                            torch.tensor(target, device='cuda'), reduction='none')
                        error = max(abs(a-b) for a,b in zip(full.tolist(), baseline['token_nll']))
                        save(output/f'scoring-check-{length}.json', {'max_abs_token_nll_error': error})
                        if error > .002:
                            raise RuntimeError(f'Scoring alignment check failed: {error}')
                        del logits, cache, full
                    for method in methods:
                        key = case['article_id'], w, length, method
                        if key in done:
                            continue
                        tick = time.monotonic()
                        wire_bytes = None
                        if method == 'raw':
                            restored, score = raw, baseline
                        else:
                            if method in ('paper-r8-original', 'no-delta-r10'):
                                config = CodecConfig(layers=32, vector_range=8)
                                if method == 'no-delta-r10':
                                    config = replace(config, vector_range=10, use_delta=False)
                                quantized = quantize(raw, config)
                                restored = reconstruct(quantized)
                                del quantized
                            else:
                                payload, _, restore = engine.encode(raw, method)
                                wire_bytes = len(payload)
                                restored = restore(payload)
                                del payload, restore
                            score = engine.nll(restored, context, target)
                        errors = []
                        for layer in range(32):
                            a, b = raw[layer].float(), restored[layer].float()
                            errors.append(float((a-b).square().sum()/a.square().sum().clamp_min(1e-30)))
                            del a, b
                        row = {'article_id': case['article_id'], 'window': w,
                               'target_start': window['target_start'], 'context_tokens': length,
                               'method': method, 'nll': score['nll'], 'token_nll': score['token_nll'],
                               'token_delta_nll': [a-b for a,b in zip(score['token_nll'], baseline['token_nll'])],
                               'layer_relative_squared_error': errors, 'wire_bytes': wire_bytes,
                               'seconds': time.monotonic()-tick}
                        stream.write(json.dumps(row, allow_nan=False)+'\n'); stream.flush(); os.fsync(stream.fileno())
                        rows.append(row); done.add(key)
                        del restored
                        elapsed = time.monotonic()-started
                        progress = {'done': len(done), 'expected': len(expected), 'elapsed_this_attempt_seconds': elapsed,
                                    'estimated_remaining_seconds': (len(expected)-len(done))*elapsed/(len(done)-initial_done)}
                        save(output/'progress.json', progress)
                        print(json.dumps({**progress, 'last': key}), flush=True)
                    del raw
                    gc.collect()
    if done != expected:
        raise RuntimeError('Incomplete matrix')
    save(output/'summary.json', aggregate(rows))
    save(output/'complete.json', {'articles': len(cases), 'rows': len(done), 'seconds_this_attempt': time.monotonic()-started})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['export', 'select', 'run'])
    parser.add_argument('--source')
    parser.add_argument('--output')
    parser.add_argument('--cases')
    parser.add_argument('--documents', type=int, default=500)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    {'export': export_reserved, 'select': select, 'run': run}[args.action](args)
