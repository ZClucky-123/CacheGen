"""Server-only WikiText KV fidelity study. No transmission benchmark or tuning."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
METHODS = ['raw', 'uniform8', 'uniform4', 'cachegen1', 'cachegen2', 'cachegen3',
           'paper-r8-original', 'no-delta-r10']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def articles(lines):
    title, parts = None, []
    for line in lines:
        match = re.fullmatch(r'=\s+([^=].*?)\s+=', line.strip())
        if match:
            if title is not None:
                yield title, ''.join(parts)
            title, parts = match.group(1), [line]
        elif title is not None:
            parts.append(line)
        elif line.strip():
            raise ValueError('Nonempty text before first article title')
    if title is not None:
        yield title, ''.join(parts)


def export(source, destination):
    import pyarrow.parquet as pq
    source = Path(source)
    manifest = json.loads((source.parent / 'source-manifest.json').read_text())
    entry = next(x for x in manifest['files'] if x['path'] == source.name)
    assert sha(source) == entry['sha256']
    with Path(destination).open('x') as stream:
        for index, (title, text) in enumerate(articles(pq.read_table(source)['text'].to_pylist())):
            stream.write(json.dumps({'article_id': index, 'title': title, 'text': text,
                                     'split': 'test', 'source_sha256': sha(source),
                                     'dataset_revision': manifest['revision']}) + '\n')


def summarize(rows):
    summary = []
    for length in sorted({r['context_tokens'] for r in rows}):
        for method in METHODS:
            group = [r for r in rows if r['context_tokens'] == length and r['method'] == method]
            if not group:
                continue
            count = sum(len(r['token_nll']) for r in group)
            nll = sum(sum(r['token_nll']) for r in group) / count
            delta = sum(sum(r['token_delta_nll']) for r in group) / count
            summary.append({'context_tokens': length, 'method': method, 'documents': len(group),
                            'target_tokens': count, 'nll': nll, 'ppl': math.exp(nll),
                            'delta_nll': delta, 'ppl_ratio_to_raw': math.exp(delta)})
    return summary


def run(args):
    import gc
    import torch
    from dataclasses import replace
    from experiments.engine import Engine
    from paper_compression.config import CodecConfig
    from paper_compression.quantization import quantize, reconstruct
    torch.set_num_threads(8)
    torch.manual_seed(0)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    study = json.loads((ROOT / 'paper_compression/configs/core-study.json').read_text())
    engine = Engine(study['model'], load=False, execution=study['execution'])
    cases = []
    for line in Path(args.articles).read_text().splitlines():
        article = json.loads(line)
        ids = engine.tokenizer.encode(article['text'], add_special_tokens=False)
        if len(ids) >= 4096 + 128:
            cases.append({'article_id': article['article_id'], 'title': article['title'],
                          'article_tokens': len(ids), 'ids': ids[:4096 + 128]})
        if len(cases) == args.documents:
            break
    if not cases:
        raise ValueError('No articles satisfy the paired length requirement')
    methods = METHODS if not args.smoke else ['raw', 'uniform8', 'cachegen3', 'paper-r8-original']
    lengths = [1024, 4096] if not args.smoke else [4096]
    protocol = {'preparation_only': False, 'purpose': 'KV quantization quality; not full-corpus LM perplexity',
                'dataset': 'Salesforce/wikitext/wikitext-103-raw-v1', 'split': 'test',
                'dataset_revision': 'b08601e04326c79dfdd32d625aee71d232d685c3',
                'article_file_sha256': sha(args.articles), 'script_sha256': sha(__file__),
                'model': study['model'], 'execution': study['execution'], 'methods': methods,
                'context_lengths': lengths, 'target_tokens': 128, 'selection': 'first eligible articles in source order',
                'eligible_requirement': 'at least 4224 tokens; same articles for both lengths',
                'selected_articles': [{k: v for k, v in r.items() if k != 'ids'} for r in cases],
                'scoring': 'replay last context token with KV[0:L-1], then teacher force 128 true target tokens',
                'paper_quantizers': {'core': CodecConfig(layers=32, vector_range=8).to_dict(),
                                     'no_delta': CodecConfig(layers=32, vector_range=10, use_delta=False).to_dict()},
                'parameter_source': 'previous LongChat validation selections; no WikiText test tuning',
                'paper_encoding': 'quantize/reconstruct only; no shared CDF fit, no paper wire byte claim',
                'comparison_caveat': 'methods are not matched for encoded size',
                'source_sha256': {str(p.relative_to(ROOT)): sha(p) for folder in ('experiments', 'paper_compression', 'mini_repro')
                                  for p in sorted((ROOT / folder).glob('*.py'))}}
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    engine.load()
    rows = []
    started = time.monotonic()
    with torch.inference_mode(), (output / 'rows.jsonl').open('x') as stream:
        for case in cases:
            for length in lengths:
                context, target = case['ids'][:length], case['ids'][length:length+128]
                raw = engine.prefill(context)
                baseline = engine.nll(raw, context, target)
                # Full uncached teacher forcing checks the cache scoring alignment on the first case.
                if not rows:
                    logits, cache = engine.forward(context + target[:-1], last_only=False)
                    full = torch.nn.functional.cross_entropy(logits[0, length-1:].float(),
                        torch.tensor(target, device='cuda'), reduction='none')
                    error = max(abs(a-b) for a, b in zip(full.tolist(), baseline['token_nll']))
                    (output / 'scoring-check.json').write_text(json.dumps({'max_abs_token_nll_error': error})+'\n')
                    if error > 0.002:
                        raise RuntimeError(f'Cached/full scoring disagreement: {error}')
                    del logits, cache, full
                for method in methods:
                    tick = time.monotonic()
                    wire_bytes = None
                    if method == 'raw':
                        restored, result = raw, baseline
                    else:
                        if method.startswith('paper') or method.startswith('no-delta'):
                            cfg = CodecConfig(layers=32, vector_range=8)
                            if method == 'no-delta-r10':
                                cfg = replace(cfg, vector_range=10, use_delta=False)
                            q = quantize(raw, cfg)
                            restored = reconstruct(q)
                            del q
                        else:
                            payload, _, restore = engine.encode(raw, method)
                            wire_bytes = len(payload)
                            restored = restore(payload)
                            del payload, restore
                        result = engine.nll(restored, context, target)
                    errors = []
                    for layer in range(raw.shape[0]):
                        a, b = raw[layer].float(), restored[layer].float()
                        errors.append(float((a-b).square().sum() / a.square().sum().clamp_min(1e-30)))
                        del a, b
                    row = {'article_id': case['article_id'], 'context_tokens': length, 'method': method,
                           **result, 'token_delta_nll': [a-b for a,b in zip(result['token_nll'], baseline['token_nll'])],
                           'layer_relative_squared_error': errors, 'wire_bytes': wire_bytes,
                           'seconds': time.monotonic()-tick}
                    stream.write(json.dumps(row)+'\n'); stream.flush()
                    rows.append(row)
                    del restored
                    print(f'{len(rows)}/{len(cases)*len(lengths)*len(methods)} article={case["article_id"]} L={length} {method} delta_nll={sum(row["token_delta_nll"])/128:.6f} elapsed={time.monotonic()-started:.1f}s', flush=True)
                del raw
                gc.collect()
                (output / 'progress.json').write_text(json.dumps({'done': len(rows), 'expected': len(cases)*len(lengths)*len(methods),
                                                                 'elapsed_seconds': time.monotonic()-started})+'\n')
    (output / 'summary.json').write_text(json.dumps(summarize(rows), indent=2)+'\n')
    (output / 'complete.json').write_text(json.dumps({'rows': len(rows), 'documents': len(cases),
                                                     'seconds': time.monotonic()-started})+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['export', 'run'])
    parser.add_argument('--source')
    parser.add_argument('--articles', required=True)
    parser.add_argument('--output')
    parser.add_argument('--documents', type=int, default=20)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.action == 'export':
        export(args.source, args.articles)
    else:
        run(args)
