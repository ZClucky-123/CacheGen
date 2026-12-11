"""V-2. Run from any checkout with this script and the real CUDA extension.

python tools/codec_roundtrip.py                    # small local Llama prefill
python tools/codec_roundtrip.py --geometry mistral # random weights, full KV geometry
python tools/codec_roundtrip.py --mistral          # frozen 4K case and TTFT
Use --source DIR to measure another checkout with this same harness.
"""
import argparse
import inspect
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BASE = '274ecfaf80be252955b933cd54ccdd10d6c65cb3'


def coverage(cdf, codec):
    # cal_cdf.cu adds the bin index to the normalized cumulative counts.
    # Undo the signed int16 representation and exclude that unit increment.
    unsigned = cdf.int() & 0xffff
    occupied = unsigned.diff(dim=-1) > 1
    groups = []
    for kind, base, ranges in (
        ('key', 0, [(0, 10, 32), (10, 20, 16), (20, 32, 16)]),
        ('value', 32, [(0, 2, 32), (2, 32, 16)]),
    ):
        bins = getattr(codec, kind + '_bins').tolist()
        for start, end, size in ranges:
            if bins[start:end] != [size] * (end - start):
                raise RuntimeError(f'Unexpected {kind} schedule at layers {start}..{end - 1}')
            active = occupied[base + start:base + end]
            groups.append(dict(kind=kind, layers=[start, end - 1], layer_count=end - start,
                               bins=size, nonzero_entries=int(active.sum()),
                               distinct_symbols=int(active.any(dim=(0, 1)).sum())))
    return dict(cdf_shape=list(cdf.shape), cdf_bytes=cdf.nbytes, groups=groups)


def verify(args):
    sys.path[:0] = [str(args.source), str(args.source / 'LMCache')]
    import torch
    from experiments.config import load_config
    from experiments.engine import Engine, validate_blob
    from experiments.chunks import prepare
    from experiments.ttft import replay, _persist, _load
    from lmcache.storage_backend.serde import cachegen_decoder as decoder

    torch.manual_seed(274)
    cfg = load_config(ROOT / 'experiments/configs/larger-mistral.json')
    torch.set_num_threads(cfg['cpu_threads'])
    if args.mistral:
        selection = ROOT / 'results/mistral/larger/v3-larger-stable-20261025/selection.json'
        cases = json.loads(selection.read_text(encoding='utf8'))['ttft']
        case = next(row for row in cases if row['case_id'] == 'longchat-0-4096')
        ids, suffix = case['context_ids'], case['suffix_ids']
        engine = Engine(cfg['model'], execution=cfg['execution'])
    else:
        from transformers import LlamaConfig, LlamaForCausalLM
        engine = Engine.__new__(Engine)
        if args.geometry == 'mistral':
            engine.spec = cfg['model']
            # Match Mistral KV geometry with a smaller randomly initialized backbone.
            heads = 8
        else:
            engine.spec = dict(id='local/fixture', layers=2, kv_heads=2, head_dim=16,
                               context_limit=4352, key_boundaries=[1, 1, 2], value_boundary=1)
            heads = 4
        model = LlamaConfig(hidden_size=heads * engine.spec['head_dim'], intermediate_size=128,
                            num_hidden_layers=engine.spec['layers'], num_attention_heads=heads,
                            num_key_value_heads=engine.spec['kv_heads'], vocab_size=64,
                            max_position_embeddings=4352, attention_dropout=0.)
        engine.model = LlamaForCausalLM(model).half().cuda().eval()
        ids, suffix = [i % 61 + 1 for i in range(4096)], [7, 11]

    blob = engine.prefill(ids)
    large = args.geometry == 'mistral'
    if large and (blob.shape != (32, 2, 8, 4096, 128) or blob.dtype != torch.float16):
        raise RuntimeError('Unexpected Mistral KV geometry or dtype')
    if engine.first(ids, suffix, blob) != engine.first(ids, suffix):
        raise RuntimeError('Raw prefill first-token mismatch')
    packets = prepare(engine, ids, blob, 'cachegen2', 256)
    with tempfile.TemporaryDirectory() as folder:
        _persist(Path(folder), packets, 0.)
        # The frozen checkout and earlier series steps use the two-argument API.
        kwargs = {'expected_tokens': len(ids)} if 'expected_tokens' in inspect.signature(_load).parameters else {}
        reopened, _ = _load(engine, Path(folder), **kwargs)
    if [p.wire for p in packets] != [p.wire for p in reopened]:
        raise RuntimeError('Persisted wire differs')
    ctx = getattr(reopened[0], 'context', None)
    if ctx is not None and (ctx.cdf is not None or any(p.context is not ctx for p in reopened)):
        raise RuntimeError('Reopened context is seeded or not shared')

    decode = decoder.decode_function_gpu
    symbols, stream_sizes = [], []
    stats = {}
    if large and not args.write_reference and ctx is None:
        raise RuntimeError('Expected a shared CDF for the geometry regression')

    def capture(cdf, parts, layers, tokens, output):
        if large:
            if (cdf.shape != (64, 1024, 33) or cdf.nbytes != 4325376 or
                    layers != 32 or tokens != 256 or output.dtype != torch.uint8 or
                    any(p.bytestream_lengths.shape != (64, 1024) for p in parts)):
                raise RuntimeError('Unexpected CDF or prefix-sum geometry')
            if ctx is not None and cdf is not ctx.cdf:
                raise RuntimeError('Decoder did not reuse the received CDF')
            if not symbols:
                stats.update(coverage(cdf, reopened[0].restore.__self__))
        result = decode(cdf, parts, layers, tokens, output)
        symbols.append(output.reshape(2 * layers, tokens, -1).cpu().clone())
        stream_sizes.append(sum(part.bytestream.nbytes for part in parts))
        return result

    with patch.object(decoder, 'decode_function_gpu', capture):
        serial, _ = replay(engine, cfg, reopened, None, 'chunk_serial', ids, suffix)
    pipelined, _ = replay(engine, cfg, packets, None, 'chunk_pipeline', ids, suffix)
    validate_blob(serial, blob)
    if len(symbols) != 16 or not torch.equal(serial, pipelined):
        raise RuntimeError('Decoded segment count or pipeline parity failed')
    actual = dict(symbols=torch.cat(symbols, dim=1), kv=serial.cpu())
    if large and actual['symbols'].shape != (64, 4096, 1024):
        raise RuntimeError('Incomplete Mistral symbols')
    info = dict(**stats, wire_bytes=sum(len(p.wire) for p in packets),
                frames=[len(p.wire) for p in packets], stream_bytes=sum(stream_sizes))
    if args.write_reference:
        torch.save(actual, args.write_reference)
        print(json.dumps(dict(baseline=BASE, **info)), flush=True)
        return
    expected = torch.load(args.reference, map_location='cpu', weights_only=True)
    for key, value in actual.items():
        ref = expected[key]
        if (ref.dtype != value.dtype or not torch.equal(ref, value)
                or not torch.equal(ref.contiguous().view(torch.uint8), value.contiguous().view(torch.uint8))):
            raise RuntimeError(f'{key} differs from {BASE}')
    del expected, actual, serial, pipelined, reopened, blob
    if args.mistral:
        rows = []
        warmup, repeats = cfg['ttft']['warmup'], cfg['ttft']['repeats']
        for i in range(warmup + repeats):
            merged, row = replay(engine, cfg, packets, 10, 'chunk_serial', ids, suffix)
            del merged
            if i >= warmup:
                rows.append(row)
        walls = [r['ttft_wall_seconds'] for r in rows]
        info.update(mean_ttft_seconds=statistics.mean(walls), stdev_ttft_seconds=statistics.stdev(walls),
                    mean_reconstruct_seconds=statistics.mean(r['reconstruct_seconds'] for r in rows),
                    ttft_seconds=walls)
    print(json.dumps(dict(bitwise_equal=True, **info)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--mistral', action='store_true')
    mode.add_argument('--geometry', choices=['small', 'mistral'], default='small')
    parser.add_argument('--source', type=Path, default=ROOT)
    parser.add_argument('--write-reference', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.source = args.source.resolve()
    if args.write_reference:
        verify(args)
        return
    # Import the exact frozen modules in their own process, including pickle
    # class resolution. Neither checkout nor the active branch is switched.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        archive = path / 'baseline.zip'
        subprocess.run(['git', 'archive', '--format=zip', '-o', str(archive), BASE,
                        'experiments', 'mini_repro', 'LMCache/lmcache'], cwd=ROOT, check=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(path)
        args.reference = path / 'reference.pt'
        command = [sys.executable, str(Path(__file__).resolve()), '--source', str(path),
                   '--write-reference', str(args.reference)]
        command.extend(['--mistral'] if args.mistral else ['--geometry', args.geometry])
        subprocess.run(command, check=True)
        verify(args)


if __name__ == '__main__':
    main()
