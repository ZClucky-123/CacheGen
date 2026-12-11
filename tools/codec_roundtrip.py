"""V-2. Run from any checkout with this script and the real CUDA extension.

python tools/codec_roundtrip.py                    # small local Llama prefill
python tools/codec_roundtrip.py --geometry mistral # random weights, full KV geometry
python tools/codec_roundtrip.py --mistral          # frozen 4K case and TTFT
python tools/codec_roundtrip.py --whole           # frozen quality-gate inputs
Use --source DIR to measure another checkout with this same harness.
Use --expect-shared-cdf for revisions that transmit one CDF per context.
"""
import argparse
from contextlib import contextmanager
import hashlib
import inspect
from itertools import product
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
CONFIG = ROOT / 'experiments/configs/larger-mistral.json'
SELECTION = ROOT / 'results/mistral/larger/v3-larger-stable-20261025/selection.json'
MODES = ('chunk_serial', 'chunk_pipeline')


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


def describe_wire(prefixes, lengths):
    dtypes = {str(length.dtype).removeprefix('torch.') for length in lengths}
    if len(dtypes) != 1 or not dtypes <= {'int32', 'uint8'}:
        raise RuntimeError(f'Unexpected wire length dtypes: {dtypes}')
    length_dtype = dtypes.pop()
    if all(prefix.startswith(b'CGF1') for prefix in prefixes):
        width = 1 if length_dtype == 'uint8' else 4
        if any(len(prefix) != 8 or prefix[4] != 1 or prefix[6] != width for prefix in prefixes):
            raise RuntimeError('CGF1 header disagrees with decoded length dtype')
        # Version, scale dtype, length width, then the embedded-CDF flag.
        flags = [prefix[7] for prefix in prefixes]
        if all(flag == 1 for flag in flags):
            cdf_mode = 'per_frame'
        elif flags == [1] + [0] * (len(flags) - 1):
            cdf_mode = 'shared'
        else:
            raise RuntimeError('Unexpected CGF1 CDF placement')
        return dict(container='CGF1', length_dtype=length_dtype, cdf_mode=cdf_mode)
    if all(prefix.startswith(b'\x80') for prefix in prefixes):
        return dict(container='pickle', length_dtype=length_dtype, cdf_mode='per_frame')
    raise RuntimeError('Unexpected or mixed wire containers')


@contextmanager
def capture_decode(decoder):
    decode = decoder.decode_function_gpu
    output_type = decoder.CacheGenGPUEncoderOutput
    from_bytes = output_type.from_bytes
    frames, scales = [], []

    def capture_scales(*args, **kwargs):
        restored = from_bytes(*args, **kwargs)
        scales.append((restored.max_tensors_key, restored.max_tensors_value))
        return restored

    def capture_symbols(cdf, parts, layers, tokens, output):
        result = decode(cdf, parts, layers, tokens, output)
        frames.append((cdf, parts, layers, tokens, output))
        return result

    # Each packet owns its decoder buffer. Keep references until replay returns,
    # then check them before another replay can overwrite them. No tensor copies,
    # comparisons, or coverage statistics are performed inside the timing window.
    with patch.object(output_type, 'from_bytes', staticmethod(capture_scales)), \
            patch.object(decoder, 'decode_function_gpu', capture_symbols):
        yield frames, scales


def capture_replay(replay, decoder, *args):
    with capture_decode(decoder) as (frames, scales):
        kv, row = replay(*args)
    return kv, row, frames, scales


def decoded_tensors(kv, frames, scales, packets, mistral_geometry, run):
    import torch

    if len(packets) != 16 or len(frames) != len(packets) or len(scales) != len(packets):
        raise RuntimeError(f'{run}: incomplete decoded frames or quantization scales')
    ctx = getattr(packets[0], 'context', None)
    symbols = []
    for cdf, parts, layers, tokens, output in frames:
        if mistral_geometry and (
                cdf.shape != (64, 1024, 33) or cdf.nbytes != 4325376 or
                layers != 32 or tokens != 256 or output.dtype != torch.uint8 or
                any(p.bytestream_lengths.shape != (64, 1024) for p in parts)):
            raise RuntimeError(f'{run}: unexpected CDF or prefix-sum geometry')
        if mistral_geometry and ctx is not None and cdf is not ctx.cdf:
            raise RuntimeError(f'{run}: decoder did not reuse the received CDF')
        symbols.append(output.reshape(2 * layers, tokens, -1))
    if mistral_geometry and any(s.shape != (64, 256, 1024) for s in symbols):
        raise RuntimeError(f'{run}: incomplete Mistral symbols for (64, 4096, 1024) context')
    keys, values = zip(*scales)
    return dict(symbols=symbols, kv=(kv,), max_tensors_key=keys, max_tensors_value=values)


def compare_tensors(actual, expected, run, comparisons):
    import torch

    for key, tensors in actual.items():
        reference = expected[key]
        label = f'{run}.{key}'
        if len(tensors) != len(reference):
            raise RuntimeError(f'{label}: tensor count differs from {BASE}')
        matches = []
        for frame, (value, ref) in enumerate(zip(tensors, reference)):
            value = value.cpu()
            equal = (ref.shape == value.shape and ref.dtype == value.dtype and torch.equal(ref, value)
                     and torch.equal(ref.contiguous().view(torch.uint8),
                                     value.contiguous().view(torch.uint8)))
            if not equal:
                raise RuntimeError(f'{label}[{frame}] differs from {BASE}')
            matches.append(equal)
        comparisons[label] = all(matches)


def tensor_identity(tensor):
    import torch

    # Hash the complete byte representation, along with shape and dtype.
    raw = tensor.contiguous().view(torch.uint8).cpu().numpy()
    return dict(shape=list(tensor.shape), dtype=str(tensor.dtype),
                sha256=hashlib.sha256(raw).hexdigest())


def verify_whole(args, engine, decoder, validate_blob, selected):
    import torch

    # These are exactly the two input sets used to compute quality.csv acceptance.
    references = {} if args.write_reference else json.loads(args.reference.read_text(encoding='utf8'))
    for kind, field in (('quality', 'context_ids'), ('controlled', 'input_ids')):
        for case in selected[kind]:
            ids = case[field]
            case_id = case['case_id']
            methods = [f'cachegen{level}' for level in (1, 2, 3)]
            if args.whole_keys:
                methods = [method for method in methods if f'{kind}/{case_id}/{method}' in args.whole_keys]
            if not methods:
                continue
            blob = engine.prefill(ids)
            raw_identity = tensor_identity(blob)
            for method in methods:
                key = f'{kind}/{case_id}/{method}'
                payload, _, restore = engine.encode(blob, method)
                with capture_decode(decoder) as (frames, scales):
                    kv = restore(payload)
                if len(frames) != 1 or len(scales) != 1:
                    raise RuntimeError(f'{key}: whole restore must decode one frame')
                cdf, parts, layers, tokens, symbols = frames[0]
                if (layers != blob.shape[0] or tokens != len(ids) or symbols.dtype != torch.uint8 or
                        symbols.numel() != 2 * layers * tokens * cdf.shape[1] or
                        sum(part.ntokens for part in parts) != tokens):
                    raise RuntimeError(f'{key}: unexpected whole-frame decode geometry')
                validate_blob(kv, blob)
                max_key, max_value = scales[0]
                tensors = dict(raw_kv=raw_identity, symbols=tensor_identity(symbols),
                               kv=tensor_identity(kv), max_tensors_key=tensor_identity(max_key),
                               max_tensors_value=tensor_identity(max_value))
                info = dict(wire_bytes=len(payload), kv_mae=float((blob - kv).abs().float().mean()),
                            wire_format=describe_wire([payload[:8]], [p.bytestream_lengths for p in parts]),
                            tensors=tensors)
                if args.write_reference:
                    references[key] = info
                else:
                    reference = references[key]
                    for name, identity in tensors.items():
                        if reference['tensors'][name] != identity:
                            raise RuntimeError(f'{key}.{name}: tensor bytes differ from {BASE}')
                    if info['kv_mae'] != reference['kv_mae']:
                        raise RuntimeError(f'{key}: KV MAE differs from {BASE}')
                    print(json.dumps(dict(
                        step='whole', baseline=BASE, kind=kind, case_id=case_id, context_tokens=tokens,
                        method=method, bitwise_equal=True, compared=list(tensors),
                        baseline_wire_bytes=reference['wire_bytes'],
                        wire_delta_bytes=info['wire_bytes'] - reference['wire_bytes'],
                        baseline_kv_mae=reference['kv_mae'],
                        baseline_wire_format=reference['wire_format'],
                        baseline_tensors=reference['tensors'], **info)), flush=True)
                del payload, restore, kv, frames, scales, cdf, parts, symbols, max_key, max_value
            del blob
            print(f'Whole {kind}/{case_id}: all levels complete', file=sys.stderr, flush=True)
    if args.write_reference:
        args.write_reference.write_text(json.dumps(references), encoding='utf8')


def verify(args):
    sys.path[:0] = [str(args.source), str(args.source / 'LMCache')]
    import torch
    from experiments.config import load_config
    from experiments.engine import Engine, validate_blob
    from experiments.chunks import HEADER, prepare
    from experiments.ttft import replay, _persist, _load
    from lmcache.storage_backend.serde import cachegen_decoder as decoder

    cfg = load_config(CONFIG)
    torch.set_num_threads(cfg['cpu_threads'])
    torch.manual_seed(cfg['seed'] if args.whole else 274)
    if args.whole:
        selected = json.loads(SELECTION.read_text(encoding='utf8'))
        engine = Engine(cfg['model'], execution=cfg['execution'])
        verify_whole(args, engine, decoder, validate_blob, selected)
        return

    mistral_geometry = args.mistral or args.geometry == 'mistral'
    if args.mistral:
        cases = json.loads(SELECTION.read_text(encoding='utf8'))['ttft']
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
    if mistral_geometry and (blob.shape != (32, 2, 8, 4096, 128) or blob.dtype != torch.float16):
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
    if args.expect_shared_cdf and ctx is None:
        raise RuntimeError('Expected a shared CDF for this revision')

    def checked_replay(run_packets, bandwidth, mode, label):
        kv, row, frames, scales = capture_replay(
            replay, decoder, engine, cfg, run_packets, bandwidth, mode, ids, suffix)
        return row, frames, decoded_tensors(
            kv, frames, scales, run_packets, mistral_geometry, label)

    _, frames, actual = checked_replay(reopened, None, 'chunk_serial', 'serial')
    validate_blob(actual['kv'][0], blob)
    del blob
    stats = {}
    if mistral_geometry:
        stats = coverage(frames[0][0], reopened[0].restore.__self__)
    prefixes = []
    for packet in packets:
        _, metadata_bytes, _ = HEADER.unpack_from(packet.wire)
        start = HEADER.size + metadata_bytes
        prefixes.append(packet.wire[start:start + 8])
    wire_format = describe_wire(prefixes, [
        part.bytestream_lengths for _, parts, _, _, _ in frames for part in parts])
    if (wire_format['cdf_mode'] == 'shared') != (ctx is not None):
        raise RuntimeError('Receiver context disagrees with wire CDF placement')
    info = dict(**stats, wire_bytes=sum(len(p.wire) for p in packets),
                frames=[len(p.wire) for p in packets],
                stream_bytes=sum(part.bytestream.nbytes
                                 for _, parts, _, _, _ in frames for part in parts),
                wire_format=wire_format)
    del frames, reopened, ctx
    comparisons = {}
    if args.write_reference:
        expected = {key: tuple(tensor.cpu() for tensor in tensors) for key, tensors in actual.items()}
    else:
        expected = torch.load(args.reference, map_location='cpu', weights_only=True)
        compare_tensors(actual, expected, 'serial', comparisons)
    del actual
    _, frames, actual = checked_replay(packets, None, 'chunk_pipeline', 'pipeline')
    del frames
    compare_tensors(actual, expected, 'pipeline', comparisons)
    del actual
    if args.write_reference:
        torch.save(expected, args.write_reference)
        print(json.dumps(dict(baseline=BASE, **info)), flush=True)
        return
    if args.mistral:
        conditions = (product(cfg['ttft']['bandwidth_gbps'], MODES) if args.sweep else
                      args.condition or [(args.bandwidth, args.mode)])
        untimed_comparisons = dict(comparisons)
        warmup, repeats = cfg['ttft']['warmup'], cfg['ttft']['repeats']
        for bandwidth, mode in conditions:
            comparisons = dict(untimed_comparisons)
            rows = []
            for i in range(warmup + repeats):
                label = f'timed[{i - warmup + 1}]' if i >= warmup else f'warmup[{i + 1}]'
                row, frames, actual = checked_replay(packets, bandwidth, mode, label)
                del frames
                if i >= warmup:
                    compare_tensors(actual, expected, label, comparisons)
                    rows.append(row)
                del actual
            walls = [r['ttft_wall_seconds'] for r in rows]
            reconstruction = [r['reconstruct_seconds'] for r in rows]
            print(json.dumps(dict(
                bitwise_equal=all(comparisons.values()), compared=list(comparisons),
                bandwidth=bandwidth, mode=mode, warmup=warmup, repeats=repeats,
                mean_ttft_seconds=statistics.mean(walls), stdev_ttft_seconds=statistics.stdev(walls),
                mean_reconstruct_seconds=statistics.mean(reconstruction),
                ttft_seconds=walls, reconstruct_seconds=reconstruction, **info)), flush=True)
    else:
        print(json.dumps(dict(bitwise_equal=bool(comparisons) and all(comparisons.values()),
                              compared=list(comparisons), **info)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--mistral', action='store_true')
    mode.add_argument('--whole', action='store_true')
    mode.add_argument('--geometry', choices=['small', 'mistral'], default='small')
    bandwidths = json.loads(CONFIG.read_text(encoding='utf8'))['ttft']['bandwidth_gbps']
    parser.add_argument('--bandwidth', type=float, choices=bandwidths, default=10)
    parser.add_argument('--mode', choices=MODES, default='chunk_serial')
    parser.add_argument('--sweep', action='store_true', help='measure every configured bandwidth and mode')
    parser.add_argument('--condition', nargs=2, action='append', metavar=('GBPS', 'MODE'),
                        help='measure only these repeatable Mistral bandwidth and mode pairs')
    parser.add_argument('--whole-keys', type=Path,
                        help='JSON list of kind/case_id/method keys to check in whole mode')
    parser.add_argument('--expect-shared-cdf', action='store_true')
    parser.add_argument('--source', type=Path, default=ROOT)
    parser.add_argument('--write-reference', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.sweep and not args.mistral:
        parser.error('--sweep requires --mistral')
    if args.condition:
        if not args.mistral or args.sweep:
            parser.error('--condition requires --mistral without --sweep')
        supported = {(str(float(bw)), mode): (bw, mode) for bw, mode in product(bandwidths, MODES)}
        try:
            args.condition = [supported[str(float(bw)), mode] for bw, mode in args.condition]
        except (KeyError, ValueError):
            parser.error('--condition must name a configured bandwidth and chunk mode')
    whole_keys_path = args.whole_keys
    if whole_keys_path:
        if not args.whole:
            parser.error('--whole-keys requires --whole')
        keys = json.loads(whole_keys_path.read_text(encoding='utf8'))
        if not isinstance(keys, list) or not keys or not all(isinstance(key, str) for key in keys):
            parser.error('--whole-keys must contain a nonempty JSON list of strings')
        selected = json.loads(SELECTION.read_text(encoding='utf8'))
        valid = {f'{kind}/{case["case_id"]}/cachegen{level}'
                 for kind in ('quality', 'controlled') for case in selected[kind] for level in (1, 2, 3)}
        args.whole_keys = set(keys)
        if len(args.whole_keys) != len(keys) or not args.whole_keys <= valid:
            parser.error('--whole-keys contains duplicate or unknown keys')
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
        args.reference = path / ('reference.json' if args.whole else 'reference.pt')
        command = [sys.executable, str(Path(__file__).resolve()), '--source', str(path),
                   '--write-reference', str(args.reference)]
        if args.whole:
            command.append('--whole')
            if whole_keys_path:
                command.extend(['--whole-keys', str(whole_keys_path.resolve())])
        else:
            command.extend(['--mistral'] if args.mistral else ['--geometry', args.geometry])
        subprocess.run(command, check=True, stdout=sys.stderr)
        verify(args)


if __name__ == '__main__':
    main()
