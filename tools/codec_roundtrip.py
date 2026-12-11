"""V-2. Run from any checkout with this script and the real CUDA extension.

python tools/codec_roundtrip.py                    # small local Llama prefill
python tools/codec_roundtrip.py --geometry mistral # random weights, full KV geometry
python tools/codec_roundtrip.py --mistral          # frozen 4K case and TTFT
Use --source DIR to measure another checkout with this same harness.
Use --expect-shared-cdf for revisions that transmit one CDF per context.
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


def describe_wire(packets, header, lengths):
    prefixes = []
    for packet in packets:
        _, metadata_bytes, _ = header.unpack_from(packet.wire)
        start = header.size + metadata_bytes
        prefixes.append(packet.wire[start:start + 8])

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


def capture_replay(replay, decoder, *args):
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


def verify(args):
    sys.path[:0] = [str(args.source), str(args.source / 'LMCache')]
    import torch
    from experiments.config import load_config
    from experiments.engine import Engine, validate_blob
    from experiments.chunks import HEADER, prepare
    from experiments.ttft import replay, _persist, _load
    from lmcache.storage_backend.serde import cachegen_decoder as decoder

    torch.manual_seed(274)
    cfg = load_config(ROOT / 'experiments/configs/larger-mistral.json')
    torch.set_num_threads(cfg['cpu_threads'])
    mistral_geometry = args.mistral or args.geometry == 'mistral'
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
    wire_format = describe_wire(packets, HEADER, [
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
        rows = []
        warmup, repeats = cfg['ttft']['warmup'], cfg['ttft']['repeats']
        for i in range(warmup + repeats):
            label = f'timed[{i - warmup + 1}]' if i >= warmup else f'warmup[{i + 1}]'
            row, frames, actual = checked_replay(packets, 10, 'chunk_serial', label)
            del frames
            if i >= warmup:
                compare_tensors(actual, expected, label, comparisons)
                rows.append(row)
            del actual
        walls = [r['ttft_wall_seconds'] for r in rows]
        info.update(mean_ttft_seconds=statistics.mean(walls), stdev_ttft_seconds=statistics.stdev(walls),
                    mean_reconstruct_seconds=statistics.mean(r['reconstruct_seconds'] for r in rows),
                    ttft_seconds=walls)
    print(json.dumps(dict(bitwise_equal=bool(comparisons) and all(comparisons.values()),
                          compared=list(comparisons), **info)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--mistral', action='store_true')
    mode.add_argument('--geometry', choices=['small', 'mistral'], default='small')
    parser.add_argument('--expect-shared-cdf', action='store_true')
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
