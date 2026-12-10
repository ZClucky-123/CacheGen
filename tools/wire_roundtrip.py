"""Run directly without importing the optional LMCache backends or CUDA codec."""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

import torch


def load_basics():
    path = Path(__file__).resolve().parents[1] / 'LMCache/lmcache/storage_backend/serde/cachegen_basics.py'
    spec = importlib.util.spec_from_file_location('wire_basics', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # Pickle resolves classes by module name.
    utils = ModuleType('lmcache.utils')
    utils._lmcache_nvtx_annotate = lambda fn: fn
    with patch.dict(sys.modules, {'lmcache.utils': utils}):
        spec.loader.exec_module(module)
    return module


basics = load_basics()


def sample(cdf, dtype):
    segments = []
    for tokens in (96, 96, 64):
        lengths = torch.randint(1, 36, (64, 1024), dtype=dtype)
        lengths[0, :256] = torch.arange(256, dtype=dtype)
        stream = torch.randint(256, (int(lengths.sum()),), dtype=torch.uint8)
        segments.append(basics.CacheGenGPUBytestream(stream, lengths, tokens))
    maxima = [torch.rand(32, 256, 1, dtype=torch.float16) for _ in range(2)]
    return basics.CacheGenGPUEncoderOutput(segments, cdf, *maxima, 8, 128)


def same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b.cpu())


def check(expected, actual):
    assert (actual.num_heads, actual.head_size) == (8, 128)
    same(expected.cdf, actual.cdf)
    same(expected.max_tensors_key, actual.max_tensors_key)
    same(expected.max_tensors_value, actual.max_tensors_value)
    assert len(actual.data_chunks) == len(expected.data_chunks)
    for src, dst in zip(expected.data_chunks, actual.data_chunks):
        assert src.ntokens == dst.ntokens
        same(src.bytestream, dst.bytestream)
        same(src.bytestream_lengths, dst.bytestream_lengths)


def main():
    torch.manual_seed(274)
    torch.set_num_threads(2)
    cdf = torch.randint(-32768, 32768, (64, 1024, 33), dtype=torch.int16)
    for invalid in (-1, 256):
        try:
            basics.check_lengths(torch.tensor([invalid], dtype=torch.int32))
        except OverflowError:
            continue
        raise AssertionError('length overflow accepted')
    original = sample(cdf, torch.int32)
    before = len(original.to_bytes())
    for part in original.data_chunks:
        wide = part.bytestream_lengths
        basics.check_lengths(wide)
        part.bytestream_lengths = wide.to(torch.uint8)
        same(wide, part.bytestream_lengths.int())
        same(wide.flatten().cumsum(0), part.bytestream_lengths.flatten().cumsum(0))
    print('4K length bytes saved', 16 * 3 * 64 * 1024 * 3,
          'serialized delta', 16 * (before - len(original.to_bytes())))
    for dtype in (torch.int32, torch.uint8):
        src = sample(cdf, dtype)
        wire = src.to_bytes()
        check(src, type(src).from_bytes(bytearray(wire)))
        corrupt = bytearray(wire)
        offset = basics._SEGMENT.unpack_from(wire, basics._HEADER.size)[1]
        corrupt[basics._HEADER.size + 3 * basics._SEGMENT.size + offset] ^= 1
        for bad in (corrupt, wire[:-1], b'CGV3' + wire[4:], wire[:4] + b'X' + wire[5:],
                    wire[:36] + bytes(4) + wire[40:]):
            try:
                type(src).from_bytes(bad)
            except ValueError:
                continue
            raise AssertionError('corrupt frame accepted')
        print(dtype, len(wire), 'OK')

    shared = None
    for index in range(16):
        src = sample(cdf, torch.uint8)
        wire = src.to_bytes(include_cdf=index == 0)
        if index:
            assert len(src.to_bytes()) - len(wire) == cdf.nbytes
            for invalid in (None, shared[:, :, :-1]):
                try:
                    type(src).from_bytes(wire, external_cdf=invalid)
                except ValueError:
                    continue
                raise AssertionError('absent or incompatible CDF accepted')
        out = type(src).from_bytes(bytearray(wire), external_cdf=shared)
        check(src, out)
        if index:
            assert out.cdf is shared
        shared = out.cdf
    print('16 frames, one embedded CDF, 15 external references OK')


if __name__ == '__main__':
    main()
