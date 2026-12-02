"""Full-context experiment frames. The joint-v2 wire keeps its native geometry."""
from collections import Counter
import heapq
import struct
import zlib

import numpy as np

FRAME = struct.Struct('<4s8I')
VERSION = 1
TAGS = {'huffman': b'CGHF', 'fixed_bits': b'CGFB', 'ac_count': b'CGAC',
        'compact': b'CGCB'}
SUBSTREAM = 128
LOOKUP_BITS = 10
MAX_CLASSES = 45


def seal(codec, geometry, start, count, total, body):
    return FRAME.pack(TAGS[codec], VERSION, *geometry, start, count, total,
                      zlib.crc32(body)) + body


def open_frame(wire, codec, geometry, start, count, total):
    if len(wire) <= FRAME.size:
        raise ValueError('truncated experiment frame')
    tag, version, layers, heads, dim, offset, length, full, crc = FRAME.unpack_from(wire)
    if (tag, version, (layers, heads, dim), offset, length, full) != (
            TAGS[codec], VERSION, tuple(geometry), start, count, total):
        raise ValueError('frame version, encoding, geometry or token range differs')
    if not 0 <= start < start + count <= total:
        raise ValueError('invalid experiment token range')
    body = memoryview(wire)[FRAME.size:]
    if zlib.crc32(body) != crc:
        raise ValueError('frame checksum mismatch')
    return body


def _lengths(histogram):
    smoothing = max(1, int(histogram.sum()) // 256)
    while True:
        queue = [(int(weight) + smoothing, index, [index])
                 for index, weight in enumerate(histogram[:31])]
        heapq.heapify(queue)
        lengths = np.zeros(31, np.uint8)
        for rank in range(30):
            a, _, left = heapq.heappop(queue)
            b, _, right = heapq.heappop(queue)
            symbols = left + right
            lengths[symbols] += 1
            heapq.heappush(queue, (a + b, 31 + rank, symbols))
        if lengths.max() <= LOOKUP_BITS:
            return lengths
        smoothing *= 2


def _canonical(lengths):
    codes = np.empty(31, dtype=np.uint16)
    lut = np.zeros(1 << LOOKUP_BITS, dtype='<u2')
    if len(lengths) != 31 or any(not 1 <= width <= LOOKUP_BITS for width in lengths):
        raise ValueError('invalid Huffman code lengths')
    code, previous = 0, 0
    for width, symbol in sorted((int(width), symbol) for symbol, width in enumerate(lengths)):
        code <<= width - previous
        if code >= 1 << width:
            raise ValueError('oversubscribed Huffman code')
        reversed_code = int(format(code, f'0{width}b')[::-1], 2)
        codes[symbol] = reversed_code
        lut[reversed_code::1 << width] = symbol | (width << 5)
        code += 1
        previous = width
    if code != 1 << previous:
        raise ValueError('incomplete Huffman code')
    return codes, lut


def _pack_streams(symbols, classes, codes, lengths):
    """Vectorized LSB-first packing in slices of independent channel streams."""
    offsets = np.empty(len(symbols) + 1, dtype='<u4')
    offsets[0] = 0
    parts = []
    for lo in range(0, len(symbols), 8192):
        hi = min(lo + 8192, len(symbols))
        block = symbols[lo:hi]
        cls = classes[lo:hi, None]
        widths = lengths[cls, block]
        ends = np.cumsum(widths, axis=1, dtype=np.int32)
        sizes = (ends[:, -1] + 7) // 8
        starts = np.cumsum(sizes, dtype=np.int32) - sizes
        positions = ends - widths
        indexes = starts[:, None] + (positions >> 3)
        words = codes[cls, block].astype(np.uint32) << (positions & 7)
        size = int(starts[-1] + sizes[-1])
        data = np.zeros(size + 2, dtype=np.uint8)
        # Fields never overlap in a byte. The extra bytes receive only zero.
        for byte in range(3):
            np.bitwise_or.at(data, indexes + byte, (words >> (byte * 8)).astype(np.uint8))
        parts.append(data[:size].tobytes())
        offsets[lo + 1:hi + 1] = starts + sizes + offsets[lo]
    return offsets, b''.join(parts)


def encode_huffman(symbols, scales):
    planes, tokens, channels = symbols.shape
    if symbols.dtype != np.uint8 or symbols.max() > 30:
        raise ValueError('q3 symbol outside [0, 30]')
    if scales.shape != (planes, tokens, 1) or scales.dtype != np.float16:
        raise ValueError('invalid q3 scale geometry')
    group = (np.clip(np.rint(symbols.mean(axis=1) - 15) + 4, 0, 8) * 5 +
             np.digitize(symbols.std(axis=1), [.9, 1.6, 2.5, 4])).astype(np.uint8)
    ids, classes = np.unique(group, return_inverse=True)
    classes = classes.reshape(planes, channels).astype(np.uint8)
    hist = np.zeros((len(ids), 32), dtype=np.int64)
    for plane in range(planes):
        keys = symbols[plane] + 32 * classes[plane].astype(np.int32)
        hist += np.bincount(keys.ravel(), minlength=hist.size).reshape(hist.shape)
    lengths = np.stack([_lengths(row) for row in hist])
    codes = np.stack([_canonical(row)[0] for row in lengths])
    slices = (tokens + SUBSTREAM - 1) // SUBSTREAM
    per_slice = planes * channels
    offsets = np.empty(slices * per_slice + 1, dtype='<u4')
    offsets[0] = 0
    parts = []
    for index, start in enumerate(range(0, tokens, SUBSTREAM)):
        block = symbols[:, start:start + SUBSTREAM, :].transpose(0, 2, 1)
        local, data = _pack_streams(block.reshape(per_slice, -1), classes.ravel(), codes, lengths)
        base = index * per_slice
        offsets[base + 1:base + per_slice + 1] = offsets[base] + local[1:]
        parts.append(data)
    padding = bytes(-(len(ids) * 31 + per_slice) % 4)
    return b''.join((struct.pack('<I', len(ids)), scales.astype('<f2', copy=False).tobytes(),
                     lengths.tobytes(), classes.tobytes(), padding, offsets.tobytes(), *parts))


def inspect_huffman(body, planes, tokens, channels):
    if len(body) < 4:
        raise ValueError('truncated Huffman frame')
    books, = struct.unpack_from('<I', body)
    if not 1 <= books <= MAX_CLASSES:
        raise ValueError('invalid Huffman table count')
    scales_end = 4 + 2 * planes * tokens
    classes_at = scales_end + books * 31
    classes_end = classes_at + planes * channels
    offsets_at = (classes_end + 3) & ~3
    per_slice = planes * channels
    slices = (tokens + SUBSTREAM - 1) // SUBSTREAM
    data_at = offsets_at + 4 * (slices * per_slice + 1)
    if len(body) <= data_at or any(body[classes_end:offsets_at]):
        raise ValueError('truncated or unaligned Huffman sections')
    scales = np.frombuffer(body[4:scales_end], '<f2')
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError('invalid Huffman scales')
    classes = np.frombuffer(body[classes_at:classes_end], np.uint8)
    if int(classes.max()) >= books:
        raise ValueError('Huffman table index out of range')
    lengths = np.frombuffer(body[scales_end:classes_at], np.uint8).reshape(books, 31)
    lookup = np.stack([_canonical(row)[1] for row in lengths])
    offsets = np.frombuffer(body[offsets_at:data_at], '<u4')
    if offsets[0] != 0 or offsets[-1] != len(body) - data_at:
        raise ValueError('invalid Huffman stream extent')
    for i in range(slices):
        n = min(tokens - i * SUBSTREAM, SUBSTREAM)
        a = i * per_slice
        begin, end = offsets[a:a + per_slice], offsets[a + 1:a + per_slice + 1]
        if (end <= begin).any() or (end - begin < (n + 7) // 8).any() or (
                end - begin > (n * LOOKUP_BITS + 7) // 8).any():
            raise ValueError('invalid Huffman substream offsets')
    return lookup, classes_at, offsets_at, data_at


def original_quantizer(blob):
    import torch
    from lmcache.storage_backend.serde.cachegen_encoder import torch_quant_vectorized
    layers, _, heads, n, dim = blob.shape
    planes = blob.permute(1, 0, 3, 2, 4).reshape(2 * layers, n, heads * dim)
    bins = torch.full((2 * layers,), 32., device=blob.device)
    symbols, scales = torch_quant_vectorized(bins, planes)
    return symbols.to(torch.uint8), scales


def _compact_pack(payload):
    """Repack trusted, locally prepared original q3 serialization."""
    from lmcache.storage_backend.serde.cachegen_basics import CacheGenGPUEncoderOutput
    item = CacheGenGPUEncoderOutput.from_bytes(payload)
    lengths, streams = [], []
    for segment in item.data_chunks:
        sizes = segment.bytestream_lengths.cpu().numpy()
        if sizes.min() < 1 or sizes.max() > 255:
            raise ValueError('compact arithmetic length is outside one byte')
        lengths.append(sizes.astype(np.uint8).tobytes())
        streams.append(segment.bytestream.cpu().numpy().tobytes())
    return b''.join((item.cdf.cpu().numpy().astype('<i2', copy=False).tobytes(),
                     item.max_tensors_key.cpu().numpy().tobytes(),
                     item.max_tensors_value.cpu().numpy().tobytes(),
                     *lengths, *streams))


class FullLengthCodec:
    def __init__(self):
        from experiments.joint_cuda import CudaCodec
        self.cuda = CudaCodec(Counter())

    def prepare(self, codec, block, start, total, original=None):
        from experiments.joint_codec import JointCodec
        from experiments.engine import timed
        layers, _, heads, count, dim = block.shape
        if codec == 'huffman':
            def encode():
                symbols, scales = original_quantizer(block)
                return symbols.cpu().numpy(), scales.cpu().numpy()
            fields, encode_seconds = timed(encode)
            pack = lambda: encode_huffman(*fields)
        elif codec == 'compact':
            encode_seconds = original.encode_seconds
            from experiments.chunks import unframe
            pack = lambda: _compact_pack(unframe(original.wire)[1])
        else:
            joint = JointCodec('unused', device='cuda')
            joint._cuda_backend = self.cuda
            fields, encode_seconds = timed(lambda: joint.encode_gpu(block, 3, codec, 0, count))
            pack = lambda: joint.seal(fields)
        wire, pack_seconds = timed(lambda: seal(codec, (layers, heads, dim), start, count, total, pack()))
        return wire, encode_seconds, pack_seconds

    def restore(self, codec, wire, final, start, count):
        from experiments.joint_codec import inspect_wire
        layers, _, heads, total, dim = final.shape
        body = open_frame(wire, codec, (layers, heads, dim), start, count, total)
        self.cuda.bytes_h2d = 0
        if codec == 'huffman':
            lookup, classes, offsets, data = inspect_huffman(body, 2 * layers, count, heads * dim)
            gpu_body = self.cuda._h2d(body, 'full_huffman')
            gpu_lookup = self.cuda._h2d(lookup.tobytes(), 'full_lookup', self.cuda.torch.int16)
            error = self.cuda.ext.huffman_restore(gpu_body, gpu_lookup, final, start, count,
                                                  classes, offsets, data)
            if int(error.item()):
                raise ValueError('invalid Huffman substream content')
        elif codec == 'compact':
            self._restore_compact(body, final, start, count)
        else:
            body = bytes(body)
            meta = inspect_wire(body)
            if (meta['encoding'], meta['q'], meta['shape'], meta['start'], meta['total_tokens']) != (
                    codec, 3, [layers, 2, heads, count, dim], 0, count):
                raise ValueError('nested joint codec is not the expected standalone frame')
            self.cuda.restore_fields(body, final, start, meta)

    def _restore_compact(self, body, final, start, count):
        import torchac_cuda
        t = self.cuda.torch
        layers, _, heads, _, dim = final.shape
        p, c = 2 * layers, heads * dim
        cdf_end = p * c * 33 * 2
        scale_end = cdf_end + p * count * 2
        segments = (count + 95) // 96
        data_at = scale_end + segments * p * c
        if len(body) <= data_at:
            raise ValueError('truncated compact arithmetic frame')
        cdfs = np.frombuffer(body[:cdf_end], '<u2').reshape(-1, 33)
        if ((cdfs[:, 0] != 0).any() or (cdfs[:, -1] != 65535).any() or
                (cdfs[:, 1:] <= cdfs[:, :-1]).any()):
            raise ValueError('invalid compact arithmetic CDF')
        scales = np.frombuffer(body[cdf_end:scale_end], '<f2')
        lens = np.frombuffer(body[scale_end:data_at], np.uint8).reshape(segments, -1)
        sizes = lens.sum(1).tolist()
        if (not np.isfinite(scales).all() or (scales < 0).any() or not lens.all() or
                data_at + sum(sizes) != len(body)):
            raise ValueError('invalid compact arithmetic fields')
        gpu = self.cuda._h2d(body, 'full_compact')
        cdf = gpu[:cdf_end].view(t.int16).reshape(p, c, 33)
        scales_gpu = gpu[cdf_end:scale_end].view(t.float16).reshape(p, count, 1)
        prefix = gpu[scale_end:data_at].reshape(segments, -1).cumsum(1).reshape(segments, p, c)
        symbols = t.empty((p, count, c), device=final.device, dtype=t.uint8)
        for i, size in enumerate(sizes):
            at = i * 96
            torchac_cuda.decode_fast_prefsum(cdf, gpu[data_at:data_at + size], prefix[i],
                                             symbols[:, at:at + 96])
            data_at += size
        self.cuda.ext.dequant_write(symbols, scales_gpu, final, start, 3)

    def buffer_bytes(self):
        snapshot = self.cuda.workspace_snapshot()['restore']
        return {key: sum(v for k, v in snapshot.items() if k.startswith(key + '.'))
                for key in ('cpu', 'gpu')}
