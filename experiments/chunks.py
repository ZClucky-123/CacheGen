"""Shared application chunks and byte-counted wire envelopes."""
import hashlib
import json
import struct
from dataclasses import dataclass, replace
from functools import cached_property
from dataclasses import asdict
import torch
from experiments.engine import timed

HEADER = struct.Struct('!4sIQ')
MAGIC = b'CGV3'
from lmcache.storage_backend.serde.cachegen_basics import (
    CACHEGEN_SAFE_ENCODE_TOKENS as INTERNAL_SEGMENT_TOKENS,
    CACHEGEN_GPU_MAX_TOKENS_PER_CHUNK as KERNEL_MAX_SEGMENT_TOKENS,
    _HEADER as CGF1_HEADER,
    _SEGMENT as CGF1_SEGMENT,
)


def frame(payload, metadata, *, metadata_size=None):
    meta = {**metadata, 'payload_bytes': len(payload)}
    encoded = json.dumps(meta, sort_keys=True, separators=(',', ':')).encode('utf-8')
    if metadata_size is not None:
        encoded = encoded.ljust(metadata_size, b' ')
    return HEADER.pack(MAGIC, len(encoded), len(payload)) + encoded + payload


def unframe(wire):
    if len(wire) < HEADER.size:
        raise ValueError('Truncated frame header')
    magic, metadata_bytes, payload_bytes = HEADER.unpack_from(wire)
    if magic != MAGIC or len(wire) != HEADER.size + metadata_bytes + payload_bytes:
        raise ValueError('Invalid complete message size/magic')
    metadata = json.loads(bytes(wire[HEADER.size:HEADER.size + metadata_bytes]))
    if metadata['payload_bytes'] != payload_bytes:
        raise ValueError('Payload size differs from metadata')
    payload = wire[HEADER.size + metadata_bytes:]
    # Only text token repair needs a decode() method.
    return metadata, bytes(payload) if metadata.get('method') == 'text' else payload


@dataclass(eq=False)
class DecodeContext:
    cdf: torch.Tensor | None = None


@dataclass(frozen=True)
class PreparedChunk:
    index: int
    start: int
    end: int
    method: str
    wire: bytes
    restore: object
    encode_seconds: float
    metadata: dict
    total_tokens: int = 0
    context: DecodeContext | None = None

    @cached_property
    def sha256(self):
        return hashlib.sha256(self.wire).hexdigest()


def prepare_chunk(engine, ids, blob, method, index, start, end, *,
                  context=None, cdf=None, setup_seconds=0., include_cdf=None):
    if method == 'text':
        payload, seconds = timed(lambda: engine.text_payload(ids[start:end]))
        restore = engine.restore_text
    elif context is not None or include_cdf is not None:
        encoder, decoder = engine.codec(end - start, int(method[-1]))
        payload, seconds = timed(lambda: encoder.to_bytes(
            blob[:, :, :, start:end, :], cdf=cdf,
            include_cdf=index == 0 if include_cdf is None else include_cdf))
        restore = decoder.from_bytes
    else:
        payload, seconds, restore = engine.encode(blob[:, :, :, start:end, :], method)
    meta = {'chunk_index': index, 'token_start': start, 'token_end': end,
            'method': method, 'shape': list(blob[:, :, :, start:end, :].shape),
            'dtype': str(blob.dtype),
            'quantization_schedule': asdict(engine.codec_schedule(int(method[-1]))) if method.startswith('cachegen') else None,
            'internal_segment_max_tokens': KERNEL_MAX_SEGMENT_TOKENS if method.startswith('cachegen') else None,
            'internal_segment_target_tokens': INTERNAL_SEGMENT_TOKENS if method.startswith('cachegen') else None,
            'internal_segment_tokens': [min(INTERNAL_SEGMENT_TOKENS, end - start - i)
                for i in range(0, end - start, INTERNAL_SEGMENT_TOKENS)] if method.startswith('cachegen') else []}
    wire, frame_seconds = timed(lambda: frame(payload, meta))
    meta['payload_bytes'] = len(payload)
    return PreparedChunk(index, start, end, method, wire, restore,
                         seconds + frame_seconds + setup_seconds, meta, len(ids), context)


def reference_cdf_chunk(packet):
    """Derive the external-CDF variant from an already encoded inline CGF1 frame."""
    _, metadata_size, _ = HEADER.unpack_from(packet.wire)
    metadata, payload = unframe(packet.wire)
    header = list(CGF1_HEADER.unpack_from(payload))
    magic, version, _, width, flags, layers, heads, dim, bins, _, count = header
    body_start = CGF1_HEADER.size + count * CGF1_SEGMENT.size
    cdf_bytes = 4 * layers * heads * dim * bins
    if ((magic, version, flags) != (b'CGF1', 1, 1) or width not in (1, 4) or
            not cdf_bytes or cdf_bytes % width or body_start + cdf_bytes >= len(payload)):
        raise ValueError('Expected a complete inline CGF1 frame')
    header[4] = 0
    prefix = bytearray(CGF1_HEADER.pack(*header))
    for start in range(CGF1_HEADER.size, body_start, CGF1_SEGMENT.size):
        tokens, offset, length = CGF1_SEGMENT.unpack_from(payload, start)
        prefix.extend(CGF1_SEGMENT.pack(tokens, offset - cdf_bytes, length))
    payload = b''.join((prefix, payload[body_start + cdf_bytes:]))
    metadata['payload_bytes'] = len(payload)
    # Padding the shorter metadata keeps the wire delta equal to the CDF size
    # even when removing the CDF changes the digit count of payload_bytes.
    wire = frame(payload, metadata, metadata_size=metadata_size)
    if len(packet.wire) - len(wire) != cdf_bytes:
        raise ValueError('Reference frame size differs from inline size minus CDF')
    return replace(packet, wire=wire, metadata=metadata), cdf_bytes


def prepare(engine, ids, blob, method, chunk_size):
    context = cdf = None
    setup = 0.
    if method.startswith('cachegen') and chunk_size < len(ids):
        encoder, _ = engine.codec(chunk_size, int(method[-1]))
        cdf, setup = timed(lambda: encoder.context_cdf(blob))
        context = DecodeContext()  # Never seed the receiver with sender-side tensors.
    return tuple(prepare_chunk(engine, ids, blob, method, index, start, min(start + chunk_size, len(ids)),
                               context=context, cdf=cdf, setup_seconds=setup if index == 0 else 0.)
                 for index, start in enumerate(range(0, len(ids), chunk_size)))


def _append(merged, decoded, start, end, total):
    if not start and end == total:
        return decoded
    # Only extend our own allocation. Adaptive calibration may supply a view
    # into the original source KV, which must never be overwritten.
    storage = getattr(merged, '_cachegen_storage', None)
    if storage is None:
        shape = list(decoded.shape)
        shape[3] = total
        storage = decoded.new_empty(shape)
        if start:
            storage.narrow(3, 0, start).copy_(merged)
    storage.narrow(3, start, end - start).copy_(decoded)
    if end == total:
        return storage
    prefix = storage.narrow(3, 0, end)
    # A prefix exposes exactly the written tokens, also under inference_mode
    # where tensor._base is unavailable. No allocation survives the replay.
    prefix._cachegen_storage = storage
    return prefix


def restore_chunk(engine, prepared, wire, merged, *, context=None, first=None):
    meta, payload = unframe(wire)
    if meta != prepared.metadata:
        raise ValueError('Chunk order, token range, method or shape differs')
    previous = 0 if merged is None else merged.shape[3]
    if previous != prepared.start:
        raise ValueError('Restoration has a missing or duplicated prefix')
    if prepared.method == 'text':
        ids = prepared.restore(payload)  # Actual receiver-side tokenization/repair.
        if len(ids) != prepared.end - prepared.start:
            raise ValueError('Text chunk token count differs')
        result = engine.prefill(ids, merged)
    else:
        context = prepared.context if context is None else context
        if context is None:
            decoded = prepared.restore(payload)
        else:
            decoded = prepared.restore(payload, context=context,
                                       first=prepared.index == 0 if first is None else first)
        if list(decoded.shape) != meta['shape']:
            raise ValueError('Decoded chunk geometry differs')
        result = _append(merged, decoded, prepared.start, prepared.end,
                         prepared.total_tokens or prepared.end)
    if result.shape[3] != prepared.end:
        raise ValueError('Chunk restoration lost the tail')
    return result


def preparation_metadata(chunks):
    return {'prepared_payload_sha256': [c.sha256 for c in chunks],
            'bytes': sum(len(c.wire) for c in chunks),
            'offline_encode_seconds': sum(c.encode_seconds for c in chunks),
            'application_chunk_count': len(chunks),
            'application_chunks': [{**c.metadata, 'message_bytes': len(c.wire),
                                     'envelope_bytes': len(c.wire) - c.metadata['payload_bytes']} for c in chunks]}
