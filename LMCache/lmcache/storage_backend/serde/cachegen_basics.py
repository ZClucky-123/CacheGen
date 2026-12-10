import torch
import io
import pickle
import struct
import numpy as np
from dataclasses import dataclass
from typing import List
from lmcache.utils import _lmcache_nvtx_annotate
import os
CACHEGEN_GPU_MAX_TOKENS_PER_CHUNK = 256
# The CUDA kernel's shared output capacity is 256 BYTES per channel, not
# 256 arbitrary symbols. Its CDF has 16-bit precision: a rare symbol can cost
# 16 bits even though the alphabet needs only 4/5 bits. Keep ample termination
# headroom without modifying CUDA kernels or their supported symbol range.
CACHEGEN_GPU_OUTPUT_BYTES_PER_CHANNEL = 256
CACHEGEN_SAFE_ENCODE_TOKENS = 96

@dataclass
class CacheGenConfig:
    # TODO: move this class to another file like "cachegen_basics.py"
    key_first_layers: int
    key_second_layers: int
    key_third_layers: int
    key_first_bins: int
    key_second_bins: int
    key_third_bins: int
    value_first_layers: int
    value_first_bins: int
    value_second_bins: int

    def __getitem__(self, key: str) -> int:
        return getattr(self, key)

    @staticmethod
    def from_model_name(model_name: str) -> "CacheGenConfig":
        if model_name == "TinyLlama/TinyLlama-1.1B-Chat-v1.0":
            # Exploratory 22-layer schedule scaled from the 32-layer 7B setting.
            # It has not been calibrated in the paper.
            level = os.environ.get("QUANT_LEVEL", "2")
            if level not in {"1", "2", "3"}:
                raise ValueError(f"Unsupported TinyLlama QUANT_LEVEL: {level}")
            key_bins = {"1": (16, 16, 12), "2": (32, 16, 16), "3": (32, 32, 32)}[level]
            value_bins = {"1": (16, 12), "2": (32, 16), "3": (32, 32)}[level]
            return CacheGenConfig(
                key_first_layers=7,
                key_second_layers=14,
                key_third_layers=22,
                key_first_bins=key_bins[0],
                key_second_bins=key_bins[1],
                key_third_bins=key_bins[2],
                value_first_layers=2,
                value_first_bins=value_bins[0],
                value_second_bins=value_bins[1],
            )
        family_7b = ["mistralai/Mistral-7B-Instruct-v0.2",
                     "mistral-community/Mistral-7B-v0.2",
                      "lmsys/longchat-7b-16k"]
        family_70b = ["Yukang/LongAlpaca-70B-16k"]
        if "Mistral-7B" in model_name: # This is a hack for now
            if os.environ["QUANT_LEVEL"] == "1":
                return CacheGenConfig(
                    key_first_layers=10,
                    key_second_layers=20,
                    key_third_layers=32,
                    key_first_bins=16,
                    key_second_bins=16,
                    key_third_bins=12,
                    value_first_layers=2,
                    value_first_bins=16,
                    value_second_bins=12
                )
            if os.environ["QUANT_LEVEL"] == "2":
                return CacheGenConfig(
                    key_first_layers=10,
                    key_second_layers=20,
                    key_third_layers=32,
                    key_first_bins=32,
                    key_second_bins=16,
                    key_third_bins=16,
                    value_first_layers=2,
                    value_first_bins=32,
                    value_second_bins=16
                )
            if os.environ["QUANT_LEVEL"] == "3":
                return CacheGenConfig(
                    key_first_layers=10,
                    key_second_layers=20,
                    key_third_layers=32,
                    key_first_bins=32,
                    key_second_bins=32,
                    key_third_bins=32,
                    value_first_layers=2,
                    value_first_bins=32,
                    value_second_bins=32
                )
            
            
        elif model_name in family_7b:
            return CacheGenConfig(
                key_first_layers=10,
                key_second_layers=20,
                key_third_layers=32,
                key_first_bins=32,
                key_second_bins=16,
                key_third_bins=16,
                value_first_layers=2,
                value_first_bins=32,
                value_second_bins=16
            )
        elif model_name in family_70b:
            return CacheGenConfig(
                key_first_layers=20,
                key_second_layers=40,
                key_third_layers=80,
                key_first_bins=32,
                key_second_bins=32,
                key_third_bins=16,
                value_first_layers=20,
                value_first_bins=32,
                value_second_bins=16
            )
        else:
            raise ValueError(f"Model {model_name} is not supported")

@dataclass
class CacheGenEncoderOutput:
    # TODO: maybe use numpy array so that we can directly tobytes() and frombuffer() to have a better performance
    bytestream: bytes
    start_indices: torch.Tensor
    cdf: torch.Tensor
    max_tensors_key: torch.Tensor
    max_tensors_value: torch.Tensor
    num_heads: int
    head_size: int

    def __getitem__(self, key: str) -> int:
        return getattr(self, key)

    def to_bytes(self) -> bytes:
        """ Save the output to a file """
        with io.BytesIO() as f:
            #torch.save(self, f)
            pickle.dump(self, f)
            return f.getvalue()

    @staticmethod
    def from_bytes(bs: bytes) -> "CacheGenEncoderOutput":
        with io.BytesIO(bs) as f:
            return pickle.load(f)

def check_lengths(output_lengths):
    # encode_fast_new writes through an int32 accessor. Check before narrowing.
    if not (output_lengths.max() <= 255 and output_lengths.min() >= 0):
        raise OverflowError('Arithmetic stream length outside uint8 range')


@dataclass
class CacheGenGPUBytestream:
    bytestream: torch.Tensor
    bytestream_lengths: torch.Tensor  # [nlayers, nchannels]
    ntokens: int

    def __getitem__(self, key: str) -> int:
        return getattr(self, key)

# Little-endian CGF1: magic/version, scale type, length width, flags,
# layers, heads, head width, CDF width, tokens and segment count.
# Body: CDF, K/V scales, then [lengths, stream] for each segment.
_HEADER = struct.Struct('<4s4B6I')
_SEGMENT = struct.Struct('<III')  # tokens, body-relative offset, stream bytes
_SCALES = (torch.float16, torch.bfloat16, torch.float32)


def _raw(tensor):
    return tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()


@dataclass
class CacheGenGPUEncoderOutput:
    data_chunks: List[CacheGenGPUBytestream]
    cdf: torch.Tensor
    max_tensors_key: torch.Tensor
    max_tensors_value: torch.Tensor
    num_heads: int
    head_size: int

    def __getitem__(self, key: str) -> int:
        return getattr(self, key)

    @_lmcache_nvtx_annotate
    def to_bytes(self, *, include_cdf=True) -> bytes:
        key, value = self.max_tensors_key, self.max_tensors_value
        layers, tokens, _ = key.shape
        geometry = (2 * layers, self.num_heads * self.head_size)
        if (key.shape != (layers, tokens, 1) or value.shape != key.shape or
                key.dtype != value.dtype or self.cdf.shape[:2] != geometry or
                self.cdf.dtype != torch.int16):
            raise ValueError('Invalid CacheGen tensor geometry')
        length_type = self.data_chunks[0].bytestream_lengths.dtype
        width = {torch.uint8: 1, torch.int32: 4}[length_type]
        header = _HEADER.pack(b'CGF1', 1, _SCALES.index(key.dtype), width, int(include_cdf),
                              layers, self.num_heads, self.head_size, self.cdf.shape[2],
                              tokens, len(self.data_chunks))
        body = bytearray(_raw(self.cdf) if include_cdf else b'')
        body.extend(_raw(key))
        body.extend(_raw(value))
        table = bytearray()
        for part in self.data_chunks:
            lengths = part.bytestream_lengths
            if (lengths.shape != geometry or lengths.dtype != length_type or
                    part.bytestream.dtype != torch.uint8 or part.bytestream.ndim != 1):
                raise ValueError('Invalid CacheGen segment')
            body.extend(bytes(-len(body) % width))
            table.extend(_SEGMENT.pack(part.ntokens, len(body), part.bytestream.numel()))
            body.extend(_raw(lengths))
            body.extend(_raw(part.bytestream))
        return b''.join((header, table, body))

    @staticmethod
    @_lmcache_nvtx_annotate
    def from_bytes(bs, *, device=None, external_cdf=None) -> "CacheGenGPUEncoderOutput":
        if len(bs) < _HEADER.size:
            raise ValueError('Truncated CGF1 header')
        magic, version, scale, width, flags, layers, heads, dim, bins, tokens, count = _HEADER.unpack_from(bs)
        start = _HEADER.size + count * _SEGMENT.size
        if (magic != b'CGF1' or version != 1 or flags not in (0, 1) or scale >= len(_SCALES)
                or width not in (1, 4) or not min(layers, heads, dim, bins, tokens, count)
                or start >= len(bs)):
            raise ValueError('Invalid CGF1 header')
        geometry = (2 * layers, heads * dim)
        if bool(flags) == (external_cdf is not None):
            raise ValueError('Expected exactly one embedded or external CDF')
        if not flags and (external_cdf.shape != (*geometry, bins) or external_cdf.dtype != torch.int16):
            raise ValueError('External CDF geometry differs')
        cdf_bytes = flags * 2 * geometry[0] * geometry[1] * bins
        scale_bytes = layers * tokens * (4 if scale == 2 else 2)
        length_bytes = geometry[0] * geometry[1] * width
        end = cdf_bytes + 2 * scale_bytes
        segments = []
        total = 0
        for i in range(count):
            n, offset, size = _SEGMENT.unpack_from(bs, _HEADER.size + i * _SEGMENT.size)
            if not 0 < n <= CACHEGEN_SAFE_ENCODE_TOKENS or offset != end + (-end % width):
                raise ValueError('Invalid CGF1 segment descriptor')
            total += n
            end = offset + length_bytes + size
            segments.append((n, offset, end))
        if total != tokens or start + end != len(bs):
            raise ValueError('Invalid CGF1 payload size')

        # The CUDA decoder indexes each stream by an unchecked prefix sum.
        # Validate on the host before launching it, without a device sync.
        for _, offset, end in segments:
            lengths = np.frombuffer(bs, dtype=np.uint8 if width == 1 else '<i4',
                                    count=geometry[0] * geometry[1], offset=start + offset)
            if ((width == 4 and (lengths.min() < 0 or lengths.max() > 255)) or
                    lengths.sum(dtype=np.int64) != end - offset - length_bytes):
                raise ValueError('CGF1 lengths differ from stream size')

        # One H2D copy from the pinned receive slot. All GPU views share its storage.
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        host = torch.frombuffer(bs, dtype=torch.uint8, offset=start)
        raw = host.to(device, non_blocking=True)
        cdf = raw[:cdf_bytes].view(torch.int16).view(*geometry, bins) if flags else external_cdf
        if cdf.device != raw.device:
            raise ValueError('External CDF device differs')
        scales = raw[cdf_bytes:cdf_bytes + 2 * scale_bytes].view(_SCALES[scale])
        key, value = scales.view(2, layers, tokens, 1).unbind()
        dtype = torch.uint8 if width == 1 else torch.int32
        parts = []
        for n, offset, end in segments:
            split = offset + length_bytes
            lengths = raw[offset:split].view(dtype).view(geometry)
            parts.append(CacheGenGPUBytestream(raw[split:end], lengths, n))
        return CacheGenGPUEncoderOutput(parts, cdf, key, value, heads, dim)
