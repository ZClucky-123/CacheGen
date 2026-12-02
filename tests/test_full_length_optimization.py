import os
from pathlib import Path
import struct
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from optimization.full_length_codec import (FRAME, encode_huffman, inspect_huffman,
                                            open_frame, seal)
from optimization.full_length_plan import (FORMAL_IDS, SCREEN_IDS, Case, freeze, matrix,
                                           select_once, summarize)
from optimization.full_length_transport import LENGTH, WallTrace, transfer


class HuffmanFrames(unittest.TestCase):
    def test_independent_streams_preserve_every_symbol_and_scale(self):
        rng = np.random.default_rng(7)
        for n in (1, 127, 128, 129, 256):
            with self.subTest(n=n):
                symbols = rng.integers(0, 31, (4, n, 8), dtype=np.uint8)
                scales = rng.random((4, n, 1)).astype(np.float16)
                body = encode_huffman(symbols, scales)
                wire = seal('huffman', (2, 2, 4), 4096, n, 4096 + n, body)
                body = open_frame(wire, 'huffman', (2, 2, 4), 4096, n, 4096 + n)
                lut, classes, offsets, data = inspect_huffman(body, 4, n, 8)
                np.testing.assert_array_equal(np.frombuffer(body[4:4 + 8 * n], '<u2'),
                                              scales.view(np.uint16).ravel())
                unpacked = np.zeros_like(symbols)
                for i, (lo, hi) in enumerate(zip(np.frombuffer(body[offsets:data], '<u4')[:-1],
                                               np.frombuffer(body[offsets:data], '<u4')[1:])):
                    segment, channel = divmod(i, 32)
                    plane, channel = divmod(channel, 8)
                    raw = int.from_bytes(body[data + lo:data + hi], 'little')
                    book = body[classes + i % 32]
                    for t in range(segment * 128, min((segment + 1) * 128, n)):
                        entry = int(lut[book, raw & 1023])
                        unpacked[plane, t, channel] = entry & 31
                        raw >>= entry >> 5
                np.testing.assert_array_equal(unpacked, symbols)

    def test_malformed_frames(self):
        geom = (1, 1, 8)
        symbols = np.full((2, 129, 8), 15, np.uint8)
        body = encode_huffman(symbols, np.ones((2, 129, 1), np.float16))
        wire = seal('huffman', geom, 0, 129, 129, body)
        for damaged in (wire[:FRAME.size - 1], wire[:-1], wire[:4] + b'\x02' + wire[5:]):
            with self.assertRaises(ValueError):
                open_frame(damaged, 'huffman', geom, 0, 129, 129)
        with self.assertRaisesRegex(ValueError, 'range'):
            open_frame(wire, 'huffman', geom, 1, 128, 129)
        _, classes, offsets, data = inspect_huffman(body, 2, 129, 8)
        corrupt = bytearray(body)
        corrupt[classes] = 255
        with self.assertRaisesRegex(ValueError, 'index'):
            inspect_huffman(corrupt, 2, 129, 8)
        corrupt = bytearray(body)
        struct.pack_into('<I', corrupt, offsets + 4, len(body) - data + 10)
        with self.assertRaisesRegex(ValueError, 'offsets'):
            inspect_huffman(corrupt, 2, 129, 8)
        with self.assertRaises(ValueError):
            inspect_huffman(body[:data], 2, 129, 8)


class FramedTransport(unittest.TestCase):
    def test_same_frames_and_early_restore_with_bound(self):
        frames = (b'a' * 113, b'z' * (64 * 1024 + 7), b'tail')
        results = []
        for merged in (False, True):
            seen = []
            row = transfer(frames, .016, lambda i, payload: seen.append((i, bytes(payload))),
                           origin=time.perf_counter(), merged=merged, quantum=4096,
                           max_frame=65550, group_limit=70000, byte_limit=70000)
            self.assertEqual(seen, list(enumerate(frames)))
            self.assertEqual(row['wire_bytes'], sum(map(len, frames)) + LENGTH.size * len(frames))
            self.assertLessEqual(row['peak_in_flight_bytes'], 70000)
            self.assertLessEqual(row['staging_bytes'], 4096)
            self.assertLess(row['frames'][0]['restore_start'], row['frames'][1]['receive_end'])
            results.append(row)
        self.assertLess(results[1]['send_calls'], results[0]['send_calls'])

    def test_callback_error_stops_publication_and_next_request_recovers(self):
        frames = (b'one', b'two')
        called = []

        def fail(index, _):
            called.append(index)
            raise ValueError('bad frame')

        with self.assertRaisesRegex(ValueError, 'bad frame'):
            transfer(frames, None, fail, origin=time.perf_counter(), merged=True)
        self.assertEqual(called, [0])
        received = []
        transfer(frames, None, lambda i, b: received.append(bytes(b)), origin=time.perf_counter())
        self.assertEqual(received, list(frames))

    def test_trace_budget_crosses_boundaries_from_common_start(self):
        trace = WallTrace((1., 3., 2.), .125, .0625)
        self.assertAlmostEqual(trace.deadline(.05, 50_000_000), .075)
        self.assertAlmostEqual(trace.deadline(.5, 2e9), 1.5)

    def test_socket_backpressure_does_not_bank_pacing_credit(self):
        frames = (bytes(4096), bytes(4096), bytes(2 << 20))
        rate = .1
        row = transfer(frames, rate, lambda i, _: time.sleep(.31) if i == 0 else None,
                       origin=time.perf_counter(), merged=True)
        tail = row['frames'][2]
        # The socket may already contain some of the paced tail while paused.
        self.assertGreater(tail['receive_end'] - tail['receive_start'], .065)


class ExperimentPlan(unittest.TestCase):
    def test_matrix_and_freeze_from_disjoint_screen(self):
        screening = matrix('screen', SCREEN_IDS)
        self.assertEqual(len(screening), 384)
        self.assertEqual(len(matrix('fixed', FORMAL_IDS)), 1440)
        self.assertEqual(len(matrix('dynamic', FORMAL_IDS, once=True, compatibility=True)), 580)
        by_route = {'text': .6, 'huffman-merged': .4, 'huffman': .48,
                    'fixed_bits': .5, 'ac_count': .55}
        rows = [dict(vars(c), status='ok', ttft_seconds=by_route.get(c.route, .7),
                     quality_pass=True, screen_probe_goodput_gbps=c.bandwidth_gbps / 2) for c in screening]
        frozen = freeze(rows)
        self.assertEqual(frozen['winner'], 'huffman-merged')
        self.assertEqual(frozen['team_reference'], 'fixed_bits')
        self.assertEqual(frozen['threshold_gbps'], .25)
        with self.assertRaises(ValueError):
            freeze(rows[:-1])
        with self.assertRaises(ValueError):
            freeze(rows[:-1] + rows[:1])

    def test_causal_once_and_failure_denominators(self):
        frozen = dict(quality_admitted=True, threshold_gbps=1., winner='fixed_bits')
        for feedback in (None, {'completed': False, 'bytes': 100, 'seconds': 1e-9},
                         {'completed': True, 'bytes': 100, 'seconds': float('nan')}):
            self.assertEqual(select_once(frozen, feedback)[0], 'text')
        fast = {'completed': True, 'bytes': 1_000_000, 'seconds': .001}
        self.assertEqual(select_once(frozen, fast)[0], 'fixed_bits')
        self.assertEqual(select_once(dict(frozen, quality_admitted=False), fast)[0], 'text')
        rows = [dict(vars(Case(i, route, 'fixed', 1)), status=status, ttft_seconds=seconds, quality_pass=quality)
                for i, route, status, seconds, quality in (
                    (0, 'q3-1536', 'ok', .9, True), (1, 'q3-1536', 'ok', 1.1, True),
                    (0, 'fixed_bits', 'ok', .8, False), (1, 'fixed_bits', 'failed', None, False))]
        summary, pairs, _ = summarize(rows)
        item = next(row for row in summary['conditions'] if row['route'] == 'fixed_bits')
        self.assertEqual((item['total'], item['slo_pass'], item['quality_and_slo_pass'], item['failed']),
                         (2, 1, 0, 1))
        self.assertIsNone(item['p90_seconds'])
        self.assertEqual(len(pairs), 4)

    def test_warmup_and_ttft_boundaries_with_once(self):
        from optimization.full_length_runtime import _optimized
        tick = [0.]

        class Event:
            def record(self):
                pass

            def synchronize(self):
                pass

            def elapsed_time(self, _):
                return 1000.

        def sync():
            tick[0] += 10.

        def first(*_):
            tick[0] += 4.
            return 41

        def probe(_, origin):
            self.assertEqual(origin, 10.)
            tick[0] += 2.
            return dict(completed=True, bytes=10, seconds=1.), {}

        def socket_transfer(frames, bandwidth, recover, *, origin, merged):
            self.assertEqual(origin, 10.)
            self.assertEqual(frames, (b'text',))
            self.assertEqual(tick[0], 13.)
            tick[0] += 3.
            recover(0, b'text')
            return {'frames': [{}], 'wire_bytes': 4}

        def select(*_):
            tick[0] += 1.
            return 'text', 'test'

        fake_torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=sync, Event=lambda **kw: Event(),
                                reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 10))
        chunks = SimpleNamespace(restore_chunk=lambda *a: 'cache')
        codec = SimpleNamespace(cuda=SimpleNamespace(reset_buffers=lambda: None), buffer_bytes=lambda: {})
        packet = SimpleNamespace(start=0, end=11, wire=b'text')
        with patch.dict(sys.modules, {'torch': fake_torch, 'experiments.chunks': chunks}), \
             patch('optimization.full_length_runtime.time.perf_counter', side_effect=lambda: tick[0]), \
             patch('optimization.full_length_runtime.transfer', side_effect=socket_transfer), \
             patch('optimization.full_length_runtime._probe', side_effect=probe), \
             patch('optimization.full_length_runtime.select_once', side_effect=select) as selector:
            _, row = _optimized(SimpleNamespace(first=first), codec, {'text': (packet,)}, [1], 'once',
                                WallTrace((1.,), .125, 0), (1, 2, 1, 11, 8), {})
        selector.assert_called_once()
        self.assertEqual((row['ttft_seconds'], row['probe_seconds'], row['selection_seconds'],
                          row['first_token_seconds'], row['selection_count']), (10., 2., 1., 4., 1))


@unittest.skipUnless(os.environ.get('CACHEGEN_FULL_BASELINE'), 'set CACHEGEN_FULL_BASELINE after CUDA extension build')
class NativeCodec(unittest.TestCase):
    def test_mistral_geometry_tail_and_original_q3_fp16_bits(self):
        import torch
        from optimization.full_length import use_baseline
        from optimization.full_length_codec import FullLengthCodec
        use_baseline(Path(os.environ['CACHEGEN_FULL_BASELINE']).resolve())
        from experiments.chunks import frame
        from experiments.engine import Engine
        spec = {'layers': 32, 'key_boundaries': [10, 20, 32], 'value_boundary': 2, 'id': 'Mistral-7B'}
        engine = SimpleNamespace(spec=spec)
        engine.codec_schedule = lambda level: Engine.codec_schedule(engine, level)
        encode, decode = Engine.codec(engine, 256, 3)
        raw = torch.randn((32, 2, 8, 257, 128), dtype=torch.float16, device='cuda')
        original = [encode.to_bytes(raw[:, :, :, i:i + 256]) for i in (0, 256)]
        reference = torch.cat([decode.from_bytes(payload) for payload in original], dim=3)
        codec = FullLengthCodec()
        for route in ('huffman', 'ac_count', 'fixed_bits', 'compact'):
            with self.subTest(route=route):
                target = torch.empty_like(raw, memory_format=torch.contiguous_format)
                for start in (0, 256):
                    block = raw[:, :, :, start:start + 256]
                    packet = SimpleNamespace(wire=frame(original[start // 256], {}), encode_seconds=0.)
                    wire, _, _ = codec.prepare(route, block, start, 257, original=packet)
                    codec.restore(route, wire, target, start, block.shape[3])
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(reference.view(torch.int16), target.view(torch.int16)))


if __name__ == '__main__':
    unittest.main()
