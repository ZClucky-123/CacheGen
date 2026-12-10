"""Pinned replay storage must survive completion and post-TTFT validation."""
import unittest

import torch

from mini_repro.transport import ReceivePool, transfer_chunks


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA pinned host allocation required')
class ReceivePoolTests(unittest.TestCase):
    def test_independent_slots_and_repeated_replay(self):
        pool = ReceivePool()
        messages = [bytes([i]) * (4096 - i) for i in range(16)]
        for mode in ('chunk_pipeline', 'chunk_serial'):
            result = transfer_chunks(messages, None, lambda i, b: self.assertEqual(b, messages[i]),
                                     mode=mode, receive_pool=pool)
            self.assertEqual(result['received'], messages)
            addresses = [torch.frombuffer(v, dtype=torch.uint8).data_ptr() for v in result['received']]
            self.assertEqual(len(set(addresses)), 16)
            self.assertTrue(all(torch.frombuffer(v, dtype=torch.uint8).is_pinned()
                                for v in result['received']))
            if mode == 'chunk_pipeline':
                original = addresses
            else:
                self.assertEqual(addresses, original)
        pool.reserve([bytes(8192)])
        self.assertEqual(len(pool.reserve([b'x'])[0]), 1)
        self.assertEqual(len(pool.slots[0]), 8192)
