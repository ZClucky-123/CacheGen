import json
from pathlib import Path
import subprocess
import sys
import unittest

import torch

from mini_repro.run import make_codec


@unittest.skipUnless(torch.cuda.is_available(), "CacheGen CUDA codec required")
class CodecLevelsGPUTests(unittest.TestCase):
    def test_mistral_geometry_against_frozen_codec(self):
        script = Path(__file__).resolve().parents[1] / 'tools/codec_roundtrip.py'
        result = subprocess.run([sys.executable, str(script), '--geometry', 'mistral'],
                                stdout=subprocess.PIPE, text=True, check=True)
        print(result.stdout, flush=True)
        row = json.loads(result.stdout.splitlines()[-1])
        self.assertTrue(row['bitwise_equal'])
        self.assertEqual(row['cdf_shape'], [64, 1024, 33])
        self.assertEqual(row['cdf_bytes'], 4325376)
        self.assertEqual([(g['kind'], g['layer_count']) for g in row['groups']],
                         [('key', 10), ('key', 10), ('key', 12), ('value', 2), ('value', 30)])

    def test_all_levels_roundtrip_grouped_query_kv(self):
        torch.manual_seed(4)
        blob = torch.randn((22, 2, 4, 16, 64), device="cuda", dtype=torch.float16)
        sizes = []
        for level in (1, 2, 3):
            encoder, decoder = make_codec(16, level=level)
            payload = encoder.to_bytes(blob)
            restored = decoder.from_bytes(payload)
            self.assertEqual(restored.shape, blob.shape)
            self.assertTrue(torch.isfinite(restored).all())
            sizes.append(len(payload))
        self.assertEqual(len(sizes), 3)


if __name__ == "__main__":
    unittest.main()
