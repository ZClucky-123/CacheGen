"""Check adaptive CDF byte accounting from JSONL or reproduce a CPU fixture."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys


def check_replay(row):
    empty = row['receiver_cdf_empty_at_start']
    if {str(level) for level in empty} != {'1', '2', '3'} or any(v is not True for v in empty.values()):
        raise ValueError('Receiver CDF contexts did not all start empty')
    seen = set()
    paid = Counter()
    decisions = row['decisions']
    if not decisions or [d['level'] for d in decisions] != row['levels']:
        raise ValueError('Replay levels differ from its decisions')
    for decision in decisions:
        level = decision['level']
        if level not in (0, 1, 2, 3):
            raise ValueError(f'Unexpected adaptive level: {level}')
        first = level > 0 and level not in seen
        if decision['carries_cdf'] is not first:
            raise ValueError(f'Level {level}: CDF must be sent exactly at first use')
        if level:
            seen.add(level)
        if first:
            paid[level] += 1
        actual, predicted = decision['actual_bytes'], decision['predicted_bytes']
        reference, cdf_bytes = decision['reference_bytes'], decision['cdf_bytes']
        valid_cdf_size = cdf_bytes > 0 if level else cdf_bytes == 0
        if (reference <= 0 or not valid_cdf_size or
                predicted - reference != cdf_bytes or
                actual != (predicted if first else reference)):
            raise ValueError(f'Level {level}: wrong inline or reference byte count')
        if actual != decision['network_timeline']['message_bytes'] or actual != decision['bytes']:
            raise ValueError('Transport and decision byte counts differ')
        if decision['byte_identity_checked'] is not True:
            raise ValueError('Adaptive received bytes differ')
    if paid != Counter({level: 1 for level in seen}):
        raise ValueError('Expected one CDF payment per selected level')
    if sum(d['actual_bytes'] for d in decisions) != row['actual_transfer_bytes']:
        raise ValueError('Sum of frame bytes differs from transport total')


def fixture(output):
    from dataclasses import dataclass
    from unittest.mock import patch

    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / 'LMCache')]
    import torch
    from experiments import tasks
    from experiments.chunks import prepare, restore_chunk, unframe
    from lmcache.storage_backend.serde.cachegen_basics import (
        CacheGenGPUBytestream, CacheGenGPUEncoderOutput,
    )

    torch.set_num_threads(2)
    blob = torch.zeros((32, 2, 8, 1024, 128), dtype=torch.float16)
    encoded = Counter()
    decoded = Counter()
    cdfs = Counter()
    direct_reference = {}

    @dataclass
    class Schedule:
        level: int

    class Codec:
        def __init__(self, level):
            self.level = level

        def context_cdf(self, raw):
            assert raw is blob
            cdfs[self.level] += 1
            bins = 17 if self.level == 1 else 33
            return torch.full((64, 1024, bins), self.level, dtype=torch.int16)

        def to_bytes(self, raw, *, cdf, include_cdf):
            index = raw.storage_offset() // (256 * 128)
            encoded[index, self.level] += 1
            parts = []
            for part, tokens in enumerate((96, 96, 64)):
                size = 14 + 7 * self.level + 2 * index + part
                lengths = torch.full((64, 1024), size, dtype=torch.uint8)
                stream = torch.zeros(64 * 1024 * size, dtype=torch.uint8)
                parts.append(CacheGenGPUBytestream(stream, lengths, tokens))
            scale = torch.zeros((32, 256, 1), dtype=torch.float16)
            output = CacheGenGPUEncoderOutput(parts, cdf, scale, scale, 8, 128)
            direct_reference[index, self.level] = output.to_bytes(include_cdf=False)
            return output.to_bytes(include_cdf=include_cdf)

        def from_bytes(self, payload, *, context, first):
            decoded[self.level, first] += 1
            output = CacheGenGPUEncoderOutput.from_bytes(
                bytearray(payload), device='cpu', external_cdf=None if first else context.cdf)
            if first:
                assert context.cdf is None
                context.cdf = output.cdf
            assert int(output.cdf[0, 0, 0]) == self.level
            return blob[:, :, :, :256, :]

    class Engine:
        def codec(self, tokens, level):
            assert tokens == 256
            codec = Codec(level)
            return codec, codec

        def codec_schedule(self, level):
            return Schedule(level)

        def text_payload(self, ids):
            return bytes(ids)

        def restore_text(self, payload):
            return list(payload)

        def text_metadata(self, payload):
            return {}

        def prefill(self, ids, prefix):
            end = len(ids) + (0 if prefix is None else prefix.shape[3])
            return blob[:, :, :, :end, :]

        def first_state(self, prefix, suffix, raw):
            assert raw.shape == blob.shape
            return None

        def generate(self, suffix, raw, max_tokens, *, initial):
            return {'prediction': 'sample'}

    cfg = {'adaptive': {'chunk_size': 256, 'warmup': 1, 'repeats': 1, 'max_new_tokens': 1,
                       'initial_bandwidth_gbps': 1.0}, 'transport': {'pacing_quantum_bytes': None}}
    case = {'input_ids': [1] * 1024, 'suffix_ids': [2], 'answer': 'sample', 'answers': ['sample']}
    engine = Engine()
    with patch.object(torch.cuda, 'synchronize', return_value=None):
        chunks = tasks.prepare_chunks(engine, cfg, case, blob)
        assert cdfs == Counter({1: 1, 2: 1, 3: 1})
        assert encoded == Counter((i, level) for i in range(4) for level in (1, 2, 3))
        assert decoded == Counter({(level, first): 1 if first else 8
                                   for level in (1, 2, 3) for first in (False, True)})
        assert all(packet.context is None for chunk in chunks for variants in chunk['prepared'].values()
                   for packet in variants)
        variants = []
        for i, chunk in enumerate(chunks):
            for level, cost in chunk['levels'].items():
                inline, reference = chunk['prepared'][level]
                _, first_payload = unframe(inline.wire)
                _, next_payload = unframe(reference.wire)
                cdf_bytes = 2 * 64 * 1024 * (17 if level == 1 else 33)
                assert len(inline.wire) - len(reference.wire) == cdf_bytes == cost['cdf_bytes']
                assert first_payload[7] == 1 and next_payload[7] == 0
                assert next_payload == direct_reference[i, level]
                if (i, level) == (0, 3):
                    assert len(str(len(first_payload))) > len(str(len(next_payload)))
                variants.append(dict(chunk=i, level=level, inline_bytes=len(inline.wire),
                                     reference_bytes=len(reference.wire), cdf_bytes=cdf_bytes))

        # Existing TTFT preparation still embeds the CDF only in block zero.
        legacy = prepare(engine, case['input_ids'], blob, 'cachegen2', 256)
        assert [unframe(packet.wire)[1][7] for packet in legacy] == [1, 0, 0, 0]
        merged = None
        for packet in legacy:
            merged = restore_chunk(engine, packet, packet.wire, merged)
        assert torch.equal(merged, blob)
        rows = []
        for levels in ([2, 1, 2, 1], [2, 1, 2, 1], [0, 3, 0, 3]):
            with patch.object(tasks, 'next_decision', side_effect=lambda chunks, i, *args: {'level': levels[i]}):
                row = tasks.execute_adaptive(engine, cfg, case, chunks, [1000] * 4, 'adaptive', 1.0, 0.)
            check_replay(row)
            rows.append(row)

    output.mkdir(parents=True, exist_ok=True)
    with (output / 'cpu-variants.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(variants[0]))
        writer.writeheader()
        writer.writerows(variants)
    replay_path = output / 'cpu-replays.jsonl'
    with replay_path.open('w', encoding='utf-8') as stream:
        for row in rows:
            print(json.dumps(row), file=stream)
    # Validate the persisted records independently of encoder and receiver state.
    with replay_path.open(encoding='utf-8') as stream:
        for line in stream:
            check_replay(json.loads(line))
    from copy import deepcopy
    corruptions = (
        lambda row: row['receiver_cdf_empty_at_start'].update({1: False}),
        lambda row: row['decisions'][1].update(carries_cdf=False),
        lambda row: row.update(actual_transfer_bytes=row['actual_transfer_bytes'] - 1),
        lambda row: row['decisions'][0].update(actual_bytes=row['decisions'][0]['reference_bytes']),
    )
    for corrupt in corruptions:
        row = deepcopy(rows[0])
        corrupt(row)
        try:
            check_replay(row)
        except ValueError:
            pass
        else:
            raise AssertionError('Corrupted replay was accepted')
    print(f'Passed {len(rows)} CPU replays and rejected {len(corruptions)} corrupted records')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument('--records', type=Path)
    command.add_argument('--fixture-output', type=Path)
    args = parser.parse_args()
    if args.fixture_output:
        fixture(args.fixture_output)
    else:
        count = 0
        with args.records.open(encoding='utf-8') as stream:
            for line in stream:
                check_replay(json.loads(line))
                count += 1
        if not count:
            raise ValueError('No adaptive replays found')
        print(f'Passed {count} adaptive replays')


if __name__ == '__main__':
    main()
