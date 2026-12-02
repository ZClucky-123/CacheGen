"""Pinned full-context model replay and quality measurement."""
from dataclasses import dataclass
import time

from optimization.full_length_plan import PROBE_BYTES, SLOT, WALL_TRACES, select_once
from optimization.full_length_transport import WallTrace, transfer

WIDTH = {'q3-1536': 1536, 'q3-1024': 1024, 'q1-1536': 1536,
         'ac_count': 256, 'fixed_bits': 256, 'huffman': 256, 'compact': 1536}


@dataclass(frozen=True)
class Packet:
    start: int
    end: int
    wire: bytes
    encode_seconds: float
    pack_seconds: float


def base_route(route):
    return route.removesuffix('-merged')


def prepare_routes(engine, codec, context, host, routes, archive, errors):
    from experiments.chunks import prepare_chunk
    from experiments.engine import timed
    packets = {}
    routes = {base_route(r) for r in routes}
    if 'compact' in routes:
        routes.add('q3-1536')
    for route in sorted(routes, key=lambda r: (r != 'q3-1536', r)):
        try:
            width = WIDTH.get(route, len(context))
            chunks = []
            for index, start in enumerate(range(0, len(context), width)):
                end = min(start + width, len(context))
                if route == 'text' or route.startswith(('q3-', 'q1-')):
                    method = 'text' if route == 'text' else 'cachegen' + route[1]
                    chunks.append(prepare_chunk(engine, context, host, method, index, start, end))
                else:
                    block = host[:, :, :, start:end, :]
                    original = packets['q3-1536'][index] if route == 'compact' else None
                    if route != 'compact':
                        block, upload = timed(lambda: block.to('cuda'))
                    else:
                        upload = 0.
                    wire, encode, pack = codec.prepare(route, block, start, len(context), original)
                    chunks.append(Packet(start, end, wire, upload + encode, pack))
                    del block
            packets[route] = tuple(chunks)
            archive[route] = [dict(start=p.start, end=p.end, wire_bytes=len(p.wire),
                                   seconds=p.encode_seconds, pack_seconds=getattr(p, 'pack_seconds', None))
                              for p in chunks]
        except Exception as exc:
            errors[route] = str(exc)
        finally:
            codec.cuda.reset_buffers()
    return packets


def _original(engine, cfg, packets, rate, suffix, route):
    from tools.full_length_pipeline import replay
    restored, initial, timing = replay(engine, cfg, packets, 'whole' if route == 'text'
                                       else 'chunk_pipeline', rate, suffix)
    del initial
    active = timing['network_active_seconds']
    timing.update(wire_bytes=timing['bytes'], actual_goodput_gbps=8 * timing['bytes'] / max(active, 1e-12) / 1e9,
                  queue_capacity=cfg['queue_capacity'], chosen_route=route,
                  received_payload_bytes=timing['bytes'],
                  receiver_holds_all_received_frames=True)
    return restored, timing


def _probe(bandwidth, origin):
    probe = bytes(PROBE_BYTES)
    try:
        def validate(_, payload):
            if payload != probe:
                raise ValueError('probe bytes differ')
        network = transfer((probe,), bandwidth, validate, origin=origin)
    except (OSError, ValueError, RuntimeError) as exc:
        return None, {'error': str(exc), 'complete': False, **getattr(exc, 'transfer_stats', {})}
    sample = network['frames'][0]
    seconds = sample['receive_end'] - max(sample['receive_start'], network['send_start'])
    return dict(completed=True, bytes=len(probe), seconds=seconds), network


def screening_probes(cases):
    samples = {}
    for key in sorted({(case.bandwidth_gbps, case.repeat) for case in cases}):
        feedback, network = _probe(key[0], time.perf_counter())
        goodput = (8 * feedback['bytes'] / feedback['seconds'] / 1e9
                   if feedback and feedback['seconds'] > 0 else None)
        samples[key] = dict(bandwidth_gbps=key[0], repeat=key[1], goodput_gbps=goodput,
                            feedback=feedback, network=network)
    return samples


def _optimized(engine, codec, all_packets, suffix, route, bandwidth, total_shape, frozen=None):
    import torch
    from experiments.chunks import restore_chunk
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    feedback = probe_metrics = None
    probe_seconds = selection_seconds = 0.
    chosen = route
    reason = None
    if isinstance(bandwidth, WallTrace):
        feedback, probe_metrics = _probe(bandwidth, start)
        probe_seconds = time.perf_counter() - start
    if route == 'once':
        selection_start = time.perf_counter()
        chosen, reason = select_once(frozen, feedback)
        selection_seconds = time.perf_counter() - selection_start
    method = base_route(chosen)
    if method not in all_packets:
        raise ValueError(f'prepared frames unavailable for {method}')
    packets = all_packets[method]
    cursor = 0
    restored = None
    times = []
    peak_workspace = {'cpu': 0, 'gpu': 0}

    def recover(index, wire):
        nonlocal cursor, restored
        packet = packets[index]
        if packet.start != cursor:
            raise ValueError('noncontiguous frame coverage')
        cpu = time.thread_time()
        before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        before.record()
        if method in ('text', 'q3-1536', 'q3-1024', 'q1-1536'):
            # The pinned serializer uses pickle and is only consumed for locally
            # prepared control packets, with identity checked before decoding.
            if wire != packet.wire:
                raise ValueError('original control frame differs from local preparation')
            restored = restore_chunk(engine, packet, bytes(wire), restored)
            moved = None
        else:
            if restored is None:
                restored = torch.empty(total_shape, dtype=torch.float16, device='cuda')
            codec.restore(method, wire, restored, packet.start, packet.end - packet.start)
            moved = codec.cuda.bytes_h2d
        after.record()
        after.synchronize()
        cursor = packet.end
        for key, size in codec.buffer_bytes().items():
            peak_workspace[key] = max(peak_workspace[key], size)
        times.append(dict(restore_cpu_seconds=time.thread_time() - cpu,
                          cuda_stream_span_seconds=before.elapsed_time(after) / 1000, bytes_h2d=moved))

    network = transfer(tuple(p.wire for p in packets), bandwidth, recover, origin=start,
                       merged=chosen.endswith('-merged'))
    if cursor != total_shape[3]:
        raise ValueError('receiver did not restore full context')
    token_start = time.perf_counter()
    token = engine.first([], suffix, restored)
    token_end = time.perf_counter()
    for item, timing in zip(network['frames'], times):
        item.update(timing)
    return restored, {**network, 'ttft_seconds': token_end - start,
                      'first_token_seconds': token_end - token_start,
                      'first_token_id': token, 'chosen_route': chosen, 'decision_reason': reason,
                      'probe': feedback, 'probe_network': probe_metrics, 'probe_seconds': probe_seconds,
                      'selection_seconds': selection_seconds, 'selection_count': int(route == 'once'),
                      'probe_received_bytes': probe_metrics.get('received_bytes', 0) if probe_metrics else 0,
                      'bytes_with_probe': network['wire_bytes'] + (probe_metrics.get('received_bytes', 0)
                                                                  if probe_metrics else 0),
                      'restore_buffer_peak_bytes': peak_workspace,
                      'peak_gpu_bytes': torch.cuda.max_memory_allocated()}


def _history_wall(engine, cfg, historical, suffix, bandwidth):
    """Historical per-1536 decision rule on the common wall-clock limiter."""
    import torch
    from experiments.chunks import restore_chunk
    from paper_compression.policy import choose
    packets, costs, reserve = historical
    torch.cuda.synchronize()
    start = time.perf_counter()
    feedback, probe_metrics = _probe(bandwidth, start)
    if not feedback or feedback['seconds'] <= 0:
        raise ValueError('history requires a valid completed probe')
    completed, records = [], []
    restored = None
    for idx, options in enumerate(packets):
        before = time.perf_counter()
        decision = choose(costs, idx, feedback, completed, 1., before - start, reserve,
                          cfg['safety_fraction'], cfg['min_reserve_seconds'], cfg['quality_order'])
        selection = time.perf_counter() - before
        packet = options[decision['method']]

        def recover(_, wire):
            nonlocal restored
            if wire != packet.wire:
                raise ValueError('historical control frame differs from local preparation')
            restored = restore_chunk(engine, packet, bytes(wire), restored)
            torch.cuda.synchronize()

        net = transfer((packet.wire,), bandwidth, recover, origin=start)
        sample = net['frames'][0]
        elapsed = sample['receive_end'] - max(sample['receive_start'], net['send_start'])
        completed.append({'bytes': net['wire_bytes'], 'seconds': max(elapsed, 1e-12)})
        records.append({**decision, 'network': net, 'selection_seconds': selection})
    before_token = time.perf_counter()
    token = engine.first([], suffix, restored)
    end = time.perf_counter()
    size = sum(record['network']['wire_bytes'] for record in records)
    return restored, dict(ttft_seconds=end - start, first_token_id=token,
                          first_token_seconds=end - before_token, wire_bytes=size,
                          bytes_with_probe=size + probe_metrics['wire_bytes'], probe=feedback, probe_network=probe_metrics,
                          decisions=records, chosen_route='history-wall',
                          selection_seconds=sum(r['selection_seconds'] for r in records))


def request(engine, codec, pcfg, acfg, packets, context, suffix, shape, case, frozen,
            historical=None, *, warm=False):
    import torch
    codec.cuda.reset_buffers()
    torch.cuda.reset_peak_memory_stats()
    resident = torch.cuda.memory_allocated()
    route = case.route
    if case.condition == 'pinned-block':
        from tools.full_length_adaptive import replay, trace_for
        history, costs, reserve = historical
        trace = trace_for(acfg['trace_templates_gbps'][case.trace], len(history))
        strategy = {'history-compat': 'history', 'q3-compat': 'fixed3', 'text-compat': 'text'}[route]
        restored, initial, row = replay(engine, acfg, history, costs, trace, suffix, strategy, 1., reserve)
        del initial
        row.update(chosen_route=route, wire_bytes=row['bytes_with_probe'] - PROBE_BYTES)
    elif case.condition == 'wall':
        bandwidth = WallTrace(WALL_TRACES[case.trace], SLOT, case.phase_seconds)
        if route == 'history-wall':
            restored, row = _history_wall(engine, acfg, historical, suffix, bandwidth)
        else:
            restored, row = _optimized(engine, codec, packets, suffix, route, bandwidth, shape, frozen)
    elif route in ('q3-1536', 'q3-1024', 'q1-1536', 'text'):
        restored, row = _original(engine, pcfg, packets[route], None if warm else case.bandwidth_gbps, suffix, route)
    else:
        restored, row = _optimized(engine, codec, packets, suffix, route, None if warm else case.bandwidth_gbps, shape)
    row.setdefault('peak_gpu_bytes', torch.cuda.max_memory_allocated())
    row['starting_gpu_bytes'] = resident
    row['peak_gpu_increase_bytes'] = row['peak_gpu_bytes'] - resident
    return restored, row


def score_quality(engine, context, suffix, restored, label, raw, generation_tokens):
    from tools.full_length_adaptive import generate_native, predict_nll
    from tools.full_length_qa import score
    from optimization.full_length_plan import QUALITY_LIMIT
    answer = generate_native(engine, suffix, restored, generation_tokens)
    answer_nll = predict_nll(engine, suffix, restored, raw['generated_ids'])
    prefix, future = context[:-32], context[-32:]
    continuation = engine.nll(restored[:, :, :, :len(prefix), :], prefix, future)
    delta = continuation['nll'] - raw['continuation_nll']
    return {**answer, **score(answer['prediction'], label),
            'identical_to_raw': answer['prediction'] == raw['prediction'],
            'answer_nll': answer_nll, 'delta_answer_nll': answer_nll - raw['answer_nll']
            if answer_nll is not None and raw['answer_nll'] is not None else None,
            'continuation_nll': continuation['nll'], 'delta_continuation_nll': delta,
            'continuation_tokens': 32, 'quality_pass': delta <= QUALITY_LIMIT}
