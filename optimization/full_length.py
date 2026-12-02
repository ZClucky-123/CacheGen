"""Run or inspect the preregistered full-length LongChat optimization study."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

from optimization.full_length_plan import (BASELINE, EXPLORE_IDS, FORMAL_IDS, SCREEN_IDS, SLO, Case,
                                            freeze, matrix, summarize, validate_frozen)
from optimization.full_length_transport import MAX_FRAME, MAX_GROUP, MAX_IN_FLIGHT, QUANTUM

ROOT = Path(__file__).resolve().parents[1]


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()


def digest(path):
    with Path(path).open('rb') as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            sha.update(block)
        return sha.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def append(path, row):
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def use_baseline(path):
    if git(path, 'rev-parse', 'HEAD') != BASELINE or git(path, 'status', '--porcelain', '-uno'):
        raise ValueError('baseline must be a clean independent worktree at ' + BASELINE)
    if Path(git(path, 'rev-parse', '--show-toplevel')).resolve() == ROOT:
        raise ValueError('baseline and optimization must use separate worktrees')
    sys.path[:0] = [str(path), str(path / 'LMCache')]
    import experiments
    # Original modules resolve in the pinned worktree, joint modules fall back
    # to the optimization checkout. Both share the pinned LMCache Python API.
    experiments.__path__.append(str(ROOT / 'experiments'))


def environment(args, baseline, engine, cases):
    import cachegen_optim_cuda
    import numpy
    import torch
    import torchac_cuda
    import transformers
    from experiments import engine as model_module
    from tools import full_length_pipeline

    ext = {module.__name__: {'path': module.__file__, 'sha256': digest(module.__file__)}
           for module in (torchac_cuda, cachegen_optim_cuda)}
    team = read(args.team_manifest) if args.team_manifest else None
    missing = [key for key in ('commit', 'patches', 'extension_sha256', 'geometry', 'result_paths')
               if not team or key not in team]
    source_paths = sorted((ROOT / 'optimization').glob('full_length*.py'))
    source_paths += sorted(p for p in (ROOT / 'LMCache/third_party/cachegen_optim_cuda').iterdir()
                           if p.suffix in ('.cu', '.cuh', '.cpp', '.py'))
    source_paths += sorted((ROOT / 'experiments').glob('joint*.py'))
    source_paths.append(ROOT / 'optimization/docs/full-length-experiment-design.md')
    data = baseline / 'test_data/longchat.jsonl'
    return dict(protocol='cachegen-full-length-v1', mode=args.mode, baseline_commit=BASELINE,
                baseline_worktree=str(baseline), original_engine_path=model_module.__file__,
                original_pipeline_path=full_length_pipeline.__file__,
                optimization_commit=git(ROOT, 'rev-parse', 'HEAD'),
                optimization_status=git(ROOT, 'status', '--short'),
                optimization_files={str(p.relative_to(ROOT)): digest(p) for p in source_paths if p.exists()},
                dataset=dict(path=str(data), sha256=digest(data)),
                gpu=torch.cuda.get_device_name(), driver=_driver(), cuda=torch.version.cuda,
                torch=torch.__version__, transformers=transformers.__version__, numpy=numpy.__version__,
                platform=platform.platform(), python=sys.version, extensions=ext,
                model=engine.spec, execution=engine.execution, model_snapshot=str(engine.snapshot),
                team_measurement_scope='local implementation on executing host',
                server_team_reference=team, missing_team_reference_fields=missing,
                transport=dict(quantum=QUANTUM, queue_capacity=1, max_frame=MAX_FRAME,
                               group_limit=MAX_GROUP, in_flight_limit=MAX_IN_FLIGHT),
                sources=sorted({c.source_id for c in cases}), expected=len(cases))


def _driver():
    try:
        return subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                        '--format=csv,noheader'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _source(args, engine, codec, datum, cases, output, pcfg, acfg, frozen, emit):
    import torch
    from experiments.engine import timed
    from optimization.full_length_runtime import base_route, prepare_routes, request, score_quality, screening_probes
    from tools.full_length_adaptive import generate_native, predict_nll, prepare_case
    from tools.full_length_qa import split_prompt

    source = datum['test_id']
    context, suffix = split_prompt(engine.tokenizer, datum['prompt'])['clean_question']
    limit = pcfg['generation_tokens']
    if len(context) <= 33 or len(context) + len(suffix) + limit > engine.spec['context_limit']:
        raise ValueError('source cannot be represented at full length')
    raw, prefill_time = timed(lambda: engine.prefill(context))
    host = raw.cpu()
    shape = tuple(host.shape)
    raw_answer = generate_native(engine, suffix, raw, limit)
    raw_answer['answer_nll'] = predict_nll(engine, suffix, raw, raw_answer['generated_ids'])
    raw_answer['continuation_nll'] = engine.nll(raw[:, :, :, :-32, :], context[:-32], context[-32:])['nll']
    del raw
    append(output / 'raw.jsonl', dict(source_id=source, context_tokens=len(context), **raw_answer))
    routes = {c.route for c in cases if c.condition != 'pinned-block' and c.route not in ('history-wall', 'once')}
    if any(c.route == 'once' for c in cases):
        routes.update(('text', frozen['winner']))
    if routes.intersection({'q3-1024', 'ac_count', 'ac_count-merged', 'fixed_bits',
                            'fixed_bits-merged', 'huffman', 'huffman-merged', 'compact'}):
        routes.add('q3-1536')

    errors = {}
    preparations = {}
    packets = prepare_routes(engine, codec, context, host, routes, preparations, errors)
    save(output / f'preparation-{source}.json', {
        'source_prefill_seconds': prefill_time, 'source_kv_bytes': host.nbytes,
        'cpu_packet_bytes': sum(len(p.wire) for group in packets.values() for p in group),
        'context_tokens': len(context), 'question_tokens': len(suffix), 'routes': preparations})
    historical = None
    if any(c.condition == 'pinned-block' or c.route == 'history-wall' for c in cases):
        try:
            hist_packets, costs = prepare_case(engine, context, host, acfg, output / f'history-costs-{source}.json')
            device_source = host.to('cuda')
            values = [timed(lambda: engine.first([], suffix, device_source))[1]
                      for _ in range(acfg['cost_repeats'])]
            del device_source
            historical = (hist_packets, costs, max(values))
        except Exception as exc:
            errors['history'] = str(exc)
    del host
    torch.cuda.empty_cache()
    quality = {}
    tokens = {}
    q3_reference = None
    restored = None
    for route in sorted(routes, key=lambda r: (r != 'q3-1536', r)):
        if base_route(route) in errors:
            continue
        try:
            warm_case = Case(source, route, 'fixed')
            restored, timing = request(engine, codec, pcfg, acfg, packets, context, suffix,
                                       shape, warm_case, frozen, warm=True)
            token = timing['first_token_id']
            q3 = route not in ('q1-1536', 'text')
            if route == 'q3-1536':
                q3_reference = restored.cpu().view(torch.int16)
            elif q3 and (q3_reference is None or token != tokens['q3-1536'] or
                         not torch.equal(restored.cpu().view(torch.int16), q3_reference)):
                raise ValueError('restored full FP16 KV bit pattern or first token differs from original q3')
            if q3 and route != 'q3-1536':
                metric = quality['q3-1536'].copy()
            else:
                metric = score_quality(engine, context, suffix, restored, datum['label'], raw_answer, limit)
            del restored
            quality[route] = dict(metric, q3_bitwise_verified=q3, quality_reference='q3-1536' if q3 else route)
            tokens[route] = token
            append(output / 'quality.jsonl', dict(source_id=source, route=route, first_token_id=token, **quality[route]))
        except Exception as exc:
            errors[route] = str(exc)
            restored = None
        torch.cuda.empty_cache()
    del q3_reference
    probes = screening_probes(cases) if args.mode == 'screen' else {}
    if probes:
        save(output / f'screen-probes-{source}.json', list(probes.values()))
    for case in cases:
        sample = probes.get((case.bandwidth_gbps, case.repeat))
        timing = {'screen_probe_goodput_gbps': sample['goodput_gbps']} if sample else {}
        try:
            route = case.route
            if route != 'once' and (route in errors or base_route(route) in errors):
                raise ValueError(f'arm preparation or warm-up failed: {errors.get(route, errors.get(base_route(route)))}')
            history_arm = case.condition == 'pinned-block' or route == 'history-wall'
            if history_arm and historical is None:
                raise ValueError(f'historical preparation failed: {errors.get("history")}')
            restored, result = request(engine, codec, pcfg, acfg, packets, context, suffix,
                                       shape, case, frozen, historical)
            timing.update(result)
            chosen = timing['chosen_route']
            if history_arm:
                metric = score_quality(engine, context, suffix, restored, datum['label'], raw_answer, limit)
                append(output / 'quality.jsonl', {**asdict(case), **metric})
            else:
                if timing['first_token_id'] != tokens.get(chosen):
                    raise ValueError('timed first token differs from the verified warm-up')
                metric = quality[chosen]
            del restored
            emit(dict(asdict(case), **timing, status='ok', quality_pass=metric['quality_pass'],
                      delta_continuation_nll=metric['delta_continuation_nll'],
                      delta_answer_nll=metric['delta_answer_nll'], includes_answer=metric['includes_answer'],
                      slo_pass=timing['ttft_seconds'] <= SLO, context_tokens=len(context)))
        except Exception as exc:
            restored = None
            if hasattr(exc, 'transfer_stats'):
                timing['incomplete_transfer'] = exc.transfer_stats
            emit(dict({**asdict(case), **timing}, status='failed', quality_pass=False, slo_pass=False,
                      error_type=type(exc).__name__, error=str(exc), context_tokens=len(context)))
        torch.cuda.empty_cache()


def run(args, cases, frozen):
    baseline = args.baseline.resolve()
    use_baseline(baseline)
    import torch
    from experiments.engine import Engine
    from optimization.full_length_codec import FullLengthCodec
    from tools.full_length_qa import load_rows

    configs = baseline / 'paper_compression/configs'
    pcfg, acfg, core = (read(configs / f'{name}.json') for name in
                        ('full-length-pipeline', 'full-length-adaptive', 'core-study'))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    remaining = set(cases)
    started = time.monotonic()
    totals = {'ok': 0, 'failed': 0}

    def status(state, **extra):
        save(output / 'status.json', dict(state=state, expected=len(cases), **totals,
                                          wall_seconds=time.monotonic() - started, **extra))

    def emit(row):
        key = Case(**{k: row[k] for k in Case.__dataclass_fields__})
        remaining.remove(key)
        append(output / 'records.jsonl', row)
        if row['status'] == 'failed':
            append(output / 'errors.jsonl', row)
        totals[row['status']] += 1

    status('running')
    try:
        torch.set_num_threads(core['cpu_threads'])
        torch.manual_seed(pcfg['seed'])
        torch.backends.cuda.matmul.allow_tf32 = False
        engine = Engine(core['model'], execution=core['execution'])
        save(output / 'run_meta.json', environment(args, baseline, engine, cases))
        save(output / 'config.json', dict(core=core, pinned_fixed=pcfg, pinned_adaptive=acfg,
                                         frozen=frozen, matrix=[asdict(c) for c in cases]))
        ids = sorted({c.source_id for c in cases})
        data = load_rows(ids)
        for source in ids:
            scheduled = [c for c in cases if c.source_id == source]
            random.Random(pcfg['seed'] + source).shuffle(scheduled)
            save(output / f'schedule-{source}.json', [asdict(c) for c in scheduled])
            print(f'SOURCE {source} CASES {len(scheduled)}', flush=True)
            try:
                _source(args, engine, FullLengthCodec(), data[source], scheduled, output, pcfg, acfg, frozen, emit)
            except Exception as exc:
                for case in scheduled:
                    if case in remaining:
                        emit(dict(asdict(case), status='failed', quality_pass=False, slo_pass=False,
                                  error_type=type(exc).__name__, error=str(exc)))
            status('running', last_source=source)
        if remaining:
            raise RuntimeError('incomplete request matrix')
        summary, paired, oracle = summarize(rows(output / 'records.jsonl'), (frozen or {}).get('winner'))
        summary.update(mode=args.mode, winner=(frozen or {}).get('winner'),
                       sources=ids, baseline_commit=BASELINE)
        save(output / 'summary.json', summary)
        save(output / 'paired.json', paired)
        if args.mode == 'dynamic':
            save(output / 'oracle.json', oracle)
        status('completed_with_errors' if totals['failed'] else 'completed')
    except BaseException as exc:
        status('interrupted', error_type=type(exc).__name__, error=str(exc))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = ('screen', 'explore', 'team-merge', 'fixed', 'dynamic')
    parser.add_argument('task', choices=('preflight', *modes, 'freeze'))
    parser.add_argument('--mode', choices=modes, default='screen')
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ids', nargs='+', type=int)
    parser.add_argument('--frozen', type=Path)
    parser.add_argument('--screen-run', type=Path)
    parser.add_argument('--control-run', type=Path, help='completed dynamic fixed controls that warrant --once')
    parser.add_argument('--team-manifest', type=Path)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--compatibility', action='store_true')
    args = parser.parse_args(argv)
    if args.task == 'freeze':
        if not args.screen_run or not args.output:
            parser.error('freeze requires --screen-run and --output')
        records = args.screen_run / 'records.jsonl'
        frozen = freeze(rows(records))
        frozen['screen_records_sha256'] = digest(records)
        frozen['screen_run_meta'] = read(args.screen_run / 'run_meta.json')
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(json.dumps(frozen, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        return
    args.mode = args.mode if args.task == 'preflight' else args.task
    allowed = {'screen': SCREEN_IDS, 'team-merge': SCREEN_IDS, 'explore': EXPLORE_IDS}.get(args.mode, FORMAL_IDS)
    ids = tuple(args.ids) if args.ids else allowed
    if len(set(ids)) != len(ids) or not set(ids) <= set(allowed):
        parser.error('source IDs must be distinct and inside the selected split')
    if (args.once or args.compatibility) and args.mode != 'dynamic':
        parser.error('--once and --compatibility require dynamic mode')
    frozen = validate_frozen(read(args.frozen)) if args.frozen else None
    cases = matrix(args.mode, ids, frozen, args.once, args.compatibility)
    if args.task == 'preflight':
        all_routes = sorted({c.route for c in cases})
        plan = dict(mode=args.mode, baseline=BASELINE, expected=len(cases), routes=all_routes, source_ids=ids,
                    provisional=args.mode in ('team-merge', 'fixed', 'dynamic') and frozen is None, selected_once=args.once,
                    matrix=[asdict(c) for c in cases])
        if args.output:
            with args.output.open('x', encoding='utf-8') as stream:
                stream.write(json.dumps(plan, indent=2) + '\n')
        else:
            print(json.dumps(plan, indent=2))
        return
    if not args.baseline or not args.output:
        parser.error('execution requires --baseline and --output')
    if args.mode not in ('screen', 'explore') and frozen is None:
        parser.error('execution requires a --frozen screening result')
    if args.once:
        if not args.control_run:
            parser.error('--once requires --control-run with matching wall-clock fixed controls')
        observed = read(args.control_run / 'summary.json')
        controls = read(args.control_run / 'config.json')
        if (observed.get('mode') != 'dynamic' or observed.get('sources') != list(FORMAL_IDS)
                or any(c['route'] == 'once' for c in controls.get('matrix', []))
                or controls.get('frozen') != frozen or not any(r.get('once_warranted') is True
                                                               for r in observed.get('oracle', []))):
            parser.error('the matching formal wall-clock controls must show a qualifying oracle gain')
    run(args, cases, frozen)


if __name__ == '__main__':
    main()
