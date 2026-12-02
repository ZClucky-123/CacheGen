"""Preregistered experiment matrix, frozen selection, and paired reporting."""
from dataclasses import asdict, dataclass
from itertools import product
import math
from statistics import median

BASELINE = '274ecfaf80be252955b933cd54ccdd10d6c65cb3'
SCREEN_IDS = tuple(range(20, 26))
EXPLORE_IDS = tuple(range(26, 30))
FORMAL_IDS = tuple(range(20))
RATES = (.5, 1, 3, 10)
FOCUS = 3
TEAM = ('ac_count', 'fixed_bits')
CANDIDATES = ('huffman', 'huffman-merged', 'compact')
SCREEN = ('q3-1536', 'q3-1024', *TEAM, *CANDIDATES, 'text')
QUALITY_LIMIT = .02
SLO = 1.
ORACLE_MIN_GAIN = .10
PROBE_BYTES = 1 << 20
WALL_TRACES = {'rise': (.5, 1, 3, 10), 'fall': (10, 3, 1, .5)}
PHASES = (0., .0625)
SLOT = .125


@dataclass(frozen=True)
class Case:
    source_id: int
    route: str
    condition: str
    bandwidth_gbps: float = None
    trace: str = None
    phase_seconds: float = None
    repeat: int = 0

    def pair_key(self):
        return self.source_id, self.condition, self.bandwidth_gbps, self.trace, self.phase_seconds


def matrix(mode, ids, frozen=None, once=False, compatibility=False):
    frozen = frozen or {}
    winner = frozen.get('winner', 'huffman-merged')
    if mode in ('screen', 'explore', 'team-merge', 'fixed'):
        if mode in ('screen', 'explore'):
            routes, repeats = SCREEN, 2
        elif mode == 'team-merge':
            team = frozen.get('team_reference', 'fixed_bits')
            routes, repeats = (team, team + '-merged'), 2
        else:
            routes = ('q3-1536', 'q1-1536', 'text', *TEAM, winner)
            if frozen.get('include_q3_1024'):
                routes += ('q3-1024',)
            routes, repeats = tuple(dict.fromkeys(routes)), 3
        return [Case(source, route, 'fixed', bandwidth_gbps=bw, repeat=rep)
                for source, route, bw, rep in product(ids, routes, RATES, range(repeats))]
    if mode != 'dynamic':
        raise ValueError('unknown experiment mode')
    routes = tuple(dict.fromkeys(('history-wall', 'q3-1536', winner, 'text') + (('once',) if once else ())))
    cases = [Case(source, route, 'wall', trace=trace, phase_seconds=phase)
             for source, route, trace, phase in product(ids, routes, WALL_TRACES, PHASES)]
    if compatibility:
        cases += [Case(source, route, 'pinned-block', trace=trace)
                  for source, route, trace in product(ids, ('history-compat', 'q3-compat', 'text-compat'),
                                                     ('constant3', 'drop_recover', 'rise_drop'))]
    return cases


def select_once(frozen, feedback):
    """One choice from a completed, validated observation and frozen eligibility."""
    if not frozen['quality_admitted']:
        return 'text', 'kv_not_admitted'
    if frozen['threshold_gbps'] is None:
        return 'text', 'no_frozen_switch_point'
    if feedback is None or feedback.get('completed') is not True:
        return 'text', 'missing_completed_feedback'
    size, elapsed = feedback.get('bytes'), feedback.get('seconds')
    if (type(size) is not int or size <= 0 or type(elapsed) not in (float, int)
            or not math.isfinite(elapsed) or elapsed <= 0):
        return 'text', 'invalid_feedback'
    goodput = size * 8 / elapsed / 1e9
    if not math.isfinite(goodput) or goodput < frozen['threshold_gbps']:
        return 'text', 'below_threshold'
    return frozen['winner'], 'admitted_kv'


def _pct(values, p):
    return sorted(values)[math.ceil(p * len(values)) - 1] if values else None


def _success(row):
    return (row['status'] == 'ok' and type(row.get('ttft_seconds')) in (int, float)
            and math.isfinite(row['ttft_seconds']) and row['ttft_seconds'] > 0)


def _documents(rows):
    grouped = {}
    for row in rows:
        key = tuple(row[k] for k in ('source_id', 'condition', 'bandwidth_gbps', 'trace', 'phase_seconds', 'route'))
        grouped.setdefault(key, []).append(row)
    return {key: median(r['ttft_seconds'] for r in bucket) if all(map(_success, bucket)) else None
            for key, bucket in grouped.items()}


def summarize(rows, winner=None):
    docs = _documents(rows)
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ('condition', 'bandwidth_gbps', 'trace', 'phase_seconds', 'route'))
        groups.setdefault(key, []).append(row)
    conditions = []
    for key, bucket in groups.items():
        values = [value for k, value in docs.items() if k[1:] == key]
        # Failed documents sort beyond every finite latency and stay in percentile ranks.
        ordered = [v if v is not None else math.inf for v in values]
        p50, p90 = _pct(ordered, .5), _pct(ordered, .9)
        deadline = [_success(r) and r['ttft_seconds'] <= SLO for r in bucket]
        conditions.append(dict(zip(('condition', 'bandwidth_gbps', 'trace', 'phase_seconds', 'route'), key),
                               total=len(bucket), documents=len(values), failed=sum(not _success(r) for r in bucket),
                               quality_pass=sum(r.get('quality_pass') is True for r in bucket),
                               slo_pass=sum(deadline),
                               quality_and_slo_pass=sum(p and r.get('quality_pass') is True for p, r in zip(deadline, bucket)),
                               p50_seconds=None if p50 == math.inf else p50,
                               p90_seconds=None if p90 == math.inf else p90))
    pairs = []
    for key, value in docs.items():
        *meta, route = key
        baselines = ('q3-1536', *TEAM, 'text', 'huffman')
        for baseline in baselines:
            other = (*meta, baseline)
            if route == baseline or other not in docs:
                continue
            ref = docs[other]
            gain = (ref - value) / ref if value is not None and ref else None
            pairs.append(dict(zip(('source_id', 'condition', 'bandwidth_gbps', 'trace', 'phase_seconds'), meta),
                              route=route, baseline=baseline, ttft_seconds=value,
                              baseline_seconds=ref, relative_gain=gain,
                              delta_seconds=value - ref if gain is not None else None,
                              win=value is not None and (ref is None or value < ref)))
    paired_summary = {}
    for row in pairs:
        key = tuple(row[k] for k in ('condition', 'bandwidth_gbps', 'trace', 'phase_seconds', 'route', 'baseline'))
        paired_summary.setdefault(key, []).append(row)
    pair_stats = []
    for key, bucket in paired_summary.items():
        valid = [r for r in bucket if r['relative_gain'] is not None]
        pair_stats.append(dict(zip(('condition', 'bandwidth_gbps', 'trace', 'phase_seconds', 'route', 'baseline'), key),
                               total=len(bucket), finite_pairs=len(valid), wins=sum(r['win'] for r in bucket),
                               median_gain=median(r['relative_gain'] for r in valid) if valid else None,
                               median_delta_seconds=median(r['delta_seconds'] for r in valid) if valid else None))
    p90_by_route = {tuple(r[k] for k in ('condition', 'bandwidth_gbps', 'trace', 'phase_seconds', 'route')):
                    r['p90_seconds'] for r in conditions}
    for row in pair_stats:
        condition = tuple(row[k] for k in ('condition', 'bandwidth_gbps', 'trace', 'phase_seconds'))
        value = p90_by_route[(*condition, row['route'])]
        baseline = p90_by_route[(*condition, row['baseline'])]
        row['p90_relative_gain'] = 1 - value / baseline if baseline and value is not None else None
    realtime = {(r['source_id'], r['trace'], r['phase_seconds'], r['repeat'], r['route']): r
                for r in rows if r['condition'] == 'wall'}
    oracle = []
    for key, text in realtime.items():
        if key[-1] != 'text' or (*key[:-1], winner) not in realtime:
            continue
        kv = realtime[(*key[:-1], winner)]
        options = [r for r in (text, kv) if _success(r)]
        fastest = min(options, key=lambda r: r['ttft_seconds']) if options else None
        oracle.append(dict(zip(('source_id', 'trace', 'phase_seconds', 'repeat'), key[:-1]),
                           route=fastest['route'] if fastest else None,
                           ttft_seconds=fastest['ttft_seconds'] if fastest else None,
                           quality_pass=bool(fastest and fastest.get('quality_pass'))))
    oracle_summary = []
    for trace, phase in sorted({(r['trace'], r['phase_seconds']) for r in oracle}):
        group = [r for r in oracle if (r['trace'], r['phase_seconds']) == (trace, phase)]
        p90 = _pct([r['ttft_seconds'] if r['ttft_seconds'] is not None else math.inf for r in group], .9)
        passes = sum(r['ttft_seconds'] is not None and r['ttft_seconds'] <= SLO for r in group)
        controls = [r for r in conditions if r['condition'] == 'wall' and r['trace'] == trace
                    and r['phase_seconds'] == phase and r['route'] in ('text', winner, 'q3-1536')]
        best_p90 = min((r['p90_seconds'] for r in controls if r['p90_seconds'] is not None), default=None)
        best_slo = max((r['slo_pass'] for r in controls), default=0)
        gain = (best_p90 - p90) / best_p90 if best_p90 and p90 != math.inf else None
        oracle_summary.append(dict(trace=trace, phase_seconds=phase, total=len(group),
                                   p90_seconds=None if p90 == math.inf else p90, slo_pass=passes,
                                   best_fixed_p90_seconds=best_p90, best_fixed_slo_pass=best_slo,
                                   p90_relative_gain=gain, slo_pass_gain=passes - best_slo,
                                   once_warranted=(gain is not None and gain >= ORACLE_MIN_GAIN)
                                   or (passes - best_slo) / len(group) >= ORACLE_MIN_GAIN))
    return {'conditions': conditions, 'paired': pair_stats, 'oracle': oracle_summary}, pairs, oracle


def freeze(rows):
    cases = matrix('screen', SCREEN_IDS)
    fields = tuple(asdict(cases[0]))
    expected = {tuple(asdict(c).values()) for c in cases}
    actual = [tuple(row[k] for k in fields) for row in rows]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError('freeze requires one complete preregistered screening matrix')
    docs = _documents(rows)
    qualified = {route: all(_success(r) and r.get('quality_pass') is True
                            for r in rows if r['route'] == route) for route in SCREEN}

    def med(route, bw):
        values = [docs[(source, 'fixed', bw, None, None, route)] for source in SCREEN_IDS]
        return median(values) if all(v is not None for v in values) else math.inf

    def gains(route, ref):
        return [1 - docs[(src, 'fixed', FOCUS, None, None, route)] /
                docs[(src, 'fixed', FOCUS, None, None, ref)] for src in SCREEN_IDS]

    teams = [r for r in TEAM if qualified[r]]
    team_reference = min(teams, key=lambda r: med(r, FOCUS)) if teams else min(TEAM, key=lambda r: med(r, FOCUS))
    gains_by_route = {r: gains(r, team_reference) for r in (*CANDIDATES, 'q3-1024') if qualified[r] and teams}
    eligible = [r for r in CANDIDATES if r in gains_by_route and median(gains_by_route[r]) >= .10
                and sum(g > 0 for g in gains_by_route[r]) >= 4]
    reference = teams + [r for r in ('q3-1536', 'q3-1024') if qualified[r]]
    winner = min(eligible + reference, key=lambda r: med(r, FOCUS), default='q3-1536')
    # The crossover has to hold through every higher screened bandwidth tier.
    crossover = next((bw for i, bw in enumerate(RATES)
                      if all(med(winner, higher) < med('text', higher) for higher in RATES[i:])), None)
    observations = [r.get('screen_probe_goodput_gbps') for r in rows
                    if r['route'] == winner and r['bandwidth_gbps'] == crossover]
    threshold = median(observations) if observations and all(
        isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in observations) else None
    return {'protocol': 'cachegen-full-length-v1', 'screen_ids': list(SCREEN_IDS), 'winner': winner,
            'qualified': qualified, 'quality_admitted': qualified[winner],
            'focus_gbps': FOCUS, 'team_reference': team_reference, 'team_reference_admitted': bool(teams),
            'paired_screen_gains': gains_by_route, 'crossover_bandwidth_gbps': crossover,
            'threshold_gbps': threshold, 'quality_limit': QUALITY_LIMIT,
            'include_q3_1024': qualified['q3-1024'] and med('q3-1024', FOCUS) <= med('q3-1536', FOCUS)}


def validate_frozen(item):
    threshold = item.get('threshold_gbps')
    if (item.get('protocol') != 'cachegen-full-length-v1' or item.get('screen_ids') != list(SCREEN_IDS)
            or item.get('winner') not in ('q3-1536', 'q3-1024', *TEAM, *CANDIDATES)
            or item.get('team_reference') not in TEAM or type(item.get('quality_admitted')) is not bool
            or item.get('quality_limit') != QUALITY_LIMIT
            or (threshold is not None and (type(threshold) not in (int, float)
                                           or not math.isfinite(threshold) or threshold <= 0))):
        raise ValueError('invalid frozen screening result')
    return item
