"""Rebuild descriptive tables and static plots from archived losses; no ML inference."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
ORDER = ['raw', 'uniform8', 'uniform4', 'cachegen1', 'cachegen2', 'cachegen3',
         'paper-r8-original', 'no-delta-r10']
LABELS = ['Raw KV', 'Uniform8', 'Uniform4', 'Public 1', 'Public 2', 'Public 3',
          'Paper interp. r8', 'No-delta r10']


def write_csv(name, rows):
    with (ROOT/'data'/name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


def main():
    documents = defaultdict(list)
    offsets = defaultdict(lambda: [0., 0., 0., 0])
    windows = []
    seen = set()
    for path in sorted((ROOT/'data').glob('rows-*.jsonl.gz')):
        with gzip.open(path, 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                key = (row['article_id'], row['window'], row['context_tokens'], row['method'])
                assert key not in seen
                seen.add(key)
                delta = row['token_delta_nll']; count = len(delta)
                assert count == len(row['token_nll']) == 512
                item = {k: row[k] for k in ('article_id', 'window', 'target_start', 'context_tokens', 'method')}
                item.update(nll=sum(row['token_nll'])/count, delta_nll=sum(delta)/count,
                            first32_delta_nll=sum(delta[:32])/32,
                            next96_delta_nll=sum(delta[32:128])/96,
                            last384_delta_nll=sum(delta[128:])/384,
                            layer_relative_squared_error_mean=statistics.mean(row['layer_relative_squared_error']),
                            wire_bytes=row['wire_bytes'], seconds=row['seconds'])
                windows.append(item)
                documents[row['article_id'], row['context_tokens'], row['method']].append(item)
                offset = offsets[row['context_tokens'], row['method']]
                for i, value in enumerate((item['first32_delta_nll'], item['next96_delta_nll'], item['last384_delta_nll'])):
                    offset[i] += value
                offset[3] += 1
    assert len(seen) == 8640
    write_csv('windows.csv', windows)
    article_rows = []
    for (article, length, method), group in sorted(documents.items()):
        assert len(group) == 3
        article_rows.append({'article_id': article, 'context_tokens': length, 'method': method,
                             'windows': 3, 'target_tokens': 1536,
                             'nll': statistics.mean(g['nll'] for g in group),
                             'delta_nll': statistics.mean(g['delta_nll'] for g in group)})
    write_csv('articles.csv', article_rows)
    summary = json.loads((ROOT/'evidence/summary.json').read_text())
    table = []
    for length in (1024, 4096):
        for method in ORDER:
            source = next(x for x in summary if (x['context_tokens'], x['method']) == (length, method))
            offset = offsets[length, method]
            row = {k: v for k, v in source.items() if not isinstance(v, list)}
            low, high = source['delta_nll_article_bootstrap_ci95']
            row.update(ci95_low=low, ci95_high=high,
                       ppl_increase_percent=(source['ppl_ratio_to_raw']-1)*100,
                       first32_delta_nll=offset[0]/offset[3],
                       next96_delta_nll=offset[1]/offset[3], last384_delta_nll=offset[2]/offset[3])
            table.append(row)
    write_csv('summary.csv', table)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = ROOT/'figures'; figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    colors = ['#9ca3af', '#23967f', '#83b8a8', '#ef8a62', '#d69c35', '#4078ac', '#af4a73', '#8073ac']
    for ax, length in zip(axes, (1024, 4096)):
        group = [next(r for r in table if (r['context_tokens'], r['method']) == (length, m)) for m in ORDER]
        means = [r['delta_nll'] for r in group]
        ax.bar(range(8), means, color=colors)
        ax.errorbar(range(8), means, yerr=[[max(0,r['delta_nll']-r['ci95_low']) for r in group],
                    [max(0,r['ci95_high']-r['delta_nll']) for r in group]], fmt='none', ecolor='#111111', capsize=3)
        ax.set_xticks(range(8), LABELS, rotation=40, ha='right')
        ax.set_title(f'{length} context tokens')
        ax.axhline(0, color='#444444', linewidth=.7)
    axes[0].set_ylabel('Mean delta NLL (nats / target token)')
    fig.suptitle('180 articles, 3 windows each; article bootstrap 95% CI')
    fig.tight_layout()
    for suffix in ('png', 'pdf'):fig.savefig(figures/f'delta-nll.{suffix}', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
    for ax, length in zip(axes, (1024, 4096)):
        for method in ('uniform8', 'cachegen1', 'cachegen3', 'paper-r8-original', 'no-delta-r10'):
            r = next(r for r in table if (r['context_tokens'], r['method']) == (length, method))
            ax.plot(range(3), [r['first32_delta_nll'], r['next96_delta_nll'], r['last384_delta_nll']],
                    marker='o', color=colors[ORDER.index(method)], label=LABELS[ORDER.index(method)])
        ax.set_xticks(range(3), ['0–31', '32–127', '128–511'])
        ax.set_xlabel('Position in teacher-forced target block')
        ax.set_title(f'{length} context tokens')
        ax.axhline(0, color='#444444', linewidth=.7)
    axes[0].set_ylabel('Mean delta NLL (nats / target token)')
    axes[1].legend(frameon=False)
    fig.tight_layout()
    for suffix in ('png', 'pdf'):fig.savefig(figures/f'target-position.{suffix}', dpi=180)
    plt.close(fig)
    for length in (1024, 4096):
        for method in ('cachegen3', 'paper-r8-original'):
            row = next(r for r in table if (r['context_tokens'], r['method']) == (length, method))
            print(length, method, 'mean', row['delta_nll'], 'first32', row['first32_delta_nll'], 'last384', row['last384_delta_nll'])
    files = [p for p in ROOT.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.json']
    (ROOT/'SHA256SUMS.json').write_text(json.dumps({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                                  for p in sorted(files)}, indent=2)+'\n')


if __name__ == '__main__':
    main()
