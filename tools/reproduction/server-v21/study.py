"""Offline inputs, work units and durable checkpoints for the course V2.1 run."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import os
import random
import sqlite3

HERE = Path(__file__).resolve().parent
REV = '9c33697195c79370d7d2985fc6e6ab33cd7287c0'
FROZEN = 'bed02eb23a62264611695cc555bdb579f92872ed09b8e60a92eddc6ad51e5768'
LEVELS = ('cachegen1', 'cachegen2', 'cachegen3')
GENRES = ('longchat', 'code', 'chinese', 'mixed', 'multi_document', 'repetition', 'heterogeneous')


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(canonical(value) + '\n', encoding='utf8')
    os.replace(tmp, path)


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def lines(path):
    with path.open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def corpus(root, selection, tokenizer):
    """All non-synthetic sources are in the pinned project. Freeze actual token IDs."""
    docs = {}
    ids = {r['source_id']: r['context_ids'] for r in selection['quality'] if r['context_tokens']==4096}

    def add(label, tokens, sources):
        require(len(tokens)>=4096, f'Input {label} too short: {len(tokens)} tokens')
        docs[label] = dict(sources=sources, ids=tokens[:4096], token_sha256=digest(tokens[:4096]))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False, verbose=False)

    def read(names):
        return encode('\n\n'.join((root/name).read_text(encoding='utf8') for name in names))

    for i in range(20):
        add(f'longchat-{i}', ids[i], [f'test_data/longchat.jsonl#{i}'])
    chinese = [
        ['reports/mistral/20261029-paper-core-analysis/论文差异记录.md'],
        ['reports/mistral/20261024-mistral7b/小规模复现实验报告.md'],
        ['docs/reproduction/SHARED_FRAMEWORK.md','docs/reproduction/SHARED_FRAMEWORK_AUDIT.md'],
        ['docs/reproduction/PAPER_COMPRESSION.md','docs/reproduction/PAPER_ALIGNMENT.md'],
        ['reports/mistral/20261026-larger-analysis/实验结果分析.md',
         'reports/mistral/20261026-larger-analysis/loss_distribution/损失分布与原因分析.md']]
    mixed = [
        ['docs/reproduction/MISTRAL_REPRODUCTION.md'],
        ['docs/reproduction/SHARED_FRAMEWORK_V2.md','docs/reproduction/MISTRAL_ENVIRONMENT.md'],
        ['docs/reproduction/FULL_LENGTH_PIPELINE.md','docs/reproduction/FULL_LENGTH_ADAPTIVE.md'],
        ['docs/reproduction/DELTA_DIAGNOSTICS_PREPARATION.md','docs/reproduction/DELTA_MODEL_DATA_ALIGNMENT.md'],
        ['mini_repro/README.md','mini_repro/EXPERIMENT_PROTOCOL.md']]
    code = [['experiments/analysis.py','experiments/analysis_v3.py'],
            ['experiments/tasks.py','experiments/suite.py'],
            ['tools/paper_study.py','tools/paper_compression.py'],
            ['mini_repro/adaptive.py','mini_repro/transport.py'],
            ['tests/test_shared_framework.py','tests/test_workspace.py']]
    longchat = lines(root/'test_data/longchat.jsonl')
    narrative = lines(root/'test_data/nqa.jsonl')
    used = set()
    for i in range(5):
        add(f'code-{i}',read(code[i]),code[i])
        add(f'chinese-{i}',read(chinese[i]),chinese[i])
        en = encode(longchat[20+i]['prompt'])
        zh = read(mixed[i])
        tokens = []
        for start in range(0,2048,256):
            tokens.extend(en[start:start+256])
            tokens.extend(zh[start:start+256])
        add(f'mixed-{i}',tokens,[*mixed[i],f'test_data/longchat.jsonl#{20+i}'])
        pieces, sources = [], []
        for j in range(i,len(narrative),5):
            part = encode(narrative[j]['prompt'])[512:1536]
            if len(part)!=1024 or digest(part) in used:
                continue
            used.add(digest(part))
            pieces.extend(part)
            sources.append(f'test_data/nqa.jsonl#{j}[512:1536]')
            if len(pieces)==4096:
                break
        add(f'multi_document-{i}', pieces, sources)
        phrase = encode(f'The station {i+1} sends the same observation at every interval. ')
        add(f'repetition-{i}', phrase*512, [f'synthetic repeated phrase {i}'])
        rng = random.Random(90210+i)
        diverse = []
        for block in range(16):
            kind = block % 4
            if kind==0:
                content = f'第{i+1}组样本在山谷记录降雨量和气温。'*64
            elif kind==1:
                content = ' '.join(str(rng.randrange(100000)) for _ in range(260))
            elif kind==2:
                content = '\n'.join(f'def f_{i}_{k}(v): return (v+{k}) % 31' for k in range(40))
            else:
                content = f' task-{i} '*260
            diverse.extend(encode(content)[:256])
        add(f'heterogeneous-{i}',diverse,[f'synthetic alternating blocks seed={90210+i}'])
    require(len(docs)==50, 'Missing study documents')
    for n in (1024,2048,4096):
        require(len({digest(v['ids'][:n]) for v in docs.values()})==50, f'Duplicate {n}-token prefixes')
    return docs


def plans():
    arms = lines(HERE/'codec-plan.jsonl')
    ttft = lines(HERE/'ttft-plan.jsonl')
    extensions = lines(HERE/'window-extensions.jsonl')
    budgets = lines(HERE/'window-budget.jsonl')
    require(len(arms)==len({r['arm'] for r in arms})==156 and len(ttft)==145, 'Unexpected V2 matrix')
    for r in extensions:
        n, size = r['tokens'], r['chunk_tokens']
        r['target_gbps'] = r['gbps']
        r['group_chunks'] = 1 if r['policy']=='independent' else n//size
        r['arm'] = f"{r['method']}-{n}-{r['policy']}"
    return arms,ttft,extensions,budgets


def units(smoke=False):
    arms,ttft,ext,budgets = plans()
    work = defaultdict(list)
    for genre in GENRES:
        for idx in range(5):
            doc = f'{genre}-{idx}'
            if smoke and doc not in ('longchat-0','heterogeneous-0'):
                continue
            for n in (1024,2048,4096):
                if smoke and n!=4096:
                    continue
                for method in LEVELS:
                    subset=[r for r in arms if r['tokens']==n and r['method']==method]
                    if smoke:
                        subset=[r for r in subset if (r['chunk_tokens']==256 and r['group_chunks'] in (1,4,16))
                                or (r['chunk_tokens'],r['group_chunks']) in ((128,32),(4096,1))]
                    work['V2'].append((doc,n,'codec',method,subset))
                conditions=defaultdict(list)
                for r in ttft:
                    if r['genre']!=genre or r['tokens']!=n:
                        continue
                    if smoke and (r['target_gbps']==.1 or r['chunk_tokens'] not in (256,4096)):
                        continue
                    k=(r['target_gbps'],r['mode'],r['method'])
                    conditions[k].append(r)
                order=list(conditions)
                random.Random(f'{doc}/{n}').shuffle(order)
                for k in order:
                    work['V2'].append((doc,n,'ttft',str(k),conditions[k]))
    for entry in budgets[1:-1]:
        block=entry['block']
        if smoke and block not in ('X1','Y1'):
            continue
        for idx in range(10,11 if smoke else 20):
            for n in ((2560,) if smoke else (2048,2560,3072,3584,4096)):
                subset=[r for r in ext if r['block']==block and r['tokens']==n]
                require(len(subset)==(4 if block.startswith('X') else 6), 'Incomplete extension')
                work[block].append((f'longchat-{idx}',n,'ttft',block,subset))
    return work


def unit_id(block,unit):
    return '/'.join(map(str,(block,*unit[:4])))


class Journal:
    def __init__(self,path):
        self.db=sqlite3.connect(path)
        self.db.execute('CREATE TABLE IF NOT EXISTS work (id TEXT PRIMARY KEY, block TEXT, elapsed REAL, body TEXT)')
        self.done={r[0] for r in self.db.execute('SELECT id FROM work')}

    def commit(self,uid,block,elapsed,rows):
        with self.db:
            self.db.execute('INSERT INTO work VALUES (?,?,?,?)',(uid,block,elapsed,canonical(rows)))
        self.done.add(uid)

    def export(self,folder):
        counts=defaultdict(int)
        with (folder/'records.tmp').open('w',encoding='utf8') as f:
            for uid,block,elapsed,body in self.db.execute('SELECT * FROM work ORDER BY rowid'):
                for row in json.loads(body):
                    counts[row['kind']]+=1
                    print(canonical(dict(unit=uid,block=block,unit_seconds=elapsed,**row)),file=f)
        os.replace(folder/'records.tmp',folder/'records.jsonl')
        return dict(counts)
