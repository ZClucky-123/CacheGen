"""Pinned input split, selection rule, checkpoints and reports (no Torch imports)."""
from pathlib import Path
import csv
import hashlib
import json
import statistics as st
import sqlite3
import os
import tarfile
import time

HERE=Path(__file__).resolve().parent
BASE='9c33697195c79370d7d2985fc6e6ab33cd7287c0'
CONFIG_ID='bed02eb23a62264611695cc555bdb579f92872ed09b8e60a92eddc6ad51e5768'
LENGTHS=(1024,2048,4096)
CONTROLS=['raw','cachegen1','cachegen2','cachegen3']


def require(ok,detail):
    if not ok:
        raise RuntimeError(detail)


def canon(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def sha(value):
    return hashlib.sha256(canon(value).encode()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(canon(value)+'\n',encoding='utf8')
    os.replace(temp,path)


def cases(repo,selected,tokenizer):
    def tokens(prompt):
        return tokenizer.encode(prompt,add_special_tokens=False,verbose=False)
    data={}
    with (repo/'test_data/longchat.jsonl').open(encoding='utf8') as f:
        for line in f:
            row=json.loads(line)
            data[row['test_id']]=tokens(row['prompt'])
    require(set(data)==set(range(50)) and min(map(len,data.values()))>=4224,'Missing LongChat tokens')
    require(len({sha(x[:4096]) for x in data.values()})==50,'Duplicate 4K LongChat source')
    for row in selected['quality']:
        ids=data[row['source_id']]
        require(ids[:len(row['context_ids'])+32]==row['context_ids']+row['continuation_ids'],
                f"Frozen token mismatch: {row['case_id']}")
    # Deduplicate NarrativeQA by story content, before choosing the evaluation windows.
    stories={}
    with (repo/'test_data/nqa.jsonl').open(encoding='utf8') as f:
        for line in f:
            prompt=json.loads(line)['prompt']
            key=sha(prompt[500:4500])
            if key not in stories:
                ids=tokens(prompt)[256:]
                if len(ids)>=4224:stories[key]=ids
    require(len(stories)>=5,'Insufficient distinct narrative inputs')
    return data,list(stories.values())


def natural(ids,n,count=32,start=0):
    require(len(ids)>=start+n+count,'Continuation too short')
    return dict(context_ids=ids[start:start+n],continuation_ids=ids[start+n:start+n+count])


def pick(rows,methods):
    # Only development data enters this ranking. Penalize a large tail or a
    # short-context regression; use 128-token loss as a stability check.
    scores=[]
    for method in methods:
        means={}
        for n in LENGTHS:
            subset=[r for r in rows if r['method']==method and r['tokens']==n]
            require(len(subset)==10,f'Development matrix incomplete: {method}/{n}')
            means[n]=st.mean(r['delta_nll'] for r in subset)
        longest=[r for r in rows if r['method']==method and r['tokens']==4096]
        tail=st.mean(sorted(r['delta_nll'] for r in longest)[-2:])
        long_delta=st.mean(r['delta_long'] for r in longest)
        objective=means[4096]+.25*tail+.5*long_delta+.25*(means[1024]+means[2048])
        objective+=2*sum(max(0,d-.02) for d in means.values())
        scores.append(dict(method=method,means={str(k):v for k,v in means.items()},
                           tail=tail,long_delta=long_delta,objective=objective))
    ranking=sorted(scores,key=lambda r:(r['objective'],r['method']))
    winner=ranking[0]['method']
    finalists=list(dict.fromkeys([winner,'static_K','scale_K','scale_KV',
                                  *[s['method'] for s in ranking[:4]]]))
    return dict(primary=winner,finalists=finalists,ranking=ranking)


def gates(rows,methods):
    result=[]
    for m in methods:
        for n in LENGTHS:
            natural_rows=[r for r in rows if r['method']==m and r['tokens']==n and r['split']=='frozen']
            qa=[r for r in rows if r['method']==m and r['tokens']==n and r['split']=='controlled']
            if len(natural_rows)!=20 or len(qa)!=30:continue
            correct=[r for r in qa if r['raw_em']==1]
            retention=st.mean(r['em'] for r in correct) if correct else None
            losses=[r['delta_nll'] for r in natural_rows]
            result.append(dict(method=m,tokens=n,documents=len(losses),questions=len(qa),
                mean_nll=st.mean(r['nll'] for r in natural_rows),mean_delta_nll=st.mean(losses),
                tail4_delta=st.mean(sorted(losses)[-4:]),raw_correct=len(correct),
                retention=retention,mean_em=st.mean(r['em'] for r in qa),
                mean_bytes=st.mean(r['wire_bytes'] for r in natural_rows),
                gate='unassessable' if not correct else 'pass' if retention>=.9 and st.mean(losses)<=.02 else 'fail'))
    return result


class Store:
    def __init__(self,folder):
        self.folder=folder
        self.db=sqlite3.connect(folder/'progress.sqlite')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY,phase TEXT,seconds REAL,body TEXT)')
        self.done={r[0] for r in self.db.execute('SELECT id FROM jobs')}

    def run(self,key,fn,*args):
        if key in self.done:return
        begin=time.monotonic()
        stage=key.split('/')[0]
        save(self.folder/'progress.json',dict(phase=stage,current=key,completed=len(self.done),updated=time.time()))
        result=fn(*args)
        require(bool(result),'Empty result for '+key)
        elapsed=time.monotonic()-begin
        with self.db:
            self.db.execute('INSERT INTO jobs VALUES (?,?,?,?)',(key,stage,elapsed,canon(result)))
        self.done.add(key)
        if len(self.done)%10==0 or stage=='smoke':
            print(time.strftime('%Y-%m-%d %H:%M:%S UTC',time.gmtime()),key,'done',len(self.done),flush=True)

    def rows(self,phases=None):
        for key,stage,seconds,body in self.db.execute('SELECT * FROM jobs ORDER BY rowid'):
            if phases and stage not in phases:continue
            for row in json.loads(body):
                yield dict(row,job=key,split=stage,job_seconds=seconds)

    def export(self):
        dest=self.folder/'records.jsonl'
        with dest.with_suffix('.tmp').open('w',encoding='utf8') as stream:
            for row in self.rows():print(canon(row),file=stream)
        os.replace(dest.with_suffix('.tmp'),dest)

    def report(self,methods):
        records=list(self.rows({'frozen','controlled'}))
        result=gates(records,methods)
        require(len(result)==len(methods)*3,'Missing quality gate results')
        with (self.folder/'quality.csv').open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)
        self.export()
        return result


def archive(folder):
    tmp=folder.parent/(folder.name+'.partial')
    with tarfile.open(tmp,'w:gz') as tar:
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix in ('.json','.jsonl','.csv','.pt','.log'):
                tar.add(p,arcname=p.name)
        for p in sorted(HERE.iterdir()):
            if p.suffix in ('.py','.sh','.md') or p.name=='SHA256SUMS':
                tar.add(p,arcname='driver/'+p.name)
    os.replace(tmp,folder.parent/(folder.name+'.tgz'))
