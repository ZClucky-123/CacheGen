"""Run a gated CUDA smoke or time-boxed course supplement from a pinned checkout."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback

from study import HERE, REV, FROZEN, Journal, corpus, digest, lines, load, plans, require, save, unit_id, units


def now():
    return datetime.now(timezone.utc).isoformat()


def package_id():
    return digest({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(HERE.iterdir()) if p.suffix in ('.py','.jsonl','.sh')})


def check_units(work,smoke):
    ids=[unit_id(k,u) for k,items in work.items() for u in items]
    require(len(ids)==len(set(ids)), 'Duplicate work unit')
    totals={}
    for k,items in work.items():
        totals[k]=dict(units=len(items),
                       codec=sum(len(u[4]) for u in items if u[2]=='codec'),
                       ttft=sum(len(u[4])*(1 if smoke else 5) for u in items if u[2]=='ttft'))
    _,_,_,budget=plans()
    if smoke:
        require(totals['V2']['codec']==42 and sum(x['ttft'] for x in totals.values())==61,
                'Unexpected smoke coverage')
    else:
        require(totals['V2']['codec']==5460,'Incomplete codec matrix')
        for b in budget[:-1]:
            require(totals[b['block']]['ttft']==b['ttft_formal'],'TTFT matrix differs from plan')
    return totals


def pack(folder):
    target=folder.parent/(folder.name+'.tgz')
    tmp=target.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz') as bundle:
        for p in sorted(folder.iterdir()):
            if p.suffix in ('.json','.jsonl'):
                bundle.add(p,arcname=p.name)
    os.replace(tmp,target)


def measure(folder,smoke,minutes,resume):
    start=time.monotonic()
    root=Path(os.environ['CACHEGEN_REPO_ROOT']).resolve()
    sys.path[:0]=[str(root),str(root/'LMCache')]
    work=units(smoke)
    totals=check_units(work,smoke)
    identity=package_id()
    consumed=0.
    if not smoke:
        gate=load(folder.parent/'smoke/status.json')
        require(gate['status']=='passed' and gate['package']==identity,'Matching smoke required')
        consumed=gate['elapsed_s']
    if resume:
        require((folder/'checkpoint.sqlite').is_file(),'Missing checkpoint')
        previous=load(folder/'status.json')
        require(previous['package']==identity,'Driver changed since checkpoint')
        consumed=previous['consumed_before_s']+previous['elapsed_s']
    else:
        folder.mkdir(exist_ok=False)
    state=dict(status='running',phase='preflight',started_utc=now(),package=identity,
               pid=os.getpid(),plan=totals,minutes=minutes,smoke=smoke,consumed_before_s=consumed)
    def progress(**updates):
        state.update(updates,elapsed_s=round(time.monotonic()-start,2),updated_utc=now())
        save(folder/'status.json',state)
    progress()
    journal=Journal(folder/'checkpoint.sqlite')
    try:
        import torch
        import torchac
        from fastchat.model.compression import CLinear
        from experiments.config import load_config
        from experiments.engine import Engine,timed
        from experiments.records import fingerprint
        from experiments.artifacts import runtime_identity
        from measure import codec_unit,online_unit,train_tables,tensor_identity

        cfg=load_config(root/'experiments/configs/larger-mistral.json')
        require(fingerprint(cfg)==FROZEN,'Unexpected config')
        revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
        require(revision==REV,'Unexpected repository revision')
        torch.set_num_threads(cfg['cpu_threads'])
        torch.manual_seed(cfg['seed'])
        engine=Engine(cfg['model'],load=False,execution=cfg['execution'])
        archive=root/'results/mistral/larger/v3-larger-stable-20261025'
        selection=load(archive/'selection.json')
        runtime=runtime_identity()
        baseline=load(archive/'metadata.json')['runtime']
        for key in ('cpu_quota','memory_limit','gpu_name','codec_binary_sha256','threads','packages'):
            require(runtime[key]==baseline[key],f'Unexpected runtime {key}: {runtime[key]}')
        docs=corpus(root,selection,engine.tokenizer)
        suffix=selection['ttft'][0]['suffix_ids']
        manifest=dict(revision=revision,driver=identity,config_sha256=FROZEN,runtime=runtime,
                      corpus=digest(docs),suffix_ids=suffix,plan=totals)
        if not smoke:
            reference=load(folder.parent/'smoke/manifest.json')
            for key in ('corpus','runtime','revision','config_sha256','suffix_ids'):
                require(manifest[key]==reference[key],f'Smoke identity changed: {key}')
        if resume and (folder/'manifest.json').exists():
            require(manifest==load(folder/'manifest.json'),'Resume inputs differ')
        save(folder/'manifest.json',manifest)
        save(folder/'inputs.json',docs)
        progress(phase='load_model')
        print('Inputs checked. Loading Mistral.',flush=True)
        engine.load()
        with torch.inference_mode():
            progress(phase='fixed_cdf')
            fixed,seconds=timed(lambda:train_tables(engine,docs))
            tables={k:tensor_identity(t) for k,t in fixed.items()}
            if not smoke:
                require(load(folder.parent/'smoke/tables.json')['tables']==tables,'Fixed tables changed')
            save(folder/'tables.json',dict(tables=tables,elapsed_s=seconds))
            budget={r['block']:r for r in plans()[3]}
            last=None
            blob=None
            deadline=start+60*(minutes-25)-consumed
            stop_reason='matrix_exhausted'
            completed=[]
            paused=False
            for block,items in work.items():
                pending=[u for u in items if unit_id(block,u) not in journal.done]
                if not pending:
                    completed.append(block)
                    continue
                if not smoke and block!='V2':
                    remaining=deadline-time.monotonic()
                    need=budget[block]['minutes_high']*60*len(pending)/len(items)
                    if time.monotonic()-start+consumed>=420*60 or need>remaining:
                        stop_reason='target_reached' if remaining>=need else 'reserve_closeout'
                        break
                for u in pending:
                    doc,n,kind,tag,arms=u
                    uid=unit_id(block,u)
                    if not smoke and time.monotonic()>=deadline:
                        stop_reason='budget_checkpoint'
                        paused=True
                        break
                    progress(phase=block,unit=uid,completed_units=len(journal.done),
                             completed_blocks=list(completed))
                    stamp=time.monotonic()
                    if last!=(doc,n):
                        blob=None
                        ids=docs[doc]['ids'][:n]
                        blob,prefill=timed(lambda:engine.prefill(ids))
                        last=(doc,n)
                    if kind=='codec':
                        rows=codec_unit(engine,ids,blob,arms,fixed,uid,smoke)
                    else:
                        rows=online_unit(engine,cfg,ids,suffix,blob,arms,fixed,uid,smoke)
                    for row in rows:
                        row.update(document=doc,tokens=n,prefill_s=prefill)
                    journal.commit(uid,block,time.monotonic()-stamp,rows)
                    if smoke or len(journal.done)%10==0:
                        print(f'{now()} {uid} completed, units={len(journal.done)}',flush=True)
                if paused:
                    break
                completed.append(block)
        progress(phase='export',completed_units=len(journal.done),completed_blocks=completed)
        counts=journal.export(folder)
        measured=Counter()
        codec=Counter()
        for record in lines(folder/'records.jsonl'):
            if record['kind']=='codec':
                codec[record['block']]+=1
                require(record['bitwise_equal'] and len(record['encode_s'])==(1 if smoke else 3),
                        'Codec evidence missing')
            elif record['phase']=='measure':
                measured[record['block']]+=1
                require(record['byte_identity_checked'] and record['ttft_seconds']>0,'Invalid TTFT evidence')
        for k in completed:
            require(measured[k]==totals[k]['ttft'] and codec[k]==totals[k]['codec'],f'Coverage differs: {k}')
        if smoke:
            require(len(completed)==len(work),'Smoke was incomplete')
        if smoke:
            per_kind={}
            for kind in ('codec','ttft'):
                times=[elapsed for uid,elapsed in journal.db.execute('SELECT id,elapsed FROM work')
                       if f'/{kind}/' in uid]
                per_kind[kind]=dict(units=len(times),seconds=sum(times))
            save(folder/'pilot.json',dict(measured=per_kind,elapsed_s=time.monotonic()-start,
                                          planned_minutes=minutes,formal_budget_s=minutes*60-(time.monotonic()-start)))
        result='passed' if smoke else ('checkpoint' if paused else 'finished')
        progress(status=result,reason=stop_reason,counts=counts,formal_ttft=dict(measured),
                 codec=dict(codec),finished_utc=now())
        pack(folder)
        print(f'{result}: {folder} | {counts} | {stop_reason}',flush=True)
    except BaseException as exc:
        progress(status='failed',error=repr(exc),completed_units=len(journal.done))
        traceback.print_exc()
        raise
    finally:
        journal.db.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','run','resume','plan'])
    parser.add_argument('--output',type=Path)
    parser.add_argument('--minutes',type=int,default=480)
    args=parser.parse_args()
    if args.mode=='plan':
        for sm in (True,False):
            print('smoke' if sm else 'formal',check_units(units(sm),sm))
        return
    require(args.output and 30<=args.minutes<=480,'Specify output and a valid time window')
    measure(args.output.resolve(),args.mode=='smoke',args.minutes,args.mode=='resume')


if __name__=='__main__':
    main()
