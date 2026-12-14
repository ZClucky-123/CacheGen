"""Single GPU. Subprocesses never import code from the other snapshot."""
import hashlib,sys,os,time,subprocess,traceback,sqlite3,tarfile
from pathlib import Path
from protocol import HERE,Store,require,load,save,sha,CONFIG_ID,canon
from plan import tasks,cases
from check import verify
BASE=HERE.parent/'phase1-results'
def check_or_save(path,obj):
    if path.exists():require(load(path)==obj,'identity differs: '+path.name)
    else:save(path,obj)

def update(out,**items):
    path=out/'status.json'
    state=load(path) if path.exists() else {}
    state.update(items,updated=time.time())
    save(path,state)

def identity():
    return dict(driver=hashlib.sha256((HERE/'SHA256SUMS').read_bytes()).hexdigest(),versions=load(HERE/'versions.json'),
                gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip())

def child(out,side,jobs,smoke,deadline):
    root=HERE/side
    sys.path[:0]=[str(root),str(root/'LMCache')]
    print('Loading',side,len(jobs),'jobs',time.ctime(),flush=True)
    import torch,torchac_cuda
    from fastchat.model import load_model
    from fastchat.model.compression import CLinear
    from experiments.config import load_config
    from experiments.engine import Engine
    from experiments.artifacts import runtime_identity
    from experiments.records import fingerprint
    import experiments.ttft,mini_repro.transport
    from lmcache.storage_backend.serde import cachegen_decoder
    from bench import Bench
    for mod in (experiments.ttft,mini_repro.transport,cachegen_decoder):
        require(Path(mod.__file__).resolve().is_relative_to(root),mod.__file__)
    cfg=load_config(root/'experiments/configs/larger-mistral.json')
    require(fingerprint(cfg)==CONFIG_ID,'frozen cfg')
    frozen=load(HERE/'metadata.json')
    require(fingerprint(load(HERE/'selection.json'))==frozen['identity']['selection'],'frozen cases')
    torch.manual_seed(cfg['seed'])
    torch.set_num_threads(cfg['cpu_threads'])
    engine=Engine(cfg['model'],load=False,execution=cfg['execution'])
    rt=runtime_identity()
    for k in ('cpu_quota','memory_limit','gpu_name','codec_binary_sha256','threads','packages'):
        require(rt[k]==frozen['runtime'][k],f'runtime {k}: {rt[k]}')
    check_or_save(out/'runtime.json',rt)
    dataset=cases(root,engine.tokenizer)
    check_or_save(out/'inputs.json',dataset)
    print('Inputs verified. Loading Mistral.',flush=True)
    engine.load()
    tables={}
    if side=='new':
        tables=torch.load(HERE/'centers.pt',map_location='cuda',weights_only=True)
        require(all(torch.isfinite(x).all().item() for x in tables.values()),'invalid calibrated tables')
        check_or_save(out/'tables.json',dict(archive=load(HERE/'tables.json'),resident_B={k:x.nbytes for k,x in tables.items()},
            K_only_B={k:x[0].nbytes+(0 if k=='static' else tables['thresholds'][0].nbytes)
                      for k,x in tables.items() if k!='thresholds'}))
    bench=Bench(engine,cfg,tables,smoke)
    bench.cfg_id=load(HERE/'versions.json')[side]
    journal=Store(out)
    with torch.inference_mode():
        for key in jobs:
            reserve=420 if key.startswith('D/') else 180
            if time.time()>deadline-reserve:
                journal.db.close()
                return 75
            require(key.split('/')[1]==side,'wrong process')
            case=dataset[key.split('/')[2]]
            journal.run(key,bench.run,key,case)
    journal.db.close()
    return 0

def blocks(smoke):
    # Use two loads in smoke. ABBA across matched document halves in main.
    groups=[]
    for side,keys in tasks(smoke):
        if smoke:
            index=int(side=='new')
            if len(groups)<=index:groups.append((side,[]))
            groups[index][1].extend(keys)
        elif groups and groups[-1][0]==side and keys[0].startswith('A') and groups[-1][1][0].startswith('A'):
            groups[-1][1].extend(keys)
        else:groups.append((side,list(keys)))
    return groups

def export(out,final):
    temp=out.parent/(out.name+'.part')
    with tarfile.open(temp,'w:gz') as tf:
        for p in sorted(out.iterdir()):
            if p.suffix in ('.json','.jsonl','.log') and p.name!='status.json':tf.add(p,arcname=p.name)
        import io
        content=(canon(final)+'\n').encode()
        info=tarfile.TarInfo('status.json')
        info.size=len(content)
        tf.addfile(info,io.BytesIO(content))
        if out.name=='main':tf.add(BASE/'smoke.tgz',arcname='smoke.tgz')
        for p in sorted(HERE.iterdir()):
            if p.is_file() and (p.suffix in ('.py','.sh') or p.name in ('SHA256SUMS','versions.json','tables.json')):
                tf.add(p,arcname='driver/'+p.name)
    os.replace(temp,BASE/(out.name+'.tgz'))

def main(mode,budget):
    smoke=mode=='smoke'
    start=time.time()
    who=identity()
    out=BASE/('smoke' if smoke else 'main')
    if not smoke:
        pre=load(BASE/'smoke/status.json')
        require(pre['status']=='passed' and load(BASE/'smoke/run.json')==dict(who,smoke=True),'same-GPU smoke required')
        require(load(BASE/'smoke/checks.json')['matrix_complete'],'missing smoke checks')
        if mode=='start':budget-=pre['elapsed_s']/3600
    if mode=='resume':
        require((out/'progress.sqlite').is_file(),'missing main checkpoint')
        require(load(out/'status.json')['status']!='completed','already complete')
    else:require(not (out/'progress.sqlite').exists(),'existing run')
    out.mkdir(exist_ok=True,parents=True)
    check_or_save(out/'run.json',dict(who,smoke=smoke))
    journal=Store(out)
    schedule=blocks(smoke)
    total=sum(len(keys) for _,keys in schedule)
    deadline=start+budget*3600
    update(out,status='running',started=start,deadline=deadline,total=total,pid=os.getpid(),reason='',last_count=len(journal.done))
    try:
        for index,(side,keys) in enumerate(schedule):
            pending=[k for k in keys if k not in journal.done]
            if not pending:continue
            if time.time()>deadline-260:break
            sec=pending[0].split('/')[0]
            if not smoke and sec=='D' and not any(k.startswith('D/') for k in journal.done) and deadline-time.time()<6000:
                print('D deferred: less than 100 minutes left',flush=True)
                break
            update(out,block=index+1,side=side,phase=sec,first_job=pending[0],last_count=len(journal.done))
            env=dict(os.environ,CACHEGEN_REPO_ROOT=str(HERE/side),PYTHONPATH=os.pathsep.join([str(HERE/side),str(HERE/side/'LMCache')]))
            ret=subprocess.run([sys.executable,'-u',str(HERE/'runner.py'),'worker',str(out),side,str(deadline),str(int(smoke))],
                input=canon(pending),text=True,cwd=HERE/side,env=env)
            journal.db.close()
            journal=Store(out)
            if ret.returncode==75:break
            require(ret.returncode==0,'worker failed with exit '+str(ret.returncode))
            require(set(keys)<=journal.done,'incomplete worker block')
            journal.export()
            verify(out,smoke,False)
        complete=len(journal.done)==total
        require(complete or not smoke,'smoke time expired')
        journal.export()
        checks=verify(out,smoke,complete)
        state=('passed' if smoke else 'completed') if complete else 'checkpoint'
        update(out,status='exporting',phase='export',last_count=len(journal.done),elapsed_s=time.time()-start,
               reason='matrix exhausted' if complete else 'resume required')
        final=dict(load(out/'status.json'),status=state)
        export(out,final)
        save(out/'status.json',final)
        print(state,checks,'evidence',BASE/(out.name+'.tgz'),flush=True)
    except BaseException:
        update(out,status='failed',reason=traceback.format_exc()[-800:])
        raise
    finally:
        journal.db.close()
if __name__=='__main__':
    if sys.argv[1]=='worker':
        sys.exit(child(Path(sys.argv[2]),sys.argv[3],__import__('json').load(sys.stdin),bool(int(sys.argv[5])),float(sys.argv[4])))
    main(sys.argv[1],float(sys.argv[2]))
