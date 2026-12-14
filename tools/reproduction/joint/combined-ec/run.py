import sys,os,time,tarfile,traceback,hashlib,subprocess,fcntl
from protocol import HERE,load,save,require
from measure import OUT
from audit import SIDES,audit,finish
def status():
    if not (OUT/'status.json').exists():
        print('No run started');return
    state=load(OUT/'status.json')
    print(state['status'],state['stage'],'elapsed %.2f h'%((state.get('finished',time.time())-state['started'])/3600))
    done=0
    for side in SIDES:
        total=12594 if side=='joint' else 2100
        mf=OUT/side/'manifest.json'
        if not mf.exists():print(side,'pending');continue
        m=load(mf)
        p=m.get('progress',{})
        n=total if m['status']=='completed' else p.get('completed',0)
        done+=n
        print(side,m['status'],str(n)+'/'+str(total),p.get('stage'),p.get('current_observation',''))
        if m.get('error'):print(m['error'])
    print('total',str(done)+'/16794')
    if state.get('error'):print(state['error'])
    if state['status']=='completed':print('verified',OUT.parent/'combined-results.tgz')

def release_cache():
    path=Path(os.environ['HF_HUB_CACHE'])/'models--mistral-community--Mistral-7B-v0.2/snapshots/80cf49b18de6354fd8a6d1e81c177dd830e05eea'
    for i in range(1,4):
        with (path/f'model-{i:05d}-of-00003.safetensors').open('rb') as fp:
            os.posix_fadvise(fp.fileno(),0,0,os.POSIX_FADV_DONTNEED)

def archive():
    dest=OUT.parent/'combined-results.tgz'
    tmp=dest.with_suffix('.part')
    with tarfile.open(tmp,'w:gz',compresslevel=3) as tf:
        for p in sorted(OUT.iterdir()):
            if p.name in SIDES:tf.add(p,arcname=p.name)
            elif p.is_file() and p.name!='status.json':tf.add(p,arcname=p.name)
        for p in sorted(HERE.iterdir()):
            if p.is_file():tf.add(p,arcname='driver/'+p.name)
    with tarfile.open(tmp,'r|gz') as tf:
        names={m.name for m in tf}
    require({'checks.json','comparison.jsonl',*(s+'/records.jsonl' for s in SIDES)}<=names,'archive incomplete')
    os.replace(tmp,dest)
    print('archive',dest,dest.stat().st_size,flush=True)

from pathlib import Path
def run(mode):
    OUT.mkdir(exist_ok=True)
    fp=OUT/'status.json'
    if mode=='start':require(not fp.exists(),'already started; use status/resume')
    if mode=='resume':require(fp.exists(),'start first')
    if fp.exists() and load(fp)['status']=='completed':return status()
    lock=(OUT.parent/'combined-ec.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    driver=hashlib.sha256((HERE/'SHA256SUMS').read_bytes()).hexdigest()
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    if fp.exists():
        old=load(fp)
        require(old['driver']==driver and old['gpu']==gpu,'changed GPU or driver; preserve previous checkpoint')
    state=dict(started=load(fp)['started'] if fp.exists() else time.time(),status='running',stage='preflight',driver=driver,gpu=gpu)
    def update(**kw):
        state.update(kw);save(fp,state)
    update()
    try:
        for side in SIDES:
            update(stage=side)
            env=dict(os.environ,CACHEGEN_REPO_ROOT=str(HERE/side),PYTHONPATH=os.pathsep.join([str(HERE/side),str(HERE/side/'LMCache')]))
            print('Starting or resuming',side,time.ctime(),flush=True)
            for attempt in (1,2):
                release_cache()
                ret=subprocess.run([sys.executable,'-u',str(HERE/'measure.py'),side],cwd=HERE/side,env=env)
                if not ret.returncode:break
                manifest=OUT/side/'manifest.json'
                if attempt==1 and manifest.exists() and 'Preflight resource estimate' in load(manifest).get('error',''):
                    print('Resource preflight failed. Retrying after reclaiming model pages.',flush=True)
                    time.sleep(15);continue
                raise RuntimeError(side+' exit '+str(ret.returncode))
            update(stage=side+'-audit')
            audit(side)
        update(stage='pair-and-archive')
        finish()
        archive()
        update(status='completed',stage='verified',finished=time.time())
        status()
    except BaseException as e:
        update(status='failed',error=repr(e),finished=time.time())
        raise
if __name__=='__main__':
    if sys.argv[1]=='status':status()
    else:run(sys.argv[1])
