"""Run one suite process on exactly one snapshot, using the stock journal and task bodies."""
import sys,os,hashlib,time
from pathlib import Path
from functools import partial
from protocol import HERE,load,save,require,CONFIG_ID,sha
OUT=HERE.parent/'combined-results'
def prior(rows):
    gold=load(HERE/'prior.json')
    matched=set()
    for r in rows:
        key=r['case_id']+'/'+r['method']
        if key in gold:
            for name,val in gold[key].items():
                require(r[name]==val,'quality reference differs: '+key+' '+name)
            matched.add(key)
    require(len(matched)==len(gold)==680,'quality coverage')
    return len(matched)

def invoke(side):
    root=HERE/side
    folder=OUT/side
    os.environ['CACHEGEN_REPO_ROOT']=str(root)
    sys.path[:0]=[str(root),str(root/'LMCache')]
    import torch,torchac_cuda
    from fastchat.model import load_model
    from fastchat.model.compression import CLinear
    from experiments import config,suite,artifacts,analysis,tasks,ttft,datasets,engine
    from experiments.records import fingerprint,expected_keys
    import mini_repro.transport
    from lmcache.storage_backend.serde import cachegen_decoder
    from snapshot_meta import collect_metadata
    for mod in (tasks,ttft,engine,mini_repro.transport,cachegen_decoder):
        require(Path(mod.__file__).resolve().is_relative_to(root),'module outside snapshot '+mod.__file__)
    cfgpath=root/'experiments/configs/larger-mistral.json'
    cfg=config.load_config(cfgpath)
    frozen=load(HERE/'metadata.json')
    require(fingerprint(cfg)==CONFIG_ID,'config differs')
    versions=load(HERE/'versions.json')
    desc=dict(role=side,base_commit=versions['old' if side=='old' else 'new'],
        variant='shared-cdf-energy-softK-v1' if side=='joint' else 'adaptive-controls-v1',
        driver=hashlib.sha256((HERE/'SHA256SUMS').read_bytes()).hexdigest(),
        level1_rule=versions['rule'] if side=='joint' else None,table=load(HERE/'tables.json') if side=='joint' else None)
    if side=='old':
        require(artifacts.code_data_identity(root,cfg)==load(HERE/'baseline-inputs.json'),'archived baseline differs')
    path=OUT/(side+'-descriptor.json')
    if path.exists():require(load(path)==desc,'driver changed across attempts')
    else:save(path,desc)
    artifacts.collect_metadata=partial(collect_metadata,descriptor=desc)
    real_selection=datasets.selection
    def select(repo,cfg,tokenizer):
        selected=real_selection(repo,cfg,tokenizer)
        require(fingerprint(selected)==frozen['identity']['selection'],'data selection differs')
        jobs=suite.jobs(cfg)
        expected=expected_keys(cfg,selected,jobs)
        require(sum(map(len,expected.values()))==(12594 if side=='joint' else 2100),'job matrix')
        return selected
    datasets.selection=select
    old_load=engine.Engine.load
    def start(self):
        meta=load(folder/'metadata.json')
        require(meta['model_files_sha256']==frozen['model_files_sha256'],'pinned model differs')
        rt=meta['runtime']
        for k in ('gpu_name','cpu_quota','memory_limit','packages','codec_binary_sha256','threads'):
            require(rt[k]==frozen['runtime'][k],'runtime differs '+k)
        if side!='joint':require(rt==load(OUT/'joint/metadata.json')['runtime'],'GPU/runtime changed')
        print('Loading Mistral for',side,flush=True)
        old_load(self)
        if side=='joint':
            from joint_rule import install
            with torch.inference_mode():install(self,folder,cfg,load(folder/'selection.json'))
            torch.cuda.empty_cache()
    engine.Engine.load=start
    if side=='joint':
        native_report=analysis.report
        def joint_report(run,cfg,journal,expected):
            prior(journal.rows('quality'))
            native_report(run,cfg,journal,expected)
            path=run/'report.md'
            text=path.read_text(encoding='utf8')
            text=text.replace('bash experiments/run.sh --resume '+str(run),'bash '+str(HERE/'launch.sh')+' resume')
            path.write_text('Joint E / shared CDF + energy_softK, cachegen1 only. All cachegen1 rows use corrected keys.\n\n'+text,encoding='utf8')
        analysis.report=joint_report
        original=tasks.ttft
        def measured(engine,cfg,selected,run,journal,job,progress):
            count=prior(journal.rows('quality'))
            save(run/'quality-reproduction.json',dict(matched=count))
            print('Matched',count,'locked quality observations. Starting TTFT.',flush=True)
            return original(engine,cfg,selected,run,journal,job,progress)
        tasks.ttft=measured
    else:
        suite.jobs=lambda cfg:[j for j in config.jobs(cfg) if j['kind']=='adaptive']
        def adaptive_report(run,cfg,journal,expected):
            journal.validate([k for keys in expected.values() for k in keys])
            save(run/'summary.json',dict(role=side,counts={k:len(v) for k,v in expected.items()}))
        analysis.report=adaptive_report
    if side!='old':
        native=ttft.replay
        def fresh(engine,cfg,packets,*args,**kwargs):
            if packets[0].context is not None:packets[0].context.cdf=None
            return native(engine,cfg,packets,*args,**kwargs)
        ttft.replay=fresh
    manifest=folder/'manifest.json'
    if manifest.exists() and load(manifest)['status']=='completed':
        if (folder/'artifacts.json').exists():
            print('Existing complete suite',side,artifacts.verify(folder),flush=True)
            return 0
        # A power loss between the suite's completed marker and its final seal.
        # Resume only after the SQLite journal has proved the entire matrix exists.
        from experiments.records import Journal,validate_task_records
        state=load(manifest)
        require((folder/'records.sqlite3').is_file(),'missing journal')
        expected=expected_keys(cfg,load(folder/'selection.json'),state['jobs'])
        j=Journal(folder/'records.sqlite3',state['identity'])
        try:
            j.validate([item for keys in expected.values() for item in keys])
            for job in state['jobs']:validate_task_records(j,job,expected[job['name']])
        finally:j.close()
        save(manifest,dict(state,status='interrupted',error='incomplete seal'))
    if folder.exists() and not all((folder/f).exists() for f in ('metadata.json','selection.json','records.sqlite3','manifest.json','config.json')):
        require(not (folder/'records.sqlite3').exists(),'incomplete manifest with checkpoint; inspect before resume')
        folder.rename(OUT/(side+'-initialization-'+str(time.time_ns())))
    args=['--resume',str(folder)] if folder.exists() else ['--config',str(cfgpath),'--output-root',str(OUT),'--run-id',side]
    return suite.main(args)
if __name__=='__main__':sys.exit(invoke(sys.argv[1]))
