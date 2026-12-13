"""Unattended Mistral quality experiment. Smoke failures always stop the run."""
import argparse
from dataclasses import asdict
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import statistics as st
from protocol import (HERE, BASE, CONFIG_ID, LENGTHS, CONTROLS, Store, archive, cases,
                      load, natural, pick, require, save, sha)


def run(out,resume,hours):
    start=time.time()
    root=Path(os.environ['CACHEGEN_REPO_ROOT']).resolve()
    sys.path[:0]=[str(root),str(root/'LMCache')]
    if not resume:
        out.mkdir(exist_ok=False)
    require(not resume or (out/'progress.sqlite').is_file(),'Missing checkpoint')
    journal=Store(out)
    state={'started':start,'pid':os.getpid(),'budget_hours':hours,'status':'running'}

    def update(**extra):
        state.update(extra,completed=len(journal.done),updated=time.time())
        save(out/'status.json',state)

    def stage(name):
        print('STAGE',name,flush=True)
        update(phase=name)

    def finish(status,reason):
        journal.export()
        update(status=status,reason=reason,finished=time.time())
        archive(out)
        print(f'{status}: {reason}, evidence {out}.tgz',flush=True)

    def time_up():
        return time.time()>start+hours*3600-300

    try:
        stage('environment')
        import torch
        import torchac_cuda
        from fastchat.model import load_model
        from fastchat.model.compression import CLinear
        from experiments.config import load_config
        from experiments.records import fingerprint
        from experiments.artifacts import runtime_identity
        from experiments.engine import Engine
        from centers import alternatives,calibrate
        from measure import Measurement

        cfg=load_config(root/'experiments/configs/larger-mistral.json')
        require(fingerprint(cfg)==CONFIG_ID,'Frozen settings differ')
        revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
        if revision!=BASE:
            subprocess.run(['git','diff','--exit-code',BASE,revision,'--','experiments','mini_repro',
                            'LMCache/lmcache','test_data','scripts/experiment-env.sh','tools/codec_roundtrip.py'],
                           cwd=root,check=True)
        ref=root/'results/mistral/larger/v3-larger-stable-20261025'
        selected=load(ref/'selection.json')
        frozen=load(ref/'metadata.json')
        require(fingerprint(selected)==frozen['identity']['selection'],'Frozen selection differs')
        torch.manual_seed(cfg['seed'])
        torch.set_num_threads(cfg['cpu_threads'])
        engine=Engine(cfg['model'],load=False,execution=cfg['execution'])
        runtime=runtime_identity()
        for k in ('cpu_quota','memory_limit','gpu_name','codec_binary_sha256','threads','packages'):
            require(runtime[k]==frozen['runtime'][k],f'Unexpected runtime {k}: {runtime[k]}')
        data,stories=cases(root,selected,engine.tokenizer)
        methods=alternatives()
        manifest=dict(revision=revision,base=BASE,settings=CONFIG_ID,model=cfg['model'],runtime=runtime,
            selection=fingerprint(selected),corpus=sha([data,stories]),driver=sha({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in HERE.iterdir() if p.suffix in ('.py','.sh')}),rules={k:asdict(v) for k,v in methods.items()},
            calibration=list(range(20,30)),development=list(range(30,40)),holdout=list(range(40,50)),
            frozen=list(range(20)),narrative_sources=len(stories),policy='decoder-only-v1')
        if (out/'manifest.json').exists():
            require(manifest==load(out/'manifest.json'),'Checkpoint input identity changed')
        save(out/'manifest.json',manifest)
        stage('load_model')
        engine.load()
        with torch.inference_mode():
            stage('calibrate')
            file=out/'centers.pt'
            if not file.exists():
                tables=calibrate(engine,[data[i][:4096] for i in manifest['calibration']])
                torch.save(tables,out/'centers.tmp')
                os.replace(out/'centers.tmp',file)
            table_meta=dict(bytes=file.stat().st_size,sha256=hashlib.sha256(file.read_bytes()).hexdigest())
            if (out/'tables.json').exists():
                require(load(out/'tables.json')==table_meta,'Calibration file changed')
            save(out/'tables.json',table_meta)
            tables=torch.load(file,map_location='cuda',weights_only=True)
            require(all(torch.isfinite(t).all().item() for t in tables.values()),'Nonfinite lookup table')
            worker=Measurement(engine,cfg,tables)
            stage('smoke')
            for n in LENGTHS:
                case=natural(data[20],n)
                journal.run(f'smoke/{n}',worker.smoke,case)
            smoke_qa=selected['controlled'][0]
            journal.run('smoke/question',worker.score,smoke_qa,['raw','cachegen1','scale_KV'],'controlled')
            journal.export()
            print('SMOKE PASSED. All three lengths, real CUDA, unchanged code stream and decoded scale checks.',flush=True)
            stage('development')
            for i in manifest['development']:
                for n in (4096,2048,1024):
                    case=natural(data[i],n,128)
                    case.update(case_id=f'dev-{i}-{n}',source_id=i)
                    journal.run(f'development/{i}/{n}',worker.score,case,['raw','cachegen1',*methods])
            locked=pick(list(journal.rows({'development'})),list(methods))
            if (out/'selection-locked.json').exists():
                require(load(out/'selection-locked.json')==locked,'Candidate lock changed')
            save(out/'selection-locked.json',locked)
            print('Locked before evaluation:',locked['primary'],locked['finalists'],flush=True)
            shortlist=locked['finalists']
            main=['raw','cachegen2','cachegen3','cachegen1',*shortlist]
            stage('frozen')
            for case in sorted(selected['quality'],key=lambda r:-r['context_tokens']):
                journal.run('frozen/'+case['case_id'],worker.score,case,main)
            stage('controlled')
            for case in sorted(selected['controlled'],key=lambda r:-r['context_tokens']):
                journal.run('controlled/'+case['case_id'],worker.score,case,main,'controlled')
            report=journal.report(main)
            old=load(ref/'summary.json')['quality']
            for row in report:
                if row['method'] in CONTROLS:
                    match=next(r for r in old if r['method']==row['method'] and r['context_tokens']==row['tokens'])
                    require(abs(row['mean_delta_nll']-match['paired_nll_delta'])<=1e-6
                            and row['retention']==match['em_retention'],'Baseline quality reproduction failed')
            primary=locked['primary']
            decisions=[r for r in report if r['method']==primary]
            state['primary']=primary
            state['gates']={str(r['tokens']):r['gate'] for r in decisions}
            state['delta_nll']={str(r['tokens']):r['mean_delta_nll'] for r in decisions}
            print('Primary quality',decisions,flush=True)
            stage('holdout')
            for i in manifest['holdout']:
                for n in (4096,2048,1024):
                    case=natural(data[i],n,128)
                    case.update(case_id=f'holdout-{i}-{n}',source_id=i)
                    journal.run(f'holdout/{i}/{n}',worker.score,case,main)
            stage('triviaqa')
            for case in selected['triviaqa']:
                journal.run('triviaqa/'+case['case_id'],worker.score,case,main,'triviaqa')
            stage('narrative')
            for i,ids in enumerate(stories):
                for n in (4096,2048,1024):
                    case=natural(ids,n,128)
                    case.update(case_id=f'narrative-{i}-{n}',source_id=i)
                    journal.run(f'narrative/{i}/{n}',worker.score,case,main)
            generalization={}
            for phase in ('holdout','narrative'):
                observed=list(journal.rows({phase}))
                generalization[phase]={}
                for n in LENGTHS:
                    generalization[phase][str(n)]={m:dict(
                        mean_delta=st.mean(r['delta_nll'] for r in observed if r['method']==m and r['tokens']==n),
                        mean_delta128=st.mean(r['delta_long'] for r in observed if r['method']==m and r['tokens']==n))
                        for m in main}
            save(out/'holdout.json',generalization)
            journal.export()
            archive(out)
            # The first three stages establish the gate independently of optional workload coverage.
            stage('latency')
            compare=['cachegen1',primary,'cachegen2']
            for bw in (10,1):
                for n in (4096,2048,1024):
                    for mode in ('whole','chunk_pipeline','chunk_serial'):
                        for case in selected['ttft']:
                            if case['context_tokens']!=n:continue
                            if time_up():
                                finish('checkpoint','budget reached during timing')
                                return
                            journal.run(f'latency/{bw}/{mode}/{case["case_id"]}',worker.latency,case,compare,bw,mode)
            stage('ablation')
            for case in sorted(selected['quality'],key=lambda r:-r['context_tokens']):
                if time_up():
                    finish('checkpoint','budget reached during supplementary ablations')
                    return
                journal.run('ablation/'+case['case_id'],worker.score,case,
                            ['raw','cachegen1',*[m for m in methods if m not in shortlist]])
            # Extra test contexts use disjoint later windows of existing held-out sources.
            stage('extensions')
            for offset in (4224,8448,12672):
                for n in (4096,2048,1024):
                    for i in manifest['holdout']:
                        if len(data[i])<offset+n+128:continue
                        if time_up():
                            finish('checkpoint','budget reached during additional windows')
                            return
                        case=natural(data[i],n,128,offset)
                        case.update(case_id=f'window-{offset}-{i}-{n}',source_id=i)
                        journal.run('extensions/'+case['case_id'],worker.score,case,main)
            # Additional latency conditions are lower priority than the core quality results.
            stage('timing_extension')
            for bw in (1.25,.75,1.5,2,.5,.1):
                for n in (4096,2048,1024):
                    for mode in ('whole','chunk_pipeline'):
                        for case in selected['ttft']:
                            if case['context_tokens']!=n:continue
                            if time_up():
                                finish('checkpoint','budget reached during extra bandwidths')
                                return
                            journal.run(f'timing_extension/{bw}/{mode}/{case["case_id"]}',worker.latency,case,compare,bw,mode)
            finish('completed','matrix exhausted')
    except BaseException as exc:
        update(status='failed',error=repr(exc))
        traceback.print_exc()
        journal.export()
        archive(out)
        raise
    finally:
        journal.db.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--hours',type=float,default=8)
    args=parser.parse_args()
    run(args.out.resolve(),args.resume,args.hours)
