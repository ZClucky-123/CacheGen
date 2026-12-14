"""Check the actually exported records, including duplicate and missing condition guards."""
from collections import Counter,defaultdict
import json,statistics as st,math
from protocol import load,require,save
from plan import tasks,methods,ALTS,L,M,E

def verify(out,smoke,complete=True):
    expected={k for side,jobs in tasks(smoke) for k in jobs}
    data=defaultdict(list)
    with (out/'records.jsonl').open(encoding='utf8') as fp:
        for line in fp:
            r=json.loads(line)
            data[r['job']].append(r)
    require(set(data)<=expected and (not complete or set(data)==expected),'matrix coverage')
    counts=Counter()
    seen={}
    summaries=[]
    q=defaultdict(list)
    commits=load(out/'run.json')['versions']
    for key,rows in data.items():
        sec,side,case,mode,bw=key.split('/')
        timing=mode!='-'
        repeats=range(-1,1) if smoke else range(-2,10)
        wanted=Counter((m,i) for m in methods(key) for i in (repeats if timing else [None]))
        require(Counter((r['method'],r.get('repeat')) for r in rows)==wanted,key+' repetitions')
        local={}
        for r in rows:
            m=r['method']
            require((r['section'],r['side'],r['case_id'],r['commit'])==(sec,side,case,commits[side]),key+' source')
            require(r['input_sha']==seen.setdefault(case,r['input_sha']),case+' paired inputs')
            require(r['wire_bytes']>0,key+' bytes')
            if timing:
                require(r['mode']==mode and r['gbps']==float(bw) and r['byte_identity_checked'] and r['matches_whole'] and
                        r['ttft_s']>0 and math.isfinite(r['ttft_s']) and r['phase']==('measure' if r['repeat']>=0 else 'warmup'),key+' replay')
                if r['phase']=='warmup':counts[sec+'_warmup']+=1
                else:counts[sec]+=1
            else:
                require(('nll' in r and len(r['token_nll'])==32) if r['kind']=='nll' else 'generated_ids' in r,key+' score')
                if sec=='B1' and r['kind']=='nll':require(len(r['token_nll_128'])==128,key+' long score')
                if m in ALTS:require(r['k_only_checked'],key+' K only')
                counts[sec]+=1
                q[sec,side,m,0 if r['kind']=='triviaqa' else r['tokens']].append(r)
            family=L if m in ALTS else m
            wire=(r['wire_bytes'],r.get('packet_sha',r.get('wire_sha256')))
            require(wire==local.setdefault(family,wire),key+' wire identity')
        if timing:
            for m in methods(key):
                rr=[r for r in rows if r['method']==m and r['phase']=='measure']
                summaries.append(dict(job=key,method=m,count=len(rr),median_ms=1000*st.median(x['ttft_s'] for x in rr),
                    restore_ms=1000*st.median(x['reconstruct_s'] for x in rr),wire_bytes=rr[0]['wire_bytes']))
    paired=0
    for key,rows in data.items():
        if not key.startswith('A2/old/'):continue
        other=key.replace('/old/','/new/')
        if other not in data: continue
        by={r['method']:r for r in data[other]}
        for r in rows:
            s=by[r['method']]
            cols=['kv_sha256'] if r['method']!= 'raw' else []
            cols+=['token_nll','scored_ids'] if r['kind']=='nll' else ['generated_ids','em','f1']
            require(all(r[k]==s[k] for k in cols),key+' baseline mismatch '+r['method'])
            paired+=1
    quality=[]
    for (sec,side,m,t),rs in sorted(q.items()):
        row=dict(section=sec,side=side,method=m,tokens=t)
        nll=[r for r in rs if 'nll' in r]
        qa=[r for r in rs if 'em' in r]
        if nll:
            row.update(n=len(nll),delta_nll=st.mean(r['delta_nll'] for r in nll))
            if sec=='B1':row.update(delta_128=st.mean(r['delta_long'] for r in nll))
        if qa:
            correct=[r for r in qa if r['raw_em']==1]
            row.update(qa=len(qa),raw_correct=len(correct),em=st.mean(r['em'] for r in qa),f1=st.mean(r['f1'] for r in qa),
                retention=st.mean(r['em'] for r in correct) if correct else None)
            if sec=='A2' and complete and not smoke and nll:
                row['subset_gate']='unassessable' if not correct else ('pass' if row['retention']>=.9 and row['delta_nll']<=.02 else 'fail')
        quality.append(row)
    if complete and not smoke:
        require([counts[k] for k in ['A1','A2','B1','B2','D']]==[11000,1400,1260,2000,550] and paired==600,'formal counts')
    result=dict(matrix_complete=complete,smoke=smoke,jobs=len(data),expected=len(expected),counts=dict(counts),quality_pairs=paired)
    save(out/'checks.json',result)
    save(out/'timing.json',summaries)
    save(out/'quality.json',quality)
    return result

if __name__=='__main__':
    import sys
    from pathlib import Path
    out=Path(sys.argv[1])
    print(verify(out,load(out/'run.json')['smoke']))
