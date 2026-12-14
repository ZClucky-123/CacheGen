"""Validate actual exports and pair identical dynamic inputs. Never equate policy choices across versions."""
import json,sys,statistics as st,subprocess
from collections import Counter,defaultdict
from protocol import HERE,require,load,save,canon
from measure import OUT,prior
from check_adaptive_cdf import check_replay
SIDES=('joint','old','new')
FIXED={'fixed1':1,'fixed2':2,'fixed3':3,'text':0}
def check_dynamic(r,side):
    if side!='old':check_replay(r)
    levels=r['levels']
    require(len(levels)==4 and levels==[d['level'] for d in r['decisions']],'adaptive levels')
    require(r['text_fallback_chunks']==levels.count(0),'text accounting')
    require(all(d['byte_identity_checked'] and d['bytes']==d['network_timeline']['message_bytes'] for d in r['decisions']),'wire accounting')
    if r['strategy'] in FIXED:require(levels==[FIXED[r['strategy']]]*4,'fixed/text policy')
    require(r['slo_violation']==(r['ttft_seconds']>r['slo_seconds']),'SLO')
def audit(side):
    folder=OUT/side
    man=load(folder/'manifest.json')
    require(man['status']=='completed' and man['exit_code']==0,'incomplete '+side)
    gold=load(folder/'expected.json')
    wanted={k for group in gold.values() for k in group}
    require(len(wanted)==(12594 if side=='joint' else 2100),'expected IDs')
    require(man['identity']['selection']==load(HERE/'metadata.json')['identity']['selection'],'selection')
    remaining=set(wanted); counts=Counter()
    path=OUT/(side+'-adaptive.jsonl')
    quality=[]
    with (folder/'records.jsonl').open(encoding='utf8') as fp,path.open('w',encoding='utf8') as dst:
        for line in fp:
            r=json.loads(line)
            remaining.remove(r['record_id'])
            counts[r['task']]+=1
            if r['kind']=='adaptive':
                check_dynamic(r,side)
                dst.write(line)
            elif r['task']=='quality':quality.append(r)
    require(not remaining and counts=={k:len(j) for k,j in gold.items()},'record coverage')
    require(sum(v for k,v in counts.items() if k.startswith('adaptive-'))==2100,'adaptive coverage')
    if side=='joint':
        require(load(folder/'joint-smoke.json')['passed'],'joint smoke')
        prior(quality)
    if side!='old':
        subprocess.run([sys.executable,str(HERE/'check_adaptive_cdf.py'),'--records',str(path)],check=True)
    save(OUT/(side+'-audit.json'),dict(side=side,counts=dict(counts),records=len(wanted),completed=True))
    print(side,'validated',dict(counts),flush=True)
def pair(data):
    joint=data['joint']
    require(all(d.keys()==joint.keys() for d in data.values()),'dynamic IDs')
    cells=defaultdict(list)
    for k,a in joint.items():
        rows={s:data[s][k] for s in SIDES}
        for r in rows.values():
            require(all(r[f]==a[f] for f in ('case_id','trace_id','bandwidth_trace_gbps','repetition','strategy','slo_seconds','task','bandwidth_scale')),'paired inputs')
        if a['strategy'] in FIXED:
            require(all(r['levels']==a['levels'] for r in rows.values()),'fixed sequence')
            require([d['bytes'] for d in a['decisions']]==[d['bytes'] for d in rows['new']['decisions']],'unchanged fixed transport bytes')
        cells[a['task'],a['strategy']].append(rows)
    result=[]
    for (task,policy),batch in sorted(cells.items()):
        require(len(batch)==75,'dynamic cell')
        record=dict(task=task,strategy=policy,n=len(batch),same_levels_joint_system=sum(x['joint']['levels']==x['new']['levels'] for x in batch))
        for s in SIDES:
            g=[x[s] for x in batch]
            record[s]=dict(violations=sum(x['slo_violation'] for x in g),em=st.mean(x['em'] for x in g),
               median_ttft_ms=1000*st.median(x['ttft_seconds'] for x in g),
               actual_bytes=sum(d['bytes'] for x in g for d in x['decisions']),
               level1_chunks=sum(x['levels'].count(1) for x in g),text_chunks=sum(x['text_fallback_chunks'] for x in g))
        result.append(record)
    return result
def finish():
    data={}
    for s in SIDES:
        with (OUT/(s+'-adaptive.jsonl')).open(encoding='utf8') as f:data[s]={r['record_id']:r for r in map(json.loads,f)}
        require(len(data[s])==2100,'missing '+s)
    results=pair(data)
    require(len(results)==28,'strategy cells')
    for r in results:
        if r['strategy'] in FIXED:require(all(r[s]['text_chunks']==(300 if r['strategy']=='text' else 0) for s in SIDES),'text totals')
    (OUT/'comparison.jsonl').write_text(''.join(canon(r)+'\n' for r in results),encoding='utf8')
    save(OUT/'checks.json',dict(observations=16794,joint=12594,old=2100,new=2100,paired=2100,cells=28,
        joint_protocol='shared-cdf-energy-softK-v1',cdf_validated=['joint','new'],old_control='per-chunk CDF',status='passed'))
