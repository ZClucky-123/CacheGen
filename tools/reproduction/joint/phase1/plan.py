"""Frozen matrix, independent of CUDA. Key format: phase/side/case/mode/rate."""
from protocol import HERE,load,require,sha
import random
L='cachegen1'
M='cachegen2'
H='cachegen3'
E='energy_softK'
ALTS=['static_softK','scale_softK',E]
SIZES=[2048,2560,3072,3584,4096]
MODES=['whole','chunk_pipeline']
def tasks(smoke=False):
    order=[]
    def block(side,kind,part):
        jobs=[]
        def add(section,case,mode='-',bw=0):
            key=f'{section}/{side}/{case}/{mode}/{bw}'
            jobs.append(key)
        if kind=='A':
            for size in ([2560,4096] if smoke else SIZES):
                for i in ([10] if smoke else range(10+part*5,15+part*5)):
                    name=f'longchat-{i}-{size}'
                    add('A2',name)
                    for mode in MODES:
                        for bw in [1,10]:
                            if smoke and (bw,mode)!=((1,'chunk_pipeline') if size==4096 else (10,'whole')):continue
                            add('A1',name,mode,bw)
                for position in ['start','middle','end']:
                    for i in (range(1) if smoke else range(part*5,part*5+5)):
                        if smoke and (position!='middle' or size!=2560):continue
                        add('A2',f'fact-{i}-{size}-{position}')
        elif kind=='B':
            for i in range(1 if smoke else 60):
                for size in [2048,4096]:
                    name=f'passages-{i}-{size}'
                    add('B1',name)
                    if i<5:
                        for mode in MODES:
                            for bw in [1,10]:
                                if smoke and (size,mode,bw)!=(4096,'chunk_pipeline',10):continue
                                add('B2',name,mode,bw)
                add('B1',f'shortqa-{i}')
        else:
            for i in range(10,11 if smoke else 15):
                for mode in MODES:
                    if not smoke or mode=='chunk_pipeline':add('D',f'longchat-{i}-4096',mode,0.1)
        random.Random(1891+part).shuffle(jobs)
        order.append((side,jobs))
    block('old','A',0)
    block('new','A',0)
    if not smoke:
        block('new','A',1)
        block('old','A',1)
    block('new','B',0)
    block('new','D',0)
    block('old','D',0)
    return order

def methods(key):
    section,side,case,mode,_=key.split('/')
    if section=='B1':return ['raw',M,H,L]+ALTS
    if section=='B2':return [M,L]+ALTS
    if side=='old':return (['raw'] if section=='A2' else [])+[L,M]
    if section=='A2':return ['raw',M,L,E]
    return [M,L,E]+(['text'] if mode=='whole' else [])

def cases(root,tok):
    from mini_repro.experiment_common import build_positioned_case
    import json
    def ids(s):return tok.encode(s,add_special_tokens=False,verbose=False)
    frozen=load(HERE/'selection.json')
    extra=load(HERE/'extra.json')
    suffix=ids('\nQuestion: What is the main topic?\nAnswer:')
    out={}
    def add(name,i,x,kind):
        out[name]=dict(case_id=name,source_id=i,kind=kind,**x)
    with (root/'test_data/longchat.jsonl').open(encoding='utf8') as fp:
        for row in map(json.loads,fp):
            i=row['test_id']
            if 10<=i<20:
                source=ids(row['prompt'])
                require(len(source)>=4128,'short LongChat')
                for size in SIZES:
                    add(f'longchat-{i}-{size}',i,dict(context_ids=source[:size],continuation_ids=source[size:size+32],suffix_ids=suffix),'nll')
    for size in SIZES:
        for pos in ['start','middle','end']:
            for i in range(10):
                r=build_positioned_case(tok,i,size,pos)
                r.update(answers=[r['answer']],suffix_ids=ids('\nQuestion: '+r['question']+'\nAnswer:'))
                add(r.pop('case_id'),i,r,'controlled')
    for x in frozen['quality']+frozen['controlled']:
        if x['case_id'] in out:
            y=out[x['case_id']]
            require(all(y[k]==x[k] for k in x if k!='context_tokens'),x['case_id']+' differs from frozen inputs')
    require(frozen['ttft'][0]['suffix_ids']==suffix,'suffix differs')
    for i,r in enumerate(extra['docs']):
        src=ids('\n\n'.join(r['passages']))
        require(len(src)>=4224,f'B1 prompt {i} too short: {len(src)}')
        for size in [2048,4096]:
            add(f'passages-{i}-{size}',r['source_id'],dict(context_ids=src[:size],continuation_ids=src[size:size+128],suffix_ids=suffix),'nll')
    for i,r in enumerate(extra['qa']):
        src=ids(r['prompt'])
        require(1<len(src)<=4096,'untruncated QA required')
        add(f'shortqa-{i}',r['source_id'],dict(input_ids=src,answers=r['answers']),'triviaqa')
    require(len(out)==380 and len({sha(r['context_ids'][:512]) for r in out.values() if r['case_id'].startswith('passages-')})==60,'selection count or prefix collision')
    return out
