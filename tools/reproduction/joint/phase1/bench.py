"""Measurements in one isolated process per source version. No changes inside replay."""
import hashlib,random
import torch
from experiments.engine import timed,validate_blob
from experiments.chunks import prepare
from experiments.scoring import score_qa
from experiments.ttft import replay
from centers import alternatives,use_rule
from protocol import require,sha
from plan import L,M,ALTS,methods

def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy()).hexdigest()

class Bench:
    def __init__(self,engine,cfg,tables,smoke):
        self.engine,self.cfg,self.tables,self.smoke=engine,cfg,tables,smoke
        self.rules={k:v for k,v in alternatives().items() if k in ALTS}

    def apply(self,m):
        return use_rule(self.tables,self.rules.get(m))

    def run(self,key,case):
        sec,side,name,mode,bw=key.split('/')
        q=case['kind']
        ids=case.get('context_ids',case.get('input_ids'))
        suffix=case.get('suffix_ids')
        if q=='triviaqa':ids,suffix=ids[:-1],ids[-1:]
        blob,prefill=timed(lambda:self.engine.prefill(ids))
        base=dict(side=side,case_id=name,source=case['source_id'],tokens=len(ids),input_sha=sha(case),
                  commit=self.cfg_id,prefill_s=prefill,section=sec)
        if mode=='-':
            return self.score(base,case,blob,ids,suffix,methods(key))
        return self.latency(base,blob,ids,suffix,methods(key),mode,float(bw),key)

    def score(self,base,case,blob,ids,suffix,names):
        engine=self.engine
        result=[]
        prev=None
        require(names[0]=='raw','raw first')
        for name in names:
            family=L if name in ALTS else name
            if name=='raw':
                kv=blob
                size,wire_hash,enc,dec=blob.nbytes,None,0.,0.
            else:
                if family!=prev:
                    payload,enc,restore=engine.encode(blob,family)
                    prev=family
                    size=len(payload)
                    wire_hash=hashlib.sha256(payload).hexdigest()
                with self.apply(name):
                    kv,dec=timed(lambda:restore(payload))
                validate_blob(kv,blob)
                if name==L:original=kv
                if name in ALTS:
                    require(torch.equal(original[:,1],kv[:,1]),'value correction leak')
                    require(not torch.equal(original[:,0],kv[:,0]),'missing K correction')
            row=dict(base,method=name,wire_family=family,wire_bytes=size,wire_sha256=wire_hash,
                     encode_s=enc,decode_s=dec,kind=case['kind'],shared_encoding=name in ALTS)
            if base['section']=='A2' and name in [L,M]:row['kv_sha256']=digest(kv)
            if name in ALTS:row['k_only_checked']=True
            if case['kind']=='nll':
                cont=case['continuation_ids']
                row.update(engine.nll(kv,ids,cont[:32]))
                if name=='raw':ref=row['nll']
                row['delta_nll']=row['nll']-ref
                if len(cont)>32:
                    long=engine.nll(kv,ids,cont)
                    if name=='raw':ref128=long['nll']
                    row.update(nll_long=long['nll'],delta_long=long['nll']-ref128,
                               token_nll_128=long['token_nll'],scored_ids_128=long['scored_ids'])
                for side,label in enumerate(['key','value']):
                    row[label+'_mse']=float((kv[:,side]-blob[:,side]).float().square().mean())
            else:
                section='triviaqa' if case['kind']=='triviaqa' else 'quality'
                row.update(engine.generate(suffix,kv,self.cfg[section]['max_new_tokens']))
                row.update(score_qa(row['prediction'],case['answers']))
                if name=='raw':raw_em=row['em']
                row.update(raw_em=raw_em,answers=case['answers'])
            result.append(row)
            del kv
        return result

    def latency(self,base,blob,ids,suffix,names,mode,bw,key):
        size=len(ids) if mode=='whole' else 256
        engine=self.engine
        family={m:L if m in ALTS else m for m in names}
        packets={f:prepare(engine,ids,blob,f,size) for f in dict.fromkeys(family.values())}
        reference={}
        for m in names:
            if m=='text':continue
            payload,_,restore=engine.encode(blob,family[m])
            with self.apply(m):ref=restore(payload)
            validate_blob(ref,blob)
            if m in ALTS:
                require(torch.equal(reference[L][:,1],ref[:,1]) and not torch.equal(reference[L][:,0],ref[:,0]),'K-only reference')
            reference[m]=ref
            del payload,restore,ref
        cfg=self.cfg['ttft']
        rng=random.Random(key)
        runs=range(-1,1) if self.smoke else range(-cfg['warmup'],cfg['repeats'])
        result=[]
        for repeat in runs:
            order=names.copy()
            rng.shuffle(order)
            for pos,m in enumerate(order):
                parts=packets[family[m]]
                context=getattr(parts[0],'context',None)
                if context is not None:context.cdf=None
                with self.apply(m):
                    torch.cuda.reset_peak_memory_stats()
                    before=torch.cuda.memory_allocated()
                    kv,row=replay(engine,self.cfg,parts,bw,mode,ids,suffix)
                    peak=torch.cuda.max_memory_allocated()
                require(row['byte_identity_checked'],'socket bytes')
                if m!='text':
                    require(torch.equal(kv,reference[m]),'replayed KV mismatch '+key+' '+m)
                else:require(kv==ids,'text roundtrip')
                result.append(dict(base,kind='ttft',method=m,mode=mode,gbps=bw,repeat=repeat,
                    phase='warmup' if repeat<0 else 'measure',position=pos,wire_family=family[m],
                    wire_bytes=row['bytes'],packet_sha=sha(row['prepared_payload_sha256']),
                    frames=len(parts),first_token_id=row['first_token_id'],ttft_s=row['ttft_wall_seconds'],
                    reconstruct_s=row['reconstruct_seconds'],overlap_s=row['overlap_seconds'],
                    encode_s=row['offline_encode_seconds'],transfer_s=row['transfer_seconds'],
                    receive_timing_includes_frame_copy=base['side']=='old',
                    peak_allocated_B=peak,incremental_peak_B=peak-before,
                    byte_identity_checked=True,matches_whole=True))
                del kv
        return result
