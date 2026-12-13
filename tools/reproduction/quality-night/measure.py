"""All candidates consume exactly the same archived CacheGen1 wire representation."""
import hashlib
import random
import torch
from experiments.engine import timed,validate_blob
from experiments.scoring import score_qa
from experiments.chunks import prepare
from experiments.ttft import replay
from lmcache.storage_backend.serde import cachegen_decoder as decoder
from tools.codec_roundtrip import capture_decode,tensor_identity
from centers import alternatives,use_rule,components
from protocol import require


class Measurement:
    def __init__(self,engine,cfg,tables):
        self.engine=engine
        self.cfg=cfg
        self.tables=tables
        self.rules=alternatives()

    def smoke(self,case):
        ids=case['context_ids']
        blob=self.engine.prefill(ids)
        wire,_,restore=self.engine.encode(blob,'cachegen1')
        inputs=list(components(blob,restore.__self__))
        evidence=[]
        with capture_decode(decoder) as (frames,scales):
            center=restore(wire)
        require(len(frames)==len(scales)==1,'Incomplete whole decode')
        syms=frames[0][-1].reshape(2,32,len(ids),1024)
        for i,(_,codes,scale,_) in enumerate(inputs):
            require(torch.equal(codes.to(torch.uint8),syms[i]),'Unexpected symbol order')
            require(torch.equal(scale,scales[0][i]),'Unexpected scale order')
        for name in ['cachegen1','static_K','scale_V','scale_KV','energy_KV','scale_late']:
            with use_rule(self.tables,self.rules.get(name)):
                kv=restore(wire)
            validate_blob(kv,blob)
            if name=='cachegen1':
                require(torch.equal(kv,center),'Original decoder changed')
            else:
                rule=self.rules[name]
                require(not torch.equal(kv,center),'Candidate left every value unchanged')
                if not rule.value:require(torch.equal(kv[:,1],center[:,1]),'K-only modified V')
                if not rule.key:require(torch.equal(kv[:,0],center[:,0]),'V-only modified K')
                if rule.start:require(torch.equal(kv[:rule.start],center[:rule.start]),'Mask leaked')
            evidence.append(dict(method=name,kv=tensor_identity(kv),wire_bytes=len(wire),
                                 wire_sha256=hashlib.sha256(wire).hexdigest(),
                                 nll=self.engine.nll(kv,ids,case['continuation_ids'])['nll']))
            del kv
        require(torch.equal(restore(wire),center),'Calibration state leaked into original decoder')
        return evidence

    def score(self,case,methods,qa=None):
        if qa=='triviaqa':
            ids,suffix=case['input_ids'][:-1],case['input_ids'][-1:]
        elif qa:
            ids,suffix=case['input_ids'],case['suffix_ids']
        else:
            ids=case['context_ids']
        blob,prefill=timed(lambda:self.engine.prefill(ids))
        require(methods[0]=='raw','Raw must be scored first')
        # One encoder call per representation per context. The decoder receives
        # only transmitted bytes and the selected pre-calibrated lookup table.
        result=[]
        cached=None
        baseline=None
        for name in methods:
            family='cachegen1' if name in self.rules else name
            if family=='raw':
                kv=blob
                size=blob.nbytes
                sha=None
                encode_s=decode_s=0.
            else:
                if family!=cached:
                    payload,encode_s,restore=self.engine.encode(blob,family)
                    cached=family
                    size=len(payload)
                    sha=hashlib.sha256(payload).hexdigest()
                with use_rule(self.tables,self.rules.get(name)):
                    kv,decode_s=timed(lambda:restore(payload))
                validate_blob(kv,blob)
                if family=='cachegen1':
                    if baseline is None:baseline=(sha,size)
                    require((sha,size)==baseline,'Candidate wire changed')
            row=dict(method=name,source=case.get('source_id'),case_id=case.get('case_id'),
                     tokens=len(ids),wire_bytes=size,wire_sha256=sha,prefill_s=prefill,
                     encode_s=encode_s,decode_s=decode_s,wire_family=family)
            if qa:
                limit=self.cfg['triviaqa' if qa=='triviaqa' else 'quality']['max_new_tokens']
                row.update(self.engine.generate(suffix,kv,limit))
                row.update(score_qa(row['prediction'],case['answers']))
                if name=='raw': raw_em=row['em']
                row['raw_em']=raw_em
            else:
                cont=case['continuation_ids']
                row.update(self.engine.nll(kv,ids,cont[:32]))
                if name=='raw': raw_nll=row['nll']
                row['delta_nll']=row['nll']-raw_nll
                if len(cont)>32:
                    long=self.engine.nll(kv,ids,cont)
                    if name=='raw': raw_long=long['nll']
                    row.update(nll_long=long['nll'],long_tokens=len(cont),delta_long=long['nll']-raw_long)
                for side,label in enumerate(('key','value')):
                    err=(kv[:,side]-blob[:,side]).float()
                    row[label+'_mse']=float(err.square().mean())
                    del err
            result.append(row)
            del kv
        return result

    def latency(self,case,methods,bw,mode):
        ids=case['context_ids']
        suffix=case['suffix_ids']
        blob=self.engine.prefill(ids)
        size=len(ids) if mode=='whole' else 256
        variants={m:prepare(self.engine,ids,blob,m,size) for m in ('cachegen1','cachegen2')}
        # Same timed entry point as the archived TTFT. Verify each decoded result
        # against the corresponding whole-payload reconstruction outside timing.
        references={}
        for method in methods:
            family='cachegen2' if method=='cachegen2' else 'cachegen1'
            payload,_,restore=self.engine.encode(blob,family)
            with use_rule(self.tables,self.rules.get(method)):
                kv=restore(payload)
            validate_blob(kv,blob)
            references[method]=kv
        del blob,kv,payload
        rng=random.Random(f"{case['case_id']}/{bw}/{mode}")
        results=[]
        order=list(methods)
        for repeat in range(-2,10):
            rng.shuffle(order)
            for position,method in enumerate(order):
                family='cachegen2' if method=='cachegen2' else 'cachegen1'
                packets=variants[family]
                if packets[0].context is not None:
                    packets[0].context.cdf=None
                with use_rule(self.tables,self.rules.get(method)):
                    kv,row=replay(self.engine,self.cfg,packets,bw,mode,ids,suffix)
                require(row['byte_identity_checked'] and torch.equal(kv,references[method]),
                        'Whole/chunk or transmitted byte mismatch')
                results.append(dict(case_id=case['case_id'],tokens=len(ids),method=method,gbps=bw,mode=mode,
                    repeat=repeat,phase='measure' if repeat>=0 else 'warmup',position=position,
                    ttft_s=row['ttft_wall_seconds'],reconstruct_s=row['reconstruct_seconds'],
                    wire_bytes=row['bytes'],first_token_id=row['first_token_id'],byte_identity_checked=True,
                    matches_whole=True))
                del kv
        return results
