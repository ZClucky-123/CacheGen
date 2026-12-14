"""Joint E only. Level-specific decoder binding, never a global K/V call counter in measurements."""
import tempfile,time,hashlib
from functools import partial
from unittest.mock import patch
from pathlib import Path
import torch
from protocol import HERE,load,save,require
from centers import correct,alternatives,use_rule
from check_adaptive_cdf import check_replay

def install(engine,folder,cfg,selected):
    from lmcache.storage_backend.serde import cachegen_decoder as dec
    from experiments import tasks,ttft
    from experiments.chunks import prepare,restore_chunk,DecodeContext
    spec=alternatives()['energy_softK']
    require(spec.key==.25 and spec.value==0,'wrong correction')
    started=time.perf_counter()
    tables=torch.load(HERE/'centers.pt',map_location='cuda',weights_only=True)
    require(all(torch.isfinite(t).all().item() for t in tables.values()),'table values')
    correct_key=partial(correct,tables=tables,rule=spec,side=0,original=dec.do_dequantize)
    original=engine.codec
    def codec(tokens,level):
        enc,decoder=original(tokens,level)
        if level==1:decoder.correct_key=correct_key
        return enc,decoder
    engine.codec=codec
    meta=dict(table=load(HERE/'tables.json'),logical_K_bytes=tables['thresholds'][0].nbytes+tables['energy'][0].nbytes,
              resident_bytes=sum(t.nbytes for t in tables.values()),setup_seconds=time.perf_counter()-started)
    case=selected['adaptive'][0]
    ids=case['input_ids']
    require(len(ids)==1024,'switch smoke length')
    blob=engine.prefill(ids)
    ref={}
    for level in (1,2,3):
        method='cachegen'+str(level)
        wire,_,restore=engine.encode(blob,method)
        plain=original(len(ids),level)[1]
        old=plain.from_bytes(wire)
        with use_rule(tables,spec if level==1 else None):
            target=plain.from_bytes(wire)
        got=restore(wire)
        require(torch.equal(old[:,1],got[:,1]) and torch.equal(target,got),'whole correction mismatch')
        require(torch.equal(old,got)==(level!=1),'wrong level affected')
        ref[level]=got
        meta[method]=dict(matches_reference=True,value_unchanged=True,changed=level==1,wire_bytes=len(wire))
        del old,target,plain,restore,wire
    packets=prepare(engine,ids,blob,'cachegen1',256)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        path=Path(tmp)
        ttft._persist(path,packets,0.)
        loaded,_=ttft._load(engine,path,len(ids))
        for mode in ('chunk_serial','chunk_pipeline'):
            loaded[0].context.cdf=None
            result,row=ttft.replay(engine,cfg,loaded,None,mode,ids,case['suffix_ids'])
            require(torch.equal(result,ref[1]) and row['byte_identity_checked'],'persisted '+mode)
            meta[mode]=True
            del result
    chunks=tasks.prepare_chunks(engine,cfg,case,blob)
    order=[1,2,1,3]
    contexts={i:DecodeContext() for i in ref}
    merged=None
    for i,level in enumerate(order):
        ctx=contexts[level]
        first=ctx.cdf is None
        inline,reference=chunks[i]['prepared'][level]
        packet=inline if first else reference
        merged=restore_chunk(engine,packet,packet.wire,merged,context=ctx,first=first)
        sl=slice(i*256,(i+1)*256)
        require(torch.equal(merged[:,:,:,sl],ref[level][:,:,:,sl]),'mixed K/V mismatch')
    real_decide=tasks.next_decision
    def scripted(chunks,index,bandwidth,slo,elapsed,strategy,reserve):
        return real_decide(chunks,index,bandwidth,slo,elapsed,'fixed'+str(order[index]),reserve)
    with patch.object(tasks,'next_decision',scripted):
        row=tasks.execute_adaptive(engine,cfg,case,chunks,[10.]*4,'adaptive',.5,0.)
    require(row['levels']==order,'switch plan mismatch')
    check_replay(row)
    require(engine.generate(case['suffix_ids'],merged,cfg['adaptive']['max_new_tokens'])['generated_ids']==row['generated_ids'],'mixed generation')
    save(folder/'switch-smoke.json',row)
    save(folder/'joint-smoke.json',dict(meta,levels=order,passed=True))
    print('Joint smoke passed: whole, reloaded serial/pipeline, mixed 1-2-1-3 and CDF accounting',flush=True)
