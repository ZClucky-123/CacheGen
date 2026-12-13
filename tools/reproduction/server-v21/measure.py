"""Real CacheGen paths. All comparison and KL analysis run outside timing windows."""
from collections import defaultdict
from dataclasses import replace
from functools import partial
import random

import torch
from experiments.chunks import (CGF1_HEADER, CGF1_SEGMENT, HEADER, DecodeContext,
                                prepare_chunk, restore_chunk)
from experiments.engine import timed, validate_blob
from experiments.ttft import replay
from lmcache.storage_backend.serde import cachegen_decoder as decoder
from lmcache.storage_backend.serde.cachegen_encoder import _split_kv, torch_quant_vectorized
from tools.codec_roundtrip import capture_decode, tensor_identity
from study import LEVELS, require


def quantized(blob,encoder):
    key,value=_split_kv(blob.permute(0,1,3,2,4))
    k,ks=torch_quant_vectorized(encoder.key_bins,key)
    v,vs=torch_quant_vectorized(encoder.value_bins,value)
    return torch.cat((k,v)).to(torch.uint8),ks,vs


def histogram(symbols,bins):
    layers,tokens,channels=symbols.shape
    counts=torch.zeros((layers,channels,bins),dtype=torch.int32,device=symbols.device)
    for start in range(0,tokens,256):
        indices=symbols[:,start:start+256,:].transpose(1,2).long()
        counts.scatter_add_(2,indices,torch.ones_like(indices,dtype=counts.dtype))
    return counts


def from_histogram(counts):
    # Mirror cal_cdf.cu's integer normalization and strictly positive symbol masses.
    bins=counts.shape[-1]
    cumulative=counts.long().cumsum(-1)
    total=cumulative[:,:,-1:]
    require(bool((total>0).all()) and int(total.max())<65536,'Invalid calibration symbol count')
    scaled=cumulative*(65535-bins)//total
    zero=torch.zeros_like(total)
    return (torch.cat((zero,scaled),dim=-1)+torch.arange(bins+1,device=counts.device)).short()


def train_tables(engine,docs):
    counts={}
    for i in range(5,10):
        blob=engine.prefill(docs[f'longchat-{i}']['ids'])
        for level,method in enumerate(LEVELS,1):
            encoder,_=engine.codec(256,level)
            syms,_,_=quantized(blob,encoder)
            hist=histogram(syms,16 if level==1 else 32)
            if i==5:
                require(torch.equal(from_histogram(hist),encoder.context_cdf(blob)),
                        f'Calibration normalization disagrees with CUDA for {method}')
                counts[method]=hist
            else:
                counts[method]+=hist
            del syms,hist
        del blob
        print(f'Calibration document {i-4}/5',flush=True)
    return {name:from_histogram(h) for name,h in counts.items()}


def same_bytes(x,y):
    if x.shape!=y.shape or x.dtype!=y.dtype:
        return False
    return torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))


def decompose(packets,expected_tables):
    result=defaultdict(int)
    offsets=[]
    for packet in packets:
        wire=packet.wire
        _,meta,payload=HEADER.unpack_from(wire)
        start=HEADER.size+meta
        magic,version,scale,width,flag,layers,heads,dim,bins,tokens,count=CGF1_HEADER.unpack_from(wire,start)
        require((magic,version,width)==(b'CGF1',1,1) and flag in (0,1),'Unexpected frame format')
        require(payload+start==len(wire),'Frame size mismatch')
        cdf=flag*4*layers*heads*dim*bins
        prefix=CGF1_HEADER.size+count*CGF1_SEGMENT.size
        scales=2*layers*tokens*(4 if scale==2 else 2)
        lengths=2*layers*heads*dim*width*count
        streams=sum(CGF1_SEGMENT.unpack_from(wire,start+CGF1_HEADER.size+i*CGF1_SEGMENT.size)[2]
                    for i in range(count))
        require(cdf+scales+prefix+lengths+streams==payload,'Unaccounted CGF1 bytes')
        result['wire_bytes']+=len(wire)
        result['cdf_bytes']+=cdf
        result['scale_bytes']+=scales
        result['length_bytes']+=lengths
        result['stream_bytes']+=streams
        result['framing_bytes']+=start+prefix
        if flag:
            offsets.append(packet.index)
    require(offsets==expected_tables, f'CDF placement differs: {offsets} vs {expected_tables}')
    return dict(result,table_positions=offsets)


def make_packets(engine,ids,blob,arm,fixed):
    method=arm['method']
    size=arm['chunk_tokens']
    if method=='text':
        return (prepare_chunk(engine,ids,blob,'text',0,0,len(ids)),)
    group=arm['group_chunks']
    policy=arm['policy']
    encoder,_=engine.codec(size,int(method[-1]))
    packets=[]
    for i,start in enumerate(range(0,len(ids),size)):
        first=i%group==0
        setup=0.
        if first:
            if policy=='fixed':
                cdf=fixed[method]
                ctx=DecodeContext(cdf=cdf.clone())
            else:
                cdf,setup=timed(lambda:encoder.context_cdf(blob[:,:,:,start:start+size*group,:]))
                ctx=DecodeContext()
        inline=policy=='repeat' or (first and policy!='fixed')
        packet=prepare_chunk(engine,ids,blob,method,i,start,start+size,cdf=cdf,
                             include_cdf=inline,setup_seconds=setup)
        # The shared replay API identifies only global block zero. Bind group
        # boundaries at preparation time so the original replay stays untouched.
        if policy!='repeat':
            packet=replace(packet,restore=partial(packet.restore,context=ctx,first=inline))
        packets.append(packet)
    return tuple(packets)


def reset(packets):
    for packet in packets:
        if isinstance(packet.restore,partial) and packet.restore.keywords['first']:
            packet.restore.keywords['context'].cdf=None


def restore_all(engine,packets):
    merged=None
    for packet in packets:
        merged=restore_chunk(engine,packet,packet.wire,merged)
        torch.cuda.synchronize()
    return merged


def positions(arm):
    if arm['policy']=='fixed':
        return []
    step=1 if arm['policy']=='repeat' else arm['group_chunks']
    return list(range(0,arm['tokens']//arm['chunk_tokens'],step))


def audit(engine,packets,blob,arm,raw,ref):
    reset(packets)
    with capture_decode(decoder) as (frames,scales):
        kv=restore_all(engine,packets)
    validate_blob(kv,blob)
    symbols,ks,vs=raw
    require(len(packets)==len(frames)==len(scales),'Missing decoder outputs')
    loss=torch.zeros((),device=blob.device,dtype=torch.float64)
    for p,frame,scale in zip(packets,frames,scales):
        cdf,_,layers,tokens,output=frame
        source=symbols[:,p.start:p.end,:]
        require(tokens==p.end-p.start and same_bytes(output.reshape(2*layers,tokens,-1),source)
                and same_bytes(scale[0],ks[:,p.start:p.end,:]) and same_bytes(scale[1],vs[:,p.start:p.end,:]),
                f'Symbol or scale mismatch at {arm["arm"]} frame {p.index}')
        if arm['policy']!='text':
            # Last interval goes to 65536 in the arithmetic encoder.
            cuts=cdf.int() & 65535
            cuts[:,:,-1]=65536
            prob=cuts.diff(dim=-1).float()/65536
            counts=histogram(source,prob.shape[-1]).float()
            loss+=(counts*((counts.clamp_min(1)/tokens).log2()-prob.log2())).sum(dtype=torch.float64)
    if ref is not None:
        require(same_bytes(kv,ref),'Reconstructed KV differs from same-level independent encoding')
    return kv,dict(**decompose(packets,positions(arm)),kl_bits_per_symbol=loss.item()/symbols.numel(),
                   bitwise_equal=True)


def reference(engine,blob,ids,method):
    encoder,_=engine.codec(256,int(method[-1]))
    raw=quantized(blob,encoder)
    reference_arm=dict(arm='independent-reference',tokens=len(ids),method=method,chunk_tokens=256,
                       group_chunks=1,policy='independent')
    packets=make_packets(engine,ids,blob,reference_arm,{})
    kv,_=audit(engine,packets,blob,reference_arm,raw,None)
    return raw,kv


def peaks():
    import resource
    return dict(gpu_peak_bytes=torch.cuda.max_memory_allocated(),
                gpu_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
                process_max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)


def codec_unit(engine,ids,blob,arms,fixed,seed,smoke):
    raw,ref=reference(engine,blob,ids,arms[0]['method'])
    identities={k:tensor_identity(t) for k,t in zip(('symbols','max_key','max_value','kv'),(*raw,ref))}
    rows=[]
    order=list(arms)
    random.Random(seed).shuffle(order)
    for arm in order:
        torch.cuda.reset_peak_memory_stats()
        encode_times=[]; restore_times=[]
        for rep in range(1+(1 if smoke else arm['repeats'])):
            packets,encode_s=timed(lambda:make_packets(engine,ids,blob,arm,fixed))
            reset(packets)
            kv,restore_s=timed(lambda:restore_all(engine,packets))
            require(same_bytes(kv,ref),'KV changed between codec trials')
            del kv
            if rep:
                encode_times.append(encode_s)
                restore_times.append(restore_s)
            if rep==0:
                verified,info=audit(engine,packets,blob,arm,raw,ref)
                del verified
            else:
                require(decompose(packets,positions(arm))['wire_bytes']==info['wire_bytes'],
                        'Repeated encode produced different byte count')
            del packets
        rows.append(dict(kind='codec',arm=arm['arm'],policy=arm['policy'],method=arm['method'],
                         chunk_tokens=arm['chunk_tokens'],group_chunks=arm['group_chunks'],
                         encode_s=encode_times,restore_s=restore_times,reference=identities,
                         fixed_table_first_distribution_bytes=fixed[arm['method']].nbytes if arm['policy']=='fixed' else 0,
                         **info,**peaks()))
    return rows


def online_unit(engine,cfg,ids,suffix,blob,arms,fixed,seed,smoke):
    prepared={}
    references={}
    rows=[]
    for arm in arms:
        method=arm['method']
        if method!='text' and method not in references:
            raw,references[method]=reference(engine,blob,ids,method)
            del raw
        packets=make_packets(engine,ids,blob,arm,fixed)
        if method!='text':
            decompose(packets,positions(arm))
        prepared[arm['arm']]=packets
    rng=random.Random(seed)
    order=list(arms)
    rng.shuffle(order)
    for rep in range(-1 if smoke else -2,1 if smoke else 5):
        if seed.startswith('Y'):
            # Rotate paired independent/context trials on every repetition.
            order.sort(key=lambda r:r['method'])
            order=list(reversed(order))
        else:
            rng.shuffle(order)
        for position,arm in enumerate(order):
            packets=prepared[arm['arm']]
            reset(packets)
            torch.cuda.reset_peak_memory_stats()
            kv,row=replay(engine,cfg,packets,arm['target_gbps'],arm['mode'],ids,suffix)
            if arm['method']!='text':
                require(same_bytes(kv,references[arm['method']]),'TTFT restored KV differs')
            require(row['byte_identity_checked'] and row['bytes']==sum(c['message_bytes'] for c in row['chunks']),
                    'TTFT byte count or identity mismatch')
            del kv
            rows.append(dict(kind='ttft',arm=arm['arm'],method=arm['method'],policy=arm['policy'],
                             chunk_tokens=arm['chunk_tokens'],mode=arm['mode'],gbps=arm['target_gbps'],
                             phase='warmup' if rep<0 else 'measure',repetition=rep+1 if rep>=0 else -rep,
                             position=position,wire_bytes=row['bytes'],ttft_seconds=row['ttft_wall_seconds'],
                             reconstruct_seconds=row['reconstruct_seconds'],first_token_id=row['first_token_id'],
                             byte_identity_checked=True,kv_equal=True if arm['method']!='text' else None,**peaks()))
    return rows
