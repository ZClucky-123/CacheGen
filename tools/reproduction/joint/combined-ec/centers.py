"""Decoder-only alternatives for the original CacheGen1 integer symbols."""
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from unittest.mock import patch
import torch


@dataclass(frozen=True)
class Rule:
    table: str
    key: float
    value: float
    start: int = 0
    stop: int = 32


def alternatives():
    rules = {}
    for table in ('static', 'scale', 'energy'):
        for name, k, v in [('K',1,0), ('V',0,1), ('KV',1,1), ('halfK',.5,0),
                           ('halfKV',.5,.5), ('KhalfV',1,.5), ('softK',.25,0),
                           ('softKV',.25,.25), ('threeQuarterK',.75,0),
                           ('threeQuarterKV',.75,.75)]:
            rules[table+'_'+name] = Rule(table,k,v)
        for name, lo, hi in [('early',0,10), ('middle',10,20), ('late',20,32),
                             ('first20',0,20), ('last22',10,32)]:
            rules[table+'_'+name] = Rule(table,1,0,lo,hi)
    return rules


def components(blob, level_decoder):
    """Channel order matches CacheGenSerializer's huggingface permutation."""
    from lmcache.storage_backend.serde.cachegen_encoder import torch_quant_vectorized
    for side,bins in enumerate((level_decoder.key_bins,level_decoder.value_bins)):
        x = blob[:,side].transpose(1,2).flatten(2)
        code,scale = torch_quant_vectorized(bins,x)
        yield x,code,scale,bins


def calibrate(engine, docs):
    """Estimate scale-conditioned residuals with s^2 weighting and shrinkage."""
    _,decoder = engine.codec(256,1)
    examples = []
    for ids in docs:
        blob = engine.prefill(ids)
        examples.append(torch.stack([s.squeeze(-1) for _,_,s,_ in components(blob,decoder)]))
        del blob
    thresholds = torch.quantile(torch.cat(examples,dim=2).float(),
                                torch.tensor([.25,.5,.75],device='cuda'),dim=2)
    thresholds = thresholds.permute(1,2,0).contiguous()
    # [side, layer, channel, scale group, symbol]
    stats = torch.zeros((4,2,32,1024,64),device='cuda',dtype=torch.float64)
    for i,ids in enumerate(docs):
        blob = engine.prefill(ids)
        for side,(x,code,scale,bins) in enumerate(components(blob,decoder)):
            half = (bins//2-1)[:,None,None]
            for start in range(0,len(ids),128):
                part = slice(start,start+128)
                s = scale[:,part].float()
                group = (s>thresholds[side,:,None,:]).sum(-1,keepdim=True)
                index = (code[:,part].long()+16*group).transpose(1,2).contiguous()
                # Accumulate in fp64 to avoid dependence on summation precision.
                y = (x[:,part].float()*half/s.clamp_min(torch.finfo(torch.float16).tiny)).double()
                w = s.double().square().expand_as(y)
                for plane,values in enumerate((torch.ones_like(y),w,w*y,w*y.square())):
                    stats[plane,side].scatter_add_(2,index,values.transpose(1,2))
        del blob
        print(f'calibration {i+1}/{len(docs)}',flush=True)
    return build_tables(stats.view(4,2,32,1024,4,16),thresholds,
                        torch.stack([decoder.key_bins,decoder.value_bins]))


def build_tables(stats,thresholds,bins):
    count,weight,total,second = stats.unbind(0)
    half = (bins//2-1)[:,:,None,None,None].double()
    q = torch.arange(16,device=stats.device).double()-half
    global_weight = weight.sum(3,keepdim=True)
    pooled = total.sum(3,keepdim=True)/global_weight.clamp_min(1e-20)
    pooled = torch.where(global_weight>0,pooled,q)
    mean = total/weight.clamp_min(1e-20)
    strength = count/(count+32)
    local = pooled+(mean-pooled)*strength
    # Preserve per-cell second moment where sign is known. Zero bins use the
    # conditional mean because the sign cannot be recovered from the symbol.
    rms = (second/weight.clamp_min(1e-20)).sqrt()*q.sign()
    energy = torch.where(q==0,local,pooled+(rms-pooled)*strength)
    result = {'thresholds':thresholds.cpu()}
    for name,center in [('static',pooled),('scale',local),('energy',energy)]:
        offset = (center-q).clamp(-.5,.5)
        offset = torch.where(q.abs()>half,0.,offset)
        result[name]=offset.contiguous().half().cpu()
    return result


def correct(t,bins,scale,tables,rule,side,original):
    alpha = rule.key if side==0 else rule.value
    if not alpha:
        return original(t,bins,scale)
    result = original(t,bins,scale)
    span = slice(rule.start,rule.stop)
    matrix = tables[rule.table][side,span]
    half = (bins[span]//2-1)[:,None,None]
    cut = tables['thresholds'][side,span,None,:]
    # Bound lookup temporaries even for 4K/8K. Offsets stay in the original
    # normalized quantization cell. Use the received symbol and scale only.
    lut = matrix.flatten(2)
    for start in range(0,t.shape[1],512):
        part = slice(start,start+512)
        s = scale[span,part]
        index = t[span,part].long()
        if rule.table!='static':
            index.add_((s>cut).sum(-1,keepdim=True)*16)
        offset = lut.gather(2,index.transpose(1,2)).transpose(1,2).float()
        result[span,part].add_(offset*(alpha/half)*s)
    return result


@contextmanager
def use_rule(tables,rule):
    if rule is None:
        yield
        return
    from lmcache.storage_backend.serde import cachegen_decoder as decoder
    original = decoder.do_dequantize
    calls = 0
    def dequantize(t,bins,scale):
        nonlocal calls
        side = calls%2
        calls+=1
        return correct(t,bins,scale,tables,rule,side,original)
    with patch.object(decoder,'do_dequantize',dequantize):
        yield
    if not calls or calls%2:
        raise RuntimeError('Expected complete K/V correction calls')
