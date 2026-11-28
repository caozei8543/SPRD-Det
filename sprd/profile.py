"""Exact registered parameters and analytical convolution/linear MAC accounting.
The manuscript's full custom GFLOPs profiler was not supplied; do not relabel this subtotal.
"""
import argparse,time,collections
from pathlib import Path
import torch
from torch import nn
from .model import SPRD,load_checkpoint
from .data import dump,write_csv

@torch.no_grad()
def profile(model,size=640):
    groups=collections.defaultdict(int); hooks=[]
    for name,m in model.named_modules():
        if isinstance(m,(nn.Conv2d,nn.Linear)):
            def hook(mod,inp,out,n=name):
                mac=out.numel()* (mod.weight[0].numel() if isinstance(mod,nn.Conv2d) else mod.in_features)
                groups[n]+=int(mac)
            hooks.append(m.register_forward_hook(hook))
    x=torch.zeros(1,3,size,size,device=next(model.parameters()).device)
    try: model.eval(); model.decoded(x)
    finally:
        for h in hooks: h.remove()
    rows=[dict(name=n,shape=list(p.shape),parameters=p.numel(),requires_grad=bool(p.requires_grad)) for n,p in model.named_parameters()]
    return dict(parameters=sum(r['parameters'] for r in rows),registered_parameter_tensors=rows,conv_linear_macs=sum(groups.values()),conv_linear_gflops=2*sum(groups.values())/1e9,mac_by_module=dict(groups),scope='Conv2d/Linear only; counts all calls and dense masked kernels; excludes attention matrix products, elementwise, normalization, interpolation, external postprocessing; not full paper GFLOPs')

def sync(d):
    if d.type=='cuda':torch.cuda.synchronize(d)

@torch.no_grad()
def speed(model,warmup=200,iters=1000):
    d=next(model.parameters()).device; x=torch.zeros(1,3,640,640,device=d); model.eval()
    for _ in range(warmup): model.decoded(x)
    sync(d); times=[]
    for _ in range(iters):
        t=time.perf_counter(); model.decoded(x); sync(d); times.append((time.perf_counter()-t)*1e3)
    return dict(fps=1000*len(times)/sum(times),latency_ms=sum(times)/len(times),latency_samples_ms=times,scope='network forward and decode; no preprocess or NMS',device=str(d),warmup=warmup,iters=iters)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',choices=list('ABCDEFGHIJ'),default='F'); p.add_argument('--all',action='store_true'); p.add_argument('--weights'); p.add_argument('--nc',type=int,default=8); p.add_argument('--device',default='cpu'); p.add_argument('--out',required=True); p.add_argument('--speed',action='store_true'); a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    if a.all and a.weights:p.error('--all and --weights are exclusive')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); result=[]
    for c in (list('ABCDEFGHIJ') if a.all else [a.config]):
        m=load_checkpoint(a.weights,a.device)[0] if a.weights else SPRD(a.nc,c).to(a.device).eval(); report=profile(m); report['config']=m.config
        if a.speed:report['speed']=speed(m)
        dump(out/f'{m.config}.json',report); result.append({k:report[k] for k in ('config','parameters','conv_linear_gflops')})
    write_csv(out/'complexity.csv',result,list(result[0])); print(result)
if __name__=='__main__': main()
