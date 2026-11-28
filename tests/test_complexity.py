"""Analytical checks on synthetic features, not a benchmark or a PCB experiment."""
import torch
from torch import nn
from sprd.modules import StructurePath,Prediction

def test_custom_convolution_subtotal():
    m=nn.ModuleDict({'path':StructurePath('F'),'head':Prediction(8)}).eval()
    counts={}; hooks=[]
    for n,v in m.named_modules():
        if isinstance(v,nn.Conv2d):
            def hook(mod,inp,out,n=n):
                counts[n]=counts.get(n,0)+2*out.numel()*mod.weight[0].numel()
            hooks.append(v.register_forward_hook(hook))
    try:
        with torch.no_grad():
            m['head'](m['path']([torch.zeros(1,c,s,s) for c,s in [(128,80),(128,40),(256,20)]])[0])
    finally:
        for h in hooks:h.remove()
    assert sum(counts.values())==1349990400
    assert sum(v for k,v in counts.items() if k.startswith('path.routing'))==155340800
    assert sum(v for k,v in counts.items() if k.startswith('head.rho'))==78489600
    assert not any(k.startswith('head.dfl') for k in counts)
