import math
import torch
from sprd.modules import LDSP, ResidualDecoupling, CrossScale, Prediction, StructurePath, MaskedDiagonal, retention
from sprd.loss import masks, auxiliary, loss_weights
from sprd.model import decode

def n(m): return sum(p.numel() for p in m.parameters())
def test_parameter_budget():
    assert n(LDSP())==4100
    assert n(ResidualDecoupling())==45264
    assert n(CrossScale())==32384
    assert n(CrossScale('static'))-n(CrossScale())==3
    assert n(CrossScale('attention'))-n(CrossScale())==1057
    assert n(Prediction(8))==31656
    assert n(Prediction(8,True))-n(Prediction(8))==9856
    assert n(StructurePath('F'))+n(Prediction(8))==245284
    assert n(StructurePath('F'))-n(StructurePath('G'))==10572

def test_masked_diagonal_gradient():
    m=MaskedDiagonal(); x=torch.randn(1,64,8,8);m(x).sum().backward()
    assert (m.weight.grad*(1-m.mask)).abs().sum()==0
    assert 'mask' not in dict(m.named_parameters())

def test_structure_and_gradients():
    torch.manual_seed(42); net=StructurePath('F'); x=[torch.randn(2,c,s,s,requires_grad=True) for c,s in [(128,8),(128,4),(256,2)]]
    z,a=net(x); assert [v.shape[-1] for v in z]==[8,4,2];w=a['alpha'];assert torch.allclose(w.sum(1),torch.ones(2));assert torch.all(w.max(1).values/w.min(1).values<math.e)
    for level in a['levels']: assert torch.allclose(level['X'],level['B']+level['R'],atol=1e-6); assert torch.all(level['Q'].abs()<=level['R'].abs())
    h=Prediction(8);p=h(z); assert decode(p,h.dfl).shape==(2,12,84)
    b={'bboxes':torch.tensor([[.2,.2,.01,.01]]),'batch_idx':torch.tensor([0]),'valid':torch.ones(2,64,64,dtype=torch.bool)}
    bg,con=auxiliary(a['levels'],b);loss=bg+con+sum(v.mean() for v in p);loss.backward();assert torch.isfinite(loss);assert net.residual[0].psi.weight.grad.abs().sum()>0

def test_masks_small_empty_and_padding():
    valid=torch.ones(2,64,64,dtype=torch.bool);valid[:,:,0:8]=False
    fg,bg=masks(torch.tensor([[.5,.5,.005,.005]]),torch.tensor([0]),valid,2,2,32)
    assert fg[0].sum()>0 and fg[1].sum()==0 and not (fg&bg).any()
    fg,bg=masks(torch.empty(0,4),torch.empty(0,dtype=torch.long),valid,8,8,8)
    assert not bg[:,:,0].any() and not fg.any()
    levels=[{'R':torch.zeros(2,64,h,h,requires_grad=True)} for h in (8,4,2)]
    b={'bboxes':torch.empty(0,4),'batch_idx':torch.empty(0,dtype=torch.long),'valid':valid}
    l1,l2=auxiliary(levels,b); assert l1.item()==l2.item()==0; (l1+l2).backward()
    assert loss_weights('I')==(0.,.1) and loss_weights('J')==(.1,0.)

def test_routing_strategies():
    x=[torch.rand(2,64,s,s) for s in (8,4,2)]; q=[v*.5 for v in x]
    assert torch.all(retention(x,q)<.5)
    for k in ('equal','static','attention','residual'):
        z,c,a=CrossScale(k).eval()(x,x,q);assert torch.allclose(a.sum(1),torch.ones(2));assert torch.all(a.max(1).values/a.min(1).values<math.e)
        if k in ('equal','static'):assert torch.allclose(a,torch.full((2,3),1/3))
