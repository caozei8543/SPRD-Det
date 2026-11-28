"""Runs when the pinned dependency is installed; skipped otherwise."""
import pytest,torch
u=pytest.importorskip('ultralytics')
if u.__version__!='8.3.189':pytest.skip('Pinned upstream required',allow_module_level=True)
from sprd.model import SPRD,decode
from sprd.loss import auxiliary

def test_full_and_ablation_params():
    ns={}
    for c in 'ABCDEFGHIJ':
        m=SPRD(8,c);ns[c]=sum(p.numel() for p in m.parameters())
        if c=='F':assert 1.6105e6<=ns[c]<1.6115e6
    assert ns['B']-ns['A']==79244
    assert ns['C']-ns['B']==135792
    assert ns['D']-ns['C']==32384
    assert ns['F']-ns['G']==10572 and ns['H']-ns['F']==9856
    assert ns['E']==ns['F']==ns['I']==ns['J']

def test_loss_backward_and_decode():
    m=SPRD(8,'F').train();x=torch.randn(2,3,128,128);raw,aux=m(x,return_aux=True)
    b={'img':x,'batch_idx':torch.tensor([0]),'cls':torch.tensor([[1.]]),'bboxes':torch.tensor([[.5,.5,.1,.1]]),'valid':torch.ones(2,128,128,dtype=torch.bool)}
    d,_=m.criterion()(raw,b);bg,con=auxiliary(aux['levels'],b);v=d.sum()+.2*(bg+con);v.backward();assert torch.isfinite(v);assert decode(raw,m.head.dfl).shape==(2,12,336)
