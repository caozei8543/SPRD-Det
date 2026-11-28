"""Directional prior, residual decoupling, routing and prediction (Eqs. 2–9)."""
import torch
from torch import nn
from torch.nn import functional as F

C = 64
STRIDES = (8, 16, 32)

def conv_bn_silu(cin, cout, k=1, stride=1, groups=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k//2, groups=groups, bias=False),
                         nn.BatchNorm2d(cout), nn.SiLU())

class MaskedDiagonal(nn.Conv2d):
    """Dense weights, fixed mask buffer; masked weights remain registered."""
    def __init__(self, channels=C, k=5, reverse=False):
        super().__init__(channels, channels, k, padding=k//2, groups=channels, bias=False)
        mask = torch.eye(k)
        if reverse: mask = mask.flip(1)
        self.register_buffer('mask', mask[None, None])
    def forward(self, x):
        return self._conv_forward(x, self.weight * self.mask, None)

class LDSP(nn.Module):
    def __init__(self, channels=C, k=5):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv2d(channels, channels, (1,k), padding=(0,k//2), groups=channels, bias=False),
            nn.Conv2d(channels, channels, (k,1), padding=(k//2,0), groups=channels, bias=False),
            MaskedDiagonal(channels,k), MaskedDiagonal(channels,k,True)])
        self.scores = nn.ModuleList(nn.Conv2d(channels,1,1) for _ in range(4))
    def forward(self,x):
        d = [op(x) for op in self.branches]
        a = torch.cat([op(y) for op,y in zip(self.scores,d)],1).softmax(1)
        return sum(y*a[:,i:i+1] for i,y in enumerate(d))

class ResidualDecoupling(nn.Module):
    def __init__(self, c=C):
        super().__init__()
        self.psi = nn.Conv2d(c,c,3,padding=1)
        self.gamma = nn.Sequential(nn.Conv2d(3*c,16,1),nn.SiLU(),nn.Conv2d(16,c,1))
        self.phi = nn.Conv2d(c,c,1)
    def forward(self,x,s):
        b = self.psi(s); r=x-b
        # Forward differences; replicate boundary value (zero final difference).
        dx=torch.cat((r[:,:,:,1:]-r[:,:,:,:-1],torch.zeros_like(r[:,:,:,-1:])),3)
        dy=torch.cat((r[:,:,1:,:]-r[:,:,:-1,:],torch.zeros_like(r[:,:,-1:,:])),2)
        g=self.gamma(torch.cat((r.abs(),dx.abs(),dy.abs()),1)).sigmoid()
        q=g*r; z=x+self.phi(q)
        return z, {'X':x,'S':s,'B':b,'R':r,'G':g,'Q':q,'Z':z}

def retention(rs,qs,eps=1e-6):
    return torch.stack([q.float().abs().mean((1,2,3))/(r.float().abs().mean((1,2,3))+eps) for r,q in zip(rs,qs)],1)

class Down(nn.Sequential):
    def __init__(self,c=C):
        super().__init__(conv_bn_silu(c,c,3,2,c),conv_bn_silu(c,c))

class CrossScale(nn.Module):
    def __init__(self, strategy='residual', c=C, tau=1., eps=1e-6):
        super().__init__()
        if strategy not in ('equal','static','attention','residual'): raise ValueError(strategy)
        if tau<=0: raise ValueError('temperature must be positive')
        self.strategy,self.tau,self.eps=strategy,tau,eps
        self.paths=nn.ModuleDict()
        for j in range(3):
            for l in range(3):
                if j<l: self.paths[f'{j}_{l}']=nn.Sequential(*(Down(c) for _ in range(l-j)))
                if j>l: self.paths[f'{j}_{l}']=conv_bn_silu(c,c)
        if strategy=='static': self.logits=nn.Parameter(torch.zeros(3))
        if strategy=='attention': self.mlp=nn.Sequential(nn.Linear(c,16),nn.SiLU(),nn.Linear(16,1),nn.Sigmoid())
    def forward(self,z,rs,qs):
        scores=retention(rs,qs,self.eps)
        if self.strategy=='equal': a=torch.ones_like(scores)/3
        elif self.strategy=='static': a=self.logits.float().softmax(0).expand_as(scores)
        elif self.strategy=='attention':
            logits=torch.cat([self.mlp(v.mean((2,3))) for v in z],1).float()
            a=(logits/self.tau).softmax(1)
        else: a=(scores/self.tau).softmax(1)
        out=[]
        for l in range(3):
            values=[]
            for j in range(3):
                v=z[j]
                if j>l: v=F.interpolate(v,size=z[l].shape[-2:],mode='bilinear',align_corners=False)
                if j!=l: v=self.paths[f'{j}_{l}'](v)
                values.append(v*a[:,j,None,None,None].to(v.dtype))
            out.append(sum(values))
        return out,scores,a

class Prediction(nn.Module):
    def __init__(self,nc,independent=False,c=C):
        super().__init__()
        self.nc,self.reg_max=nc,16
        self.eta=nn.ModuleList(conv_bn_silu(c,c) for _ in range(3))
        def rho(): return nn.Sequential(conv_bn_silu(c,c,3,groups=c),conv_bn_silu(c,c))
        self.rho=nn.ModuleList(rho() for _ in range(3 if independent else 1))
        self.cls=nn.ModuleList(nn.Conv2d(c,nc,1) for _ in range(3))
        self.box=nn.ModuleList(nn.Conv2d(c,64,1) for _ in range(3))
        # Registered frozen integral, counted in parameters (16 weights).
        self.dfl=nn.Conv2d(16,1,1,bias=False)
        with torch.no_grad(): self.dfl.weight.copy_(torch.arange(16.).view(1,16,1,1))
        self.dfl.requires_grad_(False)
        for i,s in enumerate(STRIDES):
            nn.init.constant_(self.box[i].bias,1.)
            nn.init.constant_(self.cls[i].bias,__import__('math').log(5/nc/(640/s)**2))
    def forward(self,p):
        out=[]
        for i,v in enumerate(p):
            h=self.rho[i if len(self.rho)>1 else 0](self.eta[i](v))
            out.append(torch.cat((self.box[i](h),self.cls[i](h)),1))
        return out

class StructurePath(nn.Module):
    def __init__(self,config='F',strategy='residual'):
        super().__init__()
        self.config=config
        self.proj=nn.ModuleList(conv_bn_silu(c,C) for c in (128,128,256))
        self.prior=nn.ModuleList((nn.Conv2d(C,C,3,padding=1,groups=C,bias=False) if config=='G' else LDSP()) for _ in range(3))
        self.residual=nn.ModuleList(ResidualDecoupling() for _ in range(3)) if config!='B' else nn.ModuleList()
        self.routing=CrossScale(strategy) if config not in ('B','C') else None
    def forward(self,features):
        x=[m(v) for m,v in zip(self.proj,features)]
        s=[m(v) for m,v in zip(self.prior,x)]
        if self.config=='B': return s,{'levels':[{'X':a,'S':b} for a,b in zip(x,s)]}
        pairs=[m(a,b) for m,a,b in zip(self.residual,x,s)]
        z,levels=map(list,zip(*pairs)); aux={'levels':levels}
        if self.routing is not None:
            z,c,a=self.routing(z,[v['R'] for v in levels],[v['Q'] for v in levels]); aux.update(scores=c,alpha=a)
        return z,aux
