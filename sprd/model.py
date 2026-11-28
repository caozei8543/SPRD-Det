"""Pinned Ultralytics YOLO11n backbone and controlled configurations A–J."""
from types import SimpleNamespace
import torch
from torch import nn
from .modules import StructurePath,Prediction,conv_bn_silu,STRIDES

def require_ultralytics():
    import ultralytics
    if ultralytics.__version__!='8.3.189':
        raise RuntimeError(f'Use ultralytics==8.3.189 for A–J; found {ultralytics.__version__}')

class SPRD(nn.Module):
    def __init__(self,nc=8,config='F',strategy='residual',pretrained=None):
        super().__init__()
        require_ultralytics()
        from ultralytics.nn.tasks import DetectionModel, yaml_model_load
        if config not in 'ABCDEFGHIJ' or len(config)!=1: raise ValueError(config)
        if strategy!='residual' and config not in 'EFGHIJ': raise ValueError('Routing comparison uses the full architecture')
        self.nc,self.config,self.strategy=nc,config,strategy
        base=DetectionModel(yaml_model_load('yolo11n.yaml'),ch=3,nc=nc,verbose=False)
        self.backbone=nn.ModuleList(list(base.model)[:11])
        if pretrained:
            from ultralytics import YOLO
            src=YOLO(str(pretrained)).model.model
            self.backbone.load_state_dict(nn.ModuleList(list(src)[:11]).state_dict(),strict=True)
        self.path=StructurePath(config,strategy) if config!='A' else None
        if config in 'ABCD':
            self.neck=nn.ModuleList(list(base.model)[11:-1]); self.head=base.model[-1]
            self.restore=nn.ModuleList(conv_bn_silu(64,c) for c in (128,128,256)) if config!='A' else None
        else:
            self.head=Prediction(nc,independent=config=='H'); self.neck=None; self.restore=None
        self.register_buffer('stride',torch.tensor(STRIDES,dtype=torch.float32))
    def forward(self,x,return_aux=False):
        y=[]
        for m in self.backbone:
            x=m(x); y.append(x)
        f=[y[i] for i in (4,6,10)]; aux={}
        if self.path is not None: f,aux=self.path(f)
        if self.neck is not None:
            if self.restore is not None:
                for idx,m,v in zip((4,6,10),self.restore,f): y[idx]=m(v)
            x=y[10]
            for m in self.neck:
                arg=x if m.f==-1 else y[m.f] if isinstance(m.f,int) else [x if j==-1 else y[j] for j in m.f]
                x=m(arg); y.append(x)
            f=[y[i] for i in self.head.f]
            raw=[torch.cat((self.head.cv2[i](v),self.head.cv3[i](v)),1) for i,v in enumerate(f)]
        else: raw=self.head(f)
        return (raw,aux) if return_aux else raw
    def criterion(self):
        from ultralytics.utils.loss import v8DetectionLoss
        proxy=SimpleNamespace(parameters=self.parameters,args=SimpleNamespace(box=7.5,cls=.5,dfl=1.5),
            model=[SimpleNamespace(stride=self.stride,nc=self.nc,reg_max=16)])
        return v8DetectionLoss(proxy,tal_topk=10)
    def decoded(self,x): return decode(self(x),self.head.dfl if isinstance(self.head,Prediction) else self.head.dfl.conv)

def decode(raw, integral=None):
    """B x (4+nc) x N; pixel xywh, class probabilities; no NMS."""
    decoded=[]
    for p,s in zip(raw,STRIDES):
        b,_,h,w=p.shape
        y,x=torch.meshgrid(torch.arange(h,device=p.device,dtype=p.dtype),torch.arange(w,device=p.device,dtype=p.dtype),indexing='ij')
        anchor=torch.stack((x+.5,y+.5),0).reshape(1,2,-1)
        dist=p[:,:64].reshape(b,4,16,-1).transpose(1,2).softmax(1)
        if integral is None:
            dist=(dist*torch.arange(16,device=p.device,dtype=p.dtype).view(1,16,1,1)).sum(1)
        else: dist=integral(dist).squeeze(1)
        lo=anchor-dist[:,:2]; hi=anchor+dist[:,2:]
        box=torch.cat(((lo+hi)/2,hi-lo),1)*s
        decoded.append(torch.cat((box,p[:,64:].reshape(b,-1,h*w).sigmoid()),1))
    return torch.cat(decoded,2)

def load_checkpoint(path,device='cpu'):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    model=SPRD(saved['nc'],saved['config'],saved['strategy'])
    model.load_state_dict(saved['model'],strict=True)
    return model.to(device).eval(),saved
