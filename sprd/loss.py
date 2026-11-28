"""Positive-overlap region masks and valid-sample reductions (Eqs. 10–12)."""
import torch

def xywh_to_xyxy(box):
    return torch.cat((box[...,:2]-box[...,2:]/2,box[...,:2]+box[...,2:]/2),-1)

def masks(boxes,idx,valid,h,w,stride):
    # boxes normalized xywh after all geometry, valid BxHxW pixel mask.
    device=valid.device; B=valid.shape[0]
    H,W=valid.shape[-2:]
    assert H==h*stride and W==w*stride
    boxes=xywh_to_xyxy(boxes.float())*boxes.new_tensor([W,H,W,H])
    yy=torch.arange(h,device=device)*stride; xx=torch.arange(w,device=device)*stride
    fg=torch.zeros(B,h,w,dtype=torch.bool,device=device)
    for b in range(B):
        z=boxes[idx==b]
        if len(z):
            xo=(xx[None,:]<z[:,2:3]) & ((xx+stride)[None,:]>z[:,0:1])
            yo=(yy[None,:]<z[:,3:4]) & ((yy+stride)[None,:]>z[:,1:2])
            fg[b]=(yo[:,:,None]&xo[:,None,:]).any(0)
    v=valid[:,yy+stride//2][:,:,xx+stride//2].bool()
    return fg,v & ~fg

def region_means(t,fg,bg,eps=1e-6):
    m=t.float().abs().mean(1)
    nf,nb=fg.sum((1,2)),bg.sum((1,2))
    ef=(m*fg).sum((1,2))/(nf+eps); eb=(m*bg).sum((1,2))/(nb+eps)
    return ef,eb,nf>0,nb>0

def validmean(x,valid): return (x*valid).sum()/valid.sum().clamp_min(1)

def auxiliary(levels,batch,margin=.2,eps=1e-6):
    bg=levels[0]['R'].sum()*0.; con=bg
    for level,s in zip(levels,(8,16,32)):
        r=level['R']; fg,bm=masks(batch['bboxes'],batch['batch_idx'],batch['valid'],*r.shape[-2:],s)
        ef,eb,hf,hb=region_means(r,fg,bm,eps)
        bg=bg+validmean(eb,hb); con=con+validmean((margin-ef+eb).clamp_min(0),hf&hb)
    return bg,con

def loss_weights(config): return (.1 if config in 'FGHJ' else 0.,.1 if config in 'FGHI' else 0.)
