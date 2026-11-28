"""Common class-aware evaluation on fixed letterboxed inputs."""
import argparse,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
from torch.utils.data import DataLoader
from .data import PCBData,collate,names_from_yaml,dump
from .loss import xywh_to_xyxy
from .records import sha256
from .model import load_checkpoint,decode

@torch.no_grad()
def postprocess(pred,conf=.001,iou=.7,max_det=300):
    from ultralytics.utils.ops import non_max_suppression
    return non_max_suppression(pred.float(),conf_thres=conf,iou_thres=iou,max_det=max_det,agnostic=False,multi_label=True,in_place=False)

def metric_from_records(records,names):
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import box_iou,ap_per_class
    iouv=torch.linspace(.5,.95,10); v=SimpleNamespace(iouv=iouv)
    stats=[]
    for p,g in records:
        p,g=torch.as_tensor(p,dtype=torch.float32).reshape(-1,6),torch.as_tensor(g,dtype=torch.float32).reshape(-1,5)
        tp=BaseValidator.match_predictions(v,p[:,5],g[:,0],box_iou(g[:,1:],p[:,:4])).numpy()
        stats.append((tp,p[:,4].numpy(),p[:,5].numpy(),g[:,0].numpy()))
    if not stats: raise ValueError('Empty evaluation')
    tp,conf,pc,tc=[np.concatenate(x) for x in zip(*stats)]
    if len(tc)==0: raise ValueError('AP undefined: no annotated targets')
    result=ap_per_class(tp,conf,pc,tc,names=dict(enumerate(names)))
    p,r,ap,classes=result[2],result[3],result[5],result[6]
    return dict(P=float(p.mean()*100),R=float(r.mean()*100),mAP50=float(ap[:,0].mean()*100),mAP50_95=float(ap.mean()*100),per_class=[{'class_id':int(c),'class_name':names[int(c)],'AP50':float(a[0]*100),'AP50_95':float(a.mean()*100)} for c,a in zip(classes,ap)])

def gt_for(b,i,size):
    mask=b['batch_idx']==i
    return torch.cat((b['cls'][mask],xywh_to_xyxy(b['bboxes'][mask])*size),1).cpu()

@torch.no_grad()
def evaluate(model,loader,names,device,save_predictions=None):
    model.eval(); records=[]; predictions=[]
    for b in loader:
        x=b['img'].to(device).float()/255
        ps=postprocess(model.decoded(x)); size=x.shape[-1]
        for i,p in enumerate(ps):
            p=p.cpu(); p[:,:4].clamp_(0,size); g=gt_for(b,i,size)
            records.append((p,g))
            if save_predictions is not None: predictions.append({'image_path':b['image_path'][i],'detections':p.tolist(),'targets':g.tolist()})
    if save_predictions is not None: dump(save_predictions,predictions)
    return metric_from_records(records,names)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--weights',required=True); p.add_argument('--data',required=True); p.add_argument('--root',required=True); p.add_argument('--manifest',required=True); p.add_argument('--split',default='test',choices=['val','test']); p.add_argument('--device',default='cuda:0'); p.add_argument('--out',required=True); p.add_argument('--batch',type=int,default=8)
    a=p.parse_args(); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; names=names_from_yaml(a.data); model,saved=load_checkpoint(a.weights,a.device)
    if saved.get('manifest_sha256') and saved['manifest_sha256']!=sha256(a.manifest):raise ValueError('Manifest hash differs from training run')
    if len(names)!=model.nc: raise ValueError('Class mapping mismatch')
    if saved.get('names')!=names: raise ValueError('Ordered class names differ from checkpoint')
    loader=DataLoader(PCBData(a.root,a.manifest,a.split,len(names)),batch_size=a.batch,collate_fn=collate)
    r=evaluate(model,loader,names,a.device,Path(a.out).with_suffix('.predictions.json')); r.update(config=saved['config'],strategy=saved['strategy'],seed=saved['seed'],manifest_sha256=sha256(a.manifest),checkpoint_sha256=sha256(a.weights),split=a.split,precision='FP32'); dump(a.out,r); print(r)
if __name__=='__main__': main()
