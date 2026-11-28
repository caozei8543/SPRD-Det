"""Interchange for comparison models with native architectures.
Predictions are stored in the shared 640x640 letterboxed input coordinate space.
"""
import argparse,json
from pathlib import Path
import numpy as np,torch
from .data import PCBData,names_from_yaml,dump,collate
from .evaluate import metric_from_records,gt_for

def validate_predictions(path,ds,names):
    rows=json.loads(Path(path).read_text()); indexed={}
    for row in rows:
        key=row['image_path']
        if key in indexed: raise ValueError(f'Duplicate prediction record {key}')
        p=np.asarray(row['detections'],dtype=np.float32).reshape(-1,6)
        if len(p)>300 or not np.isfinite(p).all() or (p[:,4]<.001).any() or (p[:,4]>1).any() or (p[:,5]!=p[:,5].astype(int)).any() or (p[:,5]<0).any() or (p[:,5]>=len(names)).any(): raise ValueError(f'Invalid detections for {key}')
        if (p[:,:4]<-1e-5).any() or (p[:,:4]>640+1e-5).any() or (p[:,2:4]<p[:,:2]).any():raise ValueError(f'Invalid coordinates for {key}')
        indexed[key]=p
    expected={r['image_path'] for r in ds.rows}
    if set(indexed)!=expected:raise ValueError(f'Missing {len(expected-set(indexed))} or extra {len(set(indexed)-expected)} image records; explicit empty detections required')
    records=[]
    for i,row in enumerate(ds.rows):
        b=collate([ds[i]]);records.append((indexed[row['image_path']],gt_for(b,0,640)))
    return metric_from_records(records,names)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    for command in ('predict','score'):
        s=sub.add_parser(command)
        for k in ('data','root','manifest','out'):s.add_argument('--'+k,required=True)
        s.add_argument('--split',choices=['val','test'],default='test')
        if command=='predict':
            s.add_argument('--weights',required=True);s.add_argument('--framework',choices=['yolo','rtdetr'],default='yolo');s.add_argument('--device',default='cuda:0')
        else:s.add_argument('--predictions',required=True)
    a=p.parse_args();names=names_from_yaml(a.data);ds=PCBData(a.root,a.manifest,a.split,len(names))
    if a.command=='score':dump(a.out,validate_predictions(a.predictions,ds,names));return
    from ultralytics import YOLO,RTDETR
    model=(YOLO if a.framework=='yolo' else RTDETR)(a.weights)
    order=[model.names[i] for i in range(len(model.names))]
    if order!=names:raise ValueError(f'Class mapping differs: checkpoint {order}, data {names}')
    rows=[]
    for i,r in enumerate(ds.rows):
        im,_,_=ds.one(i);result=model.predict(source=im,imgsz=640,conf=.001,iou=.7,max_det=300,device=a.device,half=False,augment=False,verbose=False)[0]
        b=result.boxes.data.detach().cpu().numpy();b[:,:4]=b[:,:4].clip(0,640)
        rows.append({'image_path':r['image_path'],'detections':b[:,:6].tolist()})
    dump(a.out,rows)
if __name__=='__main__':main()
