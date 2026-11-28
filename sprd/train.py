"""Single-GPU reference training, validation-only model selection, held-out test evaluation."""
import argparse,hashlib,math,random,platform
from pathlib import Path
import torch,numpy as np,yaml
from torch.utils.data import DataLoader
from .data import PCBData,collate,names_from_yaml,dump,write_csv
from .model import SPRD
from .loss import auxiliary,loss_weights
from .evaluate import evaluate
from .records import validate_manifest, environment, sha256

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('data','root','manifest','out'): p.add_argument('--'+k,required=True)
    p.add_argument('--config',choices=list('ABCDEFGHIJ'),default='F'); p.add_argument('--routing',choices=['residual','equal','static','attention'],default='residual'); p.add_argument('--seed',type=int,default=42); p.add_argument('--pretrained',required=True,help='Local trusted COCO YOLO11n checkpoint; use none only for a smoke run'); p.add_argument('--settings',default='configs/train.yaml'); p.add_argument('--device',default='cuda:0'); p.add_argument('--epochs',type=int); p.add_argument('--batch',type=int); p.add_argument('--workers',type=int)
    a=p.parse_args(); cfg=yaml.safe_load(Path(a.settings).read_text()); cfg.update({k:v for k,v in vars(a).items() if k in ('epochs','batch','workers') and v is not None}); seed_all(a.seed)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False); names=names_from_yaml(a.data); nc=len(names); d=torch.device(a.device)
    if cfg['imgsz']!=640: raise ValueError('Paper protocol fixes imgsz=640')
    if a.pretrained!='none' and not Path(a.pretrained).is_file(): raise FileNotFoundError(a.pretrained)
    dump(out/'manifest_check.json',validate_manifest(a.root,a.manifest,nc)); dump(out/'environment.json',environment())
    dump(out/'run_config.json',dict(arguments=vars(a),settings=cfg,names=names,manifest_sha256=hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),pretrained_sha256=hashlib.sha256(Path(a.pretrained).read_bytes()).hexdigest() if a.pretrained!='none' else None,torch=torch.__version__,python=platform.python_version(),cuda=torch.version.cuda))
    train=PCBData(a.root,a.manifest,'train',nc,mosaic=cfg['mosaic'],copy_paste=cfg['copy_paste']); val=PCBData(a.root,a.manifest,'val',nc); test=PCBData(a.root,a.manifest,'test',nc)
    gen=torch.Generator().manual_seed(a.seed)
    def loader(ds,shuffle=False): return DataLoader(ds,batch_size=cfg['batch'],shuffle=shuffle,generator=gen,num_workers=cfg['workers'],collate_fn=collate,pin_memory=d.type=='cuda',persistent_workers=False)
    tl,vl=loader(train,True),loader(val); model=SPRD(nc,a.config,a.routing,None if a.pretrained=='none' else a.pretrained).to(d); criterion=model.criterion()
    # Reference optimizer groups: decay only convolution/linear weights, not bias/BN.
    decay,other=[],[]
    for name,param in model.named_parameters():
        if param.requires_grad: (decay if param.ndim>1 and not name.endswith('.bias') else other).append(param)
    opt=torch.optim.SGD([{'params':decay,'weight_decay':cfg['weight_decay']},{'params':other,'weight_decay':0}],lr=cfg['lr'],momentum=cfg['momentum'],nesterov=True)
    wb,wc=loss_weights(a.config); best=-1.; stale=0; history=[]
    for ep in range(cfg['epochs']):
        if ep>=cfg['epochs']-cfg['close_mosaic']: train.mosaic=0.
        model.train(); acc=0.
        for step,b in enumerate(tl):
            b={k:v.to(d,non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in b.items()}; b['img']=b['img'].float()/255
            progress=ep+step/max(len(tl),1); factor=cfg['final_lr_factor']+(1-cfg['final_lr_factor'])*(1+math.cos(math.pi*progress/cfg['epochs']))/2
            warm=min(1.,(progress+1/max(len(tl),1))/max(cfg['warmup_epochs'],1e-9))
            for g in opt.param_groups:g['lr']=cfg['lr']*factor*warm
            opt.zero_grad(set_to_none=True); raw,aux=model(b['img'],return_aux=True); det,_=criterion(raw,b); loss=det.sum()
            if wb or wc:
                bg,con=auxiliary(aux['levels'],b); loss=loss+len(b['img'])*(wb*bg+wc*con)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            loss.backward(); opt.step(); acc+=float(loss.detach())/len(b['img'])
        r=evaluate(model,vl,names,d); row={'epoch':ep+1,'train_loss':acc/max(len(tl),1),**{k:r[k] for k in ('P','R','mAP50','mAP50_95')}}; history.append(row); write_csv(out/'history.csv',history,list(row)); print(row,flush=True)
        if r['mAP50_95']>best:
            best=r['mAP50_95']; stale=0
            torch.save({'model':model.state_dict(),'config':a.config,'strategy':a.routing,'nc':nc,'names':names,'seed':a.seed,'epoch':ep+1,'val_map':best,'manifest_sha256':sha256(a.manifest)},out/'best.pt')
        else: stale+=1
        if stale>=cfg['patience']: break
    model.load_state_dict(torch.load(out/'best.pt',weights_only=True,map_location=d)['model']); result=evaluate(model,loader(test),names,d,out/'test_predictions.json'); result.update(split='test',precision='FP32',seed=a.seed,config=a.config,strategy=a.routing,validation_best_mAP50_95=best,parameters=sum(v.numel() for v in model.parameters()),manifest_sha256=sha256(a.manifest),checkpoint_sha256=sha256(out/'best.pt')); dump(out/'test_metrics.json',result); print(result)
if __name__=='__main__': main()
