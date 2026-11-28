"""Extract actual intermediate activations, regional statistics and routing coefficients."""
import argparse,hashlib,math
from pathlib import Path
from collections import defaultdict
import cv2,numpy as np,torch
from torch.utils.data import DataLoader
from .data import PCBData,collate,names_from_yaml,dump,write_csv
from .records import sha256
from .model import load_checkpoint,decode
from .loss import masks,region_means,xywh_to_xyxy
from .evaluate import postprocess,gt_for

@torch.no_grad()
def run(a):
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    names=names_from_yaml(a.data); model,ck=load_checkpoint(a.weights,a.device)
    if ck.get('manifest_sha256') and ck['manifest_sha256']!=sha256(a.manifest):raise ValueError('Manifest hash differs from training run')
    if names!=ck['names']: raise ValueError('Ordered class mapping mismatch')
    if model.config not in 'EFGHIJ': raise ValueError('Analysis requires full inference architecture')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    train=PCBData(a.root,a.manifest,'train',len(names)); test=PCBData(a.root,a.manifest,'test',len(names))
    # Thresholds computed from actual transformed training annotations, without augmentation.
    areas=[]
    for i in range(len(train)):
        _,l,_=train.one(i); areas.extend((l[:,3]*l[:,4]*640**2).tolist())
    if not areas: raise ValueError('No training boxes')
    q33,q67=np.percentile(areas,[33,67],method='linear').tolist()
    print('Training area thresholds:',q33,q67)
    thresholds=(a.small,a.large) if a.small is not None and a.large is not None else (q33,q67)
    if not 0<thresholds[0]<thresholds[1]: raise ValueError('Invalid thresholds')
    rows=[]; region=[]; failure=[]; groups=defaultdict(list); invalid=0
    wanted=set(a.visualize or [])
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    for b in DataLoader(test,batch_size=1,collate_fn=collate):
        x=b['img'].to(a.device).float()/255; raw,aux=model(x,return_aux=True); p=postprocess(decode(raw),conf=.25)[0].cpu(); p[:,:4].clamp_(0,640); gt=gt_for(b,0,640)
        path=b['image_path'][0]; alpha=aux['alpha'][0].cpu().numpy(); scores=aux['scores'][0].cpu().numpy()
        ratio=float(alpha.max()/alpha.min()) if alpha.min()>0 else float('inf')
        good=np.isfinite(alpha).all() and abs(float(alpha.sum())-1)<=1e-6 and ratio<=math.e+1e-6 and (alpha>0).all()
        if model.strategy=='residual': good=good and (scores>=0).all() and (scores<=1+1e-6).all()
        invalid+=not good
        area=None; category=''; size=''
        if len(gt)==1:
            area=float((gt[0,3]-gt[0,1])*(gt[0,4]-gt[0,2])); size='Small' if area<=thresholds[0] else 'Medium' if area<=thresholds[1] else 'Large'
            category=names[int(gt[0,0])]; cat=category.lower().replace('_',' ').replace('-',' ').strip()
            cat='Spur' if cat in ('spur','copper burr','burr') else 'Scratch' if cat=='scratch' else 'Stain' if cat=='stain' else 'Open' if cat in ('open','open circuit') else 'Other'
            groups[('scale',size)].append(alpha); groups[('category',cat)].append(alpha)
        rows.append(dict(image_path=path,n_instances=len(gt),area=area,category=category,size=size,c3=float(scores[0]),c4=float(scores[1]),c5=float(scores[2]),alpha3=float(alpha[0]),alpha4=float(alpha[1]),alpha5=float(alpha[2]),ratio=ratio,valid=int(good)))
        for l,s in zip(aux['levels'],(8,16,32)):
            fg,bg=masks(b['bboxes'].to(a.device),b['batch_idx'].to(a.device),b['valid'].to(a.device),*l['R'].shape[-2:],s)
            for k in ('X','R','Q'):
                ef,eb,hf,hb=region_means(l[k],fg,bg)
                if bool((hf&hb).item()): region.append(dict(image_path=path,level=s,representation=k,fg=float(ef),bg=float(eb)))
        # Save failure candidates; match class and IoU; actual figure selection remains author-controlled.
        from ultralytics.utils.metrics import box_iou
        iou=box_iou(gt[:,1:],p[:,:4]) if len(gt) and len(p) else torch.zeros(len(gt),len(p))
        match=iou*(gt[:,0,None]==p[None,:,5]); gm=match.max(1).values if len(p) else torch.zeros(len(gt)); pm=match.max(0).values if len(gt) else torch.zeros(len(p))
        failure.append(dict(image_path=path,unmatched_gt=int((gm<.5).sum()),unmatched_predictions=int((pm<.5).sum()),localization_candidates=int(((gm>=.1)&(gm<.5)).sum())))
        if path in wanted:
            wanted.remove(path); lv=aux['levels'][0]; rgb=b['img'][0].permute(1,2,0).numpy(); maps={k:(v[0].float().mean(0) if k=='G' else v[0].float().abs().mean(0)).cpu().numpy() for k,v in lv.items()}; stem=hashlib.sha256(path.encode()).hexdigest()[:12]
            np.savez_compressed(out/f'{stem}_activations.npz',**{k:v[0].cpu().numpy() for k,v in lv.items()},input=rgb,gt=gt.numpy(),predictions=p.numpy())
            canvas=rgb.copy()
            for g in gt: cv2.rectangle(canvas,tuple(g[1:3].int().tolist()),tuple(g[3:5].int().tolist()),(255,0,0),2)
            for det in p: cv2.rectangle(canvas,tuple(det[:2].int().tolist()),tuple(det[2:4].int().tolist()),(255,255,0),2)
            # ROI is in full 640x640 coordinates; assert it is in valid image and contains no annotated boxes.
            roi=None
            if a.roi and path==a.roi[0]:
                rx1,ry1,rx2,ry2=map(int,a.roi[1:]); roi=(rx1,ry1,rx2,ry2)
                if not (0<=rx1<rx2<=640 and 0<=ry1<ry2<=640) or not b['valid'][0,ry1:ry2,rx1:rx2].all(): raise ValueError('ROI out of valid image')
                if not len(gt) or ((gt[:,1]<rx2)&(gt[:,3]>rx1)&(gt[:,2]<ry2)&(gt[:,4]>ry1)).any(): raise ValueError('ROI must avoid every GT box, with defects elsewhere')
            crop=lambda v:v[roi[1]:roi[3],roi[0]:roi[2]] if roi else v
            fig,axs=plt.subplots(1,8,figsize=(16,2.5)); axs[0].imshow(crop(rgb)); axs[0].set_title('Input'); shared=max(float(maps['R'].max()),float(maps['Q'].max()),1e-9)
            for ax,k in zip(axs[1:7],('X','S','B','R','G','Q')):
                vis=cv2.resize(maps[k],(640,640),interpolation=cv2.INTER_LINEAR); ax.imshow(crop(vis),cmap='viridis',vmin=0,vmax=1 if k=='G' else shared if k in ('R','Q') else max(float(vis.max()),1e-9)); ax.set_title(k)
            axs[-1].imshow(crop(canvas)); axs[-1].set_title('Detection'); [ax.axis('off') for ax in axs]; fig.tight_layout(); fig.savefig(out/f'{stem}_maps.png',dpi=200); plt.close(fig)
            dump(out/f'{stem}_provenance.json',dict(image_path=path,level=3,roi=roi,checkpoint=str(a.weights),config=ck['config'],seed=ck['seed'],residual_display_max=shared))
    if wanted: raise ValueError(f'Requested visualization paths absent: {wanted}')
    write_csv(out/'routing_per_image.csv',rows,list(rows[0])); write_csv(out/'regional_per_image_level.csv',region,['image_path','level','representation','fg','bg']); write_csv(out/'failure_candidates.csv',failure,list(failure[0]))
    stat=[]
    for (kind,g),values in groups.items():
        v=np.stack(values); sd=v.std(0,ddof=1) if len(v)>1 else [None]*3; m=v.mean(0); stat.append(dict(grouping=kind,group=g,n=len(v),alpha3=float(m[0]),alpha4=float(m[1]),alpha5=float(m[2]),sd3=None if sd[0] is None else float(sd[0]),sd4=None if sd[1] is None else float(sd[1]),sd5=None if sd[2] is None else float(sd[2])))
    write_csv(out/'routing_groups.csv',stat,['grouping','group','n','alpha3','alpha4','alpha5','sd3','sd4','sd5'])
    reg=[]
    for k in ('X','R','Q'):
        means=[]
        for s in (8,16,32):
            v=[(r['fg'],r['bg']) for r in region if r['representation']==k and r['level']==s]
            if not v: raise ValueError(f'No valid regional pairs for {k}/{s}')
            means.append(np.mean(v,0))
        ef,eb=np.mean(means,0); reg.append(dict(representation=k,fg=float(ef),bg=float(eb),gamma=float(ef/(eb+1e-6))))
    write_csv(out/'regional_summary.csv',reg,list(reg[0])); dump(out/'analysis_meta.json',dict(config=ck['config'],seed=ck['seed'],strategy=ck['strategy'],checkpoint_sha256=hashlib.sha256(Path(a.weights).read_bytes()).hexdigest(),manifest_sha256=sha256(a.manifest),test_images=len(rows),single_instance=sum(r['n_instances']==1 for r in rows),multi_instance=sum(r['n_instances']>1 for r in rows),invalid_routing=invalid,computed_percentiles=[q33,q67],used_thresholds=thresholds))
    for kind in ('scale','category'):
        selected=[r for r in stat if r['grouping']==kind]
        if not selected: continue
        fig,ax=plt.subplots(figsize=(8,4)); positions=np.arange(len(selected))
        for i in range(3): ax.bar(positions+(i-1)*.24,[r[f'alpha{i+3}'] for r in selected],width=.23,yerr=[r[f'sd{i+3}'] or 0 for r in selected],label=f'P{i+3}',capsize=2)
        ax.set_xticks(positions,[f"{r['group']}\n(n={r['n']})" for r in selected]); ax.set_ylabel('Routing weight'); ax.axhline(1/3,ls='--',color='gray'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'routing_{kind}.png',dpi=250); plt.close(fig)
    if invalid: raise RuntimeError(f'{invalid} samples failed routing checks; inspect CSV')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('weights','data','root','manifest','out'): p.add_argument('--'+k,required=True)
    p.add_argument('--device',default='cuda:0'); p.add_argument('--small',type=float); p.add_argument('--large',type=float); p.add_argument('--visualize',nargs='+'); p.add_argument('--roi',nargs=5,metavar=('IMAGE','X1','Y1','X2','Y2'))
    a=p.parse_args();
    if (a.small is None)!=(a.large is None): p.error('Supply both thresholds or neither')
    if a.roi and a.roi[0] not in (a.visualize or []): p.error('ROI image must also be in --visualize')
    run(a)
if __name__=='__main__': main()
