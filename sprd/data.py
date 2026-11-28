"""Export exact *existing* splits, audit them, and load YOLO bounding-box labels.
No random reconstruction of the authors' original partitions is performed.
"""
import argparse,csv,hashlib,itertools,json,random
from pathlib import Path
from collections import Counter
import cv2,numpy as np,torch,yaml
from torch.utils.data import Dataset

EXT={'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}
FIELDS=['dataset','image_id','image_path','annotation_path','split','n_instances','class_ids','sha256','phash64','annotation_sha256','read_error']

def write_csv(path,rows,fields):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def read_csv(path):
    with open(path,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def dump(path,x):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def names_from_yaml(path):
    spec=yaml.safe_load(Path(path).read_text(encoding='utf-8')); n=spec['names']
    if isinstance(n,dict):
        if sorted(map(int,n))!=list(range(len(n))):raise ValueError('Class IDs must be contiguous from zero')
        n=[n[k] for k in sorted(n,key=lambda k:int(k))]
    if not n or len(n)!=len(set(n)): raise ValueError('Supply actual ordered, unique class names')
    return list(n)

def labels(path,nc=None):
    p=Path(path)
    if not p.is_file(): raise FileNotFoundError(f'Missing annotation (empty label file required for negatives): {p}')
    rows=[]
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip(): continue
        v=list(map(float,line.split()))
        if len(v)!=5 or not np.isfinite(v).all() or int(v[0])!=v[0] or v[0]<0 or (nc is not None and v[0]>=nc): raise ValueError(f'Invalid YOLO label: {p}: {line}')
        x,y,w,h=v[1:]; tol=1e-5
        if w<=0 or h<=0 or min(x-w/2,y-h/2)<-tol or max(x+w/2,y+h/2)>1+tol: raise ValueError(f'Invalid bbox: {p}: {line}')
        rows.append(v)
    return np.array(rows,dtype=np.float32).reshape(-1,5)

def read_image(p):
    a=cv2.imread(str(p),cv2.IMREAD_COLOR)
    if a is None: raise ValueError(f'Unreadable image: {p}')
    return a

def phash64(img):
    # Reference algorithm: grayscale, 32x32 cubic resampling, top-left 8x8 DCT,
    # median threshold including DC, row-major bits. Original audit implementation not supplied.
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    small=cv2.resize(gray,(32,32),interpolation=cv2.INTER_CUBIC).astype(np.float32)
    d=cv2.dct(small)[:8,:8]; bits=(d>np.median(d)).reshape(-1)
    return f'{int("".join("1" if x else "0" for x in bits),2):016x}'

def annotation_path(p):
    parts=list(p.parts)
    if 'images' not in parts: raise ValueError(f'Expected YOLO images/labels layout: {p}')
    i=len(parts)-1-parts[::-1].index('images'); parts[i]='labels'
    return Path(*parts).with_suffix('.txt')

def source_images(value,root):
    values=value if isinstance(value,list) else [value]
    paths=[]
    for v in values:
        p=(root/str(v)).resolve()
        if p.is_dir(): paths.extend(q.resolve() for q in p.rglob('*') if q.suffix.lower() in EXT)
        elif p.is_file() and p.suffix=='.txt':
            for line in p.read_text(encoding='utf-8-sig').splitlines():
                if not line.strip(): continue
                q=Path(line.strip()); q=q if q.is_absolute() else (p.parent/q if line.strip().startswith('./') else root/q)
                paths.append(q.resolve())
        elif p.is_file() and p.suffix.lower() in EXT: paths.append(p)
        else: raise FileNotFoundError(p)
    if not paths: raise ValueError(f'Empty split {values}')
    if len(paths)!=len(set(paths)): raise ValueError('Repeated image path within split')
    return sorted(paths)

def export_manifest(data_yaml,root,dataset,out,expected=None):
    root=Path(root).resolve(); names=names_from_yaml(data_yaml); spec=yaml.safe_load(Path(data_yaml).read_text())
    rows=[]; failures=[]
    for split in ('train','val','test'):
        for p in source_images(spec[split],root):
            a=annotation_path(p); r=dict(dataset=dataset,image_id=p.stem,image_path=p.relative_to(root).as_posix(),annotation_path=a.relative_to(root).as_posix(),split=split,n_instances='',class_ids='',sha256='',phash64='',annotation_sha256='',read_error='')
            try:
                lab=labels(a,len(names)); r.update(n_instances=len(lab),class_ids=';'.join(map(str,sorted(set(lab[:,0].astype(int))))),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),phash64=phash64(read_image(p)),annotation_sha256=hashlib.sha256(a.read_bytes()).hexdigest())
            except (ValueError,OSError) as e: r['read_error']=str(e); failures.append(r)
            rows.append(r)
    write_csv(out,rows,FIELDS)
    if failures: raise RuntimeError(f'{len(failures)} unreadable images/labels; inspect {out}')
    counts=Counter(r['split'] for r in rows); empty=Counter(r['split'] for r in rows if r['n_instances']==0)
    if expected:
        if dict(counts)!=expected['splits']: raise ValueError(f'Actual splits {counts} != paper {expected["splits"]}')
        if 'empty' in expected and any(empty[s]!=n for s,n in expected['empty'].items()): raise ValueError(f'Negative-image counts differ: {empty}')
        if len(names)!=expected['nc']: raise ValueError('Class count differs from manuscript')
    print('Split counts:',dict(counts),'empty:',dict(empty))
    return rows

def audit(rows,outdir,threshold=5):
    if not rows or any(r['read_error'] or not r['sha256'] or not r['phash64'] for r in rows): raise ValueError('Manifest incomplete; do not infer zeros')
    by={s:[r for r in rows if r['split']==s] for s in ('train','val','test')}; summary=[]; candidates=[]
    for s,t in itertools.combinations(by,2):
        A,B=by[s],by[t]; aid=[(r,int(r['phash64'],16)) for r in A]; bid=[(r,int(r['phash64'],16)) for r in B]
        ids=ident=near=0
        for a,ah in aid:
            for b,bh in bid:
                same_id=a['image_id']==b['image_id']; same_hash=a['sha256']==b['sha256']; dist=(ah^bh).bit_count()
                ids+=same_id; ident+=same_hash; near+=dist<=threshold
                if same_id or same_hash or dist<=threshold: candidates.append(dict(split_a=s,split_b=t,image_a=a['image_path'],image_b=b['image_path'],shared_id=int(same_id),identical_sha256=int(same_hash),hamming=dist))
        summary.append(dict(split_a=s,split_b=t,n_a=len(A),n_b=len(B),comparisons=len(A)*len(B),shared_id_pairs=ids,identical_sha256_pairs=ident,near_duplicate_pairs=near,threshold=threshold))
    outdir=Path(outdir); write_csv(outdir/'partition_audit.csv',summary,list(summary[0])); write_csv(outdir/'audit_candidates.csv',candidates,['split_a','split_b','image_a','image_b','shared_id','identical_sha256','hamming'])
    dump(outdir/'audit_meta.json',{'phash':'OpenCV 32x32 cubic, 8x8 DCT, median including DC','scope':'image-level cross-partition candidate screening; not board-level independence','manifest_rows':len(rows)})
    print(summary); return summary

def letterbox(img,lab,size=640):
    h,w=img.shape[:2]; r=min(size/h,size/w); nw,nh=round(w*r),round(h*r); left=(size-nw)//2; top=(size-nh)//2
    out=np.full((size,size,3),114,np.uint8); out[top:top+nh,left:left+nw]=cv2.resize(img,(nw,nh),interpolation=cv2.INTER_LINEAR)
    valid=np.zeros((size,size),np.uint8); valid[top:top+nh,left:left+nw]=1
    z=lab.copy()
    if len(z): z[:,1]=(z[:,1]*nw+left)/size; z[:,2]=(z[:,2]*nh+top)/size; z[:,3]*=nw/size; z[:,4]*=nh/size
    return out,z,valid

class PCBData(Dataset):
    def __init__(self,root,manifest,split,nc,size=640,mosaic=0.,copy_paste=0.):
        self.root=Path(root); self.rows=[r for r in read_csv(manifest) if r['split']==split]; self.nc=nc; self.size=size; self.mosaic=mosaic; self.copy_paste=copy_paste
        if not self.rows: raise ValueError(f'No records in {split}')
        if any(r.get('read_error') for r in self.rows): raise ValueError('Invalid manifest rows')
    def __len__(self): return len(self.rows)
    def one(self,i,size=None):
        r=self.rows[i]; return letterbox(read_image(self.root/r['image_path']),labels(self.root/r['annotation_path'],self.nc),size or self.size)
    def mosaic4(self,i):
        # Explicit reference augmentation (not claimed identical to original unpublished code).
        s=self.size; k=s//2; im=np.full((s,s,3),114,np.uint8); valid=np.zeros((s,s),np.uint8); labs=[]
        for j,ix in enumerate([i]+random.choices(range(len(self)),k=3)):
            a,l,v=self.one(ix,k); y,x=divmod(j,2); im[y*k:(y+1)*k,x*k:(x+1)*k]=a; valid[y*k:(y+1)*k,x*k:(x+1)*k]=v
            l[:,1]=(l[:,1]+x)/2; l[:,2]=(l[:,2]+y)/2; l[:,3:]/=2; labs.append(l)
        return im,np.concatenate(labs),valid
    def paste(self,im,lab,valid):
        # One donor bbox patch at a non-overlapping valid location. No masks are invented.
        donor,dl,dv=self.one(random.randrange(len(self))); s=self.size
        if not len(dl): return im,lab,valid
        chosen=random.randrange(len(dl)); cl,x,y,w,h=dl[chosen]; x1,y1=max(0,int((x-w/2)*s)),max(0,int((y-h/2)*s)); x2,y2=min(s,int(np.ceil((x+w/2)*s))),min(s,int(np.ceil((y+h/2)*s)))
        pw,ph=x2-x1,y2-y1
        others=np.delete(dl,chosen,axis=0)
        if len(others):
            lo=(others[:,1:3]-others[:,3:5]/2)*s; hi=(others[:,1:3]+others[:,3:5]/2)*s
            if ((lo[:,0]<x2)&(hi[:,0]>x1)&(lo[:,1]<y2)&(hi[:,1]>y1)).any(): return im,lab,valid
        if pw<1 or ph<1 or not dv[y1:y2,x1:x2].all(): return im,lab,valid
        for _ in range(20):
            tx,ty=random.randint(0,s-pw),random.randint(0,s-ph)
            if not valid[ty:ty+ph,tx:tx+pw].all(): continue
            if len(lab):
                lo=(lab[:,1:3]-lab[:,3:5]/2)*s; hi=(lab[:,1:3]+lab[:,3:5]/2)*s
                if ((lo[:,0]<tx+pw)&(hi[:,0]>tx)&(lo[:,1]<ty+ph)&(hi[:,1]>ty)).any(): continue
            im[ty:ty+ph,tx:tx+pw]=donor[y1:y2,x1:x2]; lab=np.concatenate((lab,np.array([[cl,(tx+pw/2)/s,(ty+ph/2)/s,pw/s,ph/s]],dtype=np.float32))); break
        return im,lab,valid
    def __getitem__(self,i):
        im,lab,valid=self.mosaic4(i) if self.mosaic and random.random()<self.mosaic else self.one(i)
        if self.copy_paste and random.random()<self.copy_paste: im,lab,valid=self.paste(im,lab,valid)
        x=torch.from_numpy(np.ascontiguousarray(im[:,:,::-1].transpose(2,0,1)))
        return x,torch.from_numpy(lab),torch.from_numpy(valid),self.rows[i]['image_path']

def collate(samples):
    x,lab,v,ids=zip(*samples); idx=torch.cat([torch.full((len(a),),i,dtype=torch.long) for i,a in enumerate(lab)]); lab=torch.cat(lab)
    return {'img':torch.stack(x),'valid':torch.stack(v),'cls':lab[:,0:1],'bboxes':lab[:,1:5],'batch_idx':idx,'image_path':list(ids)}

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    m=sub.add_parser('manifest'); m.add_argument('--data',required=True); m.add_argument('--root',required=True); m.add_argument('--dataset',required=True,choices=['PCB-IND','HRIPCB','DeepPCB']); m.add_argument('--out',required=True); m.add_argument('--check-paper-counts',action='store_true')
    a=sub.add_parser('audit'); a.add_argument('--manifest',required=True); a.add_argument('--out',required=True)
    args=p.parse_args()
    if args.command=='manifest':
        ref=yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/datasets.yaml').read_text())[args.dataset] if args.check_paper_counts else None
        export_manifest(args.data,args.root,args.dataset,args.out,ref)
    else: audit(read_csv(args.manifest),args.out)
if __name__=='__main__': main()
