"""Local-only evidence validation; never create experimental records from aggregates."""
import argparse, hashlib, json, math, platform, re, subprocess, sys
from collections import Counter
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
from .data import read_csv, dump, labels, read_image, phash64, names_from_yaml

SEEDS={0,42,3407}
HEX=re.compile(r'^[0-9a-f]+$',re.I)
def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def inside(root, name):
    p=(root/name).resolve()
    if not p.is_relative_to(root):raise ValueError(f'Path outside dataset root: {name}')
    return p

def validate_manifest(root,manifest,nc,deep=True):
    """Check actual file hashes, labels and IDs against a fixed local manifest.
    Does not establish original provenance or physical-board independence.
    """
    root=Path(root).resolve(); rows=read_csv(manifest)
    if not rows:raise ValueError('Empty manifest')
    seen_id=set();seen_path=set();counts=Counter();empty=Counter();instances=Counter()
    dataset={r['dataset'] for r in rows}
    if len(dataset)!=1:raise ValueError('One dataset per manifest required')
    for r in rows:
        s=r['split'];p=inside(root,r['image_path']);a=inside(root,r['annotation_path'])
        if s not in ('train','val','test'):raise ValueError(f'Invalid split: {s}')
        if not r['image_id'] or r['image_id'] in seen_id or p in seen_path:raise ValueError(f'Duplicate or missing identifier/path: {r["image_id"]}')
        seen_id.add(r['image_id']);seen_path.add(p)
        if r.get('read_error'):raise ValueError(f'Invalid manifest row: {r["image_id"]}')
        lab=labels(a,nc); ids=';'.join(map(str,sorted(set(lab[:,0].astype(int)))))
        if len(lab)!=int(r['n_instances']) or ids!=r['class_ids']:raise ValueError(f'Annotation mismatch: {a}')
        if len(r['sha256'])!=64 or not HEX.fullmatch(r['sha256']) or len(r['phash64'])!=16 or not HEX.fullmatch(r['phash64']):raise ValueError(f'Invalid hash field: {p}')
        if deep and (sha256(p)!=r['sha256'].lower() or phash64(read_image(p))!=r['phash64'].lower()):raise ValueError(f'Image changed: {p}')
        if r.get('annotation_sha256') and sha256(a)!=r['annotation_sha256'].lower():raise ValueError(f'Annotation changed: {a}')
        counts[s]+=1;empty[s]+=len(lab)==0
        if s=='test':instances['empty' if len(lab)==0 else 'single' if len(lab)==1 else 'multi']+=1
    if set(counts)!={'train','val','test'}:raise ValueError('Missing split')
    return dict(dataset=next(iter(dataset)),manifest_sha256=sha256(manifest),counts=dict(counts),empty=dict(empty),test_instances=dict(instances),image_hashes_checked=deep,annotation_hashes_present=all(bool(r.get('annotation_sha256')) for r in rows),scope='Local file consistency only; not original experiment provenance')

def environment():
    packages={}
    for p in ('torch','torchvision','ultralytics','ultralytics-thop','numpy','opencv-python','onnx','tensorrt','PyYAML','scipy','matplotlib'):
        try: packages[p]=version(p)
        except PackageNotFoundError: packages[p]=None
    def cmd(args):
        try:return subprocess.check_output(args,stderr=subprocess.STDOUT,text=True,timeout=10).strip()
        except (OSError,subprocess.SubprocessError):return None
    import torch
    return dict(python=sys.version,platform=platform.platform(),packages=packages,cuda_build=torch.version.cuda,cuda_available=torch.cuda.is_available(),gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],source_commit=cmd(['git','rev-parse','HEAD']),source_status=cmd(['git','status','--porcelain']),nvidia_smi=cmd(['nvidia-smi']),nvpmodel=cmd(['nvpmodel','-q']),jetson_clocks=cmd(['jetson_clocks','--show']),l4t_release=Path('/etc/nv_tegra_release').read_text().strip() if Path('/etc/nv_tegra_release').is_file() else None)

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='command',required=True)
    m=sub.add_parser('manifest');m.add_argument('--root',required=True);m.add_argument('--manifest',required=True);m.add_argument('--data',required=True);m.add_argument('--out',required=True)
    e=sub.add_parser('environment');e.add_argument('--out',required=True)
    a=p.parse_args()
    result=validate_manifest(a.root,a.manifest,len(names_from_yaml(a.data))) if a.command=='manifest' else environment()
    dump(a.out,result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
