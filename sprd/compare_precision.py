"""Compare matched FP32 and FP16 test metric records; no synthetic seed values."""
import argparse,json,math,statistics
from pathlib import Path
from .data import write_csv,dump

def compare(fp32,fp16):
    def load(paths):
        rows={}
        for p in paths:
            r=json.loads(Path(p).read_text());
            if r.get('split','test')!='test':raise ValueError('Test metrics required')
            seed=int(r['seed']);key=(r['config'],r['strategy'],seed)
            if key in rows:raise ValueError(f'Duplicate run: {key}')
            for k in ('manifest_sha256','checkpoint_sha256'):
                if len(r.get(k,''))!=64:raise ValueError(f'Missing provenance: {k} in {p}')
            for k in ('mAP50','mAP50_95'):
                if not math.isfinite(r[k]) or not 0<=r[k]<=100:raise ValueError(f'Invalid metric: {p}')
            rows[key]=r
        return rows
    a,b=load(fp32),load(fp16)
    if set(a)!=set(b) or not a:raise ValueError('The two precision sets must cover identical configurations and seeds')
    out=[];groups={}
    for key in sorted(a):
        x,y=a[key],b[key]
        for k in ('manifest_sha256','checkpoint_sha256'):
            if x[k]!=y[k]:raise ValueError(f'Mismatched {k}: {key}')
        row=dict(config=key[0],strategy=key[1],seed=key[2],manifest_sha256=x['manifest_sha256'],checkpoint_sha256=x['checkpoint_sha256'])
        for k in ('mAP50','mAP50_95'):
            row.update({f'fp32_{k}':x[k],f'fp16_{k}':y[k],f'delta_{k}_pp':y[k]-x[k]})
        out.append(row);groups.setdefault(key[:2],[]).append(row)
    summaries=[]
    for key,rs in groups.items():
        if {r['seed'] for r in rs}!={0,42,3407}:raise ValueError(f'Expected all three manuscript seeds: {key}')
        if len({r['manifest_sha256'] for r in rs})!=1:raise ValueError(f'Mixed partitions: {key}')
        row=dict(config=key[0],strategy=key[1],n=len(rs))
        for k in ('fp32_mAP50','fp16_mAP50','delta_mAP50_pp','fp32_mAP50_95','fp16_mAP50_95','delta_mAP50_95_pp'):
            v=[r[k] for r in rs];row[k+'_mean']=statistics.mean(v);row[k+'_sd']=statistics.stdev(v)
        summaries.append(row)
    return out,summaries

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fp32',nargs='+',required=True);p.add_argument('--fp16',nargs='+',required=True);p.add_argument('--out',required=True);a=p.parse_args();rows,summary=compare(a.fp32,a.fp16);out=Path(a.out);out.mkdir(parents=True,exist_ok=False);write_csv(out/'paired_precision.csv',rows,list(rows[0]));dump(out/'summary.json',summary)
if __name__=='__main__':main()
