"""Aggregate actual test_metrics.json files; refuse missing/duplicate seeds."""
import argparse,json,statistics,math
from pathlib import Path
from .data import write_csv

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',required=True);p.add_argument('--out',required=True);a=p.parse_args();groups={}
    for path in Path(a.runs).rglob('test_metrics.json'):
        r=json.loads(path.read_text()); key=(r['config'],r['strategy']);g=groups.setdefault(key,{})
        if r['seed'] in g:raise ValueError(f'Duplicate seed for {key}; summarize one dataset per call')
        g[r['seed']]=r
    if not groups:raise ValueError('No actual run logs')
    rows=[]
    for (config,strategy),g in sorted(groups.items()):
        if set(g)!={0,42,3407}:raise ValueError(f'Incomplete seeds for {(config,strategy)}: {sorted(g)}')
        hashes={r.get('manifest_sha256') for r in g.values()}
        if len(hashes)!=1 or None in hashes:raise ValueError('All seeds must identify the same fixed manifest')
        row=dict(config=config,strategy=strategy,n=3,manifest_sha256=next(iter(hashes)))
        for k in ('P','R','mAP50','mAP50_95'):
            v=[r[k] for r in g.values()]
            if not all(math.isfinite(x) and 0<=x<=100 for x in v):raise ValueError(f'Invalid percentage: {k}')
            row[k+'_mean']=statistics.mean(v);row[k+'_sd']=statistics.stdev(v)
        ns={r['parameters'] for r in g.values()}
        if len(ns)!=1:raise ValueError('Parameter counts differ between seeds')
        row['parameters']=ns.pop();rows.append(row)
    write_csv(a.out,rows,list(rows[0]));print(rows)
if __name__=='__main__':main()
