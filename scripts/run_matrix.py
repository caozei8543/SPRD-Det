"""Execute only actual experiment jobs; prints commands first by default."""
import argparse,subprocess,sys,shlex
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
for k in ('data','root','manifest','out','pretrained'):p.add_argument('--'+k,required=True)
p.add_argument('--device',default='cuda:0');p.add_argument('--scope',choices=['main','all','routing'],default='all');p.add_argument('--execute',action='store_true');a=p.parse_args()
configs=[('A','residual'),('F','residual')] if a.scope=='main' else [('F',x) for x in ('residual','equal','static','attention')] if a.scope=='routing' else [(x,'residual') for x in 'ABCDEFGHIJ']+[('F',x) for x in ('equal','static','attention')]
for c,r in configs:
    for s in (0,42,3407):
        out=Path(a.out)/f'{c}_{r}_seed{s}';cmd=[sys.executable,'-m','sprd.train','--data',a.data,'--root',a.root,'--manifest',a.manifest,'--out',str(out),'--pretrained',a.pretrained,'--device',a.device,'--config',c,'--routing',r,'--seed',str(s)];print(shlex.join(cmd),flush=True)
        if a.execute:subprocess.run(cmd,check=True)
