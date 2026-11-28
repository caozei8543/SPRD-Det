"""TensorRT 10.x static engine: accuracy check, synchronized timing and sustained log.
Run on Jetson. External raw detection format must match --layout.
"""
import argparse,re,subprocess,threading,time,hashlib,statistics,json
from pathlib import Path
import numpy as np,torch
from .data import PCBData,letterbox,read_image,names_from_yaml,dump,write_csv
from .evaluate import postprocess,metric_from_records,gt_for
from .data import collate
from .records import sha256,environment

class Engine:
    def __init__(self,path,device):
        import tensorrt as trt
        self.trt=trt;self.device=torch.device(device);torch.cuda.set_device(self.device)
        self.logger=trt.Logger(trt.Logger.WARNING);self.runtime=trt.Runtime(self.logger);self.engine=self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:raise ValueError('Engine deserialization failed')
        self.context=self.engine.create_execution_context(); self.stream=torch.cuda.current_stream(self.device)
        ins=[]; outs=[]
        for i in range(self.engine.num_io_tensors):
            n=self.engine.get_tensor_name(i);(ins if self.engine.get_tensor_mode(n)==trt.TensorIOMode.INPUT else outs).append(n)
        if len(ins)!=1 or len(outs)!=1:raise ValueError('Adapter expects one input and one output; implement native adapter for other engines')
        self.input,self.output=ins[0],outs[0]
        def dtype(n):return torch.from_numpy(np.empty((),dtype=trt.nptype(self.engine.get_tensor_dtype(n)))).dtype
        self.dtype=dtype(self.input); shape=tuple(self.engine.get_tensor_shape(self.input))
        if any(s<0 for s in shape):self.context.set_input_shape(self.input,(1,3,640,640))
        elif shape!=(1,3,640,640):raise ValueError(f'Unexpected shape {shape}')
        shape=tuple(self.context.get_tensor_shape(self.output))
        if any(s<0 for s in shape):raise ValueError('Dynamic output not supported')
        self.y=torch.empty(shape,dtype=dtype(self.output),device=self.device)
    def __call__(self,img):
        x=img.to(self.device,dtype=self.dtype).contiguous();self.context.set_tensor_address(self.input,x.data_ptr());self.context.set_tensor_address(self.output,self.y.data_ptr())
        if not self.context.execute_async_v3(self.stream.cuda_stream):raise RuntimeError('TensorRT inference failed')
        self.stream.synchronize();return self.y

class RAM:
    def __init__(self):self.samples=[];self.proc=None
    def __enter__(self):
        self.proc=subprocess.Popen(['tegrastats','--interval','100'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        def read():
            for line in self.proc.stdout:
                m=re.search(r'RAM\s+(\d+)/\d+MB',line)
                if m:self.samples.append((time.time(),int(m.group(1)),line.strip()))
        self.thread=threading.Thread(target=read,daemon=True);self.thread.start();return self
    def __exit__(self,*exc):self.proc.terminate();self.proc.wait();self.thread.join(timeout=2)

def get_predictions(y,layout,conf):
    if layout=='bcn':return postprocess(y,conf=conf)[0]
    if y.ndim!=3 or y.shape[-1]!=6:raise ValueError('Native layout must be BxNx6 xyxy, score, class')
    p=y[0].float();return p[p[:,4]>=conf][p[p[:,4]>=conf,4].argsort(descending=True)][:300]

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('engine','root','data','manifest','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--layout',choices=['bcn','native'],default='bcn');p.add_argument('--device',default='cuda:0');p.add_argument('--mode',choices=['accuracy','timing'],default='timing');p.add_argument('--warmup',type=int,default=200);p.add_argument('--frames',type=int,default=1000);p.add_argument('--minutes',type=int,default=30);p.add_argument('--export-meta',help='ONNX export JSON for provenance (required for paired precision comparison)');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False);names=names_from_yaml(a.data);ds=PCBData(a.root,a.manifest,'test',len(names));
    dump(out/'environment.json',environment())
    provenance=dict(manifest_sha256=sha256(a.manifest),engine_sha256=sha256(a.engine),split='test',precision='TensorRT FP16 requested; inspect layer report')
    if a.export_meta:
        meta=json.loads(Path(a.export_meta).read_text())
        build_path=Path(str(a.engine)+'.build.json')
        if not build_path.is_file():raise ValueError('Engine build hash record required with --export-meta')
        build=json.loads(build_path.read_text())
        if build['engine_sha256']!=provenance['engine_sha256'] or build['onnx_sha256']!=meta['onnx_sha256']:raise ValueError('Engine/ONNX hash binding mismatch')
        if meta['names']!=names:raise ValueError('Export class mapping mismatch')
        if meta.get('manifest_sha256') and meta['manifest_sha256']!=provenance['manifest_sha256']:raise ValueError('Export manifest mismatch')
        provenance.update({k:meta[k] for k in ('config','strategy','seed','checkpoint_sha256','onnx_sha256')})
    dump(out/'provenance.json',provenance)
    if a.mode=='accuracy':
        engine=Engine(a.engine,a.device);records=[]
        for i in range(len(ds)):
            sample=ds[i];b=collate([sample]);y=engine(b['img'].float()/255);pr=get_predictions(y,a.layout,.001).cpu();pr[:,:4].clamp_(0,640);records.append((pr,gt_for(b,0,640)))
        result=metric_from_records(records,names);result.update(provenance);dump(out/'metrics.json',result);return
    # Input images decoded into host RAM before idle baseline; image loading excluded, letterbox included.
    images=[read_image(Path(a.root)/r['image_path']) for r in ds.rows]; empty=np.empty((0,5),np.float32);i=0
    with RAM() as ram:
        time.sleep(30);idle_end=time.time(); idle=[v for t,v,_ in ram.samples if t<=idle_end]
        if not idle:raise RuntimeError('tegrastats idle samples missing')
        engine=Engine(a.engine,a.device)
        def step():
            nonlocal i
            t=time.perf_counter();im=images[i%len(images)];i+=1; im,_,_=letterbox(im,empty);x=torch.from_numpy(np.ascontiguousarray(im[:,:,::-1].transpose(2,0,1))).unsqueeze(0).float()/255;y=engine(x);pred=get_predictions(y,a.layout,.25);pred=pred.cpu();torch.cuda.synchronize();return (time.perf_counter()-t)*1000
        for _ in range(a.warmup):step()
        start=time.time();t0=time.perf_counter();times=[step() for _ in range(a.frames)];elapsed=time.perf_counter()-t0;end=time.time()
        intervals=[]
        # 30 consecutive nominal minute windows. Complete every frame; boundary overshoot is logged.
        for minute in range(a.minutes):
            t0=time.perf_counter();ts=[]
            while time.perf_counter()-t0<60:ts.append(step())
            elapsed_i=time.perf_counter()-t0;intervals.append(dict(minute=minute+1,frames=len(ts),duration_s=elapsed_i,fps=len(ts)/elapsed_i,mean_latency_ms=float(np.mean(ts))));write_csv(out/'intervals.csv',intervals,list(intervals[0]))
    timed_ram=[v for t,v,_ in ram.samples if start<=t<=end]
    if not timed_ram:raise RuntimeError('No RAM samples in timed window')
    f=[v['fps'] for v in intervals];lat=[v['mean_latency_ms'] for v in intervals]; report=dict(engine_sha256=hashlib.sha256(Path(a.engine).read_bytes()).hexdigest(),mean_latency_ms=float(np.mean(times)),p95_latency_ms=float(np.percentile(times,95)),fps=len(times)/elapsed,peak_incremental_ram_mb=max(timed_ram)-statistics.median(idle),idle_ram_mb=statistics.median(idle),timed_frames=a.frames,warmup=a.warmup,scope='host decoded image -> letterbox -> GPU TensorRT -> postprocess -> CPU detections')
    if f:report.update(sustained_mean_fps=statistics.mean(f),min_interval_fps=min(f),mean_interval_latency_ms=statistics.mean(lat),max_interval_mean_latency_ms=max(lat),cv_percent=statistics.stdev(f)/statistics.mean(f)*100 if len(f)>1 else None)
    write_csv(out/'frame_latency.csv',[dict(frame=i,latency_ms=t) for i,t in enumerate(times)],['frame','latency_ms']);write_csv(out/'tegrastats.csv',[dict(timestamp=t,ram_mb=v,raw=line) for t,v,line in ram.samples],['timestamp','ram_mb','raw']);dump(out/'timing.json',report);print(report)
if __name__=='__main__':main()
