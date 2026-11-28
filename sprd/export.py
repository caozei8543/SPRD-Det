"""Static batch-one ONNX export; TensorRT conversion is performed on the target device."""
import argparse,hashlib
from pathlib import Path
import torch
from torch import nn
from .model import load_checkpoint
from .data import dump

class Export(nn.Module):
    def __init__(self,model): super().__init__(); self.model=model
    def forward(self,x): return self.model.decoded(x)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--weights',required=True);p.add_argument('--out',required=True);a=p.parse_args(); model,ck=load_checkpoint(a.weights,'cpu'); out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    torch.onnx.export(Export(model).eval(),torch.zeros(1,3,640,640),str(out),input_names=['images'],output_names=['predictions'],opset_version=17,do_constant_folding=True)
    import onnx
    onnx.checker.check_model(onnx.load(str(out)))
    dump(out.with_suffix('.json'),dict(checkpoint_sha256=hashlib.sha256(Path(a.weights).read_bytes()).hexdigest(),onnx_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),names=ck['names'],input_shape=[1,3,640,640],output_layout='BCN: xywh pixels + sigmoid class scores; external NMS',config=ck['config'],strategy=ck['strategy'],seed=ck['seed'],manifest_sha256=ck.get('manifest_sha256')))
if __name__=='__main__': main()
