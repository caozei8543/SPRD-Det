"""Check proposed release files for common private-artifact types (not a secret scanner)."""
import argparse,subprocess
from pathlib import Path
PRIVATE_DIRS={'data','runs','artifacts','private_records','manifests','checkpoints','logs','.venv','.pytest_cache','__pycache__'}
PRIVATE_SUFFIX={'.pt','.pth','.ckpt','.safetensors','.onnx','.engine','.npz','.npy','.csv','.log','.jsonl','.zip','.tar','.gz','.jpg','.jpeg','.png','.tif','.tiff','.bmp','.webp','.key','.pem'}
def rejected(paths):
    return [str(p) for p in paths if (set(p.parts)&PRIVATE_DIRS) or p.suffix.lower() in PRIVATE_SUFFIX or p.name=='.env' or p.name.startswith('.env.')]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='.');p.add_argument('--tracked',action='store_true',help='Check Git index rather than filesystem');a=p.parse_args();root=Path(a.root).resolve()
    paths=[Path(x) for x in subprocess.check_output(['git','-C',str(root),'ls-files','-z']).decode().split('\0') if x] if a.tracked else [x.relative_to(root) for x in root.rglob('*') if x.is_file() and '.git' not in x.relative_to(root).parts]
    bad=rejected(paths)
    if bad:print('Private or generated artifacts detected:\n'+'\n'.join(bad));raise SystemExit(1)
    print(f'Checked {len(paths)} paths: no listed private artifact types. Manual content and license review still required.')
if __name__=='__main__':main()
