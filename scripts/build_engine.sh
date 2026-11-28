#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ]; then echo 'Usage: build_engine.sh model.onnx model.engine' >&2; exit 2; fi
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
"$TRTEXEC" --onnx="$1" --saveEngine="$2" --fp16 --skipInference --profilingVerbosity=detailed --verbose 2>&1 | tee "$2.build.log"
# Inspect actual engine precision and verify FP16 vs FP32 accuracy before reporting paper parity.
"$TRTEXEC" --loadEngine="$2" --dumpLayerInfo --skipInference 2>&1 | tee "$2.layers.log"
# Record exact input/output bytes. This does not certify numerical parity or kernel precision.
python3 - "$1" "$2" <<'PY'
import hashlib, json, sys
from pathlib import Path
onnx, engine = map(Path,sys.argv[1:])
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
Path(str(engine)+'.build.json').write_text(json.dumps(dict(onnx_sha256=digest(onnx),engine_sha256=digest(engine),requested_precision='FP16',scope='Reference trtexec build; actual kernel precision must be inspected'),indent=2)+'\n')
PY
