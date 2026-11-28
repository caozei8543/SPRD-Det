# Verification report — reference release 0.2.1

Local checks for this revised package were run with Python 3.13.5 and PyTorch 2.10.0+cpu, not the manuscript's pinned GPU environment.

```
$ OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q --disable-warnings -rs
...........                                                              [100%]
SKIPPED [1] tests/test_integration.py:3: could not import 'ultralytics': No module named 'ultralytics'
11 passed, 1 skipped in 1.67s
```

Passed checks include exact custom-module parameter counts, masked diagonal gradient support, forward/backward through the structural path and prediction, DFL shape, region masks including small boxes and empty foreground, routing strategies and bounds, manifest/duplicate screening, letterbox, actual file and annotation hash checks, unsafe relative paths, analytical convolution cost, and paired-precision record matching. Tests use generated tensors and temporary artificial fixtures, not study data.

The actual execution of convolution hooks on synthetic feature tensors of shapes 128×80×80, 128×40×40 and 256×20×20 gave 1,349,990,400 FLOPs for the full custom pathway, excluding backbone and DFL decoding. This equals Supplementary Material Table S4's analytical subtotal. The tested custom parameter count including the fixed DFL integral is 245,284. These results do not validate the paper's full-network 5.1 GFLOPs or trained model accuracy.

`python -m compileall -q sprd scripts tests` and `bash -n scripts/build_engine.sh` passed. The public-tree path checker and ZIP integrity checker were also run after removing generated caches.

The pinned Ultralytics integration test module was skipped because Ultralytics is absent from this local environment. GitHub Actions installs the pinned dependency and explicitly checks its version before pytest. Remote CI has not been executed here. The corrected Table S8 comparison is consistent with the rounded A–D totals in the final manuscript, but exact original model exports remain unverified. Complete upstream integration, real training, ONNX execution, TensorRT build and Jetson measurements are unverified. No actual data, weights, or original research logs were available during preparation, and no reproduction of the manuscript's measured performance is claimed.
