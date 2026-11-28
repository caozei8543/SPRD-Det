# Architecture and complexity audit

Source: revised manuscript Sections 3–5 and corrected final supplementary Tables S4–S9. This document specifies the reference code, not undisclosed original implementation details.

## Tensor shapes and registered parameters

Backbone uses the installed official Ultralytics v8.3.189 `yolo11n.yaml` (depth 0.50, width 0.25, max channels 1024). Retain layers 0–10, read 4, 6, 10 with 128, 128, 256 channels. For 640×640: P3 80×80, P4 40×40, P5 20×20. Independent input projections map each to 64 channels.

| Custom path component | Parameter calculation | Parameters |
|---|---|---:|
| Input projections | 64×(128+128+256)+3×128 | 33,152 |
| LDSP | 3×[64×(5+5+25+25)+4×65] | 12,300 |
| Background reconstruction | 3×(64²×9+64) | 110,784 |
| Gate | 3×[(192×16+16)+(16×64+64)] | 12,528 |
| Residual projection | 3×(64²+64) | 12,480 |
| Cross-scale alignment | 3×4,224+4×4,928 | 32,384 |
| Prediction projections | 3×(64²+128) | 12,672 |
| Shared transformation | (64×9+128)+(64²+128) | 4,928 |
| Classification, 8 classes | 3×(64×8+8) | 1,560 |
| Regression | 3×(64²+64) | 12,480 |
| Fixed DFL integral | 16 | 16 |
| Custom path including decoder | | **245,284** |

These analytical counts are asserted by `tests/test_core.py`. If the backbone is 1,365,472 parameters, the full model is 1,610,756 parameters (1.611 M). The official model must be instantiated and checked in the pinned environment. Do not set parameters artificially to hit a table value. A→B adds 79,244; B→C adds 135,792; C→D adds 32,384; F→G subtracts 10,572; F→H adds 9,856; E/F/I/J have identical inference topology. Static routing adds 3 and feature-based attention adds 1,057. The analytical A–D increments agree with the rounded totals in final manuscript Table 4 and corrected Supplementary Material Table S8 (differences +756, −792 and +616 parameters). This does not verify exact counts from the original experimental models. See [paper crosswalk](PAPER_CROSSWALK.md).

All masks are fixed buffers; diagonal kernels retain dense weights. Every independent alignment path has its own parameters. The two successive stages on P3→P5 are not shared with P3→P4. The shared prediction transform uses the same convolution weights and BN statistics at each level. DFL output is 4 distributions of 16 bins each. The foreground mask uses positive-area intersection even when the GT is smaller than a cell. Background mask uses the valid-region status of the cell center; empty-mask loss terms are skipped by valid-sample averaging. Auxiliary objectives do not add inference parameters.

The registered parameter count is exact for an instantiated model. Convolution/linear MACs are counted by execution hooks. They exclude attention matrix products, BN, activation, interpolation, and other non-convolution operations. The manuscript's reported full custom profiler result is 5.1 GFLOPs; its exact custom hooks are not in this package. Export the original profiler's rules and per-operator counts if full GFLOPs parity is required.

## Upstream interface references

- [Official YOLO11 YAML, v8.3.189](https://github.com/ultralytics/ultralytics/blob/v8.3.189/ultralytics/cfg/models/11/yolo11.yaml)
- [Detection model and loading interface](https://github.com/ultralytics/ultralytics/blob/v8.3.189/ultralytics/nn/tasks.py)
- [Detection loss / task-aligned assignment](https://github.com/ultralytics/ultralytics/blob/v8.3.189/ultralytics/utils/loss.py)
- [Detect head](https://github.com/ultralytics/ultralytics/blob/v8.3.189/ultralytics/nn/modules/head.py)
- [Validation matching](https://github.com/ultralytics/ultralytics/blob/v8.3.189/ultralytics/engine/validator.py)
- [AP computation](https://github.com/ultralytics/ultralytics/blob/v8.3.189/ultralytics/utils/metrics.py)

No upstream source is vendored. Install the pinned dependency rather than copying its implementation into this repository.
