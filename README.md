# SPRD-Det | Structure-to-Deviation Modeling for Lightweight PCB Defect Detection in Embedded AOI Systems

**Manuscript-derived reference implementation · v0.2.1** · Engineering Research Express · ERX-122442

Paper authors: Shuchen Bai, Xiaofeng Ren, Tao Cao (corresponding author), Baojian Ren, Zhengyang Zhang and Xinglin Zhang.

SPRD-Det models local directional structural regularity, reconstructs background features, extracts and gates structural residuals, and uses residual retention scores to softly reweight cross-scale aggregation. A unified lightweight prediction path reduces parameter redundancy.

## Release status and scope

This repository provides a reference implementation of the architecture and evaluation protocol described in the final revised manuscript and corrected supplementary material. Version 0.2.1 synchronizes the documentation with the corrected Table S8; it does not change the network architecture or experimental utilities. It is **not a copy of the original experiment repository**. The original training source, exact image manifests, checkpoints, random-seed logs, profiler hooks and Jetson recordings were not supplied to the preparation of this package. No measured detection accuracy, speed, hashes or source-image IDs have been invented. The included synthetic unit tests are not PCB experiments.

The core PyTorch modules and data utilities have been tested locally. Full YOLO11n integration requires the pinned upstream dependency; GPU training, ONNX conversion and Jetson execution require the appropriate environments. The data-access policy is described in [Data and code access](docs/DATA_ACCESS.md), and the correspondence to the latest supplement is in the [paper crosswalk](docs/PAPER_CROSSWALK.md). See [verification status](docs/VERIFICATION.md) and [release checklist](docs/RELEASE_CHECKLIST.md) before describing the repository as the exact paper implementation.

## 1. Installation (desktop training and evaluation)

Use Python 3.10, PyTorch 2.5.1, CUDA 12.1 (the manuscript's training environment) and Ultralytics 8.3.189. From the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pytest -q
```

For CPU development, use the corresponding PyTorch CPU index rather than cu121. The `requirements.txt` pins additional dependencies for this reference environment; the original full package freeze was not available. Jetson uses a separate ARM64 environment; see Section 7.

## 2. Dataset preparation and exact partition manifests

| Dataset | Train | Val | Test | Classes | Source |
|---|---:|---:|---:|---:|---|
| PCB-IND | 3833 | 478 | 478 | 8 | [Zenodo, PCB-IND_v4.zip](https://doi.org/10.5281/zenodo.19723114) |
| HRIPCB | 1108 | 139 | 139 | 6 | [Dataset reference](https://doi.org/10.1049/joe.2019.1183) |
| DeepPCB | 900 | 100 | 500 | 6 | [Dataset reference](https://doi.org/10.48550/arXiv.1902.06197) |

These counts are **manuscript-reported**, not measurements made by this repository. Use the original experiment's fixed splits. PCB-IND includes all 127 images without defect annotations exclusively in training. DeepPCB uses inspected images only, retains the official test set and draws 100 validation images from the original train set. An arbitrary new split using seed 1234 is not equivalent to the exact original split. This repository deliberately does not regenerate a purported original partition from counts and seed alone.

Convert the original annotations to standard YOLO normalized detection labels while preserving the original class-ID order. Use `images/{train,val,test}` and parallel `labels/{train,val,test}`; an empty `.txt` is required for a genuinely negative image. Supply a data YAML (see `configs/data.example.yaml`). Record the raw annotation conversion and source identifiers in the release. Do not redistribute data unless its license allows it.

```bash
# Edit these three paths for the actual existing split.
ROOT=/absolute/path/to/pcb_ind
DATA=/absolute/path/to/pcb_ind.yaml
MAN=artifacts/pcb_ind_partitions.csv
python -m sprd.data manifest --root "$ROOT" --data "$DATA" --dataset PCB-IND --out "$MAN" --check-paper-counts
python -m sprd.data audit --manifest "$MAN" --out artifacts/pcb_ind_audit
python -m sprd.records manifest --root "$ROOT" --data "$DATA" --manifest "$MAN" --out artifacts/manifest_check.json
python -m sprd.records environment --out artifacts/environment.json
```

Repeat with `HRIPCB` and `DeepPCB`. The manifest contains one record per image, relative image/annotation path, ID, split, instance count, class IDs, SHA-256 and 64-bit pHash and annotation SHA-256. These records remain local by default. The reference audit checks all cross-split pairs; a Hamming distance ≤5 flags a near-duplicate candidate. It saves candidate pairs, counts and hash-method metadata. It does not establish board-level independence. Image ID defaults to the filename stem; use the original dataset identifier if it differs. The pHash implementation is explicitly documented in `sprd/data.py` and should be verified against the original audit before claiming exact parity.

## 3. Train and evaluate

Obtain the trusted COCO-pretrained `yolo11n.pt` from the official Ultralytics release and retain its SHA-256. The reference training loop transfers backbone weights only to both the YOLO11n control and SPRD-Det, uses SGD, cosine LR, fixed splits and validation-only checkpoint selection. It preserves the paper's principal parameters and regional losses. Details not fully specified by the manuscript (including the exact augmentation implementation, optimizer warmup and additional transforms) are documented as reference choices rather than assumed original settings.

```bash
WEIGHTS=/absolute/path/to/yolo11n.pt
python -m sprd.train --data "$DATA" --root "$ROOT" --manifest "$MAN" --config F --seed 42 --pretrained "$WEIGHTS" --out runs/pcb_ind/F_residual_seed42
python -m sprd.evaluate --data "$DATA" --root "$ROOT" --manifest "$MAN" --weights runs/pcb_ind/F_residual_seed42/best.pt --split test --out artifacts/F_seed42_metrics.json
```

The training command validates the local manifest and writes the full settings, environment, manifest hash, pretrained checkpoint hash, per-epoch validation results, validation-best state dictionary, actual test predictions and test metrics. `best.pt` is this repository's state-dict format, not a native Ultralytics checkpoint. A run directory must be new to avoid overwriting evidence.

### Three-seed, ablation and routing matrix

```bash
# Dry-run lists commands without training. Add --execute to launch them.
python scripts/run_matrix.py --data "$DATA" --root "$ROOT" --manifest "$MAN" --pretrained "$WEIGHTS" --out runs/pcb_ind --scope all
python scripts/run_matrix.py --data "$DATA" --root "$ROOT" --manifest "$MAN" --pretrained "$WEIGHTS" --out runs/pcb_ind --scope all --execute
python -m sprd.summarize --runs runs/pcb_ind --out artifacts/pcb_ind_three_seed_summary.csv
```

The full matrix runs A–J and three alternative routing strategies using seeds 0, 42 and 3407 (39 jobs). Use `--scope main` for the architectural control and full detector, or `--scope routing` for the four routing strategies. Do not run the same output directory twice. Use separate roots for each dataset. The summary rejects missing or duplicate seeds, different manifests, and invalid metric values, and reports sample SD (`n−1`).

| Config | Meaning |
|---|---|
| A | Original YOLO11n architecture |
| B | LDSP, original neck/head retained |
| C | + residual decoupling, original neck/head retained |
| D | + residual-guided routing, original neck/head retained |
| E | Lightweight prediction pathway, no auxiliary objectives |
| F | E + background and contrast objectives (SPRD-Det) |
| G | F with ordinary 3×3 depthwise convolutions in place of LDSP |
| H | F with independent prediction transforms |
| I | F without background objective |
| J | F without contrast objective |

Alternative routing options: `equal`, `static`, `attention`, `residual`. For Table 7, use config F and change only `--routing`.

## 4. Baseline interchange and complexity

Native comparison-model source code and original configurations are not included. Use the original implementations/checkpoints, preserve class IDs, generate one prediction record per test image (including empty detections), and evaluate all with the common evaluator. See [baseline interoperability](docs/BASELINES.md).

```bash
python -m sprd.profile --all --nc 8 --out artifacts/complexity
python -m sprd.profile --weights runs/pcb_ind/F_residual_seed42/best.pt --device cuda:0 --speed --out artifacts/profile_seed42
```

The profiler counts all registered parameters, including frozen DFL weights, excluding buffers; shared weights are counted once. It separately counts all actual convolution/linear invocations, including dense diagonal kernels. It explicitly reports a **convolution/linear MAC subtotal**, not a reconstruction of the manuscript's full custom 5.1 GFLOPs profiler. Do not relabel the subtotal as total GFLOPs. See [architecture audit](docs/ARCHITECTURE.md). The analytical A–D parameter increments are consistent with final manuscript Table 4 at the reported rounding precision (see corrected Supplementary Material Table S8 and the [paper crosswalk](docs/PAPER_CROSSWALK.md)). Exact original model counts and full-network profiling remain to be verified from the study records.

## 5. Mechanism analysis (real model activations only)

```bash
# Representation comparison: E, seed 42; no auxiliary constraints.
python -m sprd.analysis --weights runs/pcb_ind/E_residual_seed42/best.pt --data "$DATA" --root "$ROOT" --manifest "$MAN" --out artifacts/mechanism_E
# Routing analysis: F, seed 42. The reported paper thresholds are explicit options.
python -m sprd.analysis --weights runs/pcb_ind/F_residual_seed42/best.pt --data "$DATA" --root "$ROOT" --manifest "$MAN" --small 1024 --large 4096 --out artifacts/mechanism_F
```

The tool recomputes training-area percentiles; records them separately from any explicitly supplied thresholds; exports per-image routing scores, ratios and checks, group means/sample SD, per-image per-level regional responses, aggregate concentration ratios and failure candidates. For manuscript Table 6, run E, I, J and F with seed 42 and compare the raw residual summary, rather than mixing different feature types.

`--visualize` accepts one or more exact relative paths from the test manifest. Add `--roi IMAGE X1 Y1 X2 Y2` to crop a valid region from the full-image activations; the code rejects an ROI that intersects any GT box or comes from a wholly unannotated test image. The raw/gated residual maps use a common display range, and gates use [0,1]. NPZ activations and provenance JSON are retained. Choose examples from the exported real failures, not idealized drawings. Example plots generated by this tool are not the original publication figures unless their checkpoints, images and coordinates are matched.

## 6. ONNX export

```bash
python -m sprd.export --weights runs/pcb_ind/F_residual_seed42/best.pt --out artifacts/sprd_det.onnx
```

The static FP32 ONNX output is B×(4+Nc)×N (pixel xywh and sigmoid class probabilities), with external class-aware NMS. Metadata records source checkpoint and ONNX hashes. The script checks the ONNX graph, not numerical equivalence. Run FP32 and FP16 accuracy checks before interpreting a conversion as equivalent.

## 7. NVIDIA Jetson Orin Nano deployment

Paper target: Jetson Orin Nano 8 GB; JetPack 6.2/L4T 36.4.3, CUDA 12.6, TensorRT 10.3, FP16, batch 1, 640×640, 15 W, `jetson_clocks`, active cooling. Install the target-compatible NVIDIA PyTorch/TorchVision and TensorRT Python packages (do not install desktop x86 CUDA wheels on Jetson). Install the reference data/evaluation dependencies and package without replacing Jetson's CUDA runtime.

Verify `nvpmodel -q`, `jetson_clocks --show` and thermal conditions. Select the proper 15 W profile for the actual device; power-mode IDs can differ with firmware. Preserve the environment and engine logs. On Jetson:

```bash
bash scripts/build_engine.sh artifacts/sprd_det.onnx artifacts/sprd_det.engine
python -m sprd.jetson --engine artifacts/sprd_det.engine --data "$DATA" --root "$ROOT" --manifest "$MAN" --mode accuracy --export-meta artifacts/sprd_det.json --out artifacts/jetson_accuracy
python -m sprd.jetson --engine artifacts/sprd_det.engine --data "$DATA" --root "$ROOT" --manifest "$MAN" --mode timing --out artifacts/jetson_timing
```

The timing tool performs 200 warm-up frames and 1,000 synchronous timed frames with letterbox, transfer, inference and post-processing. It logs frame latency, RAM samples and 30 consecutive nominal minute windows (actual elapsed time logged). It computes mean/P95 latency, throughput, incremental RAM relative to a 30-second idle median, and sustained throughput CV. Image decoding into host RAM occurs before measurement; these timings are reference measurements under the documented pipeline. The FP32 reduction and softmax casts in the PyTorch graph do not by themselves guarantee TensorRT kernel precision; inspect the layer report and verify routing/accuracy after conversion. A native B×N×6 decoded output adapter is available via `--layout native`; other model-specific formats require their own adapter.

For matched conversion analysis, evaluate each of the three original checkpoints in FP32, export and build each corresponding engine, and run the accuracy command for each. The `--export-meta` option requires the engine build hash record and binds the metadata to the engine/ONNX bytes. Then provide the six real metric JSON files to `python -m sprd.compare_precision --fp32 <three JSON paths> --fp16 <three JSON paths> --out artifacts/precision_comparison`. The tool requires matching seeds, configurations, manifest hashes and checkpoint hashes; it reports paired changes and sample SD. The checks do not independently authenticate the historical experiment or certify TensorRT layer precision.

## 8. Release and citation

See [CHANGELOG.md](CHANGELOG.md) for version history. This archive is prepared for publication, not evidence that a GitHub release already exists.

See `docs/RELEASE_CHECKLIST.md` for the exact artifacts required to substantiate the manuscript. Keep private data, logs, weights and original evidence outside the public Git tree. Before publishing, run `python scripts/check_public_tree.py --tracked` on the staged repository; it is a path-level hygiene check, not a guarantee of privacy. Do not claim that the present reference code reproduced the paper's numerical results until actual runs and logs support that statement. `CITATION.cff` identifies the manuscript without inventing a DOI or publication status. Upstream Ultralytics is AGPL-3.0; review `LICENSE-NOTICE.md` and add the approved complete license before public release. Third-party datasets, weights and implementations retain their own terms.
