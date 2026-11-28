# Baseline interoperability

The manuscript compares YOLOv8n, YOLO11n/s, YOLO13n, YOLO26n, GS-YOLO, SD-YOLO, NanoDet-Plus, PP-YOLOE-tiny, RT-DETR-R18 and D-FINE-n. The reference repository implements the YOLO11n control and SPRD-Det A–J using official YOLO11n modules. It does not claim to contain the authors' original third-party baseline training implementations.

For each native baseline, preserve upstream repository URL, commit/version, actual model config, training hyperparameters, pretrained checkpoint hash, fixed split hash, seed and validation-selected checkpoint. YOLO26n uses a separate environment with the reported Ultralytics 8.4.0 release. Other models should retain their original native optimizer and preprocessing configurations, consistent with the manuscript. Do not overwrite architecture-specific training settings or invent checkpoint files.

For compatible native Ultralytics checkpoints, export predictions in their corresponding environment:

```bash
python -m sprd.external predict --framework yolo --weights /path/to/native_best.pt --data "$DATA" --root "$ROOT" --manifest "$MAN" --out artifacts/native_predictions.json
```

Use `--framework rtdetr` for compatible Ultralytics RT-DETR checkpoints. Native output processing may differ from the authors' original adapters; inspect the format and prediction parity. For other frameworks, convert native outputs into the same interchange schema. Score with the pinned 8.3.189 evaluation environment:

```bash
python -m sprd.external score --predictions artifacts/native_predictions.json --data "$DATA" --root "$ROOT" --manifest "$MAN" --out artifacts/native_metrics.json
```

Each JSON array element is `{ "image_path": "<exact relative manifest path>", "detections": [[x1,y1,x2,y2,confidence,class_id], ...] }`. The six numeric fields refer to the **640×640 letterboxed input space**, not raw-image coordinates or normalized coordinates. Explicit empty `detections` lists are required for no detections. Clip boxes to the input, preserve class order, use confidence threshold 0.001 and at most 300 predictions. Use class-aware NMS IoU 0.7 where required; retain native NMS-free inference otherwise. This interchange is a schema description, not experimental predictions. Scoring reloads GT from actual labels and rejects missing/duplicate/extra image records.

The common evaluator calls the pinned Ultralytics one-to-one IoU matching and AP functions. Metrics are class-averaged with IoU 0.50:0.05:0.95 and 101-point interpolated/trapezoidal AP; P/R are at the smoothed mean F1 operating point. For NMS-based reference detections, multi-label candidate processing is enabled. Compare exact native post-processing choices against original evaluation code before claiming numerical parity.

For hardware benchmarking, record each model's actual engine format, native post-processing and precision. The provided TensorRT runner supports a single input and single output, either BCN decoded YOLO-like logits/probabilities as documented or native B×N×6 pixel-xyxy detections; it does not silently reinterpret other outputs. Add explicit native adapters where necessary.
