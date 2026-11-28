# Author-side release checklist

This is a reference implementation prepared from the revised paper and its English supplementary material. The following evidence must come from the actual study, not from simulation, interpolation, or expected values.

## Required for the paper's supporting evidence (retain privately; provide upon reasonable request)

- Exact original manifests: `pcb_ind_partitions.csv` (4,789 records), `hripcb_partitions.csv` (1,386), `deeppcb_partitions.csv` (1,500). Export the actual original splits and verify class mapping/annotation paths.
- Actual integrity audit output: `partition_audit.csv`, `audit_candidates.csv`, and hash/manifest records. Compare pHash settings and ID definition with the original audit. Record the actual result even if candidates are found.
- Original study code or documented parity comparison between this reconstruction and the actual code. Verify exact registered counts for A–J using the corresponding unfused experimental models. The analytical A–D increments are consistent with final manuscript Table 4 and corrected Supplementary Material Table S8 at the reported rounding precision.
- Original configurations and weights for each reported configuration, dataset and seed, subject to redistribution rights; SHA-256 and download location for released weights. The package contains no weights.
- Per-run original metrics and validation selection logs. Recompute means and sample SD directly from the records; no synthetic seed values.
- Exact full-network GFLOPs custom hooks and profiler logs. Do not substitute the convolution/linear subtotal for the reported 5.1 GFLOPs.
- True feature activations and full-image/ROI identifiers for Figs. 9 and 13, and per-image weights for Fig. 10; retain raw arrays and figure script arguments. Verify normal crops come from defect-containing held-out images.
- Actual Jetson engine settings, environment logs, FP16 versus FP32 accuracy, raw latency and RAM records, and all 30 sustained intervals.
- External baseline source/commit references and original configs, checkpoints and model-specific adapters.

## Before GitHub publication

1. Run all tests in the pinned environment; run a forward/backward, a short train/validation, ONNX export, and actual engine test. Preserve logs. Local unit-test status is in `VERIFICATION.md`.
2. Verify data/weight redistribution permissions and institutional/author approval; review the upstream AGPL license and add the approved full license file. No third-party source/data is bundled.
3. Retain the reference-implementation designation unless parity with the original source has been verified; document any changes and evaluate them instead of assuming identical results. Record dependency versions, GPU/Jetson environment, original class order and augmentation details.
4. Remove absolute personal paths, secrets and unpublished credentials. Keep original records and checkpoints private by default, consistent with Supplementary Material S7. Confirm actual ability to provide promised records. Run the staged-tree privacy check and manually review content.
5. Create the v0.2.1 release tag and cite its commit in the manuscript and supplementary files. Update Supplementary Material S7 from v0.2.0 to v0.2.1 if this is the released version. Add the actual repository URL only when publicly accessible; align the manuscript Data Availability Statement and Table 1 note with the materials actually provided. No URL or DOI is asserted here.

Suggested private archive structure (not GitHub release contents) for actual artifacts: `manifests/`, `audit/`, `configs/original/`, `runs_summary/`, `weights/README.md`, `figures/provenance/`, `deployment/`. The supplied CLI writes outputs to caller-selected directories; no empty evidence folder or mock CSV is represented as actual study data.
