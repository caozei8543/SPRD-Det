# Manuscript–supplement–code crosswalk

The following mapping uses the revised manuscript and the corrected final supplementary material (Table S8). It specifies what the reference implementation covers and where the original evidence remains necessary.

| Manuscript item | Supplement | Reference entry point | Evidence or scope limit |
|---|---|---|---|
| Table 1 / Section 4.1 | S1–S2 | `sprd.data`, `sprd.records` | Actual fixed manifests and original audit method required. |
| Eqs. (1)–(6) | S3, S5 | `sprd.model`, `sprd.modules`, `sprd.loss` | Architecture implemented from description; original code parity unverified. |
| Eqs. (7)–(9) | S3, S5 | `CrossScale`, `Prediction` | Parameter counts and routing bounds tested on synthetic features. |
| Eqs. (10)–(12) | S5 | `sprd.loss`, `sprd.analysis` | Positive overlap, nonempty masks and regional reductions; compare original loss scaling. |
| Tables 3, 8 | S4 | `sprd.train`, `sprd.evaluate`, `sprd.external` | Native baseline training implementations and checkpoint provenance remain required. |
| Table 4 | S3 | `scripts/run_matrix.py`, `sprd.profile` | A–J supported; analytical A–D increments agree with the rounded totals. Exact experimental model exports remain necessary for independent verification. |
| Tables 5, 6 / Figs. 9, 13 | S5 | `sprd.analysis` | Real model activations and source ROI; no original figure arrays included. |
| Table 7 / Fig. 10 | S3, S5 | `sprd.analysis`, `scripts/run_matrix.py` | Four routing variants; per-image/group statistics generated only from inputs. |
| Table 9 / Fig. 12 | S6 | `sprd.export`, `scripts/build_engine.sh`, `sprd.jetson`, `sprd.compare_precision` | Native engine adapters, original device settings and raw records required. |
| Availability statement | S7 | `docs/DATA_ACCESS.md` | Supporting data on request subject to author confirmation. |

## Quantitative scope

The supplement's analytical custom path contains 245,268 parameters before the fixed DFL integral; the reference adds 16 registered frozen parameters. The analytical convolution cost of this path, excluding DFL and backbone, is 1.3499904 GFLOPs at the stated three feature sizes. Both counts are checked in local tests. With the stated 1,365,472-parameter backbone the conditional total is 1,610,756 (1.611 M). This is not a measurement of the authors' original model.

The corrected Supplementary Material Table S8 and final manuscript Table 4 are consistent at the reported precision. The rounded parameter totals for A, B, C and D are 2.591, 2.671, 2.806 and 2.839 M, respectively.

| Transition | Analytical increment | Difference of reported totals | Reported minus analytical |
|---|---:|---:|---:|
| A→B | 79,244 | 80,000 | +756 |
| B→C | 135,792 | 135,000 | −792 |
| C→D | 32,384 | 33,000 | +616 |

Each difference is within the rounding tolerance of up to 1,000 parameters for the difference of two totals rounded to 0.001 M. This is an analytical consistency check, not an export from the original experimental models. Verify exact registered counts against the corresponding unfused models before claiming exact parity; do not add unused parameters to match a reported total.

The manuscript-reported full-network 5.1 GFLOPs is distinct from the reference profiler's convolution/linear subtotal. Original model exports, full profiling output and custom counting rules remain necessary to verify that value independently.
