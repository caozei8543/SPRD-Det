# Data and code access

Version 0.2.1 is designed to accompany the final revised manuscript and corrected supplementary material (ERX-122442). The code and reproduction instructions are separated from the study's supporting records.

The input datasets are available from their cited original sources:

- PCB-IND: https://doi.org/10.5281/zenodo.19723114 (manuscript identifies `PCB-IND_v4.zip`).
- HRIPCB: https://doi.org/10.1049/joe.2019.1183.
- DeepPCB: https://doi.org/10.48550/arXiv.1902.06197.

The intended access route for the study's exact partitions, audit records, individual training runs, actual model-complexity logs, activation arrays, deployment measurements and trained checkpoints is the corresponding author, Tao Cao (caotao@sqxy.edu.cn), upon reasonable request, as described in Supplementary Material S7. The authors must confirm that the requested records are retained, accessible and shareable under applicable terms before publishing that statement. This repository contains neither these records nor any claim that they were independently inspected during preparation.

The package contains a manuscript-derived reference implementation and configuration examples, not the original experimental code, exact partition manifests or raw records. It must not be described as independently reproducing the reported measurements without actual verification. Supplementary Material S1–S2 describe partition counts and reported audit summaries, not the exact manifest files. The manuscript Table 1 note and Data Availability Statement should reflect that distinction. The public release should cite its real repository URL and immutable commit or release tag. No publication DOI or repository URL has been invented.

## Local use of supporting records

Keep original research records outside the public Git tree, or under the ignored `private_records/` directory. The README uses `artifacts/` and `runs/` for locally generated outputs. All such folders, CSVs, model binaries, arrays and logs are excluded by default. A local audit or training run does not publish data. The release hygiene checker (`python scripts/check_public_tree.py --tracked`) checks tracked paths for common artifact types; it is not a substitute for manual review of file contents, credentials, paths and licenses.

If the authors choose to publish exact split manifests in a later release, review their contents and explicitly revise the release policy and publication wording. Do not generate a replacement split and claim it is the original.
