# Phase 11 pre-registration: TriRank on two unrelated domain families (written 2026-12-03, before any Phase 11 data exist)

## Why this phase
Reviewers noted that (i) the significant gain over ID in Phase 8 comes from camera-trap targets drawn from the same source
(iWildCam-WILDS) as two design datasets, and (ii) the Phase 8 pre-registration was an internal log and one confirmatory dataset
(iwildcam3) was built shortly before the freeze. Phase 11 tests the frozen TriRank on two domain families that were never used
in this project, and this document and the hashes of every script are time-stamped publicly (OpenTimestamps, Bitcoin-anchored)
BEFORE either dataset is built. No image of either dataset has been decoded and no model has been trained on them.

## Datasets (rules scripted; files hashed below)
- **vlcs** (prep_vlcs2.py): VLCS as constructed by DomainBed, streamed from the Hugging Face mirror
  PTeterwak/DomainBed_OOP (all/VLCS.tar.gz). Domains Caltech101, LabelMe, SUN09, VOC2007; classes bird, car, chair, dog,
  person; <= 6000 images per domain (RandomState(0)); 256x256; fixed 80/20 ID split. VLCS was considered once in Phase 3
  (2026-11-20) but its download failed; no image of it was ever obtained or used.
- **nico** (prep_nico.py): the 20-class, 6-domain NICO++ DG subset (2018LZY/NICOplusplus, NICOpp.zip), read with range
  requests. The four domains (of autumn, dim, grass, outdoor, rock, water) with the largest min-over-classes image count
  (ties by name) are used; <= 4000 images per domain (RandomState(0)); 256x256; fixed 80/20 ID split.
- Registered targets: all four domains of each dataset (8 targets).

## Pools (unchanged recipe)
10 architectures x {ERM, IRM, CORAL, DANN}, reg none, seed 0, 12 epochs, Adam 5e-5, batch 32 per source (train.py); for every
target the leave-one-source-out fold models (3 per recipe); per-sample prediction dump (tools/dump_preds.py). Jobs:
jobs/p11_prep.pbs -> jobs/p11_train.pbs -> jobs/p11_conf.pbs.

## Frozen analysis
tools/eval_p11.py, which calls the Phase 8 frozen tools/eval_p8.py unchanged (sha256 66f67c7f...). Before freezing it was run
on the existing Phase 8 sets only and reproduced the published joint 6-target result (results/p11_test.txt).

## Hypotheses and primary tests (joint over the 8 new targets; recipe-cluster bootstrap, B = 10000, rng seed 0; Holm over 3)
- P1: TriRank has a higher mean per-target Spearman rho with target accuracy than ID validation accuracy.
- P2: TriRank is better than DoC.
- P3: TriRank-0 (no retraining) is better than ID validation accuracy.
Success criterion for each: Holm-adjusted two-sided p < .05 with a positive difference. The paper will report every
outcome, including failures, and per-dataset results (secondary). Secondary: TriRank vs LB, ATC, AC, agreement jointly;
TriRank vs ID and DoC over all 14 fresh targets (Phase 8 + Phase 11).

## What is NOT changed
No part of TriRank, the elite fraction, the weights, the recipes or the analysis code of Phase 8 is modified.

## Hashes (sha256, files relative to the code root; also in prereg/phase11.sha256)
```
88d3dbab760c4392b9a0928c30fdc66e8a588ff4ff54fcb700e775d5e86e197c  tools/eval_p11.py
66f67c7feff076d4f3bb066c9f7150a78e65b81946fdf40e2fddb417a5c3962d  tools/eval_p8.py
6e9c85458aa47b3e91b8b44c2007e6cc3f2656fff6056e1f7a84a0823249eed4  tools/eval_p6.py
d804b70f62534d4ed25b0ac3e10aff6c72bd8f872bd735b81f9135ffb897eb51  eval_corr.py
1d784a771c2375ff902a703233e9a95ce73417b42c524deea334c33cc40e5f7a  train.py
2d1a7002c5e0c42d29685c1e0ae339850ad24db2109a59acd53f4fc439a0d1e1  tools/dump_preds.py
6bc7a337142dd546bcbe4fd5a3c698354611d1339812bda587ba68337dc0440e  common.py
6c6474c212ab58aeb0b7dd387c37f9ac8e1192aad43b89c22cc57e9286a1a882  models.py
495e91f558da18da56f1748044f7d6cb9ebe287607d7a515e440e6161f791ee1  prep_vlcs2.py
5d20eb7c210c381f495e332aa4bf7938dba574879f7738619673e878b72c8220  prep_nico.py
```
Pre-freeze check output (existing Phase 8 sets only): TriRank − ID +0.0977 (p .0008), − DoC +0.1239, − LB +0.0602, TriRank-0 − ID +0.0904; identical to the published values.

