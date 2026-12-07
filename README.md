# TriRank: pre-registered ranking of models by out-of-distribution accuracy

Code, frozen evaluation scripts, pre-registration log and result summaries for the paper
**"Ranking Models Under Distribution Shift with Source and Target Evidence"**
(Pranjal Kumar, Muktesh Gupta).

Given a pool of models trained on labelled source domains, TriRank ranks them by their accuracy on an unseen target domain
using unlabelled target images. It sums three within-pool ranks:

- **LB** (leave-one-source-out blend; `gl2` in the code): ID accuracy blended with leave-one-source-out retraining accuracy,
  weighted by source-only reliabilities (`tools/eval_p6.py`);
- **DoC**: ID accuracy minus the drop in mean max-softmax from source validation to target;
- **elite agreement**: agreement with the leave-one-out majority vote of the top quarter of the pool ranked by
  zr(LB) + zr(DoC).

**TriRank-0** replaces LB by ID accuracy and needs no retraining.

## Repository layout

| Path | Contents |
|---|---|
| `prep_*.py` | Dataset preparation (PACS, OfficeHome, DomainNet, TerraIncognita, Camelyon17, FMoW, iWildCam, iwildcam2/3, domainnet2, and `prep_vlcs2.py`/`prep_nico.py`, which stream VLCS and NICO++ from Hugging Face). Selection rules for domains and classes are scripted; large archives are streamed. |
| `models.py`, `common.py`, `train.py` | Frozen `timm` backbones with residual adapters; ERM, IRM, CORAL, DANN; leave-one-domain-out training. |
| `tools/eval_p8.py` | **Frozen** Phase 8 confirmatory evaluation (TriRank). SHA-256 recorded in `PREREGISTRATION.md`. |
| `tools/eval_p11.py` | **Frozen** Phase 11 evaluation (second registered test, VLCS + NICO++); calls `eval_p8.py` unchanged. Hashes of every script in `prereg/phase11.sha256`. |
| `prereg/` | Phase 11 pre-registration and hash list with OpenTimestamps proofs (`*.ots`, anchored in Bitcoin block 978536); check with `ots verify`. |
| `tools/eval_p6.py` | **Frozen** GL2 score (sha256 `6e9c8545…`). |
| `tools/eval_p3.py`–`eval_p5.py`, `eval_pse.py`, `final_eval.py` | Earlier frozen evaluations (source-only phases). |
| `tools/dump_preds.py` | Per-sample predictions of every learner on fixed samples of every domain. |
| `explore/` | Development and post hoc analyses; `explore/review8.py` holds the reviewer analyses (exact tests, ablations, LODO selection, modern baselines, seed replication) and first checks that it reproduces the frozen TriRank exactly. |
| `analyze*.py`, `eval_corr.py`, `combo.py` | Analysis utilities used by the phases. |
| `jobs/` | PBS job scripts for every run (one GPU/MIG slice; set `MIG_UUID`). |
| `results/` | Text outputs of every registered test and analysis. |
| `PREREGISTRATION.md` | Time-stamped hypotheses, primary tests, success criteria and hashes, recorded before any prediction on the corresponding test set was computed. (`iwildcam3` was built about one hour before the Phase 8 script was frozen; the Phase 11 datasets were built after the public time stamp.) |
| `REPORT.md` | Results of all phases, including negative results. |

## Reproducing

1. Create the environment (Python 3, PyTorch with CUDA, `timm`, `numpy`, `scipy`, `pandas`) and set
   `PYTHONNOUSERSITE=1`.
2. Prepare a dataset, for example `python prep_iwildcam3.py` (data are written under `~/ace/data`).
3. Train the pool and the leave-one-source-out folds with `train.py` (see `jobs/p8_iwc3_train.pbs` for the exact arguments).
4. Dump predictions with `python tools/dump_preds.py --dataset iwildcam3`.
5. Run the frozen evaluation with `python tools/eval_p8.py iwildcam3 domainnet2` and compare its SHA-256 with
   `PREREGISTRATION.md`. For the second registered test: `sha256sum -c prereg/phase11.sha256`, then
   `python tools/eval_p11.py` (see `jobs/p11_*.pbs`; result in `results/p11_conf.txt`).

All runs in the paper used one NVIDIA MIG slice and were scheduled through PBS (`jobs/`).

## Status

This repository contains the code, the frozen evaluation scripts, the
pre-registration documents, the scheduler job log and the text outputs of the analyses. The full per-learner results and the
per-sample predictions are not included yet; they will be added on acceptance. Until then, reproducing the evaluations
requires training the pools and dumping the predictions (steps 2–4 above).
