# Can circuit alignment predict OOD generalization? A pre-registered re-test

Final report, 18 Nov 2026; Phase 2 added 19 Nov 2026. Code: `ace2/`. Raw results: `ace2/results/`. Decision log: `ace2/PREREGISTRATION.md`.

## 1. Question and setup

The preprint (arXiv 2609.31996) reports that its circuit alignment score (ACE-CAS), which uses only source-domain
data, ranks models by out-of-distribution accuracy with Spearman ρ = 0.88 on PACS. We tested this claim and a set of
new circuit-based scores against simple baselines. Every method was fixed before the data it was tested on was seen.

- **Protocol:** leave-one-domain-out domain generalization. PACS (4 targets, 7 classes) was the development set.
  OfficeHome (4 targets, 65 classes) was the held-out test set, used once.
- **Learner pool:** a frozen timm backbone with residual adapters at 3 sites and a linear head.
  - 10 architectures: ResNet-18/34/50, MobileNetV2, EfficientNet-B0, ViT-S, ViT-B, CLIP ViT-B, DeiT-S, ConvNeXt-T.
  - 4 objectives (ERM, IRM, CORAL, DANN) × {no dropout, dropout}.
  - That gives 96 learners per PACS target (384 in total) and 80 per OfficeHome target (320 in total).
- **Metric:** Spearman ρ between a score and target accuracy, computed within each target and then averaged. We also
  report Kendall τ, ρ within architectures, partial ρ given ID validation accuracy, and paired bootstrap CIs
  (learners resampled within each target, 2000 resamples).

## 2. Scores compared

Source-only scores (use only source-domain data):
- **Baselines:** ID validation accuracy, train accuracy, worst-domain validation accuracy, CKA/SVCCA/RSA across
  domains, MMD, gradient norm, Fisher trace.
- **Paper:** ACE-CAS, reimplemented faithfully with the Jaccard, weighted and random-walk kernels. We also tested a
  dense variant, Soft-CAS.
- **New, circuit-based:**
  - **CTA:** accuracy of a circuit found on one source domain, applied to another source domain.
  - **CTA-F:** ID accuracy × the circuit transfer factor at 90% faithfulness.
  - **Domain-swap invariance (DSI):** the model's accuracy after the circuit's activation means are swapped between
    domains. ID × DSI multiplies this by ID accuracy.
  - **CTA-P:** accuracy on synthetic style probes when the model is restricted to its clean circuit.
- **New, not circuit-based (the control for CTA-P):** **style-probe accuracy**, the full model's accuracy on source
  validation images after four fixed texture and colour removals: grayscale, inverted Sobel edge map, blur plus
  4-level posterize, and chroma inversion.

Reference methods that see unlabelled target images: ATC and DoC.

## 3. Results

### PACS (development set, 384 learners), mean ρ
| Score | ρ |
|---|---|
| Style-probe accuracy* | 0.739 |
| CTA-P* | 0.705 |
| CKA | 0.696 |
| CTA-F (τ = .9) | 0.669 |
| ID acc × DSI | 0.659 |
| ID accuracy | 0.651 |
| CTA (pre-registered primary score) | 0.621 |
| DoC (sees unlabelled target images) | 0.621 |
| ACE-CAS, random-walk kernel | 0.604 |
| ACE-CAS, Jaccard kernel (faithful) | −0.232 |

\*The probes were designed after we saw that Sketch was the hard target, so PACS is not a fair test of them.

### OfficeHome (held-out test set, all 320 learners)
| Score | Art | Clipart | Product | Real World | **Mean ρ** | within-arch ρ | partial ρ given ID |
|---|---|---|---|---|---|---|---|
| ID acc × DSI | .911 | .948 | .964 | .947 | **.943** | .588 | **.542** |
| Style-probe accuracy | .927 | .944 | .950 | .921 | **.936** | **.881** | .264 |
| CTA-F (τ = .95) | .909 | .913 | .974 | .944 | .935 | .774 | .285 |
| **ID accuracy** | .902 | .908 | .970 | .944 | **.931** | .844 | – |
| CTA-F (τ = .9) | .882 | .890 | .966 | .956 | .924 | .731 | .384 |
| DoC (sees unlabelled target) | .943 | .794 | .984 | .972 | .923 | .631 | .521 |
| CTA-P | .863 | .896 | .944 | .910 | .903 | .774 | .226 |
| ATC (sees unlabelled target) | .950 | .739 | .972 | .940 | .901 | .539 | .481 |
| ACE-CAS, random-walk kernel | .730 | .826 | .836 | .811 | .801 | .332 | .168 |
| CKA | .764 | .807 | .800 | .786 | .789 | .797 | .307 |
| CTA (pre-registered primary score) | .249 | .552 | .622 | .638 | .515 | .834 | −.302 |
| ACE-CAS, weighted kernel | −.109 | −.013 | −.038 | −.082 | −.060 | .043 | −.431 |
| ACE-CAS, Jaccard kernel (faithful) | −.443 | −.241 | −.255 | −.314 | −.313 | .285 | −.534 |

### Pre-registered tests on OfficeHome
| Hypothesis | Result | Verdict |
|---|---|---|
| Primary: CTA beats ID accuracy | .515 vs .931 | **Not supported** |
| H1: on Product and Real World, ID × DSI beats ID accuracy and CKA | Δρ vs ID −0.002 (CI −.021, +.018); vs CKA +.162 (CI +.107, +.232) | **Not supported** |
| H2: the meta-predictor fitted on PACS (not refitted) does better with circuit features added to ID + CKA than with ID + CKA alone, and better than ID alone (Product and Real World) | .932 vs .899 vs .957 | **Not supported** |
| H3: CTA-P beats ID accuracy, style-probe accuracy and CKA (all 4 targets) | Δρ vs ID −.028 (CI −.051, −.006); vs probe −.032 (CI −.054, −.016); vs CKA +.114 | **Not supported**: significantly worse than ID accuracy |

Exploratory comparisons, not pre-registered as primary tests:
- **Style-probe accuracy:** vs ID +.005 (not significant); vs ATC +.035 (CI +.006, +.067); vs DoC +.012 (not
  significant).
- **ID × DSI:** vs ID +.012 (not significant).

## 4. Conclusions

1. **The paper's result does not reproduce.** The faithful ACE-CAS (Jaccard kernel) is negatively correlated with
   OOD accuracy on both datasets: −0.23 on PACS and −0.31 on OfficeHome, against the reported +0.88. Only the
   random-walk kernel variant is positive, and it is still well below ID accuracy on OfficeHome (0.80 vs 0.93).
2. **No circuit-based score beat ID accuracy significantly on the held-out data.** This includes our own designs:
   CTA, CTA-F, ID × DSI and CTA-P. Restricting the model to its circuit removes information (CTA-P < style-probe
   accuracy, on both datasets).
3. **The circuit signal is real but redundant.** ID × DSI has the highest partial correlation of any source-only
   score after controlling for ID accuracy (0.54 on OfficeHome), but this does not turn into a significant gain over
   ID accuracy in rank correlation.
4. **The most useful new score is not circuit-based.** Style-probe accuracy:
   - is the best source-only score on PACS;
   - has the highest within-architecture ρ on OfficeHome;
   - significantly beats ATC, which sees unlabelled target images;
   - combined with ID accuracy in the frozen meta-predictor, gives a high worst-target ρ (0.913, behind only ID + CKA + circuit at 0.917).

   It is a cheap, label-free check that we recommend reporting alongside ID accuracy.
5. **Most of the PACS difficulty is the Sketch domain.** PACS rankings are dominated by it (ID accuracy ρ = 0.41 on
   Sketch). OfficeHome is in the regime where accuracy-on-the-line holds (ID accuracy ρ = 0.90–0.97), so there is
   little room for any score to add information.

## 5. Limitations
- Seed 0 only.
- Adapters on frozen backbones, not full fine-tuning.
- Circuits found with attribution patching (AtP) at 3 residual sites, so the circuits are coarse.
- PACS was used for development, so only the OfficeHome numbers count as tests.
- 18 Real World ViT analyses were rerun after out-of-memory failures on a shared GPU slice. The final 13 used
  attribution batch 32 instead of 128. Attributions are computed per sample, so this does not change the results.

## 6. Reproduction
Run `ace2/make_jobs.sh` (PBS, one MIG slice). The pipeline is `train.py` → `analyze.py` (ACE-CAS, CTA, CKA and other
baselines) → `analyze2.py` (CTA-F, DSI) → `analyze3.py` (style probes). Evaluation: `eval_corr.py`, `combo.py`,
`tools/final_eval.py`.

## 7. Phase 2: a source-only proxy-shift ensemble (PSE-4c)

After Phase 1, we designed a new score using PACS only, froze it (19 Nov 02:51), and then tested it once on OfficeHome, on a
new mini-DomainNet pool (clipart, painting, real, sketch; 126 classes; 160 learners, 40 per target) and on a
TerraIncognita pool (camera-trap locations L100/L38/L43/L46; 10 classes; same 160-learner design).

**PSE-4c.** Within each target's pool of learners, it is the mean of z-scores of five source-only signals. There are no fitted
weights.
- probit of ID validation accuracy;
- probit of style-probe accuracy;
- probit of leave-one-source-out accuracy, from a cosine nearest-class-mean head on the learner's own features;
- probit of accuracy after Fourier-amplitude swaps between source domains (FDA, β = .5);
- class-matched cross-domain CKA (ccka), a new representation-invariance term. Its rows are same-class image pairs from two
  source domains, so unlike the Phase 1 CKA baseline it does not depend on file order.

| Mean ρ | PACS (dev) | OfficeHome (test 1) | mini-DomainNet (test 2) | TerraIncognita (test 3) |
|---|---|---|---|---|
| **PSE-4c (frozen)** | **.745** | **.960** | .965 | .731 |
| ID accuracy | .651 | .931 | .970 | .760 |
| Style-probe accuracy | .739 | .936 | .972 | .561 |
| STAMP (arXiv 2609.32672) | .607 | .942 | .971 | **.791** |
| Cross-domain STAMP | .613 | .944 | .975 | .752 |
| LOSO-NCM transfer | .664 | .945 | .944 | .560 |
| ccka alone | .757 | .832 | .774 | .199 |
| ATC / DoC (see unlabelled target images) | .443 / .621 | .901 / .923 | – | – |

**Pre-registered primary test: PSE-4c beats ID accuracy (paired bootstrap, 2000 resamples).**

| Test set | Δρ vs ID accuracy (95% CI) | Verdict |
|---|---|---|
| OfficeHome | +.029 (+.010, +.052) | **Supported** |
| mini-DomainNet | −.005 (−.029, +.018) | **Not supported** (tie) |
| TerraIncognita | −.029 (−.084, +.023) | **Not supported** (n.s.; STAMP best at .791) |

**Other comparisons on OfficeHome.**
- PSE-4c also significantly beats style-probe accuracy (+.025), STAMP (+.019), ATC (+.060) and DoC (+.037).
- ATC and DoC see unlabelled target images; PSE-4c does not.

**Secondary hypotheses (ccka alone; ccka + style-probe).** These were chosen after looking at PACS. Both failed on both test sets.

**Interpretation.**
- Overall verdict: PSE-4c significantly beats ID accuracy on 1 of 3 held-out test sets. The general claim is **not supported**.
- The ensemble helps on style shifts (PACS; OfficeHome Art and Clipart), where the style-probe, FDA and ccka terms carry signal.
- On mini-DomainNet every accuracy-type score is already at ρ ≈ .97, so no source-only score could improve on ID accuracy there.
- On TerraIncognita (location/background shift) those added terms are weak: style-probe .56, LOSO .56, ccka .20. They pull
  the ensemble slightly below ID accuracy (n.s.). On the hard target L38 (ID ρ .32), PSE-4c falls to .29, while STAMP and
  xSTAMP reach .46–.49.
- PSE-4c never loses significantly to ID accuracy on any test set, but it is not uniformly strong: on TerraIncognita L38 it
  reaches only .285.
- ccka is informative only inside the ensemble, and only for style shifts.
- The "more domain-separable features ↔ better OOD accuracy" pattern (PACS −.44, OfficeHome −.51) did not replicate on
  DomainNet (−.06).

**Limitations.** These are the same as in Phase 1: seed 0, adapters on frozen backbones. In addition, the PSE-4c candidate set
was small but chosen after Phase 1 had already been run on PACS and OfficeHome. The OfficeHome learners were therefore not new.
Their analyze4 scores, however, were computed after the freeze.

## 8. Phase 3: a source-only shift battery (SBA-3), tested on a fresh dataset

**Design.** Each learner is scored by its accuracy on ≤500 source-validation images per source domain, under 8 generic
perturbations (hue rotation, desaturation, low contrast, darkening, blur, noise, patch shuffle, zoom). The frozen score SBA-3
combines three terms: the battery mean, low-contrast accuracy and FDA cross-source accuracy (fda_b05). Each term is weighted
by its mean rank agreement with the other two, so there are no fitted weights. The score was selected on all four seen
datasets with a pre-registered rule, then frozen (PREREGISTRATION.md, 20 Nov 11:26) before any Camelyon17 learner was trained.

**Development (seen) data.** Mean ρ was .862 vs .828 for ID accuracy. The paired bootstrap was significant on PACS (+.064)
and OfficeHome (+.043), and not significant on DomainNet (+.010) or TerraIncognita (+.019).

**Fresh test (Camelyon17-WILDS, 5 hospitals, 200 learners, run once).**

| score | mean ρ | Δ vs SBA-3, 95% CI |
|---|---|---|
| SBA-3 (frozen) | .606 | — |
| ID val accuracy | .588 | SBA-3 +.018 (−.033, +.066), n.s. |
| PSE-4c (Phase 2) | .547 | SBA-3 +.058 (−.031, +.148), n.s. |
| STAMP | .542 | SBA-3 +.064 (−.007, +.143), n.s. |
| battery mean alone | .639 | SBA-3 −.033 (−.067, −.004), worse |

**Verdict: not supported.** SBA-3 ranks above ID accuracy, PSE-4c and STAMP on Camelyon17, but none of these differences is
significant. The pre-registered claim (beating ID accuracy) therefore fails.

The battery itself carries signal that ID accuracy lacks:
- On H4, where ID accuracy is anti-correlated (−.09), the battery mean is +.10 and SBA-3 is +.09.
- The battery mean alone was the best score on Camelyon (.639).

The FDA term (ρ .235 on Camelyon) diluted SBA-3. Whether the battery mean alone generalises would need another fresh dataset;
the Camelyon number for it is post hoc.

**Overall.** Across three pre-registered tests, no frozen source-only score beat ID accuracy significantly in general:
- PSE-4c on DomainNet and TerraIncognita.
- SBA-3 on Camelyon17.

The only significant fresh-data win is PSE-4c on OfficeHome.

## 9. Phase 4: a two-term battery score (CSB-2), tested on FMoW-WILDS

**Design.** Phase 3's three-term score lost to its own battery term on fresh data. So the Phase 4 search was restricted to
battery scores of at most two terms, and the winner was the score with the best worst-dataset gain over ID accuracy across all
five seen datasets.

The rule selected CSB-2: the mean of the z-scored probit accuracies under hue rotation and under low contrast. On seen data it
was at least as good as ID accuracy on all five datasets, and significantly better on PACS (+.081) and OfficeHome (+.025).

The score was frozen (PREREGISTRATION.md, 21 Nov 09:42) before any FMoW image was decoded. FMoW was streamed from the WILDS
mirror. Domains are 4 regions (Africa, Americas, Asia, Europe) with 6000 images each, and the pool has 160 learners.

**Fresh test (run once).**

| score | mean ρ | Δ CSB-2 vs score, 95% CI |
|---|---|---|
| CSB-2 (frozen) | .951 | — |
| ID val accuracy | .957 | −.006 (−.035, +.019), n.s. |
| SBA-3 (Phase 3) | .965 | −.014 (−.040, +.003), n.s. |
| PSE-4c (Phase 2) | .934 | +.017 (−.010, +.048), n.s. |
| STAMP | .920 | +.031 (−.006, +.075), n.s. |
| xSTAMP | .896 | +.055 (+.014, +.106), better |

**Verdict: not supported.** On FMoW, region shift barely reorders the learners: ID accuracy already reaches ρ .957, and every
battery variant ties with it.

**Summary of all fresh-data tests** (each score frozen before the test data existed):

| test | frozen score | Δρ vs ID, 95% CI |
|---|---|---|
| OfficeHome | PSE-4c | **+.029, significant** |
| mini-DomainNet | PSE-4c | −.005, n.s. |
| TerraIncognita | PSE-4c | −.029, n.s. |
| Camelyon17 | SBA-3 | +.018, n.s. |
| FMoW | CSB-2 | −.006, n.s. |

One of five tests is significant, and no test is significantly negative. Source-only accuracy under synthetic shifts (the
battery) matches ID accuracy and sometimes adds to it. The added signal shows mainly on style-shift benchmarks where ID ρ is
moderate (PACS, OfficeHome). It does not reliably transfer to new kinds of shift.

The honest conclusion is that, for ranking learners by OOD accuracy, **ID validation accuracy is a strong baseline that none of
our source-only designs beats in general**. Circuit-alignment scores (Phase 1) did worse than ID accuracy.

## 10. Phase 5: CSB-2 on a low-ID-ρ fresh test set (iWildCam-WILDS)

**Question.** Does the shift battery help when ID accuracy ranks learners poorly? On seen data the answer looked like yes: on
the 8 seen targets with ρ(ID) < .80, CSB-2 added +.105 on average. The pre-registered selection rule therefore chose CSB-2
again.

**Test set.** iWildCam-WILDS, streamed. Domains are 4 camera locations chosen by image counts only, with 7 shared species and
160 learners. The test set landed in the intended regime: ρ(ID) is .34–.78 per camera, mean .648.

**Result (run once).**

| score | mean ρ |
|---|---|
| CSB-2 | .660 |
| ID accuracy | .648 |

Δ = +.011, 95% CI (−.020, +.046), so the result is **not supported**. On the hardest camera (C54, ID ρ .34) CSB-2 reached .41,
but the gain is within noise over 40 learners. No source-only score significantly beat ID accuracy. The best was SBA-3 at .672,
also n.s.

**All six fresh-data tests.** Each score was frozen before its test data existed.

| test | frozen score | ID ρ | Δρ vs ID, 95% CI |
|---|---|---|---|
| OfficeHome | PSE-4c | .93 | **+.029, significant** |
| mini-DomainNet | PSE-4c | .97 | −.005, n.s. |
| TerraIncognita | PSE-4c | .76 | −.029, n.s. |
| Camelyon17 | SBA-3 | .59 | +.018, n.s. |
| FMoW | CSB-2 | .96 | −.006, n.s. |
| iWildCam | CSB-2 | .65 | +.011, n.s. |

**Conclusion.**
- On the five tests run with a battery score or later, the point estimate is positive in 3 of 5.
- None of those five is significant, and no test is significantly negative.
- The large gains seen during development (PACS +.08, hard seen targets +.10) shrink to about +.01–.03 on fresh data.
  Selection on seen data overstated them, even with pre-registered rules.

The defensible claims are:
1. Circuit-alignment scores (CAS/CTA) do not predict OOD accuracy better than ID accuracy (Phase 1).
2. Accuracy under generic synthetic shifts of the source data is a source-only predictor about as good as ID accuracy, across
   seven benchmarks and many shift types. It never significantly worse, and it is significantly better on one fresh test.
3. **Beating ID validation accuracy at ranking learners by OOD accuracy is hard. No method tried here does it reliably.**
   This is consistent with "accuracy on the line" findings.

## 11. Phase 6 — reliability-gated leave-one-source-out retraining (GL2): first significant fresh-data win in a hard setting

**Design.** Inspired by DomainBed's leave-one-domain-out validation (Gulrajani & Lopez-Paz, 2021), used here not to select
hyper-parameters but to *predict the OOD rank* of each learner. For target T, every recipe (arch × objective) is retrained on
T's sources minus one source s and tested on s: accuracy under a *real* domain shift, built from source data only. The same
folds give source-only reliability estimates of ID accuracy (rID) and of LOSO accuracy (rL); the score weights
z(ID) and z(LOSO) by w = rID/(rID+rL). Parameter-free; target data never used. Cost: K−1 extra trainings per learner.

**Development (seen data).** LOSO alone: iWildCam +.063 (n.s.), Terra −.146 (reversed). GL2: iWildCam +.096 (sig), Terra −.012
(n.s.). Chosen among 4 variants on these 2 datasets (risk acknowledged in the registration).

**Fresh test (pre-registered, 4 iWildCam cameras disjoint from all seen ones, single guarded run):**

| Target | ρ ID | ρ CSB-2 | ρ GL2 |
|---|---|---|---|
| C230 | .543 | .637 | .701 |
| C255 | .776 | .699 | .820 |
| C296 | .476 | .595 | .594 |
| C307 | .505 | .562 | .692 |
| **mean** | **.575** | .623 | **.702** |

Primary Δρ(GL2 − ID) = **+0.126, 95% CI (+0.062, +0.194), supported**; vs CSB-2 +0.078 (+0.011, +0.145), supported.

**Defensible claim.** Under real camera shift where ID accuracy ranks learners poorly (ρ ≈ .5–.6), reliability-gated LOSO
retraining improves source-only OOD rank prediction substantially and significantly over ID validation accuracy and over the
best earlier proxy (CSB-2). **Limits:** one fresh dataset family (camera traps); on Terra (dev) no gain; requires (K−1)× extra
training; when ID is already near-perfect (ρ > .9) the method cannot add and slightly costs (Terra L100/L43).

## 12. Phase 7: external validity of GL2 (registered 24 Nov; completed 29 Nov 2026)
Frozen GL2 on 5 datasets not used in its design (seed 0, 40 recipes per target):
PACS +.027 (n.s.), Camelyon17 **−.057 (significantly worse)**, OfficeHome **+.041**, DomainNet +.004 (n.s.), FMoW **+.014**.
**Pooled random-effects over the 5 external datasets: +.005, 95% CI (−.016, +.027): the registered general claim is NOT supported.**
Seed-1 replication of the fresh test: +.112 (4/4). GL2 beats target-aware ATC/DoC on OfficeHome. Exploratory (post hoc)
gate "GL2 if w ≤ .5 else ID" is never worse than ID on any dataset. Details: PREREGISTRATION.md (Phase 7), REVIEW.md (passes 2–4),
MANUSCRIPT.md v2.

## 13. Phase 8: TriRank, a target-aware ensemble rank (registered 30 Nov; completed 1 Dec 2026)
Setting widened (user decision): labelled sources **plus unlabelled target images** (the setting of ATC/DoC/agreement).
TriRank = zr(GL2) + zr(DoC) + zr(agr_top), where agr_top is agreement with the leave-one-out majority vote of the top 25% of
the pool by zr(GL2) + zr(DoC); no fitted parameters. Designed on the 8 seen datasets (16 candidates, fully disclosed),
frozen (tools/eval_p8.py sha256 66f67c7f…), then run once on two fresh datasets built after registration.

| Fresh dataset | ρ ID | ρ GL2 | ρ DoC | ρ ATC | ρ agr | **ρ TriRank** | TriRank − ID | TriRank − DoC |
|---|---|---|---|---|---|---|---|---|
| iwildcam3 (4 new cameras) | .660 | .706 | .712 | .487 | .421 | **.794** | **+.135** (+.065, +.224) | **+.082** (+.044, +.134) |
| domainnet2 (infograph, quickdraw) | .902 | .922 | .718 | .692 | .417 | **.927** | +.024 (−.048, +.110) n.s. | **+.208** (+.102, +.351) |

Cluster-bootstrap 95% CIs. Holm over the 4 primary tests: **3/4 rejected** (H8.2 on both, H8.1 on iwildcam3). TriRank also
beats ATC, agreement and average confidence significantly on both datasets, and is never below any baseline in a pooled sense.
**Defensible claim:** in the unlabelled-target setting, combining source-side LOSO evidence with target-side confidence and
elite-pool agreement gives a significantly better OOD ranker than every single estimator; it is robust where each component
fails (DoC/agreement on quickdraw, GL2 on Camelyon in dev). **Limits:** no significant gain over ID when ID is already near
ceiling (DomainNet2 ρ .90); vs GL2 the gain is significant on iwildcam3 only; 2 fresh datasets, seed 0.

## 14. Phase 11: second registered test on unrelated domain families (registered 2 Dec 23:55 IST; completed 3 Dec 2026)
Pre-registration `prereg/phase11.md` and the hashes of every script were time-stamped with OpenTimestamps before either
dataset was built (calendars 2 Dec 23:55:43 IST; Bitcoin block 978536, 3 Dec 04:47 IST; first prediction 3 Dec 07:53).
Datasets: VLCS (Caltech101, LabelMe, SUN09, VOC2007; 10,725 of 10,729 images, 4 truncated skipped) and NICO++ (dim, grass,
outdoor, water; 4,000 each), streamed from Hugging Face. 160 base learners + 480 fold models per dataset. NICO++ training
was resumed once after the shared timm cache was deleted (weights re-fetched; repositories unchanged since 2025).
Result (`results/p11_conf.txt`, hash check OK), joint over 8 targets, B = 10000, Holm over 3:
- P1 TriRank − ID **+0.042** (CI +0.004, +0.087), Holm p = .027, 6/8 targets — SUPPORTED
- P2 TriRank − DoC **+0.110** (CI +0.071, +0.155), Holm p = .0003, 8/8 — SUPPORTED
- P3 TriRank-0 − ID **+0.042** (CI +0.010, +0.081), Holm p = .018, 6/8 — SUPPORTED
Per dataset: VLCS ID .667, TriRank .725 (+.058 n.s.); NICO++ ID .954, TriRank .980 (+.026 sig). Secondary: TriRank − GL2
+.035 (p .055, n.s.); vs ATC/AC/agreement p .0001. All 14 fresh targets: TriRank − ID +.066 (p .0001, 12/14), − DoC +.116 (14/14).

Post hoc round 12 (4 Dec, explore/review12.py, results/review12.txt): re-streamed data identical to the registered run (100% of
predictions); TriRank-0 VLCS .732 / NICO++ .973; RE TriRank − ID over 12 datasets +.069 (CI +.036, +.103; PI −.046, +.184);
TriRank beats all 13 further estimators over the 8 new targets (p ≤ .006); on the new families agreement and the elite vote matter,
LB and DoC as summands do not (n.s.).

Post hoc round 13 (4 Dec, explore/review13.py, results/review13.txt): within one backbone (4 objectives) TriRank − ID on the 14
fresh targets +.030 (n.s.), within one objective (10 backbones) +.066 (n.s.), backbone-cluster bootstrap; on design datasets +.042 / +.100
(the latter sig.); vs DoC significant in both. The significant fresh gain over ID is for ranking a mixed pool.

## Acknowledgment
The authors gratefully acknowledge the High Performance Computing (HPC) facility provided by Dr. B. R. Ambedkar
National Institute of Technology Jalandhar (NIT Jalandhar) for supporting the computational requirements of this
research work.
