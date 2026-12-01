# Pre-registered evaluation plan (written 2026-11-17, before any extended-pool / OfficeHome results)

Dev results so far: PACS original pool only (4 archs x 4 objectives x 3 regs = 48 learners per target, 192 total).
Mean Spearman rho with OOD accuracy (source-only scores):
  CTA class-union 0.551 | CTA-min 0.548 | CKA 0.528 | CTA-F(tau=.9) 0.512 | ID acc 0.394 | faithful ACE-CAS (Jaccard) 0.011
  DoC (uses unlabeled target) 0.483

Rule fixed now:
1. Primary proposed score  = CTA (class-union circuits, `cta_u`), the only family positive on all 4 PACS targets.
   Secondary = CTA-min (`cta_min_u`). CTA-F tau=.9 is reported as an ablation (fails on sketch: -0.166).
2. No hyperparameter of CTA (rho grid, mean-ablation, union rule) changes after this point.
3. Confirmation sets, evaluated once with the score above:
   a. PACS extended pool (10 archs, 96 learners/target), all learners pooled.
   b. OfficeHome (10 archs, 4 targets), held-out; analyze --K 60 for ACE-CAS only.
4. Report mean rho, Kendall tau, within-arch rho, partial rho given ID acc, and bootstrap CIs; all baselines.

## Confirmation 3a result — PACS extended pool (10 archs, 384 learners), recorded 2026-11-17 11:40
Mean Spearman rho (art / cartoon / photo / sketch):
  CKA 0.696 (0.84/0.87/0.75/0.32) | CTA-F tau=.9 0.669 | ID acc x DSI 0.659 | ID acc 0.651 (0.72/0.72/0.75/0.41)
  **CTA class-union (pre-registered primary) 0.621** (0.72/0.58/0.71/0.48) | CTA-min 0.606 | DoC (target) 0.621
  ACE-RW 0.604 | faithful ACE-CAS Jaccard -0.232
Verdict: the pre-registered primary did NOT beat ID accuracy or CKA on mean rho. It has the best worst-target
rho among source-only scores (0.477 on sketch vs CKA 0.319, ID acc 0.414), but that is not a pre-registered criterion.
OfficeHome (3b) will still be evaluated with cta_u as registered; no OfficeHome metrics have been inspected yet.

## Addendum 2 — fixed 2026-11-17 ~12:40, before ANY OfficeHome metric has been inspected
A. Meta-predictor (combo.py): ridge (lambda=1) on within-target ranks, fit on ALL PACS targets, applied
   frozen to OfficeHome (`python combo.py transfer pacs officehome`). PACS LOTO dev results:
   ID only 0.651 | ID+CKA 0.700 | all non-circuit 0.713 | ID+circuit(I,DSI,CTA,size) 0.697 (best worst-target 0.427)
   | ID+CKA+circuit 0.706 | all+circuit 0.708. Circuit features gave no LOTO gain on PACS.
B. New source-only probe: synthetic style shifts of SOURCE val images (no target data), a fixed generic set
   (Geirhos-style texture/colour removal): gray, inverted Sobel edge map, posterize(4 levels)+blur, chroma inversion.
   Caveat: designed after seeing that sketch is the hard PACS target, so PACS is not a fair test of it;
   OfficeHome (no sketch domain) is.
   Scores (analyze3.py):
     probe_acc  = mean_{source d, probe p} acc(model, p(X_d))                       [non-circuit control]
     **CTA-P**  = mean_{d,p} acc(model restricted to clean tau=.9-faithful circuit of d, p(X_d)),
                  non-circuit channels mean-ablated with clean-domain means          [primary, circuit]
     ctap_rel   = mean_{d,p} CTA-P_{d,p} / clean acc_d
   Primary claim tested on OfficeHome: CTA-P mean rho > ID acc AND > probe_acc AND > CKA.

## Interim 3b result (OfficeHome Art + Clipart, 160 learners) and Addendum 3 — 2026-11-17 19:00
Pre-registered primary CTA (cta_u): 0.401 -> FAILS (ID acc 0.905). CTA-min 0.546. CTA-F 0.886. CKA 0.785.
Faithful ACE-CAS Jaccard -0.342. DoC 0.869, ATC 0.845 (both use unlabeled target).
Exploratory (not pre-registered as primary, but defined before OfficeHome was seen):
  ID acc x DSI = 0.930 (Art .911, Clipart .948), partial rho given ID acc 0.563 (highest of all scores).
  Frozen PACS-fit meta-predictor: ID+CKA+circuit(I,DSI) 0.924 > ID only 0.905 > ID+CKA 0.885.
Addendum 3 (fixed BEFORE Product / Real_World learners exist — they are not trained yet):
  Confirmation test on OfficeHome Product + Real World only:
   H1: ID acc x DSI (`dsi_acc`) mean rho > ID acc mean rho, and > CKA, on those two targets.
   H2: frozen PACS-fit "ID+CKA+circuit (I, DSI)" > frozen "ID+CKA (non-circuit)" and > "ID only".
   H3 (from Addendum 2): CTA-P > ID acc, probe_acc and CKA (all four OfficeHome targets).
  Also report the partial rho given ID acc and a paired bootstrap over learners for dsi_acc vs id_val_acc.

## PACS style-probe result (dev; NOT a fair test — probes designed after seeing sketch) — 2026-11-17 19:20
Mean rho: style-probe accuracy (non-circuit control) 0.739 (art .71 / cartoon .76 / photo .76 / sketch .73)
          CTA-P (circuit-restricted) 0.705 (.68/.69/.68/.77) | CTA-P relative 0.361 | ID acc 0.651 | CKA 0.696
Per probe (probe_acc / ctap): gray .663/.652, edge .747/.673, poster .698/.626, chroma .692/.653.
LOTO: ID+probe_acc 0.720 (worst target .643) | ID+CTA-P 0.643 | all non-circuit+probe_acc 0.731.
Reading: synthetic style shifts fix the sketch failure, but restricting the model to its circuit does NOT add
information beyond plain probe accuracy on PACS. H3 is evaluated unchanged on OfficeHome.

## Confirmation (Addendum 3) — interim on Product only (80 learners), 2026-11-18 01:25
rho: ID acc 0.970 | ID x DSI 0.964 (partial .548) | CTA-F .966 | CKA .800 | DSI .796 | CTA .622 | ACE-RW .836
     | ACE-CAS Jaccard -.255 | ATC .972, DoC .984 (use unlabeled target).
H1 on Product: NOT supported. Paired bootstrap rho(ID x DSI) - rho(ID) = -0.007, 95% CI (-0.030, 0.016).
H2 on Product: ID+CKA+circuit 0.944 > ID+CKA 0.901 but < ID only 0.970 -> NOT supported.
Note: ID acc is near ceiling on Product (0.970), leaving little headroom. Real World pending.

## H3 interim — OfficeHome Art/Clipart/Product (240 learners), 2026-11-18 01:58
CTA-P 0.901 < ID acc 0.927 and < style-probe accuracy 0.940 -> H3 NOT supported (Real World pending).
Style-probe accuracy (pre-registered non-circuit control) 0.940 (Art .927 / Clipart .944 / Product .950),
within-arch 0.862 (highest of all scores), partial 0.413; beats ID acc on both datasets (PACS .739 vs .651)
and beats ATC (.887) / DoC (.907) which use unlabeled target data. ID x DSI 0.941 (partial .558).

## Final OfficeHome evaluation — INTERIM, 307/320 learners, 2026-11-18 16:55
Status: the HPC job redoing the last 13 Real World analyses was deleted by root (PBS trace: "Job to be deleted at
request of root@master", 16:18) and the resubmission was killed after 2 min (Exit 265). Not resubmitted pending admin
clarification. Missing (Real World, first analysis pass only; their metrics2/metrics3 exist): vit_base__erm__none vit_base__irm__dropout vit_base__irm__none vit_clip__coral__dropout vit_clip__coral__none vit_clip__dann__dropout vit_clip__erm__dropout vit_clip__erm__none vit_clip__irm__none vit_small__coral__none vit_small__dann__none vit_small__erm__none vit_small__irm__none 
These are all ViTs; the missing set is not random, so Real World numbers may shift slightly. Raw output:
results/final_eval_interim_307.txt, results/combo_transfer_interim_307.txt. Paired bootstrap, 2000 resamples.

- H1 (Product + Real World): rho(ID x DSI) - rho(ID) = +0.001, 95% CI (-0.019, +0.022); vs CKA +0.182 (+0.122, +0.265).
  -> NOT SUPPORTED (does not beat ID accuracy).
- H2 (frozen PACS-fit, Product + Real World means): ID+CKA+circuit 0.928 > ID+CKA 0.889 but < ID only 0.958.
  -> NOT SUPPORTED. (4-target means: 0.926 / 0.887 / 0.931.)
- H3 (all four): rho(CTA-P) - rho(ID) = -0.024 (-0.048, -0.003); - rho(probe_acc) = -0.032 (-0.054, -0.016);
  - rho(CKA) = +0.126 (+0.077, +0.181). -> NOT SUPPORTED (significantly worse than ID accuracy and than its control).
- Exploratory: style-probe accuracy vs ID +0.008 (-0.005, +0.023) n.s.; vs ATC +0.040 (+0.011, +0.073);
  vs DoC +0.018 (-0.006, +0.042) n.s.; best within-architecture rho of all scores (0.882 vs ID 0.843).
  Frozen "ID+probe_acc" meta-predictor: mean 0.936, min 0.932 (highest worst-target rho of any score/combination).

## FINAL OfficeHome evaluation — all 320 learners (4 targets x 80), 2026-11-18 22:55
Last 13 Real World ViT analyses completed by s4f (attribution batch 128 -> 32; per-sample quantity, results unchanged).
Raw output: results/final_eval_320.txt, results/combo_transfer_320.txt. Paired bootstrap within target, 2000 resamples.

- H1 (Product + Real World): rho(ID x DSI) - rho(ID) = -0.002, 95% CI (-0.021, +0.018); vs CKA +0.162 (+0.107, +0.232).
  -> **NOT SUPPORTED.**
- H2 (frozen PACS-fit; Product + Real World means): ID+CKA+circuit 0.932 > ID+CKA 0.899, but < ID only 0.957.
  -> **NOT SUPPORTED.** (4-target means 0.928 / 0.892 / 0.931.)
- H3 (four targets): rho(CTA-P) - rho(ID) = -0.028 (-0.051, -0.006); - rho(probe_acc) = -0.032 (-0.054, -0.016);
  - rho(CKA) = +0.114 (+0.070, +0.163). -> **NOT SUPPORTED** (significantly worse than ID accuracy and than its control).
- Reference: ACE-CAS (paper's score, faithful reimplementation) mean rho: Jaccard -0.313, weighted -0.060,
  random-walk 0.801; Soft-CAS -0.612. ID accuracy 0.931.
- Exploratory: style-probe accuracy 0.936 (vs ID +0.005, CI (-0.010, +0.021) n.s.; vs ATC +0.035 (+0.006, +0.067);
  vs DoC +0.012 n.s.); highest within-architecture rho (0.881 vs ID 0.844). ID x DSI 0.943 (vs ID +0.012 n.s.),
  highest partial rho given ID among source-only scores (0.542).
Conclusion: no pre-registered circuit hypothesis survives on the held-out dataset; source-only circuit scores do not
add significant ranking information beyond ID accuracy on this pool.

# PHASE 2 — new source-only design (written 2026-11-19 00:20, before any analyze4 result on OfficeHome/DomainNet)
Candidate scores (analyze4.py): leave-one-source-out (LOSO) linear / NCM transfer on the learner's own features,
STAMP (arXiv 2609.32672, baseline) and cross-domain STAMP, cross-source FDA amplitude-swap probes.
Protocol:
1. Development ONLY on PACS (384 learners). The final score (one formula, incl. any combination with ID accuracy)
   is frozen and written here BEFORE analyze4 is run on OfficeHome or DomainNet.
2. Test 1: OfficeHome (320 learners; analyze4 not yet run there).
3. Test 2 (fresh): mini-DomainNet (clipart, painting, real, sketch; 126 labels; HF HongyiPeng/DomainNet_FL_by_domain,
   all splits pooled, fixed 80/20 ID split). Pool: 10 archs x {ERM, IRM, CORAL, DANN} x reg none, 12 epochs
   (~1800 steps), seed 0 -> 40 learners/target. Pool fixed now, before training.
4. Success criterion (per test set): mean rho of the frozen score > mean rho of ID accuracy with the paired
   bootstrap 95% CI of the difference excluding 0; also reported vs STAMP and style-probe accuracy.

## PHASE 2 — FROZEN FORMULA (written 2026-11-19 02:50 IST, before any OfficeHome or DomainNet analyze4 output was evaluated)

State at freeze: s10 (analyze4 on OfficeHome) started 02:43 and its outputs have not been read; DomainNet learners are not yet trained.
PACS (dev, all 384 learners) was the only data used to choose.

**Selection rule (declared in the session at ~02:35, before ccka/dom_inv values were seen):** among the three candidates
PSE-4, PSE-4c, PSE-4cd, freeze the one with the highest PACS mean ρ. Result: PSE-4 .723, **PSE-4c .745**, PSE-4cd .690.

**Frozen score: PSE-4c (Proxy-Shift Ensemble + class-matched invariance).** Within each target's learner pool:
`PSE-4c = mean( z(probit ID-val acc), z(probit style-probe acc), z(probit LOSO-NCM acc), z(probit FDA β=.5 acc), z(ccka) )`,
z = within-pool standardisation, probit clipped to [1e-3, 1-1e-3]; no fitted weights. Code: `tools/eval_pse.py`, `analyze4.py`.
- ccka = class-matched cross-domain linear CKA of penultimate features: rows are random same-class image pairs from two
  source domains (≤1000 rows), mean over source-domain pairs. Unlike the Phase-1 `cka` baseline, it does not depend on file order.

PACS dev numbers: PSE-4c .745 vs ID .651 (Δ +.094, CI +.064, +.126); vs probe_acc +.005 (n.s.); vs ccka −.012 (n.s.); vs STAMP +.138.

**Primary test H_P2 (OfficeHome all 4 targets, 320 learners; repeated on mini-DomainNet, 4 targets):**
mean ρ(PSE-4c) − mean ρ(ID val acc) > 0 with paired-bootstrap 95% CI excluding 0 (B = 2000, learners resampled within target).
Reported regardless of outcome against: STAMP, xSTAMP, probe_acc, LOSO-NCM, ccka, and (OfficeHome only) index-matched cka, ATC, DoC.

**Secondary (pre-declared here, but chosen after looking at PACS; treat as weaker evidence):**
- S1: ccka alone > ID accuracy (PACS .757 — best single source-only score on dev).
- S2: mean(z(ccka), z(probit probe_acc)) > ID accuracy (PACS .783 — best of the handful of pairs examined).
No other variants will be reported as tests. dom_inv is reported descriptively only: on PACS it is negatively correlated with OOD
accuracy (−.44), i.e. more domain-separable features went with better OOD accuracy.

### PHASE 2 — OfficeHome test result (evaluated 2026-11-19 05:55 IST, once, with the frozen code; raw: results/phase2_officehome_test.txt)
- **H_P2 SUPPORTED:** PSE-4c mean ρ .960 vs ID .931, Δ +.029, 95% CI (+.010, +.052). Per target .960/.960/.966/.955 (ID .902/.908/.970/.944).
- PSE-4c also significantly beats probe_acc (+.025), STAMP (+.019), ATC (+.060) and DoC (+.037) (the last two see unlabelled target
  images); vs LOSO-NCM +.015 and xSTAMP +.017 are not significant (CIs touch 0). Exploratory vs Phase-1 ID×DSI: +.018 (CI +.005, +.035).
- S1 (ccka alone > ID): REVERSED, −.099 (CI −.156, −.053). S2 (ccka + probe > ID): not significant, +.016 (CI −.009, +.042).
- dom_inv negative again (−.51): more domain-separable penultimate features ↔ higher OOD accuracy (replicates PACS −.44).
Next: the same frozen test on mini-DomainNet (s8b, running).

### PHASE 2 — mini-DomainNet test result (evaluated 2026-11-19 17:05 IST, once, frozen code; raw: results/phase2_domainnet_test.txt)
160 learners (10 archs × 4 objectives, reg none, 12 epochs), 40 per target. Only change: eval_pse.py reads rows from
results/train (DomainNet has no Phase-1 metrics files); the scoring code is unchanged.
- **H_P2 NOT SUPPORTED:** PSE-4c mean ρ .965 vs ID .970, Δ −.005, 95% CI (−.029, +.018). Per target .964/.969/.951/.974
  (ID .983/.935/.981/.979). Ceiling regime: ID, STAMP (.971), xSTAMP (.975), probe_acc (.972) all ≈ .97.
- PSE-4c vs LOSO-NCM +.021 (CI +.005, +.045, significant); vs probe, STAMP, xSTAMP: n.s. (−.007 to −.010).
- S1 (ccka alone): REVERSED, −.196 (CI −.295, −.124). S2 (ccka + probe): REVERSED, −.041 (CI −.083, −.011).
- dom_inv ≈ 0 (−.06): the negative relation seen on PACS (−.44) and OfficeHome (−.51) did not replicate.

**Phase 2 verdict:** PSE-4c significantly beats ID accuracy on 1 of the 2 held-out test sets (OfficeHome, +.029) and ties it on
the other (DomainNet, −.005, n.s.). It never loses significantly to ID accuracy, and it is the only source-only score that is
≥ .95 on every one of the 8 test targets (worst: .951). Its gains are concentrated where ID accuracy is weak (PACS dev,
OfficeHome Art/Clipart); where accuracy-on-the-line already gives ρ ≈ .97 there is nothing left to gain.

## PHASE 2 — TEST 3: TerraIncognita (registered 2026-11-19 17:29 IST, before any TerraIncognita data was downloaded)

Motivation: OfficeHome and mini-DomainNet are in the accuracy-on-the-line regime (ID ρ ≈ .93–.97), which leaves little room.
TerraIncognita (camera-trap locations) is the standard DomainBed dataset where ID accuracy is known to predict OOD accuracy poorly.
- Data: DomainBed construction (locations 100/38/43/46 = domains L100/L38/L43/L46; 10 classes), from the LILA GCS mirror,
  resized to 256, fixed 80/20 ID split (prep_terra.py). Images whose included annotations conflict are dropped.
- Pool (fixed now, identical to mini-DomainNet): 10 architectures × {ERM, IRM, CORAL, DANN} × reg none, 12 epochs, seed 0,
  40 learners per target, 160 in total. analyze4 --probes. No code or formula change.
- **Test: frozen PSE-4c** (definition above, unchanged) vs ID accuracy, paired bootstrap B = 2000, success = CI excludes 0.
  Reported against the same baselines (probe_acc, STAMP, xSTAMP, LOSO-NCM, ccka). S1/S2 are not re-tested (both already failed).
- Learners that fail to train are reported; the test runs on all learners that have analyze4 outputs.

### PHASE 2 — TerraIncognita test result (evaluated 2026-11-20 04:12 IST, once, frozen code; raw: results/phase2_terra_test.txt)

All 160 learners trained and analysed. 19 L38 learners were lost when PBS killed the 2-worker job (s11b), and the single-worker
job s11c retrained them with the same settings.

| mean ρ (L100 / L38 / L43 / L46) | |
|---|---|
| PSE-4c | .731 (.916 / .285 / .947 / .776) |
| ID accuracy | .760 (.950 / .322 / .961 / .807) |
| STAMP | **.791** (.935 / .463 / .919 / .848) |
| xSTAMP | .752 (.896 / .488 / .864 / .760) |
| probe_acc | .561 · LOSO-NCM .560 · ccka .199 · dom_inv −.201 |

- **Primary test: PSE-4c − ID = −.029, 95% CI (−.084, +.023) → NOT SUPPORTED.**
- PSE-4c vs STAMP −.060 and vs xSTAMP −.021: both n.s.
- PSE-4c vs probe_acc +.170, vs LOSO-NCM +.171 and vs ccka +.532: all significant.
- The registration's premise was only partly true. ID accuracy is weak on L38 alone (.322). On that target the source-only
  signals that PSE-4c adds (probe .084, LOSO .176, ccka .205) are weaker still, so they pull the ensemble down.
- ccka collapses on TerraIncognita (.199, vs .757 on PACS dev). Fixed backgrounds per camera location make same-class
  cross-location CKA uninformative.

**Final Phase 2 verdict (3 held-out tests):** PSE-4c beats ID accuracy significantly on 1 of 3 test sets (OfficeHome +.029).
It ties on DomainNet (−.005) and on TerraIncognita (−.029), both n.s.
H_P2 ("a source-only ensemble significantly beats ID accuracy in general") is therefore **not supported**.
PSE-4c never loses significantly to ID accuracy, but its gain does not generalise beyond the style-shift datasets
(PACS, OfficeHome), where the style/FDA/ccka terms carry signal.

## PHASE 3 — fresh test set registered: Camelyon17-WILDS (2026-11-20 08:52 IST, before any Camelyon data was downloaded)

All four Phase 2 datasets (PACS, OfficeHome, mini-DomainNet, TerraIncognita) have now been looked at, so any new score designed
from them is only development. The fresh held-out test is **Camelyon17-WILDS**: 5 hospitals = 5 domains (H0–H4), binary tumour
patches, a staining/scanner shift. VLCS was the first choice, but its only distribution (DomainBed Google Drive) refuses
automated download.
- Data: HF parquet mirror wltjr1007/Camelyon17-WILDS, all splits pooled, ≤3000 patches per class per hospital (RandomState(0)),
  resized to 256, fixed 80/20 ID split (prep_camelyon.py).
- Pool (same design as mini-DomainNet/TerraIncognita): 10 architectures × {ERM, IRM, CORAL, DANN} × reg none, 12 epochs, seed 0,
  40 learners per target. All 5 hospitals are targets (200 learners). analyze4 --probes, no code change.
- The Phase 3 score will be frozen in this file, with a timestamp, **before** any Camelyon analyze4 output is evaluated. It is then
  run once against ID accuracy (primary test: paired bootstrap B = 2000, CI excludes 0), PSE-4c, STAMP and xSTAMP.

### PHASE 3 — new signal and selection rule (written 2026-11-20 08:56 IST, before any shift-battery number was seen)

Re-weighting the existing scores on the 4 seen datasets tops out at mean ρ ≈ .86 (ID .83); x1_meta5 shows the same targets
failing for every ensemble. So Phase 3 adds a new source-only signal: **analyze5 shift battery**. It measures accuracy on
≤500 source-val images per source domain under 8 generic perturbations that do not overlap the style or FDA probes: hue
rotation, desaturation, low contrast, darkening (night), blur, noise, 4×4 patch shuffle, centre zoom. Summaries: bat = mean
probit accuracy; bat_min; bat_rel.
- **Selection rule (explore/meta6.py):** label-free combiners only (z-mean, agreement weighting) over terms from {ID, STAMP,
  xSTAMP, style-probe, LOSO-NCM, FDA .5/.05, ccka, battery terms}, ≤5 terms. Maximise the mean over the 4 seen datasets of
  mean per-target ρ, subject to ρ ≥ ID − .01 on every seen dataset. Among candidates within .005 of the best, take the
  fewest terms. The selected formula is frozen here and then applied once to Camelyon17.

## PHASE 3 — FROZEN FORMULA (written 2026-11-20 11:26 IST; no Camelyon analyze4/analyze5 output exists yet: 0 learners analysed)

Applying the pre-registered rule (explore/meta6.py → results/x2_meta6.txt): the best mean ρ was .866 (5 terms). The fewest-term
candidate within .005 of it is:

**SBA-3 (shift-battery agreement).** Terms: fda_b05, bat, bat_lowcon. Within each target's learner pool:
- t = probit(acc) for fda_b05 and bat_lowcon (clipped to [1e-3, 1−1e-3]); t = bat (already a mean probit).
- w_k = max(0, mean Spearman correlation of term k with the other two terms across the pool).
- score = Σ_k w_k · z(t_k).
No target data, no fitted weights. Code: tools/eval_p3.py (sha256 prefix be375d8cc0f24814); battery: analyze5.py
(88cfa5283de1d8ba; only chunking added since the seen-data run, not the perturbations).

Development (seen) mean ρ: PACS .715, OfficeHome .974, DomainNet .980, TerraIncognita .779 → .862, vs ID .828 and PSE-4c .850.

**Primary test (Camelyon17, run once): ρ(SBA-3) − ρ(ID accuracy) > 0.** Paired bootstrap B = 2000, learners resampled within
target; success = 95% CI excludes 0. Secondary (reported, not a gate): SBA-3 vs PSE-4c, vs STAMP, vs xSTAMP, vs battery mean
alone. Learners that fail are reported; the test runs on all learners that have analyze4 and analyze5 outputs.

## PHASE 3 — RESULT (Camelyon17-WILDS, run once on 2026-11-21 at 06:13 IST; s15b, guarded)

The file hashes match the freeze: eval_p3.py be375d8cc0f24814…, analyze5.py 88cfa5283de1d8ba…. 200/200 learners (40 per
hospital), all with analyze4 and analyze5 outputs; no failures. Raw output: results/phase3_camelyon_test.txt.

| score | mean ρ | H0 | H1 | H2 | H3 | H4 |
|---|---|---|---|---|---|---|
| SBA-3 (frozen) | .606 | .750 | .880 | .798 | .514 | .086 |
| ID val accuracy | .588 | .766 | .912 | .845 | .504 | −.090 |
| PSE-4c | .547 | .570 | .720 | .676 | .472 | .298 |
| STAMP / xSTAMP | .542 / .543 | | | | | |
| battery mean `bat` | .639 | .789 | .919 | .816 | .574 | .097 |

**Primary test: ρ(SBA-3) − ρ(ID) = +.018, 95% CI (−.033, +.066) → NOT SUPPORTED.**
Secondary: vs PSE-4c +.058 (−.031, +.148), n.s.; vs STAMP +.064 (−.007, +.143), n.s.; vs xSTAMP +.063 (−.008, +.140), n.s.;
vs `bat` −.033 (−.067, −.004), REVERSED (the frozen combination does worse than one of its own terms, because fda_b05 is weak
here, at ρ .235).
The higher mean ρ of `bat` alone is a post-hoc observation and is not a confirmed result.

## PHASE 4 — fresh test set and selection rule (registered 2026-11-21 09:37 IST, before any download and before the selection script was run)

**Fresh test set: FMoW-WILDS v1.1** (satellite images, 62 land-use classes; HF mirror pangwei/wilds-fmow).
- The archive is streamed and never stored.
- Domains are WILDS regions: Africa, Americas, Asia, Europe. Oceania (the smallest) and 'Other' are excluded; seq rows are
  dropped.
- Each region is subsampled to ≤6000 images with RandomState(0), resized to 256, with the fixed 80/20 ID split. Code: prep_fmow.py.
- Learner pool: the same as Camelyon. That is 10 architectures × {ERM, IRM, CORAL, DANN} × reg none × 12 epochs, giving 40 per
  target and 160 in total.
- No result on FMoW has been seen by anyone in this project.

**Development data: all five seen datasets** (PACS, OfficeHome, mini-DomainNet, TerraIncognita, Camelyon17).

**Selection rule (explore/meta7.py; fixed now).** Lesson from Phase 3: the 3-term SBA-3 lost to its own battery term on fresh
data. So the candidate family is restricted to the shift battery:
- Single terms: bat, bat_min, bat_rel, and bat_<p> for the 8 perturbations.
- Two-term zmean or agree combinations from {id_val_acc} ∪ the battery terms.

Criterion: maximise the **worst-dataset gain** min_d [mean ρ_d(candidate) − mean ρ_d(ID)]. Ties within .005: fewest terms, then
the higher mean gain. The selected score is then frozen in tools/eval_p4.py (hash recorded here) before FMoW training starts.

**Primary test (FMoW, run once): ρ(selected) − ρ(ID accuracy) > 0**, paired bootstrap B = 2000, 95% CI excludes 0.
Secondary (reported, not a gate): vs SBA-3, PSE-4c, STAMP, xSTAMP. The evaluation refuses to run unless 160/160 learners are
trained and have analyze4 and analyze5 outputs.

## PHASE 4 — FROZEN FORMULA (2026-11-21 09:42 IST; before any FMoW image was decoded or model trained)

The rule applied in explore/meta7.py (sha256 fbdbf396…; output results/x5_meta7.txt):
- The best worst-dataset gain was +.007 (zmean id_val_acc + bat).
- Every candidate within .005 of it has 2 terms. The higher mean gain then selects
  **CSB-2 = mean( z(probit bat_hue), z(probit bat_lowcon) )** within each target pool (worst gain +.005, mean gain +.028).

Code: tools/eval_p4.py, sha256 **5197949e036cf36075d09c8507112ee795182b763e0b051234d98fe12fd9db2d**. Battery: analyze5.py 88cfa5283de1d8ba
(unchanged). It reproduces the selection exactly (results/phase4_dev_seen.txt). Seen mean ρ vs ID:

| | PACS | OfficeHome | DomainNet | Terra | Camelyon |
|---|---|---|---|---|---|
| CSB-2 | .732 | .956 | .974 | .765 | .612 |
| ID | .651 | .931 | .970 | .760 | .588 |
| Δ, 95% CI | +.081 (+.050, +.116) | +.025 (+.015, +.038) | +.005 (−.011, +.023) | +.005 (−.019, +.028) | +.024 (−.070, +.121) |

**Primary test (FMoW, once): ρ(CSB-2) − ρ(ID) > 0, CI excludes 0.** Secondary: vs SBA-3, PSE-4c, STAMP, xSTAMP, bat.
Run: `BASE=results/train python tools/eval_p4.py fmow 4 40`. It refuses unless 4 targets × 40 learners are complete.

## PHASE 4 — RESULT (FMoW-WILDS, run once on 2026-11-21 at 23:05 IST; s18, guarded)

The hashes match the freeze: eval_p4.py 5197949e…, eval_p3.py be375d8c…, analyze5.py 88cfa528…. 160/160 learners (40 per
region), no failures. Raw output: results/phase4_fmow_test.txt.

| score | mean ρ | Africa | Americas | Asia | Europe |
|---|---|---|---|---|---|
| CSB-2 (frozen) | .951 | .968 | .962 | .965 | .908 |
| ID val accuracy | .957 | .965 | .947 | .965 | .950 |
| SBA-3 | .965 | .963 | .968 | .977 | .952 |
| PSE-4c | .934 | | | | |
| STAMP | .920 | | | | |

**Primary test: ρ(CSB-2) − ρ(ID) = −.006, 95% CI (−.035, +.019) → NOT SUPPORTED.**
Secondary comparisons:

| comparison | Δ, 95% CI | verdict |
|---|---|---|
| vs SBA-3 | −.014 (−.040, +.003) | n.s. |
| vs PSE-4c | +.017 (−.010, +.048) | n.s. |
| vs STAMP | +.031 (−.006, +.075) | n.s. |
| vs xSTAMP | +.055 (+.014, +.106) | better |
| vs bat | −.004 | n.s. |

On FMoW, ID accuracy is already at ρ .957, so a source-only score has little room to improve on it.

## PHASE 5 — low-ID-ρ fresh test set and selection rule (registered 2026-11-22 11:13 IST, before any download or selection run)

**Rationale.** Across five fresh tests, the battery added over ID accuracy only where ID ρ was moderate. FMoW (ID ρ .957) left
no room. This phase tests the narrower claim that matters in practice: **when ID accuracy ranks learners poorly, a
source-only shift-battery score ranks them better.**

**Fresh test set: iWildCam-WILDS v2.0** (camera traps; HF mirror pangwei/wilds-iwildcam). The archive is streamed and never
stored. No result on iWildCam has been seen in this project.

Domains are single camera locations, chosen by image counts only (prep_iwildcam.py):
1. Take the 12 locations with the most images.
2. Take the 4-subset that maximises the smallest per-location image count (capped at 6000) over the classes that have ≥60
   images at all 4 locations. This needs ≥8 such classes; fall back to 6, then 5.
3. Subsample each location to ≤6000 images with RandomState(0), resize to 256, and use the fixed 80/20 ID split.

Learner pool: the same 10 architectures × {ERM, IRM, CORAL, DANN} × 12 epochs, 40 per target, 160 in total.

**Development data:** the six seen datasets (PACS, OfficeHome, mini-DomainNet, TerraIncognita, Camelyon17, FMoW).

**Selection rule (explore/meta8.py; fixed now).**
- HARD targets are the seen targets with ρ(ID) < .80.
- The candidate family is the same as Phase 4: single battery terms, plus two-term zmean or agree combinations from
  {id_val_acc} ∪ the battery terms.
- Criterion: maximise the mean over HARD targets of ρ(cand) − ρ(ID), subject to mean ρ ≥ ID − .02 on every seen dataset.
- Ties within .005: fewest terms, then the higher overall mean gain.
- The winner is frozen in tools/eval_p5.py, with its hash recorded here, before iWildCam training starts.

**Primary test (iWildCam, run once): ρ(selected) − ρ(ID) > 0**, paired bootstrap B = 2000, 95% CI excludes 0, over all 4
targets.

**Secondary tests** (reported, not a gate):
- The same comparison restricted to iWildCam targets with ρ(ID) < .80.
- Comparisons vs CSB-2, SBA-3, PSE-4c, STAMP and xSTAMP.

If iWildCam turns out to have ID ρ ≥ .80 on every target, that is reported. The primary test still stands as registered.

## PHASE 5 — FROZEN (2026-11-22 11:16 IST; before any iWildCam image was decoded or model trained)

Applying the rule in explore/meta8.py (sha256 e4d48f70…; results/x7_meta8.txt):
- There were 8 HARD seen targets (ρ(ID) < .80): PACS art/cartoon/photo/sketch, Terra L38, Camelyon H0/H3/H4.
- The best admissible candidate is **CSB-2 again** (zmean of probit bat_hue and probit bat_lowcon). Its hard-target gain is
  +.105, and its overall mean gain is +.022.
- Two candidates scored higher on the hard targets but failed the every-dataset constraint: hue+shuffle (FMoW .783) and
  hue+noise (Terra .693).

The score code is unchanged: tools/eval_p4.py (5197949e036cf360…). Wrapper: tools/eval_p5.py, sha256 **254148f7ad32955d4380bb542e3a9b3984a845401e0e99dbd69f658659ccdcb0**. It was checked on Camelyon
(results/phase5_dev_seen.txt), including the refusal on an incomplete pool.
Run: `BASE=results/train python tools/eval_p5.py iwildcam 4 40`.

## PHASE 5 — RESULT (iWildCam-WILDS, run once on 2026-11-22 at 15:45 IST; s21, guarded)

The hashes match the freeze: eval_p5.py 254148f7…, eval_p4.py 5197949e…, analyze5.py 88cfa528…. 160/160 learners (40 per
camera: C120, C2, C26, C54), no failures. Raw output: results/phase5_iwildcam_test.txt.

The test set is in the intended regime: ρ(ID) is .766 / .714 / .776 / .338, mean .648. All four targets are HARD (< .80).

| score | mean ρ | C120 | C2 | C26 | C54 |
|---|---|---|---|---|---|
| CSB-2 (frozen) | .660 | .747 | .716 | .771 | .406 |
| ID val accuracy | .648 | .766 | .714 | .776 | .338 |
| SBA-3 | .672 | .771 | .790 | .711 | .416 |
| STAMP / xSTAMP | .626 / .643 | | | | |
| PSE-4c | .512 | | | | |

**Primary test: ρ(CSB-2) − ρ(ID) = +.011, 95% CI (−.020, +.046) → NOT SUPPORTED.**
**Secondary (hard targets): these are all 4 targets, so the result is identical: +.011, n.s.**

Other comparisons: vs SBA-3 −.012 (n.s.); vs STAMP +.033 (n.s.); vs xSTAMP +.017 (n.s.); vs PSE-4c +.148 (better).

## PHASE 6 — development log (opened 2026-11-22 21:29 IST; SEEN data only, nothing frozen yet)

- explore/meta9.py: a cross-benchmark meta-learned ridge ranker over ~31 source-only features, validated leave-one-dataset-out
  with inner-LODO tuning. Mean gain over ID was +.017, significant on 3/7 held-out datasets (PACS, OfficeHome, Camelyon), with
  0 reversed. Gradient boosting did worse (Terra reversed).
- New signal under development: **leave-one-source-out RETRAINING accuracy** (DomainBed LODO validation, used as an OOD-rank
  predictor). For target T, each recipe is retrained on T's sources minus one and scored on the held-out source. The target is
  never touched. This is being computed on seen iWildCam and Terra (job s22_loso_dev).
- Any design from Phase 6 is frozen and registered here before it touches a new fresh dataset.

### Phase 6 dev log — 2026-11-23 08:47 IST (seen data; nothing frozen)
- explore/meta10.py (sha 48856431…) on seen iWildCam: LOSO-retrain alone ρ .711 vs ID .648 (+.063 n.s.);
  candidate RLID = z(LOSO) + z(probit ID) ρ .741, Δ vs ID **+.092 CI (+.030,+.158)**; vs CSB-2 +.081 CI (+.016,+.147).
- Candidate frozen script drafted: tools/eval_p6.py (NOT frozen; hash recorded only after the Terra confirmation, x11).
- Candidate fresh set drafted: prep_iwildcam2.py = same counts-only rule with seen locations 120/2/26/54 excluded.
  No fresh data downloaded.

## PHASE 6 — REGISTRATION (2026-11-23 16:01 IST, before any fresh data is downloaded)
**Dev evidence (seen data, explore/meta10.py, meta11.py; x10–x13):** LOSO-retrain alone helps iWildCam (+.063 n.s.) but is
REVERSED on Terra (−.146). Reliability weighting (GL2) fixes the Terra harm: iWildCam +.096 CI (+.033,+.161) significant;
Terra −.012 CI (−.056,+.035) n.s. Four variants were tried (rlid, gl, gl2, gate); GL2 was chosen as best on both seen sets
(selection on 2 datasets: a known risk, reported).

**FROZEN SCORE:** GL2, tools/eval_p6.py, sha256 `6e9c85458aa47b3e91b8b44c2007e6cc3f2656fff6056e1f7a84a0823249eed4` (definition in the file docstring; parameter-free).

**FRESH TEST SET:** iWildCam, DISJOINT cameras: prep_iwildcam2.py, sha256 `cf221a359b456ccb30591e75a7ba049377808d55ce68c699f91a9bffc63bf072` = the Phase 5 counts-only rule with seen
locations 120/2/26/54 excluded before the top-12 list is formed. Dataset name `iwildcam2`. Same 40-learner pool
(10 archs × erm/irm/coral/dann, 12 epochs), same battery (analyze4/5), LOSO retraining of every recipe for every target (480 runs).

**PRIMARY TEST:** BASE=results/train python tools/eval_p6.py iwildcam2 4 40 → rho(gl2) − rho(id_val_acc), paired bootstrap,
B = 2000. Success = 95% CI lower bound > 0. Secondary (reported, not decisive): vs CSB-2, rlid vs ID, hard targets.
Run ONCE, guarded (refuses on incomplete pool/LOSO/battery).
**Scope of claim if supported:** real camera shift with low ID–OOD rank agreement; Terra-like settings show no gain.

## PHASE 6 — RESULT (2026-11-24 03:49 IST, single guarded run, results/phase6_iwildcam2_test.txt)
Hashes in the output match the registration (eval_p6 6e9c8545…, prep_iwildcam2 cf221a35…). Fresh cameras C230/C255/C296/C307,
6 classes, 160 learners, 480 LOSO runs.
**PRIMARY: rho(GL2) − rho(ID) = +0.126, 95% CI (+0.062, +0.194) → SUPPORTED.** GL2 ρ .702 vs ID .575 (mean of 4 targets);
better on every target (C230 .701/.543, C255 .820/.776, C296 .594/.476, C307 .692/.505).
Secondary: vs CSB-2 +0.078 CI (+0.011,+0.145) supported; rlid vs ID +0.119 CI (+0.055,+0.183) supported.

## PHASE 7 — REGISTRATION (2026-11-24 10:15 IST): reviewer-driven external validity of the FROZEN GL2 (no change to the score)
GL2 (tools/eval_p6.py, sha 6e9c8545…) was selected on iWildCam + Terra only. PACS, OfficeHome, Camelyon17, DomainNet and FMoW
played NO part in its selection and have NO LOSO runs yet. Their LOSO runs are now produced with each dataset's original recipe
(PACS/OfficeHome 30 epochs, others 12; reg none; the same 10 archs × 4 objectives; seed 0).
**Test per dataset:** rho(GL2) − rho(ID) on that dataset's reg-none, 10-arch pool (40 per target), paired bootstrap as in
eval_p6 plus the recipe-cluster bootstrap. **Pooled claim:** random-effects mean of Δρ over all 8 dataset pools
(dev iWildCam/Terra reported separately from the 6 not used for selection). Expected (registered now): little or no gain where
ρ(ID) > .9 (OfficeHome, DomainNet, FMoW), gain where ρ(ID) is low; any significant NEGATIVE result will be reported as a failure.
**Seed study:** iwildcam2 seed-1 pool + seed-1 LOSO: ground-truth ceiling ρ(ood_s0, ood_s1) and GL2 stability across seeds.
Note: adding seed-1 files makes tools/eval_p6.py refuse on iwildcam2 (80 per target); the Phase 6 result file is final.

### PHASE 7 — RESULT 1/5: PACS (2026-11-24 21:52, results/r4_p7_pacs.txt; frozen eval_p6 sha 6e9c8545… re-verified in the log)
480/480 LOSO runs (30 epochs), 0 errors. ρ(ID) .710 → ρ(GL2) .737, **Δ +0.027, CI (−0.027, +0.084); cluster CI (−0.017, +0.085): n.s.**
3/4 targets positive (art +.048, cartoon +.087, photo +.056, **sketch −.084**). No harm (not a significant negative), no significant gain.
Secondary (post hoc): within-architecture ρ .702 vs ID .542; top-1 regret 0.43 vs 0.44 pp; perturbation battery beats GL2 by
+0.038 (CI excludes 0 marginally: −0.081, −0.000). Sketch is the domain least exchangeable with the other three, LOSO alone −.170
there, and the weight stayed at w = .50 (it did not detect the failure). Recorded as is; the score is unchanged.

### PHASE 7 — RESULT 2/5: Camelyon17 (2026-11-26 09:43, results/r4_p7_camelyon.txt; eval_p6 sha 6e9c8545… re-verified)
800/800 LOSO runs (12 epochs), 0 errors. ρ(ID) .588 → ρ(GL2) .530, **Δ −0.057, CI (−0.092, −0.028); cluster CI (−0.102, −0.024):
SIGNIFICANT NEGATIVE — registered failure.** 0/5 targets positive (H0 −.035, H1 −.042, H2 −.077, H3 −.071, H4 −.062).
LOSO alone is far worse (−0.313; 0/5). The weight did move toward ID (w .53–.76, the highest of any dataset), which limited
the damage but did not prevent it. Hospital (stain/scanner) shift is not exchangeable in the sense GL2 assumes: the accuracy on
a held-out source hospital ranks recipes poorly for another held-out hospital. GL2 is NOT changed. Running random-effects
over the 2 external sets: −0.017 (CI −0.099, +0.066).

### PHASE 7 — SEED STUDY (2026-11-26 19:11, results/r5_seed.txt; explore/review5_seed.py)
iwildcam2 seed-1 pool (160/160) + seed-1 LOSO (480/480), 0 errors. Seed-0 numbers reproduce the registered result exactly (+0.126).
- Ground-truth seed noise: ρ(ood_s0, ood_s1) = .725 mean (.603–.927). Single-seed target rankings are noisy.
- Score stability across seeds: GL2 .933, ID .961.
- **Seed-1 replication: GL2 − ID +0.112, CI (+0.054, +0.173), cluster CI (+0.043, +0.201), 4/4 targets.**
- Cross-seed (seed-0 scores vs seed-1 accuracy): +0.122, cluster CI (+0.035, +0.232). 2-seed mean ground truth: +0.119, 4/4.
- ρ(GL2_s0, y_s1) = .798 is above the seed-to-seed ceiling .725, because GL2 averages K−1 retrains plus ID while a single
  seed's accuracy carries its own run noise.

### PHASE 7 — RESULT 3/5: OfficeHome (2026-11-27 21:11, results/r4_p7_officehome.txt; eval_p6 sha 6e9c8545… re-verified)
480/480 LOSO runs (30 epochs), 0 errors. ρ(ID) .925 → ρ(GL2) .966, **Δ +0.041, CI (+0.020, +0.076); cluster CI (+0.013, +0.103):
SIGNIFICANT POSITIVE**, 4/4 targets (Art +.070, Clipart +.033, Product +.019, Real World +.042). The registered expectation
("little or no gain where ρ(ID) > .9") was too pessimistic: residual rank error 1 − ρ falls from .075 to .034.
Running random-effects: external k=3 +0.003 (CI −0.061, +0.066); external+fresh k=4 +0.027; all k=6 +0.027 (p = .13).

### PHASE 7 — RESULT 4/5: DomainNet (2026-11-28 16:43, results/r4_p7_domainnet.txt; eval_p6 sha 6e9c8545… re-verified)
480/480 LOSO runs (12 epochs), 0 errors. ρ(ID) .970 → ρ(GL2) .974, **Δ +0.004, CI (−0.005, +0.015); cluster CI (−0.003, +0.016):
n.s.**, 3/4 targets. This matches the registered expectation (no room where ρ(ID) > .9) and shows no harm. Running random-effects:
external k=4 +0.003 (CI −0.032, +0.037); external+fresh k=5 +0.016; all k=7 +0.018 (p = .13).

### PHASE 7 — RESULT 5/5: FMoW (2026-11-29 17:26, results/r4_p7_fmow.txt; eval_p6 sha 6e9c8545… re-verified)
480/480 LOSO runs (12 epochs), 0 errors. ρ(ID) .957 → ρ(GL2) .971, **Δ +0.014, CI (+0.003, +0.033); cluster CI (+0.001, +0.037):
SIGNIFICANT POSITIVE**, 4/4 targets.

### PHASE 7 — FINAL VERDICT (registered pooled claim)
Random-effects (DerSimonian–Laird, SE from the recipe-cluster bootstrap) of Δρ(GL2 − ID):
- **External, not used to select GL2 (k = 5): +0.005, 95% CI (−0.016, +0.027), one-sided p = .31 → NOT SUPPORTED.** τ² = .0004.
- External + fresh (k = 6): +0.012, CI (−0.012, +0.037), p = .16.
- All 8 (k = 8): +0.014, CI (−0.009, +0.036), p = .11.
Per external dataset: 2 significant wins (OfficeHome +.041, FMoW +.014), 2 nulls (PACS +.027, DomainNet +.004), 1 significant
failure (Camelyon17 −.057). Point estimate positive on 6/8 datasets. The fresh registered test (Phase 6) and its seed-1
replication remain significant. Any analysis after this line is post hoc and is labelled as exploratory.

---

## PHASE 8 — TriRank: target-aware ranking (registered 2026-11-30, before any confirmatory prediction exists)

### Setting change (decided by the user, 2026-11-30)
Phase 8 allows **unlabelled target images**, the standard setting of label-free accuracy estimation (ATC, DoC,
agreement-based estimators). Source labels only; target labels are used solely as ground truth (ood_acc).

### How the method was chosen (full disclosure of the design search, all on the 8 already-seen datasets)
Data: per-sample predictions of every reg-none learner on a fixed ≤2000-image val-split sample of every domain
(tools/dump_preds.py; first run discarded because of an autocast weight-cache bug caught by a sanity check; the fixed run
passes a per-architecture check, source-val accuracy within 0.03 of the stored value, 80/80 files).
- Round 1 (explore/p8_dev.py, sha faa7e6e1…, results/p8_dev.txt): single estimators id, ac, doc, atc, agr, gl2 and two
  episode-calibrated candidates (hosc_sel, hosc_lin). Pooled mean ρ: id .767, gl2 .796, doc .782, atc .693, agr .582,
  hosc_sel .804, hosc_lin .788.
- Round 2 (explore/p8_dev2.py, results/p8_dev2.txt): 7 further candidates (ra_gl2_doc, ra_gl2_doc_atc, ra_gl2_doc_agr,
  relw, relw_gl2, agr_top, ra_gl2_doc_agrtop). Selection rule: largest pooled random-effects Δ vs ID, subject to no
  dataset significantly worse than ID, GL2 or DoC. Only ra_gl2_doc_agrtop met the constraint; it is TriRank.
- Dev numbers (optimistic, selection-biased; 16 candidates were tried): TriRank mean ρ .867; pooled Δ vs ID +0.082
  (+0.034, +0.131), vs GL2 +0.044 (+0.013, +0.074), vs DoC +0.064 (+0.029, +0.099); no dataset significantly worse.

### Frozen method
**tools/eval_p8.py, sha256 66f67c7feff076d4f3bb066c9f7150a78e65b81946fdf40e2fddb417a5c3962d** (reproduction of the dev
numbers: results/p8_repro.txt). TriRank = zr(GL2) + zr(DoC) + zr(agr_top); agr_top = agreement with the leave-one-out
majority vote of the top 25% of the pool ranked by zr(GL2) + zr(DoC). zr = standardised rank. No parameter is fitted.

### Confirmatory data (never used for design; no prediction of any learner on them existed at registration)
1. **iwildcam3**: four camera locations disjoint from all 8 used (C102, C117, C221, C309; 6 classes; prep_iwildcam3.py,
   rule fixed from image counts only; candidate list widened 12→24 because the original rule could not be met).
   Pool 160 + LOSO 480 runs, same recipe as Phase 6 (job p8_iwc3_train).
2. **domainnet2**: DomainNet domains never used in the project, **targets infograph and quickdraw only** (sources among
   clipart, infograph, painting, quickdraw; 40 classes chosen by counts; prep_domainnet2.py). Pool 80 + LOSO 240 runs.

### Registered hypotheses (per confirmatory dataset; verdict from the recipe-cluster bootstrap 95% CI, B = 2000)
- **H8.1 (primary): TriRank − ID > 0.**
- **H8.2 (primary): TriRank − DoC > 0** (best target-aware baseline on dev).
- H8.3 (secondary): TriRank − GL2 > 0.
- H8.4 (secondary): TriRank − ATC > 0, TriRank − agreement > 0.
- Pooled: random-effects over the two confirmatory datasets is reported, but with k = 2 it is descriptive only.
Holm correction over the two primary hypotheses × two datasets is reported alongside the raw verdicts.
Expectation (stated in advance): on camera-trap data the dev gains over ID were large (+0.15 to +0.22), so H8.1 is
expected to hold on iwildcam3; H8.2 is less certain. quickdraw may be near chance for frozen ImageNet backbones, which
makes its ranking noisy. Any change to tools/eval_p8.py after this point voids the registration.

### RESULT 1/2 — iwildcam3 (job 46117, 1 Dec 2026 05:48 IST; results/p8_conf_iwc3.txt; hash line matched 66f67c7f…)
Frozen script run once, unchanged. Mean per-target Spearman ρ over 4 targets (C102, C117, C221, C309):
ID .660, GL2 .706, DoC .712, ATC .487, AC .633, agreement .421, **TriRank .794** (per target .831 .829 .852 .665).

| Hypothesis | Δρ | learner CI | cluster CI (verdict) | wins |
|---|---|---|---|---|
| **H8.1 TriRank − ID** | **+0.135** | (+0.064, +0.211) | (+0.065, +0.224) **SUPPORTED** | 4/4 |
| **H8.2 TriRank − DoC** | **+0.082** | (+0.046, +0.128) | (+0.044, +0.134) **SUPPORTED** | 4/4 |
| H8.3 TriRank − GL2 | +0.088 | (+0.036, +0.148) | (+0.032, +0.150) SUPPORTED | 4/4 |
| H8.4 TriRank − ATC | +0.307 | (+0.211, +0.421) | (+0.225, +0.394) SUPPORTED | 4/4 |
| H8.4 TriRank − agreement | +0.373 | (+0.225, +0.500) | (+0.184, +0.550) SUPPORTED | 3/4 |
| (extra) TriRank − AC | +0.161 | (+0.093, +0.239) | (+0.093, +0.239) | 4/4 |

Both primary hypotheses hold on iwildcam3. Holm over the 4 primary tests is applied once domainnet2 is in. Sanity: every
arch's prediction dump passed the source-val check (val diff ≤ 0.01). Training: 160 pool + 480 LOSO runs, 0 failures.

### RESULT 2/2 — domainnet2 (job 46118, 1 Dec 2026 15:22 IST; results/p8_conf_dn2.txt; hash line matched 66f67c7f…)
Frozen script run once, unchanged. Targets infograph, quickdraw. Mean per-target ρ: ID .902, GL2 .922, DoC .718,
ATC .692, AC .642, agreement .417, **TriRank .927** (per target .972, .881). All 10 prediction dumps passed sanity.

| Hypothesis | Δρ | learner CI | cluster CI (verdict) | wins |
|---|---|---|---|---|
| **H8.1 TriRank − ID** | +0.024 | (−0.037, +0.090) | (−0.048, +0.110) **not significant** | 2/2 |
| **H8.2 TriRank − DoC** | **+0.208** | (+0.105, +0.345) | (+0.102, +0.351) **SUPPORTED** | 2/2 |
| H8.3 TriRank − GL2 | +0.004 | (−0.046, +0.061) | (−0.055, +0.065) not significant | 1/2 |
| H8.4 TriRank − ATC | +0.235 | (+0.128, +0.374) | (+0.125, +0.385) SUPPORTED | 2/2 |
| H8.4 TriRank − agreement | +0.509 | (+0.323, +0.707) | (+0.302, +0.735) SUPPORTED | 2/2 |
| (extra) TriRank − AC | +0.285 | (+0.167, +0.443) | (+0.156, +0.470) | 2/2 |

### Phase 8 overall verdict
Holm over the 4 primary tests (H8.1, H8.2 × 2 datasets). Two-sided p from the normal approximation to the cluster
bootstrap (SE = CI width / 3.92): iwc3 H8.2 p ≈ .0004, iwc3 H8.1 p ≈ .0009, dn2 H8.2 p ≈ .001, dn2 H8.1 p ≈ .55.
Holm thresholds .0125, .0167, .025, .05 → **3 of 4 primary tests rejected** (both H8.2; H8.1 on iwildcam3).
H8.1 fails on domainnet2, where ID is already a strong ranker (ρ .902, ceiling); TriRank does not hurt there (+0.024).
Descriptive pooled means (k = 2, not a test): TriRank − ID +0.080, TriRank − DoC +0.145, TriRank − GL2 +0.046.
Stated expectation check: H8.1 on iwildcam3 held as expected; H8.2 held on both (stated as less certain); quickdraw was
noisy for the target-only estimators (DoC .48, agreement .07) but TriRank stayed at .88 because GL2 dominates there.
