# GroundedDNA — Modification Log (text path)

Living record of the **text-path modification line** (branch `text-diag-2026-09`, worktree
`/home/yschoi/gdna_textdiag`). It follows the same rules and layout as `docs/PROJECT_LOG.md`:
dated entries, newest first; a status marker at the top of each entry (🟢 active / 🟡 superseded or
analysis / 🔴 reverted or negative); tables over prose for numbers; each model change stated as
"base + one delta"; completed results only (no in-progress entries); never delete, mark
`[reverted YYYY-MM-DD]`.

**Scope and merge policy (agreed 2026-10-01).**
- This file is updated **only on this branch**. `docs/PROJECT_LOG.md` on `arch-exp-2026-09`/`main`
  is not edited from here.
- If a model from this line is adopted as the final model, its entries are **merged** into
  `main`'s `PROJECT_LOG.md` then; until then nothing here is a paper result.
- The anchor-confirmation chain (audit §709–§729: stage S/D/probes, N record, L/R/T) belongs to
  another line and is not driven from this branch. Its results are cited here only as context.
- Nothing in this line modifies the sealed inputs, the audited worktree, or a running campaign.
  Measurements use CPU unless a GPU job is explicitly requested; audited checkpoints are not loaded
  without their own admission.

---

## 2026-11-04 [no training; 24 CPU scorer jobs; COCO seeds 42-44] FIXED-K16 × existing W .05 (the user's tuning question: R4K16 held fixed, one different existing hyperparameter varied, λ_wasserstein .05 vs CURRENT .15, using the already trained COCO W .05 parents): on its own W .05 parent R4K16 meets the U/N gain (+.0103), S4 (+.0019) and action AP that it missed at W .15, but still fails own lift (slot 2 −5.8 %, scene −5.4 %) and slot-2 decoding AP (−.0067). Against the original CURRENT it fails retrieval (−.0209) and several semantic axes because the W .05 parent itself is weaker. Not a COCO rescue

**Status:** 🔴 negative (not rescued); interaction recorded as an observation.
- Authorization: decision_fixed_k16_existing_w_20261104. It followed tuning_scope_corrected_review_20261104: the user's question is to keep an improvement fixed and tune a different existing h. The earlier K8 → K16 change was an improvement-setting change, not this test.
- Pre-registration: `stageRK/fixed_w05/PREREGISTRATION.md` (166f4e59), written before any command. Pins: `stageRK/fixed_w05/PINS.txt`. Summary: `stageRK/fixed_w05/SUMMARY_FIXED_K16_W05.md`.

**What ran.**
- Preflight passed. The three W .05 COCO opt-train parents (`261022+…V6c1fK64apG0PS_N44_s42-44`, e044) exist.
  - Their args differ from CURRENT only in λ_w, tag / paths, and 8 later default-off flags. Each of those flags passed a G1 byte-identical reproduction of this command (2 epochs).
  - run_identity, cache, rows and scorer contract are identical; the scorer pins are unchanged.
- `stageRK/fixed_w05/run_w05.sh all` (tmux w05_all, 17:53:10–17:58:33, rc 0) ran 12 R0 and 12 R4K16 calls through the pinned `stageRK/k16/rk_score_k16.py` (b29e0200).
  - Fresh R0 vs the stored W .05 readouts: max |diff| 0 (parity gate). The parity harness was shown to fail on missing and on mismatched inputs first.
  - Controls 24 / 24: UOT control 0, mask 0, lift ≤ 1.4e-9, empty clusters 0 / 144,000 per scorer.

**Result (COCO, final global-first BIOG, means of 3 seed-paired deltas; n = 3, selection-informed, no significance claim).**

| comparison | mAP | BIOG U/N | pair (down) | S4 | own rel (primary / slot 2 / action / scene) | decoding AP Δ | near rel | guards | gain |
|---|---|---|---|---|---|---|---|---|---|
| D15 = K16 − R0 at W .15 (recorded) | −.0016 | +.0093 | −9.4e-5 (3/3) | −.0074 | −0.5 / −4.3 / −0.1 / −5.7 % | −.0025 / −.0054 / −.0059 / −.0042 | +0.8 / −2.0 / −1.4 / −0.7 % | FAIL | ✗ |
| (a) D05 = K16 − R0 at W .05 | +.0001 | +.0103 | −8.7e-5 (3/3) | +.0019 | +2.0 / −5.8 / +5.9 / −5.4 % | +.0012 / −.0067 / −.0028 / −.0040 | +4.0 / +1.1 / +7.4 / −0.9 % | FAIL (own slot 2, scene; AP slot 2) | ✓ |
| R0(W .05) − CURRENT | −.0210 | +.0319 | −3.1e-4 (3/3) | −.0080 | −7.7 / −24.0 / −8.2 / −2.5 % | −.0018 / −.0037 / −.0058 / −.0142 | −12.7 / −10.7 / −15.9 / +2.9 % | — | — |
| (b) K16(W .05) − CURRENT | −.0209 | +.0423 | −4.0e-4 (3/3) | −.0062 | −5.9 / −28.1 / −4.6 / −7.6 % | −.0005 / −.0104 / −.0086 / −.0183 | −9.3 / −9.7 / −10.3 / +2.0 % | FAIL | ✓ |

- Interaction D05 − D15 (means): mAP +.0017, BIOG U/N +.0011, S4 +.0093 (per seed +.0004 / +.0295 / −.0020).
- At the lower W, R4K16's own effect clears 3 of its 6 COCO misses: the U/N gain, S4 and action AP.
- At the same time, the slot-2 own lift (−4.3 → −5.8 %) and slot-2 AP (−.0054 → −.0067) get worse, and the scene own lift stays just past −5 %.
- The final-candidate reading (b) fails because the W .05 parent is itself −.021 mAP and −24 % slot-2 own lift below CURRENT. A relative gain on a weaker parent is not a rescue.

**Reading and limits.**
- One alternative value of one existing h, on COCO only. Flickr's K16 gain miss and the other cells are untouched, so R4K16 is still not a three-dataset candidate.
- The interaction varies by seed. This result neither establishes that tuning works in general nor shows that other existing h values are futile.
- No W .30 training, other dataset, threshold change or test read follows from this entry. CURRENT is unchanged.

---

## 2026-11-04 [no training; 36 CPU scorer jobs; seeds 42-44] R4K16-3S (the fixed R4 with K = 16, deploy-only; all nine CURRENT parents): pair collision falls on 9 / 9 seed-dataset pairs and every control is clean, but COCO fails the guard (S4 −.0074; scene own lift −5.7 %; decoding AP slot 2 −.0054, action −.0059) and Flickr misses the prospective gain (U/N +.0090 < +.010). NUS passes the guards and the gain on the 3-seed means (individual seeds still miss). Verdict FAIL (guards 2 / 3); retired

**Status:** 🔴 negative screen.
- Authorization: decision_k16_bounded_screen_20261104, after the owner's critical tuning review. FNE alpha and THH stay held.
- Pins: `stageRK/k16/PINS.txt`. Summary: `stageRK/k16/SUMMARY_RK_K16.md`. Bundle: `textdiag_stageRK_router_screen_20261102/k16`.

**What ran.**
- `stageRK/k16/rk_score_k16.py`, run on the 9 CURRENT parents of `manifest.txt` (COCO T10W15 N44 e044, NUS / Flickr base N9 e009, seeds 42-44).
  - The only algorithm change vs the reviewed R4 (`rk_score.py` b91efe73) is K 8 -> 16.
  - A separate, diagnostics-only diff (`DIAG_DIFF.txt`) adds:
    - finite checks that raise on P0, Ppre, Pn, the cluster plan before empty-row zeroing, the final plan and the control scalars
    - a positive routing mass required for every image
    - empty / occupied cluster counts and the empty-row mass
- All nine K16 results are new; there is no K8 or seed-42 reuse.
- Checks:
  - K8 parity of the diagnostics copy: the recorded R4 mideval is reproduced on 8 / 8 numeric fields (flickr s43).
  - One real K16 smoke first.
  - 36 / 36 logs: UOT control ≤ 1e-5, mask / lift ≤ 1e-6, 29,832 finite checks passed.
  - Empty clusters 0 of 3.74 M cluster slots; empty-row mass 0; minimum image routing mass .770.
  - Run 15:52:57 -> 15:59:11, CPU only.

| 3-seed paired mean (SD) vs own CURRENT | COCO T10W15 | NUS | Flickr |
|---|---|---|---|
| mAP Δ | −.0016 (.0013) | −.0010 (.0005) | −.0008 (.0007) |
| BIOG U/N Δ | +.0093 (.0037) | +.0147 (.0023) | +.0090 (.0011) |
| pair collision Δ (down on 9 / 9 seeds) | −9.4e-5 | −6.2e-5 | −1.2e-4 |
| S4 Δ (per seed 42 / 43 / 44) | −.0074 (+.011 / −.018 / −.014) | +.0004 (+.009 / +.003 / −.011) | +.0058 (+.004 / +.003 / +.011) |
| own-lift rel (primary / slot 2 / action / scene) | −0.5 / −4.3 / −0.1 / −5.7 % | −2.0 / −1.3 / −0.1 / −0.7 % | +0.2 / +0.5 / −0.8 / −0.8 % |
| decoding AP Δ | −.0025 / −.0054 / −.0059 / −.0042 | −.0032 / −.0023 / −.0026 / −.0012 | +.0018 / +.0022 / −.0017 / +.0002 |
| near rel | +0.8 / −2.0 / −1.4 / −0.7 % | −0.0 / −1.7 / +3.5 / −1.4 % | +0.5 / +0.0 / +0.5 / +0.8 % |
| guard | FAIL (S4, own scene, AP slot 2 / action) | PASS | PASS |
| prospective gain (mean U/N ≥ +.010 and mean pair < 0) | ✗ (U/N +.0093) | ✓ | ✗ (U/N +.0090) |

**Reading.**
- The screen fails: COCO misses the semantic guards and the U/N bar; Flickr passes the guards but misses the prospective U/N bar. Under the common-model rule there is no candidate.
- NUS meets the guards and the gain on the 3-seed MEANS: U/N +.0147, pair down 3 / 3. This is a scoped positive result of a K change inside R4 (an improvement-setting change): the K8 mean semantic failure becomes a mean pass with the prospective gain at K16. It is not a test of the user's tuning question (keep the improvement fixed, tune a different existing hyperparameter); that question is not yet evaluated (correction 2026-11-04 17:39 KST, tuning_scope_corrected_review_20261104). It is selection-informed on reused validation, with no significance claim, and does not close the decoding-reliability, weak-action, composition or retrieval-floor gaps.
  - S4 +.0004 is near-zero preservation, not an established semantic gain.
  - Individual seeds still miss: seed 42 decoding AP primary −.0081 / slot 2 −.0056 and slot-2 near −5.5 %; seed 43 action AP −.0058; seed 44 S4 −.0109. This is not all-seed semantic protection.
- Flickr passes the mean semantic guards; it fails only the U/N bar (+.0090), which is not a semantic collapse. Seed 42 action AP −.0059 is an individual miss.
- Against the K8 R4-REPEAT means (context only, not a control):
  - The diversity gain shrinks on all three datasets: U/N +.0093 / +.0147 / +.0090 vs +.0143 / +.0290 / +.0158.
  - The COCO / NUS semantic losses shrink: S4 −.0074 / +.0004 vs −.0194 / −.0182. COCO / NUS mAP losses also shrink (−.0016 / −.0010 vs −.0038 / −.0024).
  - Flickr's positive S4 gain shrinks (+.0083 -> +.0058), and its mAP loss grows slightly (−.0005 -> −.0008).
  - Two K values give a bounded comparison, not a monotone trend or an optimum.
- Dataset-specific numeric hyperparameters are allowed by the existing policy; the failure is of the fixed K16 screen. No qualifying COCO cluster setting has been shown, and no dataset-wise rescue or grid is opened.
- COCO's semantic loss (scene own lift, slot-2 / action decoding AP) persists at K16 while its diversity gain shrinks below the bar.
- Unrelated collisions: P(coll | no shared label) falls on 9 / 9 seed-dataset pairs. P(no shared label | coll) falls on 8 / 9 and rises on Flickr seed 43 (.0327 -> .0344). The two denominators differ.
- Retired. No K12 / K32, no threshold / top-p change, no trained router, no combination or extra seed. CURRENT unchanged.
- Corrected 16:18 KST per decision_k16_completed_20261104. The first version said "both directions are smaller at K16" and "NUS alone meets everything". The K8 comparison is now separated by direction and dataset, and the NUS pass is stated on means, with the individual-seed misses listed.

---

## 2026-11-03 [3 cells, seed 42, from scratch] Addendum FNE-LEO (local lexical-element-overlap negative exclusion in the per-slot pre-VQ instance NT-Xent): fails the screen guard on 3 / 3 datasets — each misses the near P(share | d = 1) protection on the action axis (−42 / −48 / −7 %). NUS and Flickr gain slot semantics and diversity (S4 +.280 / +.183, U/N +.079 / +.045, pair collision −23 / −30 %), but NUS loses retrieval (−.012). COCO loses retrieval (−.021), S4 (−.039) and slot-2 meaning, and its pair collision rises. No expansion

**Status:** 🔴 negative screen.
- Authorization: decision_fne_leo_screen_20261103. The launch source review (review_fne_launch_20261103) gave core PASS.
- Pins: `stageFNE/PINS_s42.txt`. Summary: `stageFNE/SUMMARY_FNE_s42.md`; the runner's earlier `SUMMARY_FNE_s42.PROVISIONAL.md` is superseded. Bundle: `textdiag_stageFNE_leo_20261103`.
- No pinned source edited; worktree HEAD 56f239d3.

**The one change.**
- Model: CURRENT, i.e. the selected recipe per dataset (COCO T10W15 N44, NUS base N9, Flickr base N9). Each run is paired with the existing CURRENT seed-42 outputs; no new control run.
- Change: in the local slots (m >= 1) of the per-slot pre-VQ instance NT-Xent, in-batch negatives whose axis-m caption shares a filtered lexical element are removed from the denominator (logit -1e9).
  - The mask is symmetric and covers both views.
  - The positive, the self entry and the global slot are never masked.
- Unchanged: dynamic tau, cross-entropy normalization (an anchor with every negative removed would contribute exactly 0), all other losses, the router, VQ / EMA, augmentations and the sampler. No attraction term.
- Relation: frozen per-row element incidence over all own opt-train rows.
  - Rules: the existing A3 v6 element rules, imported unchanged.
  - Generic words: max_df .20 on all opt rows. Dropped: COCO 'man'; NUS 'sky'; Flickr 'sky', 'indoor', 'daylight', 'backdrop'.
  - The predicate is computed exactly per batch, with no RNG.
  - The action axis uses content-word overlap, which can be a shared object noun; it is not verified same action.

**Checks and resources.**
- P1-P3 on a real batch of each dataset all passed:
  - S = 0 is bitwise equal to the pinned loss and gradients.
  - On a nonempty mask: exact masked locations, untouched retained / positive / global logits, symmetric two-view expansion, the independent reference loss matches, the loss effect is nonzero, the derivative is zero at excluded logits, and all-masked rows give exactly 0 loss.
  - The Rows wrapper gives identical batches and RNG state.
- P5: 5 / 5 mutants detected.
- P4: flag-off vs the pinned trainer gives an identical log.csv.
- P6: the 1-epoch smoke did not evaluate (eval_every 5); P6b with --eval_every 1 confirmed evaluation runs, with the cell commands unchanged.
- Cells: launched 22:03:53, runner rc 0 at 22:48:10. fne_stats covers epochs 0..44 / 0..9 / 0..9 at exactly 140 / 147 / 70 calls per axis per epoch.
- Peak own disk footprint 1.34 GB; /home free never below 6.1 GB; the external monitor never alerted.
- The summary's completeness checks (epochs, calls, cell rc, collision denominators, statistic ranges) were added after the runner exited. They are pinned, and regenerating from the same outputs changed no number.

| seed 42, CURRENT -> FNE-LEO | COCO T10W15 | NUS | Flickr |
|---|---|---|---|
| mAP@R (val -> full opt DB, BIOG) | .6260 -> .6050 (−.0211) | .6929 -> .6806 (−.0122) | .7425 -> .7477 (+.0052) |
| U/N tuple / RAW / BIOG Δ | +.048 / +.023 / +.017 | +.135 / +.080 / +.079 | +.051 / +.037 / +.045 |
| pair collision (BIOG) | 1.47e-3 -> 1.74e-3 (+19 %) | 1.34e-3 -> 1.02e-3 (−23 %) | 1.96e-3 -> 1.36e-3 (−30 %) |
| P(coll given no shared label) / P(no shared label given coll) | 9.9e-5 -> 1.25e-4 / .044 -> .047 | 1.99e-4 -> 1.61e-4 / .079 -> .084 | 1.50e-4 -> 1.11e-4 / .035 -> .037 |
| S4 Δ | −.0387 | +.2801 | +.1831 |
| own-lift rel (primary / slot 2 / action / scene) | −2.5 / −42.2 / +51.4 / +21.0 % | +50.8 / +14.8 / +8.7 / +28.1 % | +0.9 / +28.8 / +20.4 / +4.5 % |
| decoding AP Δ | +.001 / −.030 / −.035 / +.028 | +.020 / −.002 / −.005 / +.028 | −.004 / +.054 / +.012 / +.000 |
| near P(share given d = 1) rel | −3.2 / −5.6 / −41.6 / +15.2 % | +3.0 / −20.2 / −47.6 / +4.4 % | +18.0 / +11.3 / −7.1 / +2.5 % |
| realized masked share of negatives, last epoch (min retained per anchor; all-masked anchors 0 everywhere) | .039 / .023 / .017 / .078 (≥ 80) | .022 / .138 / .024 / .096 (≥ 70) | .029 / .083 / .019 / .040 (≥ 90) |
| guard | FAIL (mAP, S4, own, AP, near) | FAIL (mAP, near) | FAIL (near: action −7.1 %) |
| collision improvement (U/N up AND pair down) | no (pair up) | yes | yes |

Slot 2 is the other-object axis on COCO and the condition axis on NUS / Flickr. The NUS action decoding AP Δ is −.0049, inside the −.005 tolerance.

**Reading.**
- No dataset passes, so FNE-LEO is not a common-model candidate. No rescue: no change to the cutoff, axes or tau; no seeds 43 / 44, random-exclusion control or combination.
- Flickr misses one protection only, action near −7.1 %. On Flickr retrieval, diversity, S4 and own lift improved. The all-axis decoding-AP protection passed, with primary −.0040, condition +.0536, action +.0121 and scene +.0002. (Corrected 23:18 KST per decision_fne_completed_20261103. The first version said decoding AP "all moved in the favourable direction"; in fact primary AP fell, though within the −.005 tolerance.)
- NUS has the largest gains: S4 +.28, own lift up on every axis, decoding AP within tolerance, U/N +.079, pair −23 %. These come with a retrieval loss past the guard (−.012) and near losses on condition (−20 %) and action (−48 %).
- COCO moves the other way: retrieval −.021, S4 −.039, and the slot-2 axis loses own lift (−42 %) and decoding AP (−.030). Action and scene own lift rise while action decoding AP (−.035) and near (−42 %) fall. U/N rises but pair collision also rises, so this is not a collision improvement.
- The action-axis near protection fails on all three datasets. The action predicate is content-word overlap that can match on a shared object noun. Whether the loss comes from that proxy is not tested here.
- Interpretation limits:
  - The semantic endpoints use the same lexical vocabulary as the predicate. The relation was fitted on opt-train rows only and evaluated on held-out images, so the S4 / own-lift gains show generalization within the lexical target. They are not independent visual truth and not unseen-combination generalization.
  - Selection versus simply fewer negatives is not isolated.
  - The text-DNA term's false negatives and augmentation mismatch are untouched.
  - One seed; no significance. The lower masked training loss is descriptive only.
- Partial positives to keep in mind, without any claim of a trade-off law: NUS / Flickr semantic and diversity gains; Flickr retrieval +.005.
- CURRENT unchanged.

---

## 2026-11-03 [no training; 30 CPU scorer jobs; seeds 43 / 44 added to 42] R4-REPEAT (the fixed deploy-only K8 cluster UOT + CURRENT top-p on the existing seed-43 / 44 parents): the diversity gain repeats on every seed and dataset (U/N +.011 … +.040, pair collision down 9 / 9), retrieval stays within −.008 on 9 / 9, but slot semantics do not hold on COCO / NUS (3-seed mean S4 −.019 / −.018; slot-2 and scene own lift −8 to −9 % on COCO; decoding AP below the −.005 tolerance on COCO / NUS); Flickr passes the general screen and the AP / near protection on the 3-seed means (not on every seed: decoding AP misses −.005 at seed 42 action −.0120 and seed 43 scene −.0096). Pooled verdict: general screen 1 / 3 datasets; no adoption

**Status:** 🟡 diagnostic repetition (supervision review_macro_r4_repeat_20261103; selection-informed, motivated by the seed-42 near-threshold result, so not an independent confirmation). The seed-42 FAIL (SUMMARY_RK_R4_s42.md) is preserved. Pins: `stageRK/r4repeat/PINS.txt`; summary `stageRK/r4repeat/SUMMARY_RK_R4_REPEAT.md`; bundle `textdiag_stageRK_router_screen_20261102/r4repeat`.

**What ran.** `stageRK/rk_score.py --mode R4` unchanged (per-image spherical k-means K = 8, 20 iterations, membership-count mass, the CURRENT UOT and adaptive top-p, lift), on the seed-43 / 44 parents of COCO T10W15 N44 e044, NUS / Flickr base N9 e009 (manifest), full opt_train DB, final global-first BIOG, the existing scorers; seed-42 outputs reused unmodified. Controls: 24 / 24 R4 logs with the patch fired and mask / lift-order / UOT controls ≤ 1e-5; R0 wrapper mideval equals the recorded mAP / unique on all 6 parents.

| 3-seed paired mean (SD) vs own parent | COCO T10W15 | NUS | Flickr |
|---|---|---|---|
| mAP Δ | −.0038 (.0015) | −.0024 (.0002) | −.0005 (.0007) |
| U/N Δ | +.0143 (.0036) | +.0290 (.0058) | +.0158 (.0027) |
| pair collision Δ (all 9 seeds down) | −1e-4 | −1.3e-4 | −1.5e-4 |
| S4 Δ | −.0194 (.0250) | −.0182 (.0296) | +.0083 (.0072) |
| own-lift rel (primary / slot 2 / action / scene) | −0.2 / −8.4 / +5.2 / −9.1 % | −5.1 / −2.6 / +2.5 / −3.6 % | +1.0 / −0.5 / +0.5 / −1.3 % |
| decoding AP Δ per axis | −.005 / −.008 / −.004 / −.006 | −.005 / −.010 / −.005 / −.006 | +.003 / +.002 / −.002 / −.004 |
| near P(share\|d=1) rel | −0.7 / −1.8 / +2.0 / −1.7 % | −2.2 / −2.7 / +3.9 / −1.5 % | −0.3 / 0 / +1.3 / +0.3 % |
| general screen (mAP ≥ −.008, U/N ≥ −.05, S4 ≥ 0, own ≥ −5 %) | FAIL (S4, own) | FAIL (S4, own) | PASS |
| collision signal (U/N up and pair down) | yes, 3 / 3 seeds | yes, 3 / 3 | yes, 3 / 3 |
| AP / near protection on the means (AP ≥ −.005, near ≥ −5 %) | FAIL (AP) | FAIL (AP) | PASS (mean; per seed AP misses at s42 action −.0120 and s43 scene −.0096, only s44 meets every axis) |
| new seeds 43 / 44 only, general | FAIL | FAIL | PASS |

Per-seed S4 Δ: COCO +.007 / −.022 / −.043; NUS +.003 / −.005 / −.052; Flickr +.002 / +.016 / +.007. The seed-42 S4 gains were the favourable end of the seed spread on COCO / NUS.

**Reading.**
- The deploy-only diversity effect is robust: U/N up and pair collision down on all 9 seed-dataset pairs, with retrieval within −.004 on average. Tuple → RAW → BIOG U/N rises at every stage.
- The semantic cost is also real: on COCO and NUS, S4 falls on 2 of 3 seeds, the mean slot-2 / scene own lift falls 8–9 % (COCO) and primary / scene own lift falls 5.8–8.3 % on NUS seeds 43 / 44, and the mean decoding AP misses the −.005 tolerance on 3 / 4 axes on COCO and on 2 / 4 on NUS (slot 2 −.0103, scene −.0057). Flickr passes on the 3-seed means but not on every seed: decoding AP misses the tolerance at seed 42 action (−.0120) and seed 43 scene (−.0096); only seed 44 meets every per-axis AP tolerance.
- NUS: the original seed-42 failure (slot-2 own lift −5.44 %) does not replicate as a 3-seed mean (slot 2 −2.6 %, within the guard). Additional seeds reveal S4 and other-axis losses (S4 −.0182, primary own lift −5.1 %), so the whole recipe still fails; slot-2 decoding AP −.0103 remains a separate loss. This repetition cannot establish whether the original axis-specific value was noise.
- Under the common-model rule a Flickr-only pass is not a candidate. No adoption, extra seeds, alternative K, trained-router restart (RG8 / RGS8 stay closed) or combination follows.

**Correction (2026-11-03 20:49 KST, decision_r4_repeat_completed_20261103; wording only, no rerun, verdicts unchanged).** (1) Flickr: the pass is on the 3-seed means; the first version said "on 3 / 3 seeds" and "Only Flickr keeps every semantic reading", but per-seed decoding AP misses at s42 action and s43 scene. (2) NUS: the first version said the repetition "settles" that the seed-42 slot-2 −5.44 % "was not noise around a pass"; the 3-seed slot-2 mean is −2.6 % and passes, and the failure comes from S4 and primary own lift. (3) COCO scene near rel mean is −1.7 %, not −2.3 %. (4) NUS mean decoding AP misses the tolerance on 2 / 4 axes, not "most". The R4 retirement and the CURRENT selection are unchanged.

---

## 2026-11-03 [6 cells, seed 42, from scratch] Addendum PEV (patch evidence before codeword selection; MEAN vs LSE aggregation of centered-L2 patch–codeword scores): both arms fail the screen guard on 3 / 3 datasets. MEAN (a hard-forward identity to CURRENT with a different gradient path) is worse than CURRENT everywhere (mAP −.035 / −.023 / −.015, S4 −.40 / −.20 / −.16, U/N down). LSE beats MEAN on COCO / NUS (S4 +.16 / +.18, U/N +.14 / +.19) and is the closest arm on NUS (mAP −.006, U/N +.071, pair ×0.62, S4 −.017), but collapses on Flickr (mAP −.075, S4 −.37); no expansion

**Status:** 🔴 negative screen (supervision directive_sib_pev_20261103 section 2, relaying the user's approval). Implemented by a sub-agent of this session in `stagePEV/` (no pinned file edited; I verified the key artifacts). Two changes were made before launch:
- Temperatures: decision_pev_temperature_20261103 replaced the directive's fresh-init calibration with the same rule on the trained CURRENT parent. The fresh-init rule gave τ ≈ .001, ×106–395 below the trained scale, and the 1-epoch fresh-init smoke saturated (LSE loss 80, KL 1464). This was a feasibility correction made after the train-only smoke, with one constant pair per dataset for both arms and no grid.
- Low-mass legacy fallback added for both arms (plan mass < 1e-6).
Pins: `stagePEV/PINS_s42.txt` (+ pre-launch amendment); `stagePEV/CRITIQUE.md`.

**Change (vs the selected parents; same commands, seed, epochs; through `stagePEV/pev_entry.py --pev mean|lse`, `PEV_TAU_SOURCE=trained_parent_reference`).** For the four local slots of the image quantizer call:
- Weights: alpha = plan column / mass.
- Scores: centered-L2 patch–codeword s = (2 v·C − ||C||²) / D.
- Aggregation: MEAN e = Σ alpha s; LSE e = τ_p logsumexp(log alpha + s / τ_p).
- Selection: k* = argmax e; pi = softmax(e / τ_c); STE through pi; the hard forward is one codeword.
- Updates: EMA and commitment on the selected evidence mu; text-code KL and usage read pi.
- Unchanged: global slot, text path, plan.
- Temperatures τ_p / τ_c: COCO .149 / .488, NUS .114 / .367, Flickr .150 / .317.

**Checks.**
- Off parity: 54 / 54 columns.
- MEAN index == legacy nearest-mean (0 / 288 mismatches); MEAN final codes == off.
- The synthetic same-mean / different-patch-set case separates MEAN and LSE.
- One EMA write per image call; repeat and singleton == batch; BIOG 1.0 / 15; slim reload equivalent.
- Low-mass toy PASS.
- Real run: tmux `pev_s42` rc 0, 18:38:32 → 19:44:23; trained 6 / 6, all scorers + view diagnostics + codes; every scorer log shows PEV image calls.

| reading (seed 42, full DB, final BIOG); MEAN / LSE | COCO T10W15 | NUS | Flickr |
|---|---|---|---|
| val mAP@R Δ vs CURRENT (.6260 / .6929 / .7425) | −.0352 / −.0186 | −.0227 / −.0061 | −.0152 / −.0748 |
| U/N Δ (CURRENT .464 / .548 / .536) | −.186 / −.049 | −.116 / +.071 | −.070 / −.050 |
| pair collision (CURRENT 1.47 / 1.34 / 1.96 e-3) | 3.62 / 3.39 e-3 | 1.76 / .82 e-3 | 2.44 / 1.66 e-3 |
| parent same-tuple pairs split / newly merged tuple pairs | .41 / .49 split; 91k / 74k merged | .50 / .72; 48k / 15k | .53 / .82; 11k / 3.4k |
| S4 Δ (CURRENT .594 / .700 / .447) | −.405 / −.248 | −.200 / −.017 | −.157 / −.370 |
| own-lift rel per axis | −37…−47 % / −10, +1, +32, +4 % | −20…−30 % / +0, −21, −24, −26 % | −36, −2, −9, −14 % / −42…−79 % |
| codon-only decoding AP | lower on 4 / 4 (both) | lower on 4 / 4 (both) | lower on 4 / 4 (both) |
| aug0–aug1 5-tuple agreement (CURRENT .44 / .34 / .37) | .55 / .26 | .36 / .20 | .48 / .23 |
| run-mean support / assignment entropy | 5.15 / 3.17 vs 1.43 / 1.76 | 4.79 / 3.85 vs 1.90 / 2.77 | 5.20 / 4.01 vs 3.33 / 3.27 |
| guard | FAIL / FAIL | FAIL / FAIL (LSE: S4, own) | FAIL / FAIL |
| collision metrics improved (U/N up and pair down) | no / no | no / yes | no / no |

**Reading.** Screen guard 0 / 3 for PEV-MEAN and for PEV-LSE; no useful collision claim; seeds 43 / 44 not run.
- **MEAN vs CURRENT** (not a pure aggregation contrast). MEAN picks exactly the legacy codeword for the same inputs, but its STE gradient flows through pi into the patch values and plan. Trained that way, it is worse than CURRENT on every guard reading on every dataset. The changed gradient path / soft assignment alone costs retrieval, uniqueness and slot specificity.
- **LSE vs MEAN** (the matched aggregation contrast: same wiring and temperatures). LSE splits more of the parent's same-tuple pairs and creates fewer new merges on all three datasets.
  - On COCO / NUS it also beats MEAN in mAP (+.017 / +.017), U/N (+.14 / +.19) and S4 (+.16 / +.18).
  - On Flickr it collapses: mAP −.06 and S4 −.21 vs MEAN.
  - So the nonlinear (max-like) evidence aggregation helps separation where it is stable, but not consistently.
- **The closest arm** is NUS LSE: mAP −.006 (within the −.008 guard), U/N +.071, pair collision 1.34 → .82 e-3 (collision metrics improved). It fails on S4 (−.017) and on own lift for three axes (−21 to −26 %).
- Flickr LSE: tuple U/N .633 → .670, but RAW .558 → .534 and BIOG .536 → .486. The tuple diversity gain is not retained downstream (RAW already loses it, so the projection is not isolated as the cause); its pair collision is lower even though U/N is lower — both reported.
- This screen rejects the fixed recipes, not patch-first quantization in general or the OT-bottleneck hypothesis; the SIB screen does not refute the user's semantic false-negative / augmentation-preservation critiques or IB in general (decision_sib_pev_completed_20261103).
- **Limits.** The temperatures are borrowed from the trained CURRENT scale (train-only), with a warm early phase while the codebook grows. Seed 42 only. Soft-loss changes are not read as final-DNA gains. Nothing adopted; working selection unchanged; no test / refit / terminal change.

---

## 2026-11-03 [6 cells, seed 42, from scratch; revision r2] Addendum SIB (semantic-neighbourhood conditional-IB surrogate; SIB0 beta 0 / SIB beta .1): replacing the local instance NT-Xent and the diagonal text-DNA NT-Xent with pseudo-caption-graph multi-positive objectives raises U/N on all three datasets (+.018 to +.232 across both arms) and retrieval on NUS / Flickr (+.004 to +.028) but drops it on COCO (−.06). S4 falls on every dataset; own lift and decoding AP fall on most axes (some individual own-lift / near readings improve); in this multi-change package augmentation agreement falls (5-tuple .34–.44 → .06–.15). Screen guard 0 / 3 for both arms; the beta effect is inconsistent across datasets; no expansion

**Status:** 🔴 negative screen (supervision directive_sib_pev_20261103 section 1, relaying the user's approval). r1 (stopped) was invalid. The exhaustive check found actual negative-mask differences between the running median rule / renormalised runtime and the directed F_right rule / fit space (up to 94,922 pairs on NUS action). Identical-caption pairs marked negative: measured 0. r2 is the implementation repair (`stageSIB/INVALID_r1_manifest.txt`, `stageSIB/r2/PINS_s42.txt`). Supervision reviews: decision_ia_completed_sib_review_20261103, review_sib_r2_pev_launch_20261103 (r2 source PASS).

**Change (vs the selected parents; same commands, seed, epochs, caches; through `stageSIB/r2/sib_entry.py`).**
- Graph (opt rows only), per local axis:
  - float32 unit whitened caption features, stored and read unchanged at runtime;
  - qcos = round(float64 dot, 1e-7); F_right = empirical right CDF over <= 100000 seed-42 pairs;
  - positive = reciprocal top-8 (stable tie break) AND F_right >= .995; negative F_right <= .5; else unknown.
- Loss (the original lambda_cibhash_ntxent and lambda_text_hash_ntxent are zeroed in the base criterion; every other term unchanged):
  - (lambda_cib / 5) global visual-token NT-Xent between caption-free aug0 / aug1 forwards (no EMA);
  - (lambda_cib · 4 / 5) local graph multi-positive on the clean pre-VQ local tokens;
  - lambda_text_hash × symmetric image-text multi-positive on the RAW 64-codon distributions (√-dot / .1);
  - beta × R / log 2, with R = pair JS of the live codon distributions on trusted edges.
- Sampler: half of each batch = trusted-edge endpoints (equal quotas over axes with unused edges, each edge at most once per epoch), the rest a running fill; clean main forward (EMA once). UOT teacher / student kept.

**Checks.**
- Default-off parity of the overlay: 54 / 54 columns × 2 epochs.
- Unit tests:
  - q64 / JS / masked gradients / sampler;
  - tie example knots [0,1,1,1] → cos 1 not negative;
  - relation == direct right-CDF on 20 batches × 4 axes; identical-caption pairs never negative.
- Model smoke: EMA / revival +1 / +0, routing text + student plan, beta components equal (total diff .1 R), eval repeat identical, BIOG 1.0 / 15.
- Real run: tmux `sib_r2_s42` rc 0, 18:29:46 → 19:34:08; trained 6 / 6, scored 24 / 24 + 6 view diagnostics. The summarizer has completion guards (graph coverage, decoding / near, view, R / entropy, CURRENT inputs).

Graph coverage (rows with ≥ 1 trusted edge), primary / slot 2 / action / scene:
- COCO .64 / .22 / .05 / .35; NUS .77 / .03 / .12 / .30; Flickr .87 / .006 / .06 / .09.
- Flickr condition (83 edges) leaves the compression mechanism effectively untested on that axis. Identical-caption coverage is an arbitrary subset by tie order.

| reading (seed 42, full DB, final BIOG); SIB0 / SIB(β .1) | COCO T10W15 | NUS | Flickr |
|---|---|---|---|
| val mAP@R (CURRENT .6260 / .6929 / .7425) | −.0620 / −.0612 | +.0072 / +.0041 | +.0279 / +.0275 |
| U/N (CURRENT .464 / .548 / .536) | +.092 / +.063 | +.232 / +.171 | +.052 / +.018 |
| pair collision (CURRENT 1.47 / 1.34 / 1.96 e-3) | 1.48 / 1.75 e-3 | .17 / .30 e-3 | 1.96 / 1.69 e-3 |
| largest bucket (CURRENT 105 / 212 / 72) | 160 / 134 | 43 / 57 | 119 / 100 |
| S4 (CURRENT .594 / .700 / .447) | −.257 / −.271 | −.102 / −.022 | −.102 / −.282 |
| worst own-lift rel | −38 % / −27 % | −37 % / −21 % | −48 % / −69 % |
| codon-only decoding AP | lower on 4 / 4 axes (both arms) | lower on 4 / 4 (both arms) | SIB0 lower on 3 / 4 (slot 2 +.002); SIB lower on 4 / 4 |
| aug0–aug1 5-tuple / local-12 BIOG agreement (CURRENT .44 / .48, .34 / .40, .37 / .43) | .15 / .23, .15 / .29 | .06 / .11, .06 / .16 | .15 / .29, .13 / .29 |
| last-epoch R (β 0 / β .1); q entropy (of 4.16) | .053 / .038; 1.4–1.8 | .159 / .087; 2.0–2.7 | .105 / .073; 1.6–2.4 |
| guard | FAIL / FAIL (mAP, S4, own) | FAIL / FAIL (S4, own) | FAIL / FAIL (S4, own) |
| collision metrics improved (U/N up and pair down) | no / no | yes / yes | yes (pair −.003e-3) / yes |

**Reading.** Screen guard 0 / 3 for SIB0 and for SIB; no useful collision claim (it needs the guard); seeds 43 / 44 not run.
- The objective package (graph positives replacing instance / diagonal targets) spreads the codes: U/N rises everywhere, NUS buckets split (largest 212 → 43), and retrieval improves on Flickr (+.028) and NUS (+.004 to +.007). On COCO, U/N rises while pair collision and the largest bucket worsen, so U/N alone is not a collision solution.
- But COCO retrieval falls by .06, and slot specificity (S4, own lift, decoding AP) falls on every dataset. This is the trade the guard forbids.
- Augmentation agreement falls in this package (5-tuple .34–.44 → .06–.15). The CURRENT comparison changes the clean input, the graph objectives, the sampler and the EMA schedule together, so removing the local augmented positives was not isolated as the cause. Because augmentations can change axis content, view agreement is descriptive, not an extra invariance gate (narrowed 2026-11-03, decision_sib_pev_completed_20261103).
- β effect (SIB − SIB0, the matched control): mAP ≈ 0 (−.003 to +.001), U/N lower (−.03 to −.06). S4 is inconsistent: COCO −.014, NUS +.080, Flickr −.180. The R term lowered R as intended but did not give a consistent semantic gain.
- Limits: R is a conditional-IB surrogate on RAW soft codons under pseudo-caption edges (not the true semantic I(X;C|S), not final-BIOG MI). The global visual-token NT-Xent is a retrieval surrogate, not full-DNA sufficiency. Lower soft losses are not read as final-DNA improvement.
- Nothing adopted; working selection unchanged; no test / refit / terminal change. r1 runs are kept unused (manifest).

---

## 2026-11-03 [사용자 문제 제기·코드 감사 완료] 의미 축에 맞지 않는 증강·instance contrastive 가정과 정보 병목의 역할 재정의

**Status:** 🟡 완료된 분석 기록. 사용자가 제기한 문제와 후속 코드 검증에서 확인한 설계상 원인을 기록한다. 새 모델의 성능 향상이나 최종 원인별 기여율을 입증한 기록은 아니다. 포트폴리오에서는 **사용자의 문제 정의·설계 판단**과 **후속 코드 감사·실험의 확인 범위**를 구분해 사용한다.

**추가 범위.** 기존 10-05 설계 기록의 instance 목표·pre-VQ 적용 위치, 10-07의 duplicate-caption false negative, 10-28 R2 진단과 가설 철회, 11-01 충돌 분해, 11-03 IA·GR·수정된 FN 수치는 이미 기록되어 있다. 여기에는 빠져 있던 사용자 문제 제기의 맥락, 의미 보존 조건, 목적함수의 충돌을 설명하는 수식과 설계 원칙만 추가한다. 기존 결과표를 다시 만들거나 진행 중인 실험을 성공 사례로 기록하지 않는다.

### 1. 사용자 지적: 같은 원본의 augmented view라도 해당 의미 축의 positive는 아닐 수 있다

**문제 제기.** 사용자는 두 증강에서 코돈이 달라지는 현상을 보고, 단순히 출력 일치율을 높이기 전에 “색처럼 slot을 설명하는 요소가 augmentation으로 바뀐다면 그 두 view를 positive로 둘 수 있는가?”를 점검하도록 요청했다. 이는 증강 강도의 조정에 앞서 **무엇에 대한 불변성을 학습해야 하는가**를 다시 정의한 지적이다.

**코드로 확인한 원인.** 현재 cache의 두 증강은 아래 변환을 포함하지만, 기존 local instance NT-Xent는 같은 이미지 ID의 두 view를 각 local slot에서 positive로 연결한다. 해당 slot의 객체·조건이 두 view에 모두 남아 있는지 확인하는 visibility/meaning-preservation mask는 없다. 같은 이미지의 축별 caption도 재사용하므로, crop에서 증거가 사라져도 원본 caption의 목표가 그대로 주어질 수 있다.

| 실제 변환 | 의미 보존 가정이 깨질 수 있는 경우 |
|---|---|
| RandomResizedCrop, 면적 비율 .5–1.0 | 주·보조 객체, 행동의 상대 객체, 장면 문맥이나 하늘이 crop 밖으로 사라짐 |
| HorizontalFlip, 확률 .5 | 좌우 관계, 진행 방향 등 방향성 요소가 바뀜. 일반적인 객체 종류까지 항상 바뀌는 것은 아님 |
| ColorJitter(.4, .4, .4, .1), 적용 확률 .8 | 색·밝기·조명 및 시간대/하늘 상태를 판단하는 시각적 단서가 변함 |
| Grayscale, 확률 .2 | 색 정보가 제거되어 색에 의존하는 조건 구별이 어려워짐 |

근거: [`extract_clip_features.py`](../extract_clip_features.py)의 `_build_aug_transform`, [`train_siglip2.py`](../train_siglip2.py)의 cached paired-view 전달, [`loss_siglip2.py`](../loss_siglip2.py)의 `_loss_cibhash_visual_per_codebook`. Clean cache는 deterministic resize·normalization 경로다. 증강 두 view는 cache 생성 때 만들어 저장되며 학습 forward마다 새로 추첨되는 것이 아니다. 기존 IA 항목의 동일 입력 재실행 진단은 결정론적 출력을 확인했으므로, 증강 간 코돈 차이를 곧바로 무작위 decoder의 증거로 해석할 수 없다.

**확인된 설계 결론.** 축 m에서 positive 불변성을 요구하려면 관측 가능한 요소 S_m이 보존되어야 한다: `S_m(T1(x)) = S_m(T2(x))`. 객체 종류는 같아도 색이 바뀐 경우, 객체 축과 색 관련 축의 positive 판정은 달라질 수 있다. 보존 여부가 불명확한 쌍은 그 축의 positive에서 제외할 수 있으며, 곧바로 negative로 바꾸는 것도 정당화되지 않는다. Clean 이미지–해당 축 텍스트, 또는 같은 요소를 가진 서로 다른 clean 이미지의 관계도 positive의 출처가 될 수 있다. [InfoMin](https://proceedings.neurips.cc/paper/2020/file/4c2e5eaae9152079b9e95845750bb9ab-Paper.pdf)의 task-relevant information 보존 원칙과 부합한다.

**입증 범위.** 실제 변환과 무조건적 positive 연결은 확인했다. 각 변환이 의미를 바꾼 이미지의 비율, 그리고 그것이 관측된 코돈 불일치·검색 손실의 몇 %를 설명하는지는 아직 측정하지 않았다. “모든 증강은 잘못됐다” 또는 “증강만 고치면 충돌이 해결된다”는 결론은 아니다.

### 2. 사용자 지적: instance NT-Xent의 negative 정의가 같은 요소의 local codeword 공유 목표와 충돌한다

**문제 제기.** 사용자는 “비슷한 객체를 가진 다른 이미지는 해당 codon에서는 공유되어야 하는데, 현재 손실은 이들을 negative로 밀어낸다”는 점을 정보이론 관점에서 지적했다. 연구 목표는 각 local slot이 이미지 ID를 독립적으로 식별하는 것이 아니라, 그 slot의 요소를 보존하고 같은 요소끼리 표현을 공유하게 하는 것이다.

**코드·수식으로 확인한 원인.** 기존 선택 recipe의 `cibhash_local_target=instance`에서는 같은 원본의 다른 view 하나만 positive다. 다른 이미지의 같은-slot 표현은 요소가 같아도 negative 분모에 들어간다. 캡션 유사도에 따른 dynamic temperature는 가중 강도를 바꾸지만, 이를 positive로 바꾸거나 분모에서 제거하지 않는다. 슬롯별 NT-Xent를 다음과 같이 쓰면:

\[
L_i^m=-\log\frac{\exp(s_{ip}^m/\tau_{ip}^m)}{\sum_{a\ne i}\exp(s_{ia}^m/\tau_{ia}^m)},\qquad
\frac{\partial L_i^m}{\partial s_{ij}^m}=\frac{P_{ij}^m}{\tau_{ij}^m}>0\quad(j\text{는 negative}).
\]

여기서 s는 시각 표현의 cosine, p는 같은 이미지의 다른 view, P는 분모 softmax 확률이며, 캡션으로 정한 temperature를 고정한 편미분이다. 따라서 동일 요소를 가진 다른 이미지 j도 **해당 슬롯 표현의 유사도를 낮추는 방향의 손실 압력**을 받는다. 두 이미지의 주 객체가 모두 개여도 이 항은 같은 개의 의미를 공유하도록 묶어 주지 않는다. 이것이 사용자가 지적한 semantic sharing과 instance discrimination 사이의 목적 충돌이다.

적용 위치는 정확히 구분한다. 주 CIBHash NT-Xent는 hard codeword ID나 최종 DNA가 아니라 **VQ 전 `semantic_visual_tokens` 계열**에 걸린다. 따라서 확인된 사실은 “codebook에 들어갈 표현 공간에서 같은 요소를 밀어내는 항이 존재한다”는 것이다. 서로 멀어진 token도 같은 Voronoi 영역 안에 있으면 같은 codeword를 받을 수 있으므로, 이를 “같은 요소의 동일 codeword 배정이 불가능하다”로 확대할 수 없다. 별도의 local text–DNA diagonal contrastive도 동일 이미지의 캡션만 positive로 두는 경로이므로, 의미적 positive 재정의는 두 항을 함께 점검해야 한다. 코드 근거는 `_loss_cibhash_visual_per_codebook`, `forward`의 `_cibhash_pair`와 text–DNA 대조학습 경로다.

**정보이론적 재정의.** local 코돈 C_m에는 축 요소 S_m을 예측하는 정보를 남기되, 같은 요소 내에서 불필요한 이미지별 차이는 줄이는 것이 목표다. 개념적으로는 `I(C_m; S_m)` 보존과 `I(C_m; X | S_m)` 제한을 구분한다. 전체 DNA D는 검색에 필요한 이미지 차이를 보존해야 하므로 local 공유와 전체 코드 구별을 동시에 평가한다. 모든 코돈에서 instance를 밀어내거나, 전체 코드의 정보를 무조건 줄이는 것은 이 역할 분리를 직접 표현하지 못한다. 이 식은 설계 목표이지 현재 모델에서 실제 의미 MI를 측정했다는 주장은 아니다.

**수정 원칙과 근거.** 같은 축의 텍스트 관계를 이용한 cross-image multi-positive와 불확실한 쌍의 제외를 검토한다. 유사도 [0,1] 값은 affinity이며, 보정 없이 “같은 요소일 확률”로 해석하지 않는다. X-CLR의 caption similarity graph와 DUH-EG의 text-guided hashing은 관련 선례다. [X-CLR](https://arxiv.org/abs/2407.18134), [DUH-EG](https://proceedings.mlr.press/v267/song25h.html). 새 목표를 추가하면서 기존의 반대되는 local instance 항을 그대로 남기는지까지 확인해야 한다.

**입증 범위.** 목적함수 수준의 충돌은 확인됐다. 수정된 FN 진단과 한계는 위 IA 항목을 참조한다. 이것이 전체 DNA 충돌이나 약한 행동 축의 주원인이라는 인과적 결론은 아직 없다. 특히 10-28 R2에서 철회한 “NT-Xent 때문에 모든 slot이 공통 전역 요약만 담는다”는 설명을 되살리지 않는다. 기존 local instance 삭제·dense soft-target 시도의 실패도 여전히 유효하며, 단순 삭제가 해결책으로 검증된 것은 아니다.

### 3. 사용자 문제 제기로 명확해진 추가 설계·검증 원칙

- **의도한 local 공유와 불필요한 전체 DNA 충돌을 구분한다.** 사용자의 “비슷한 요소는 같은 부분 코드, 전체 이미지는 필요한 만큼 구별”이라는 목표에 따라, 한 slot의 같은 codeword/codon은 성공일 수 있지만 서로 구별해야 할 이미지의 5-codeword tuple 전체 일치는 별도 문제다. 기존 11-01 충돌 분해 결과는 재기록하지 않는다. 그 결과를 이용해 확인한 제약은, 추가 시각 정보 없이 동일 tuple만 받는 결정론적 후단 함수는 이미 합쳐진 두 입력을 분리할 수 없다는 것이다. codeword→codon 매핑·BIOG projection만 바꿔 앞단 정보 손실을 복원할 수 있다고 가정하지 않는다.
- **손실 이름보다 적용 tensor·positive 정의·KL의 두 분포를 확인한다.** 사용자의 “DNA에 NT-Xent와 KL을 적용해야 하지 않는가?”라는 질문은 실제 경로 감사로 이어졌다. NT-Xent를 DNA로 옮기는 것만으로 IB 압축 항이 생기지는 않는다. 두 augmented view의 일관성 KL, text→codeword 분포 증류 KL, 의미 조건부 정보 압축은 목적과 입력 분포가 다르다. 현 `visual_token` 분기는 별도 bit-KL 옵션 없이 CIBHash KL을 0으로 반환하므로 lambda만 올려 의도한 항이 활성화됐다고 가정해서도 안 된다. 반면 “과거 DNA NT-Xent 실패는 KL을 껐기 때문”이라는 원인은 대응 대조 실험으로 입증되지 않았으므로 확인된 원인 목록에 넣지 않는다.
- **축 간 경쟁을 없애도 의미적 분리는 자동으로 생기지 않는다.** 사용자는 독립 attention 제안에 대해 각 slot이 유사해질 위험을 먼저 제기했다. 기존 IA 완료 기록은 이 위험을 무시할 수 없음을 보여 주는 구체적 사례다: 해당 구성에서 높은 view 일치율과 함께 slot-specificity·다양성이 악화됐다. 따라서 reader 독립성, 증강 안정성, 의미적 구별력을 서로 다른 조건으로 평가한다. 다만 해당 결과는 여러 변경을 포함한 IA 구성의 결과이며 “OT 제거 자체가 원인” 또는 “독립 attention은 항상 실패”를 입증하지 않는다.

**포트폴리오에 사용할 수 있는 기여 서술.** “해석 가능한 조합적 코드라는 목표를 기준으로 기존 instance contrastive 학습의 positive/negative와 augmentation 가정을 재검토했다. 같은 요소를 가진 다른 이미지를 밀어내는 목적함수상의 충돌과, 증강이 의미 축의 증거를 바꿀 수 있는 무조건적 positive 연결을 코드·수식으로 확인했다. 이를 바탕으로 local 의미 공유와 전체 코드 구별의 역할을 분리하고, 최종 코드에서 의미·검색·충돌을 함께 검증하도록 문제를 재정의했다.” 성능 향상과 인과적 기여율은 후속 대조 실험으로 따로 입증해야 한다. 감독 코드 감사에서 발견한 FN 집계 오류나 SIB CDF 동률 처리 오류는 사용자가 직접 발견한 항목으로 귀속하지 않는다.

---

## 2026-11-03 [3 cells, seed 42, from scratch] Addendum IA (independent attention reader: frozen CLIP dense keys, one image-only 512-d query in training and deployment, adapter values, patch-direction softmax tau .01, no UOT / top-p / plan / Wasserstein loss): codes become much more augmentation-stable but far less diverse and less slot-specific — U/N −.160 / −.252 / −.087, pair collision ×2.2 / ×2.4 / ×1.4, S4 −.30 / −.36 / −.20, retrieval −.005 / −.008 / −.010; screen guard 0 / 3; no expansion

**Status:** 🔴 negative screen (supervision directive_independent_attention_20261103.txt relaying the user's "독립 attention을 먼저 시도해보자"; tau changed once to .01 by decision_ia_tau_launch_20261103 after a pre-training check, see below). Pins: `stageIA/PINS_s42.txt` (launch sources, split ids, commands; post-run summarizer appended).

**Change (one structure package, from scratch; the parents' exact commands otherwise).**
- Keys: K = frozen CLIP visual_projection(post_layernorm(dense half)), 512, under no_grad (`--routing_space clip_dense`).
- Query: FreeAnchorRouter(512, 4) on K.detach(), image-only, used for EVERY training and deployment forward; not detached, so the main loss reaches it. Captions are targets only: anchor distillation to the raw CLIP 512 captions (lambda 1, has_text rows).
- Values: visual_adapter(residual half), 768. A = softmax over patches of <Q/|Q|, K/|K|> / tau, z_m = sum_n A[m, n] V_n. Each axis reads independently (no axis normalisation), padding mask only.
- Removed with the reader: UOT, adaptive top-p, lambda_plan_distill (1 → 0), lambda_wasserstein (.15 → 0). lambda_cibhash_kl stays 0; every other loss weight unchanged.
- Implementation: `stageIA/ia_reader.py` + `ia_entry.py --ia 1 --` (no pinned source edited). The IA mode is not in args.txt: every load must go through the entry (loading without it silently runs Sinkhorn and gives different codes — measured).

**Pre-training temperature check (before the 3 cells).** With the directive's tau .1, the reader was nearly uniform: CLIP dense keys within an image have mean pairwise cos .82, so cos(q, k_n) varies little over patches (sd .03, max−min .12). On 32 train rows, effective patches out of 196: caption target 185, 1-epoch student 186, fresh student 178. At tau .01 (1 / CLIP logit scale 100; a reference scale, not a proven optimum): 70 / 78 / 37. Changed once to .01 for all datasets / train / eval; no grid.

**Checks.**
- Default-off parity: the Flickr parent command through `ia_entry --ia 0` for 1 epoch == the parent's epoch-0 log.csv row (54 / 54 columns).
- smoke_ia (a)–(e) true at tau .1 and .01:
  - repeat and singleton == batch;
  - per-axis weights sum to 1, and other axes are unchanged when one query is perturbed;
  - the plan is identical with captions present / shuffled / absent;
  - finite non-zero gradients on query and values; dense keys no_grad; the caption target is attached;
  - 5 × 64 codewords, valid 15 nt.
- Real run: tmux `ia_s42` rc 0, 17:17:49 → 17:54:37; trained 3 / 3; 12 / 12 scorers + 3 / 3 view diagnostics; every scorer log shows reader calls.
- Completion summarizer (bf7099ec): finite validity, CURRENT + IA view diagnostics present with the same-input repeat identical, "collision metrics improved" separated from a guard-passing claim. Same verdicts as the launch summarizer.

| reading (seed 42, full opt_train DB, final BIOG) | COCO T10W15 | NUS | Flickr |
|---|---|---|---|
| val mAP@R CURRENT → IA | .6260 → .6210 (−.0051) | .6929 → .6846 (−.0082) | .7425 → .7329 (−.0096) |
| U/N | .464 → .304 (−.160) | .548 → .297 (−.252) | .536 → .449 (−.087) |
| pair collision | 1.47e-3 → 3.30e-3 | 1.34e-3 → 3.24e-3 | 1.96e-3 → 2.82e-3 |
| singleton fraction / largest bucket | .351 / 105 → .210 / 140 | .435 / 212 → .202 / 135 | .428 / 72 → .331 / 100 |
| S4 | .594 → .295 | .700 → .339 | .447 → .245 |
| own lift rel per axis (primary / slot 2 / action / scene) | −48 / −37 / +26 / −38 % | −33 / −36 / −36 / −13 % | −43 / +1 / −8 / −9 % |
| codon-only decoding AP | lower on 4 / 4 axes | lower on 4 / 4 | lower on 4 / 4 |
| aug0–aug1 agreement 5-tuple / local-12 BIOG / BIOG-15 (256 fixed half-A rows) | .44 / .48 / .46 → .72 / .82 / .75 | .34 / .40 / .37 → .61 / .73 / .63 | .37 / .43 / .40 → .53 / .63 / .56 |
| IA attention over the run: effective patches / max weight | 108.9 / .032 | 107.2 / .030 | 109.6 / .031 |
| guard (mAP ≥ −.008, U/N ≥ −.05, S4 ≥ 0, own ≥ −5 %, validity) | FAIL (U/N, S4, own) | FAIL (all but validity) | FAIL (all but validity) |

**Reading.** Screen guard 0 / 3; collision metrics did not improve anywhere; seeds 43 / 44 not run.
- The single image-only reader made the codes far more stable across the two augmentations, but much less diverse and much less slot-specific. Over training each axis read ~108 of 196 patches (max weight ≈ .03), i.e. broad, overlapping regions. The higher view agreement occurs together with many fewer distinct codes, so it is not an independent gain.
- Scope (directive): this is the effect of the whole package (dense keys + one image-only reader + dropping the OT / plan losses it no longer needs). It is not the causal effect of removing OT. A matched UOT control on the same Q / K / V was not run.
- Nothing adopted; working selection unchanged; no test / refit / terminal change.

**Side diagnostics (no training, same day).**
- View mismatch, CURRENT (`stageIA/view_diag.py`, 256 fixed half-A rows; adopted by supervision as conditional evidence):
  - re-running the same cached input gives identical tokens / codewords / RAW / BIOG;
  - per-slot codeword agreement between aug0 and aug1 is .70–.92;
  - the codeword disagreement rate is highest in the lowest min-VQ-margin tercile, and the middle tercile also contributes;
  - no case of the same codeword with a different RAW codon;
  - the global-first BIOG creates global-codon disagreements on 33–43 / 256 rows (net of removals: 37 / 43 / 31);
  - the causal shares (crop content vs boundary sensitivity) were not measured.
- False-negative mass, CURRENT (`stageFN/fn_mass.py` 3251eef7; v1 ab872acb withdrawn: it averaged mass and count over different anchor populations, giving ×1.8–5.6). Matched population = all covered anchor views (2 per image, 1024 images):
  - same-element negatives are 1.8–13.8 % of negatives by count and 4.5–23.4 % of the dynamic-tau negative softmax mass (×1.6–2.8);
  - P(same codon | same element) .11–.35 vs .02–.05 for pairs with no shared element.
  This is a descriptive similarity of same-element pairs only. It is not causal gradient attribution, not a main-bottleneck claim and not ground-truth equivalence; the elements come from the training pseudo-captions (caption-supervised).

---

## 2026-11-03 [6 heads, seed 42; 200 steps each] Addendum GR (global residual): a global-codon head that reads only the part of the pre-VQ global feature NOT explained by the four final local codons (GR) separates far more collisions than the matched head on the whole feature (G) — pair collision ÷2.9 / ÷2.9 / ÷1.6, 72 / 72 / 53 % of the parent's same-tuple pairs split — but loses retrieval on all three datasets (−.049 / −.029 / −.029; GR − G −.037 / −.034 / −.027) and its global codon agrees across two augmentations of the same image far less often (.56 / .53 / .67 vs CURRENT .77 / .69 / .76); G moves retrieval −.012 / +.005 / −.003; seed-42 gate GR 0 / 3, G 0 / 3; no expansion

**Status:** 🔴 negative screen (supervision directive_global_residual_20261103.txt, relaying the user's explicit approval "네 의미 코돈이 설명하지 못한 차이를 global 코돈이 맡게 하기 — 바로 실험해보자"; the 11-02 residual HOLD lifted for this screen only). The fixed setting was written in the directive before any run. Pins: `stageGR/PINS_s42.txt` (launch sources, split ids, parent checkpoints, R formula, command; post-run summarizer hash appended). Source review: gr_source_review_20261103.txt (core implementation PASS; summary-only completion guard requested and applied).

**Change (parent + one stage, two matched arms).** Parents: COCO T10W15 N44 e044, NUS / Flickr v6 base N9 e009, seed 42; every parent parameter, EMA and buffer frozen.
- Per image-only view: parent RAW → global-first BIOG p = (p_g, s); s = the parent's FINAL local 12 nt, kept exactly. g = parent pre-VQ global token quantizer_input[:, 0].
- R (fit once on opt_train half A, views clean + aug0 + aug1, each view paired with its own final local codons; saved before any head): phi(s) = 4 × 64 local-codon one-hots; y = (g − mu_g) / s_A with s_A = sqrt(mean ||g − mu_g||² / 768); X = phi − mu_phi; (X'X/n + .001 I) W = X'Y/n (float64).
- G input = y; GR input = r = y − XW (same s_A, no re-normalisation). Neither arm receives s, codeword ids or image ids as features.
- H (both arms): 768 → 128 → GELU → 64, last layer zero, identical init; logit = .01·1[g = p_g] + H, infeasible codons masked → step 0 == CURRENT; final = [codon(argmax), s].
- Training: both arms in one process on the same batches, independent Adam 1e-4, wd 0; masked softmax (T 1) STE on the global 3 nt, local constant; `_loss_ntxent_dna` on the full 15 nt, tau .3, 200 steps, batch 64, half A, last step. No KL.

**Tools.** `stageGR/gr.py`, `eval_gr.py` (CURRENT / G / GR in one CPU run), `gr_score.py` (unchanged scorers, one arm on), `run_gr.sh` (tmux `gr_s42`, 15:48–16:00, rc 0), `summarize_gr.py` → `SUMMARY_GR_s42.md`. Bundle: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageGR_global_residual_20261103` (R + heads ~3 MB per dataset, summaries, eval JSONs, logs, sources). stageDGH untouched.

**Checks.**
- Smoke (20 steps, 3 datasets): step 0 == CURRENT (batch and singleton) for both arms; local 12 nt exact; parent state unchanged, no parent gradient; only H gets finite gradients (step 1: last layer only); validity 1.0 / 15; BIOG re-apply identity; R and H fit rows in half A; identical head init; singleton == batch after training.
- Identity controls: eval_gr with the initial heads gives G == GR == CURRENT exactly (RC-P values reproduced); offline_mideval through gr_score with the initial GR head == CURRENT exactly.
- Real run: trained 3 / 3, scored 27 / 27, 24 scorer logs all clean (patch calls > 0, local mismatches 0, BIOG re-apply changes 0).
- Completion guard (summarizer 4a3d94b2, re-summary of existing artifacts only): eval controls 13 / 13, training controls 15 / 15, every gate input present and finite on 3 / 3 datasets. The launch summarizer (c2a081ce) gave identical criteria and verdicts on 6 / 6 dataset-arms.

| reading (seed 42, DB = half B) | COCO T10W15 | NUS | Flickr |
|---|---|---|---|
| val mAP@R CURRENT | .5887 | .6470 | .7417 |
| Δ G / Δ GR | −.0115 / −.0486 | +.0051 / −.0290 | −.0025 / −.0291 |
| final-DNA U/N CURRENT → G / GR | .547 → .566 / .695 | .623 → .589 / .696 | .612 → .622 / .623 |
| pair collision CURRENT → G / GR | 1.43e-3 → 1.35e-3 / .47e-3 | 1.50e-3 → 1.53e-3 / .52e-3 | 1.92e-3 → 1.66e-3 / 1.20e-3 |
| largest bucket CURRENT → G / GR | 55 → 50 / 27 | 123 → 123 / 50 | 36 → 35 / 22 |
| rows whose global codon changed G / GR | .842 / .962 | .833 / .945 | .727 / .920 |
| parent same-5-tuple pairs separated G / GR | .180 / .721 of 12,404 | .222 / .721 of 8,569 | .270 / .526 of 3,133 |
| CURRENT same-DNA pairs separated / new collision pairs, G | .194 of 14,486 / 2,023 | .216 of 16,735 / 3,985 | .295 of 4,865 / 780 |
| same, GR | .719 / 666 | .735 / 1,350 | .527 / 736 |
| aug0–aug1 global-prefix agreement CURRENT / G / GR | .766 / .784 / .559 | .687 / .752 / .534 | .756 / .768 / .674 |
| aug0–aug1 full 15-nt agreement CURRENT / G / GR | .479 / .454 / .349 | .382 / .379 / .286 | .452 / .424 / .405 |
| S4 / own lift / P(share \| d = 1) | identical | identical | identical |
| decoding AP | identical | identical | identical except GR primary .408 → .409 |
| gate G | FAIL (mAP) | FAIL (U, pair) | FAIL (mAP) |
| gate GR | FAIL (mAP) | FAIL (mAP) | FAIL (mAP) |

R technical diagnostics (fixed before heads; not used for any choice): R² half A .515 / .426 / .384, out-of-fit half B .487 / .407 / .328; |r| / |y| .68 / .75 / .78; aug0–aug1 cosine on half B y .94 / .92 / .93 vs r .81 / .81 / .85; the final local 12 nt is equal across the two augmentations on only .51 / .42 / .49 of half-B rows. Training-log hard loss, first 20 → last 20 steps (different batches; log only): G 2.928 → 2.935, 3.107 → 3.141, 3.040 → 3.062; GR 2.934 → 3.035, 3.119 → 3.230, 3.056 → 3.161.

**Reading.** Seed-42 gate GR 0 / 3, G 0 / 3 → the expansion-review condition is not met; seeds 43 / 44 not run. Supervision decision_gr_completed_20261103: fixed G200 / GR200 retired, no 43 / 44, no further KL / shuffled-c / scale / step grid; working selection unchanged.
- GR − G (the residual intervention as defined): retrieval −.037 / −.034 / −.027 on 3 / 3; U/N +.129 / +.108 / +.001; pair collision lower on 3 / 3. Under the same head, budget and batches, reading y − XW(c) instead of y makes the global codon split many more images apart and makes the code worse for retrieval.
- Collision reduction co-occurs with reduced augmentation agreement, consistent with an instability hypothesis (narrowed 2026-11-03, decision_gr_completed_20261103). GR's global prefix agrees across aug0 / aug1 on .53–.67 of half-B rows, vs .69–.77 for CURRENT and .75–.78 for G. The local suffix differs between views on about half the rows, so XW differs between views, and the residual is less view-consistent than the whole feature (cos .81–.85 vs .92–.94). The separated pairs are different-image clean-DB pairs; same-image augmentation disagreement is a different population. How much of the pair splitting or of the retrieval loss this explains was NOT measured. Not every diversity reading improves: Flickr GR singleton fraction −.008.
- Positive mechanism signal kept (supervision): the residual input splits the parent's same-tuple pairs (.721 / .721 / .526) far more than the matched G head (.180 / .222 / .270). The trade is retrieval on 3 / 3. Higher uniqueness alone is not evidence of useful information. This is a negative adoption result for the fixed G200 / GR200 arms, not a proof that residual representations or DNA NT-Xent cannot work.
- G alone is close to CURRENT: retrieval within −.012 / +.005, unique / pair mixed, prefix view agreement slightly up.
- Scope (supervision): a GR − G difference describes the head on y − XW(c), including the suffix-dependent shift and the changed input geometry. It is not evidence about "independent new information". A smaller residual norm changes the optimisation geometry; no proportional-update claim. No shuffled-c or normalisation arm is authorised or run.
- Reference only (different input and scale, not a matched control): DGH (head on [unnormalised z0 ; onehot(s)]) moved retrieval −.015 / +.020 / +.010.
- Semantic readings are unchanged by construction (local fixed), except the noted +.001 decoding AP. Whole-DNA composition / generalisation readings are not claimed unchanged.
- Nothing adopted; working selection unchanged; no test, terminal, refit or pin change; no checkpoint deleted.

---

## 2026-11-03 [6 cells, seeds 42–44] Addendum P5W: on the SELECTED recipe (COCO T10W15 N44, Flickr N9) the axis-permutation control FOLLOWS on 3 / 3 seeds — under the joint four-axis permutation the primary-object code meaning moves to slot 4 (R[slot4, primary] +1.11 / +.95 / +.95 and +.70 / +.68 / +.88), and the slot-2 axis moves to slot 1; with the reused NUS N9, all three selected models now have the interventional P5 evidence; COCO action is the one axis that does not follow (descriptive)

**Status:** 🟢 evidence for the paper claim on position meaning (supervision decision_rgs8_completed_p5w_20261103.txt §3; protocol fixed before any cell, reply 01:49). Not a new model candidate; not a fix for unique / retrieval / weak axes / composition.

**Cells.** The selected parents' exact commands (stageV6/cmds_lam/td1_coco_V6c1fK64apG0PSLT10W15_N44_s*, stageV6/cmds_v6f/td1_flickr_V6fK64apG0PS_N9_s*) with only the tag changed and `--text_slot_permutation 1,2,3,0` appended. This is the same form as the earlier P arms. From scratch on the pinned tree, plain trainer.

**Scoring.**
- `stagePD/slot_axis_matrix.py` under `stageRA/postbio_score.py --mode BIOG` with the P15B arguments and canonical reference axes, on the 6 permuted finals and the 6 selected parents (exact selectors).
- NUS N9 reused from P15B.
- `stageP5W/run_p5w.sh` (tmux `p5w`, 01:49–02:35) and `summarize_p5w.py` (sha256 947a13c6…, with the NUS T .15 fix and the parent-matrix guard from p5w_source_review) → `stageRA/SUMMARY_P5W.md`.
- Bundle: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageP5W_permutation_20261103`.
- Checks: 6 / 6 trained; 12 / 12 matrices, all finite; BIOG fired in every log.

| P15B rule (unchanged) | R[slot4, primary] | R[slot1, primary] | T | primary | slot-2 axis move |
|---|---|---|---|---|---|
| COCO T10W15 N44 | +1.113 / +.945 / +.951 | −.509 / −.262 / −.127 | .18 | FOLLOWS 3 / 3 | yes |
| Flickr N9 | +.704 / +.676 / +.881 | −.997 / −.759 / −.864 | .10 | FOLLOWS 3 / 3 | yes |
| NUS N9 (reused P15B) | +.772 / +.441 / +.787 | −.767 / −.673 / −.783 | .15 | FOLLOWS 3 / 3 | yes |

**Descriptive four-axis reading** (not a predeclared rule; R at the axis's new slot vs its original slot, all seeds):
- COCO: primary, other object and scene move (scene at slot 3 +.648 / +.871 / +.593). Action does not move (slot 2 −.005 / −.654 / −.266); the selected parent's own action R is also near zero (+.054 / +.302 / +.028).
- Flickr: all four axes move (scene weakest: +.595 / +.113 / +.380).
- NUS: all four axes move.

**Reading** (supervision decision_p5w_completed_20261103: adopted as position-meaning evidence; working model unchanged).
- Under the joint four-axis permutation (1,2,3,0), the primary-object and slot-2 code meanings follow the caption assignment on 3 / 3 seeds for every selected model. This is interventional evidence that these position meanings come from the axis caption supervision.
- The intervention moved all four axes together. It does not show that the axes are independent, that every axis can be moved freely, or that compositions generalise.
- R is a log ratio of own-slot to other-slot sharing, not a probability or an AP. "3 / 3" is the predeclared seed rule, not a significance test.
- COCO action does not follow (slot 2 −.005 / −.654 / −.266) and stays unresolved.
- The scene, Flickr and NUS other-axis moves are descriptive auxiliary observations.

Resource note: 18 GB free after the run. The older best-copy pruning was denied by the permission classifier and awaits the user.

---

## 2026-11-03 [3 cells, seed 42, from scratch] Addendum RGS8 (fine-patch caption teacher + K8 region router for the image-only student and deployment only): the reported final saved non-student tensors equal the parent's, damage is much smaller than RG8, but retrieval (−.0057 / −.0032 / −.0017) and S4 (−.049 / −.018 / −.010) still fall — seed-42 gate 0 / 3; the K8 region family is closed

**Status:** 🔴 negative (supervision decision_rg8_completed_rgs8_20261103.txt: the last single region-placement comparison; gate = decision_r4_rg8 §4, fixed before any cell).

**Change.** The parents' exact commands (from scratch, seed 42, COCO T10W15 N44, NUS / Flickr N9), run through `stageRGS8/rgs8_entry.py --student_regions 8`.
- The entry loads `stageRGS8/overlay/model_siglip2.py`: the pinned model_siglip2.py (amend21 6084153384d0…) plus 4 hunks giving an explicit router role at the three SemanticSinkhornRouter call sites (main call "teacher" if route_with_text else "image_only"; student distillation "student"; grounding "ground").
- The entry installs a role dispatch: student / image_only → the unchanged RG8 region forward; teacher / ground → the original patch forward; no role → error.
- No loss, weight or detach changed. The pinned sources are untouched.

**Checks.**
- `tests/test_rgs8_dispatch.py` plus the region kernel tests: 15 pass.
- Default-off through the overlay / entry: the parent's epoch-0 log row reproduced bit-exactly (54 / 54).
- RGS8 1 epoch vs default-off: only the 5 free_router.* keys of 1,255 differ; quantizer / EMA identical. Role counts: teacher 140, student 140, image_only 8 (validation only; the recipe has no caption-free training forward).
- Scorer path verified on the smoke checkpoint.
- **Final-epoch check:** parent vs RGS8 slim checkpoints (61 keys; keys_in_one_only 0 / 0 / 0) differ only in the 5 free_router.* keys on all three datasets; quantizer / EMA 5 / 5 identical. Scope (supervision 11-03): the reported final SAVED non-student tensors are identical; identity of every intermediate step, optimizer state or unsaved buffers is not shown. The student is trained as before: its K8 premask fits the existing fine-patch teacher postmask (plan KL) plus the anchor cosine.

| parent → RGS8 (full opt_train DB, final BIOG) | COCO T10W15 | NUS | Flickr |
|---|---|---|---|
| val mAP@R | .6260 → .6203 (−.0057) | .6929 → .6897 (−.0032) | .7425 → .7408 (−.0017) |
| U/N | .4637 → .4671 (+.0034) | .5484 → .5720 (+.0236) | .5364 → .5398 (+.0033) |
| pair collision | 1.466e-3 → 1.423e-3 | 1.335e-3 → 1.201e-3 | 1.959e-3 → 1.972e-3 |
| S4 | .594 → .545 | .700 → .682 | .447 → .438 |
| own lift rel (primary / slot 2 / action / scene) | −11 / −8 / +4 / −10 % | −3 / −7 / +7 / −2 % | −3 / −1 / −1 / −6 % |
| decoding AP Δ | −.016 / −.021 / −.013 / −.008 | −.011 / −.017 / −.006 / −.006 | +.001 / −.001 / −.017 / −.005 |
| near P(share \| d = 1) rel | −3 / 0 / −1 / −2 % | −1 / −7 / +2 / −3 % | +1 / −1 / −2 / −2 % |
| gate | FAIL | FAIL | FAIL |
| auxiliary RGS8 − R4: mAP / U/N / S4 | −.0002 / −.014 / −.055 | −.0007 / −.012 / −.021 | −.0009 / −.014 / −.011 |

**Reading.** Gate 0 / 3; by the predeclared rule the K8 region-placement family is closed (no seeds 43 / 44, no K / threshold / loss / mixing search).
- Keeping the fine-patch teacher removes most of RG8's loss: S4 −.05 / −.02 / −.01 vs −.12 / −.19 / −.10. Unique rises on all three datasets. Retrieval and S4 still fall everywhere.
- Since only the saved student tensors differ from the parent, RGS8 vs R4 isolates the student (within that scope). The region-distilled student is worse than the parent's patch student used with region deployment (U/N −.012 to −.014, S4 −.011 to −.055; retrieval about equal).
- Nothing adopted; working selection, terminal pins and official-test scope unchanged. RGS8 runs load only through the entry (`stageRGS8/rgs8_entry.py --student_regions 8`).

---

## 2026-11-03 [3 cells, seed 42, from scratch] Addendum RG8 (region-unit routing K = 8 + the current top-p at every router call): the no-fit R4 gain does NOT survive training — S4 falls .10–.19 on all three datasets, retrieval −.0135 / −.0020 / −.0087, unique −.045 / −.054 / +.012; seed-42 gate 0 / 3; seeds 43 / 44 not run

**Status:** 🔴 negative (supervision decision_r4_rg8_20261102.txt; gate fixed there before any cell; executed under the user's standing order to act on an audit approval).

**Change (parent command + one change).** Parents' exact commands (COCO T10W15 N44, NUS / Flickr base N9, seed 42, from scratch); only change = routing_regions 8.
- Region rule: per-image deterministic spherical k-means (K 8, 20 iterations) on the routing keys, membership under no_grad. Region key = mean of member keys (with gradient). Count / N mass; the router's own `_log_sinkhorn` with the same cost / ε / λ / iterations.
- Adaptive top-p on the region rows (actual row mass); premask and postmask lifted to patches. `ot_cost` = Σ lifted postmask P × original patch-anchor cost.
- Applied at every SemanticSinkhornRouter call: caption teacher, student distillation, deployment.
- Implementation: `stageRG8/region_router.py` (a complete forward) installed on the router class by `stageRG8/rg8_entry.py --routing_regions 8 -- train_siglip2.py <parent args>`. The pinned sources were left untouched; amend21 and the terminal pins still hold.
- **Caveat:** routing_regions is not in args.txt / checkpoints. Load RG8 runs only through the entry wrapper.

**Checks.**
- `tests/test_region_router.py` 13 pass: identity-membership fixture == patch router to 1e-10; mask / lift order; gradients incl. through the plan; original-cost ot_cost; refusals; install / restore; empty regions.
- Sandboxed mutants 5 / 6 killed; the survivor (empty-region zeroing) is unreachable by design.
- Control parity: the default-off path through the wrapper reproduces each parent's epoch-0 log.csv row bit-exactly on 3 / 3 datasets (54 / 54 columns). args.txt differs only in tag / paths / date / stop plus later-added keys at no-op defaults. So the parents are the same-budget from-scratch controls (epoch-0 parity, not a whole-trajectory proof).
- RG8 smoke (Flickr, 1 epoch): 288 region calls, finite losses.
- Real cells: 3 / 3 trained, 4 scorers 3 / 3 each, every scorer log shows region calls; no non-finite training value.

| parent → RG8 (full opt_train DB, final BIOG) | COCO T10W15 | NUS | Flickr |
|---|---|---|---|
| val mAP@R | .6260 → .6125 (−.0135) | .6929 → .6909 (−.0020) | .7425 → .7338 (−.0087) |
| U/N | .4637 → .4184 (−.0452) | .5484 → .4948 (−.0535) | .5364 → .5489 (+.0124) |
| pair collision | 1.466e-3 → 2.078e-3 | 1.335e-3 → 1.400e-3 | 1.959e-3 → 1.954e-3 |
| tuple U_K/N | .510 → .469 | .621 → .554 | .633 → .626 |
| S4 | .594 → .473 | .700 → .507 | .447 → .343 |
| own lift rel (primary / slot 2 / action / scene) | −12 / −42 / +6 / +9 % | −10 / −11 / −10 / −2 % | −26 / +1 / +6 / 0 % |
| codon-only decoding AP Δ | +.000 / −.010 / −.038 / +.008 | −.018 / −.019 / −.025 / −.011 | +.004 / −.013 / +.003 / −.019 |
| near P(share \| d = 1) rel | −5 / −15 / −21 / +12 % | +1 / +4 / +73 / −26 % | −2 / +8 / −18 / +9 % |
| validity / length | 1.0 / 15 | 1.0 / 15 | 1.0 / 15 |
| gate | FAIL | FAIL | FAIL (U and pair pass) |

**Reading.** Gate 0 / 3 → no expansion, no grid.
- The no-fit R4 diversity gain came from a VQ trained on the fine patch plan. Training with region units throughout loses slot specificity everywhere and loses retrieval.
- Mechanism (hypothesis, not measured): region units coarsen the caption teacher's slot plans, so the per-slot caption terms act on shared region tokens. (Corrected 11-03: the earlier "one dominant region of ≈ 110–130 patches" was the K4 screen figure; K8's screen figures were 73 / 67 / 79, and neither measures the trained RG8 distribution. Not established as the sole cause.)
- Train-deploy plan agreement rose slightly (COCO .445 → .497) without code-meaning gains.
- Nothing adopted; working selection, terminal pins and official-test scope unchanged.

---

## 2026-11-02 [no training; seed 42; 16 scoring jobs] Router screen R4 (K = 8 region units + the CURRENT adaptive top-p): without retraining, unique (+.018 / +.036 / +.017), tuple U_K and pair collision improve over R0 on all three datasets with S4 at parity (+.007 / +.003 / +.002) and higher COCO object grounding, but retrieval falls (−.0055 / −.0025 / −.0008)

**Status:** 🟡 diagnostic (supervision decision_rk_completed_r4_20261102.txt). R4 = R3 + the CURRENT confidence-adaptive top-p applied to the cluster plan rows (actual row mass; the same max-probability signal, min / max, keep rule and row-mass restoration as models/semantic_router.py 4e), then lifted. R3 and R4 differ only by the mask. Tool `stageRK/rk_score.py` (mode R4 added; R0–R3 code unchanged, frozen copy `rk_score_r0r3_frozen.py`), `run_rk4.sh` (tmux `rk_r4`, 22:41–22:43), `summarize_rk.py --r4` → `SUMMARY_RK_R4_s42.md`; bundle as R0–R3.

**Controls.**
- The mask function on the original N-patch premask reproduces the CURRENT routing_matrix exactly (0.0 on 13 / 13 logs).
- Mask-then-lift vs lift-then-mask ≤ 1.4e-9; UOT re-implementation vs premask ≤ 1.1e-8.
- The R0 wrapper reproduces the recorded BIOG mAP@R / unique exactly on 3 / 3.
- The runner's grep demanded exact zeros for all three, stricter than the code's declared thresholds (1e-6 / 1e-5), and printed rc 1 on rounding-level values. Not re-run.

| R4 − R0 (R4 − R3) | COCO T10W15 | NUS | Flickr |
|---|---|---|---|
| val mAP@R | −.0055 (−.0027) | −.0025 (+.0039) | −.0008 (+.0011) |
| U/N | +.018 (+.041) | +.036 (+.089) | +.017 (+.053) |
| tuple U_K/N | +.018 (+.045) | +.031 (+.088) | +.015 (+.056) |
| pair collision (e-3) | 1.47 → 1.34 | 1.33 → 1.19 | 1.96 → 1.80 |
| S4 | +.007 (+.059) | +.003 (+.136) | +.002 (+.059) |
| own lift vs R0 (primary / slot 2 / action / scene) | 0 / −1 / +5 / −5 % | +1 / −5 / +8 / +3 % | −1 / −1 / 0 / −1 % |
| codon-only decoding AP vs R0 | −.003 / +.001 / −.009 / −.006 | −.007 / −.018 / −.003 / .000 | +.006 / .000 / −.012 / −.001 |
| validity / length | 1.0 / 15 | 1.0 / 15 | 1.0 / 15 |

COCO grounding (R0 / R3 / R4): slot-1 primary-object mass ratio 1.91 / 1.75 / 2.03; slot overlap .50 / .64 / .49; slot-token cosine .77 / .85 / .75; slots per patch 2.89 / 4 / 2.85.

**Reading.** One seed; no training; the VQ was trained under R0.
- With the top-p kept, per-image K = 8 region units raise diversity and lower collisions on every dataset without lowering S4. This is the first router arm today with that pattern.
- Retrieval falls on all three, so the GD / DGH screen gate would fail on retrieval. Weak spots: NUS slot-2 decoding AP −.018; COCO / Flickr action AP −.009 / −.012; COCO scene own lift −5 %.
- RG8 training design sent to supervision, not started. A from-scratch run with the parents' exact commands is compared with the existing parents, which are the bit-exact same-budget R0 control (no warm-start support exists). One router flag, applied at every call site (teacher, student distillation, deployment); gate unchanged; implementation 3–4 h, training ≈ 40 min (COCO dominates).

---

## 2026-11-02 [no training; seed 42; 40 scoring jobs] Router screen R0–R3: removing the post-plan top-p (R1) or aggregating patches into per-image k-means regions before the same UOT (R2 K = 4, R3 K = 8) lowers S4, unique and object grounding and raises pair collision on all three datasets; K = 4 costs the most in retrieval / S4 (one region holds 109–128 of 196 patches); K = 8 ≈ no mask, with a mixed signal vs R1 (U/N up, pair down, action own lift up; retrieval and action AP down) — see the R4 entry for K = 8 with the top-p restored

**Status:** 🟡 diagnostic (supervision router_cbm_review_20261102.txt, after the user's questions on OT + top-p, image-wise k-means → text OT and concept bottlenecks). Tool `stageRK/rk_score.py` (deployment router plan replaced; unchanged scorers), `run_rk.sh` (tmux `rk_screen`, 22:23–22:28), `summarize_rk.py` → `SUMMARY_RK_s42.md`. Bundle: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageRK_router_screen_20261102`. Nothing fitted, so the standard validation protocol applies (DB = opt_train).

**Arms.**
- R0: current router (UOT + confidence-adaptive top-p).
- R1: routing_matrix_premask, the same UOT plan with no post-plan mask. Every other mask is asserted off on every call.
- R2 / R3: per-image spherical k-means on the routing keys (K 4 / 8, deterministic init, 20 iterations), then the router's own `_log_sinkhorn` with the same cost / ε / λ and membership-count mass, lifted to patches; no mask.

**Controls.**
- R0 through the wrapper reproduces the recorded BIOG mAP@R / unique exactly.
- The re-implemented UOT on all patches equals the premask plan on every call (max |diff| 0.0).
- 40 / 40 jobs; every R1–R3 log shows a fired patch.

| reading | COCO T10W15 R0 / R1 / R2 / R3 | NUS R0 / R1 / R2 / R3 | Flickr R0 / R1 / R2 / R3 |
|---|---|---|---|
| val mAP@R (BIOG) | .6260 / −.0011 / −.0081 / −.0028 | .6929 / −.0037 / −.0109 / −.0064 | .7425 / −.0016 / −.0039 / −.0018 |
| U/N | .464 / −.034 / −.020 / −.023 | .548 / −.065 / −.059 / −.054 | .536 / −.040 / −.049 / −.036 |
| pair collision (e-3) | 1.47 / 1.74 / 1.64 / 1.64 | 1.33 / 1.70 / 1.71 / 1.66 | 1.96 / 2.44 / 2.56 / 2.41 |
| S4 | .594 / −.078 / −.123 / −.052 | .700 / −.120 / −.299 / −.134 | .447 / −.059 / −.088 / −.058 |
| own lift vs R0 (primary / slot 2 / action / scene) | R1 −21/−8/+8/−7 %; R2 −33/−15/+17/−20 %; R3 −20/−7/+15/−12 % | R1 −19/−12/−7/−10 %; R2 −27/−33/−29/−18 %; R3 −22/−14/−4/−12 % | R1 −6/−3/−2/−6 %; R2 −9/−5/0/−11 %; R3 −6/−4/−1/−6 % |
| plan argmax == R0 | 1 / 1 / .571 / .681 | 1 / 1 / .589 / .725 | 1 / 1 / .553 / .698 |
| largest region (patches of 196), R2 / R3 | 109 / 73 | 111 / 67 | 128 / 79 |

COCO grounding (router_probe, deployment, GT maps, 1,000 held-out rows), R0 / R1 / R2 / R3:
- slot-1 primary-object mass ratio: 1.91 / 1.67 / 1.58 / 1.75.
- slot overlap (histogram intersection): .50 / .65 / .67 / .64.
- slot-token cosine: .77 / .86 / .86 / .85.
- slots per patch: 2.89 / 4 / 4 / 4.

**Reading.** One seed; the VQ was trained under R0, so a no-fit screen is not a verdict on a retrained reader.
- In the trained model the post-plan top-p separates the slots rather than limiting them (not shown for retrained structures).
- K = 4 regions are one dominant region plus small ones, not four role regions; vs R1 they still raise U/N on COCO / NUS (+.013 / +.005) but cost more retrieval, S4 and decoding. The cluster UOT is not an exact reduction of the patch UOT (the lift adds −Σ Q log n_c to the entropy), so R2–R4 are cluster-unit comparisons.
- K = 8 is close to the no-mask plan.
- The only direction-of-interest signal: COCO action own lift rises when support broadens (+8 / +17 / +15 %), but NUS action falls, so it is dataset-dependent. A per-axis rule is excluded by the 10-29 user decision.
- Critique sent to supervision. The review's per-reader normalisation without a shared budget is key-softmax cross-attention, whose recorded failure here is codebook collapse (v146a/b 94–98 % dead; slot-softmax router 69 % dead). Today's R1 shows slot overlap rising as soon as sparsity is removed.
- The first version of this entry said RG8 had no positive signal; R3 removed the top-p that RG8 keeps, so that did not test RG8 (corrected after supervision review; R4 entry above). Nothing adopted; no test, terminal or pin change.

---

## 2026-11-02 [3 cells, seed 42; 200 steps each] Addendum DGH (direct global head): reading the pre-VQ global token and the parent's final local 12 nt, a new head that picks a feasible global codon moves the global codon on 72–85 % of images and lowers pair collision on all three datasets, but retrieval goes −.015 / +.020 / +.010 and unique +.024 / −.018 / +.034 — seed-42 gate 1 / 3 (Flickr only); seeds 43 / 44 not run

**Status:** 🔴 negative screen (supervision directive_dgh_20261102.txt after the user's request to have the 21:47 design comparison audited; executed under the user's standing order to act on an audit approval). Fixed setting written in the directive before any command; not changed after results.

**Change (parent + one stage).** Parents: COCO T10W15 N44 e044, NUS / Flickr v6 base N9 e009, seed 42; every parent parameter, EMA and buffer frozen.
- Per image-only view: parent RAW → global-first BIOG p = (p_g, s); s = the parent's FINAL BIOG local 12 nt, kept exactly.
- Feasible set: F(s) = {g : [g, s] valid}. The parent prefix is always in F (asserted).
- Head H: [z0 = parent quantizer_input[:, 0] (768) ; onehot(s) (48)] → 128 → GELU → 64, last layer zero.
- Logits: logit = .01·1[g = p_g] + H, infeasible codons masked. Step 0 == CURRENT exactly.
- Final code = [codon(argmax), s].
- Training (only H): masked softmax (T 1) × codon table → global soft marginals, STE; local 12 nt constant. `_loss_ntxent_dna` on the full 15 nt, tau .3, 200 steps, batch 64, Adam 1e-4, wd 0, half A.
- The parent stays in deployment (suffix, prior, z0). The new path bypasses the global VQ and codon head; it does not remove them.

**Tools.** `stageDGH/dgh.py`, `eval_dgh.py`, `dgh_score.py` (unchanged scorers with the deployment patch), `run_dgh.sh` (tmux `dgh_all`), `summarize_dgh.py` → `SUMMARY_DGH_s42.md`. Bundle: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageDGH_direct_global_head_20261102`.

**Checks.**
- Smoke (Flickr s42, 15 steps):
  - step 0 == CURRENT final BIOG (batch and singleton);
  - |F| 42.8 (7–63), parent prefix included; validity 1.0 / 15; BIOG re-apply identity;
  - only H trains (step-1 last-layer gradient .010; hidden 0, as expected); parent state unchanged;
  - local 12 nt == parent final; hard similarity == 1 − Hamming/15; fit rows ⊂ A.
- Input scale recorded before results: |z0| 9.40 ± .98, |onehot(s)| 3.46.
- Zero-H identity controls: eval_dgh DGH == CURRENT (RC-P values reproduced). The unchanged offline_mideval through dgh_score + postbio reproduces the recorded BIOG mAP@R / unique exactly.
- Real cells: every scorer log clean (patch calls > 0, local mismatches 0, BIOG re-apply changes 0); eval controls true on 3 / 3.

| reading (CURRENT → DGH, seed 42, DB = half B) | COCO T10W15 | NUS | Flickr |
|---|---|---|---|
| val mAP@R | .5887 → .5735 (−.0152) | .6470 → .6666 (+.0196) | .7417 → .7521 (+.0104) |
| val mAP@R, DB = all opt_train (reference) | −.0168 | +.0204 | +.0098 |
| final-DNA U/N | .547 → .571 (+.024) | .623 → .606 (−.018) | .612 → .646 (+.034) |
| pair collision | 1.43e-3 → 1.28e-3 | 1.50e-3 → 1.08e-3 | 1.92e-3 → 1.63e-3 |
| largest bucket / singleton fraction Δ | 55 → 50 / +.025 | 123 → 76 / −.026 | 36 → 36 / +.034 |
| rows whose global codon changed | .838 | .849 | .725 |
| parent same-5-tuple pairs separated (diagnostic) | .247 of 12,404 | .386 of 8,569 | .284 of 3,133 |
| CURRENT exact-collision pairs separated / new collision pairs | .250 of 14,486 / 2,071 | .458 of 16,735 / 2,942 | .292 of 4,865 / 683 |
| S4 / own lift / decoding AP / P(share \| d = 1) | identical | identical | identical |
| gate | FAIL (mAP) | FAIL (U) | PASS |

**Reading.** Seed-42 gate 1 / 3 → no expansion. Per the directive, no further grid of the global instance-NT-Xent family.
- Bypassing the global VQ / head changes far more than GD200 did: 72–85 % of global codons vs 8–29 % of codewords. Retrieval moves by ±.01–.02 instead of ±.001, and pair collision falls everywhere.
- The direction of retrieval and unique is dataset-dependent: COCO trades retrieval for unique; NUS gains retrieval and breaks its largest buckets but merges more small ones; Flickr improves both.
- The global 3 nt can separate a quarter to two-fifths of the parent's same-tuple pairs when it reads continuous features, while creating new collisions.
- Semantic readings are identical by construction (local fixed). Scope (supervision 22:2x): only the measured local per-position readings (S4, own lift, decoding AP, near sharing) are invariant; whole-DNA composition / generalisation readings are not claimed unchanged, since the global prefix and the retrieval geometry change.
- run_dgh.sh also ran the legacy collision_decomp; its U_K / U_RAW decomposition does not apply to the H path (the parent 5-tuple no longer determines the code) and is excluded from the evidence. The summary uses only eval_dgh's final-DNA U / pair and the parent-tuple split.
- The online loss log did not fall (first vs last 20 steps, different batches); this is a training-log reading only.
- Nothing adopted; working selection unchanged; no test, terminal or pin change.

---

## 2026-11-02 [no training; seed 42; ~30 s per dataset] GD-MECHANISM: on a fixed paired-view bank the GLOBAL-DNA stage lowered its own objective only on NUS (−.004 / −.008) and raised it on Flickr (+.027 / +.022); enumerating all 64 global codewords on one batch shows the conditional room is a few hundredths of a nat on 17–27 % of rows, mostly by copying the other view's codon, and never moves the local BIOG — neither the finite-64 expectation nor a direct global head is recommended

**Status:** 🟡 diagnostic (supervision decision_gd_s42_and_mechanism_20261102.txt; one run, no grid). Tool `stageGD/gd_mechanism.py` → `SUMMARY_GD_MECH.md`; bundle `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageGD_global_dna_20261102/mech`. Bank = first 512 rows of opt_train half A (the GD fit half) and of half B, fixed batches of 64, cached aug0 / aug1, final global-first BIOG, full-DNA NT-Xent tau .3 on hard codes. B was not used by the GD fit; the parent saw both halves. Descriptive, seed 42 only.

| CURRENT → GD200 | COCO T10W15 A / B | NUS A / B | Flickr A / B |
|---|---|---|---|
| NT-Xent (fixed bank) | 2.908 → 2.916 (+.008) / 2.959 → 2.941 (−.018) | 3.106 → 3.102 (−.004) / 3.047 → 3.039 (−.008) | 3.049 → 3.076 (+.027) / 3.028 → 3.049 (+.022) |
| global codon view agreement | .789 → .773 / .729 → .768 | .666 → .676 / .682 → .701 | .750 → .709 / .756 → .725 |
| global codeword / codon entropy (bits, both views) | 5.84 / 5.54 → 5.82 / 5.52 | 5.85 / 5.61 → 5.82 / 5.58 | 5.83 / 5.29 → 5.64 / 5.08 |
| global codeword changed on bank A | .066 | .109 | .289 |

Enumeration (CURRENT, first A batch, local RAW and head fixed, 64 candidates × 64 rows, BIOG on each): current index reproduces the current BIOG 64 / 64 on 3 / 3; head-distinct codons 58 / 55 / 45; distinct final DNA per row 41.7 / 44.8 / 28.6 (min 7); validity 1.0; projection moved a local base on 6 / 11 / 17 % of candidates but the local BIOG differs from CURRENT on only .2 / .9 / 1.4 %, and on 0 % of best candidates. Conditional row cost (others fixed): gap mean −.029 / −.068 / −.039 nats, median 0, rows improvable > 1e-3 17 / 25 / 27 %, > .1 9 / 19 / 16 %; best candidate's global codon equals the positive view's on .88 / .89 / .88 (current .80 / .72 / .73). Projection 64 × 64: 3–6 s CPU.

**Reading.** (1) The 200-step stage was not a consistent descent of the objective it trained, measured on a fixed bank (down on NUS, up on Flickr, mixed on COCO). (2) With the local 12 nt fixed, the global 3 nt can lower the row-conditional cost by only a few hundredths of a nat on a quarter of the rows, and the gain is view consistency rather than separation; the best choice never changes the local BIOG. (3) Verdict sent to supervision: neither the finite-64 conditional-expectation training nor a direct global head on the fixed local prefix is worth opening this week — the first optimises a measured, small room with no link to retrieval or unique; the second buys a guarantee the pipeline already gives for free and adds a deployment path. The global 3-nt branch has no measured room under an instance-contrastive objective; the collision bottleneck (80–91 % whole-tuple) is on the local side. Nothing adopted, nothing running.

---

## 2026-11-02 [3 cells, seed 42; 200 steps each] Addendum GLOBAL-DNA: training only the global branch (global_adapter + codon_heads[0]) with the full-DNA NT-Xent on the final global-first DNA, local path frozen, does NOT pass its seed-42 expansion gate (1 / 3) — retrieval on the unfitted half moves +.00003 / +.00095 / −.00026, unique moves +.001 / −.002 / +.017, semantic readings unchanged; the training loss did not fall; seeds 43 / 44 not run

**Status:** 🔴 negative screen (supervision decision_global_dna_stage_20261102.txt, relaying the user's 11-02 instruction "다른 접근방식 / 빠른 시일 내 목표 성능 / 계속 진행"; fixed setting written there before any command). Not a refutation of every global-branch training.

**Change (parent + one stage).** Parents: COCO T10W15 N44 e044, NUS / Flickr v6 base N9 e009, seed 42. Trained parameters: `global_adapter`, `codon_heads.0` (395,012 values). Frozen: everything else, including every codebook / EMA buffer. The model stays in eval mode, so the quantizer EMA and revival do not run (model_siglip2.py:1221).
- Objective: `DNACodonHashLoss._loss_ntxent_dna` (tau .3), called directly. Input: two cached paired augmented views (aug0 / aug1), deployment forward with no caption.
- Code used in the loss: the global-first BIOG 15-nt code. Explicit STE on the global codon (onehot − sg(c0) + c0); the local positions are constant one-hots.
- Optimiser and budget: Adam 1e-4, wd 0, batch 64, 200 steps. Last step only; no grid; nothing changed after a result.
- Fit rows: opt_train half A (the RC-P halves, ids hash-equal). Evaluation: validation queries → DB = half B. Half B is out of fit for this stage only; the parent was trained on both halves.

**Tools.** `stageGD/global_dna.py` (train + smoke), `eval_gd.py` (half-B / full-DB retrieval and collision vs the same CURRENT), `run_gd.sh` (tmux `gd_all`), `summarize_gd.py` → `stageGD/SUMMARY_GD_s42.md`. Candidate checkpoints: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageGD_global_dna_20261102/ckpt` (167 MB). Semantic readings use the existing scorers: offline_mideval and codon_word_decoding under postbio BIOG, codon_distance_sharing, collision_decomp.

**Checks (all pass).**
- Smoke (Flickr s42, 15 steps):
  - step-0 RAW / BIOG equal the CPU extraction on 256 rows: 1.000 / 1.000;
  - gradient only on the trained parameters;
  - frozen state byte-identical; probe local RAW / codewords unchanged;
  - hard similarity == 1 − Hamming/15; BIOG valid 1.000, 15 nt;
  - batch-independent; views differ on 100 % of rows; fit rows ⊂ half A.
- Evaluation identity control (candidate = parent): CURRENT half-B mAP@R / U / pair and DB-all mAP@R reproduce the RC-P output exactly. The change counts are 0.
- Real cells: frozen state unchanged on 3 / 3, fit rows ⊂ half A, training 0.52–0.55 s/step, 3 / 3 trained, 5 scorers 3 / 3 each.
- Summary bug fixed before reading: the first summary looked for the COCO T10W15 CURRENT near output in the wrong directory and reported COCO incomplete. The scores were not re-run.

| reading (CURRENT → GD, seed 42) | COCO T10W15 | NUS | Flickr |
|---|---|---|---|
| val mAP@R, DB = half B | .58866 → .58869 (+.00003) | .64704 → .64799 (+.00095) | .74169 → .74143 (−.00026) |
| val mAP@R, DB = all opt_train (incl. fit half; reference) | −.00042 | +.00112 | −.00053 |
| BIOG U/N, half B | .547 → .548 (+.0011) | .623 → .621 (−.0021) | .612 → .629 (+.0169) |
| BIOG pair collision, half B | 1.431e-3 → 1.412e-3 | 1.499e-3 → 1.495e-3 | 1.923e-3 → 1.844e-3 |
| tuple U_K/N, half B / tuple pair | +.0004 / 1.225e-3 → 1.229e-3 | −.0015 / 7.68e-4 → 7.76e-4 | +.0147 / 1.238e-3 → 1.178e-3 |
| rows changed, half B: global codeword / local RAW / local BIOG | .084 / 0 / 0 | .109 / 0 / .002 | .290 / 0 / .003 |
| S4 | .594 → .594 (+.0000) | .700 → .700 (+.0001) | .447 → .446 (−.0012) |
| own lift relative change per axis | 0 / 0 / 0 / 0 | 0 / 0 / +.1 % / 0 | +.1 % / −.5 % / 0 / 0 |
| codon-only decoding AP per axis | unchanged | ±.001 | ±.001 |
| validity / length | 1.0 / 15 | 1.0 / 15 | 1.0 / 15 |
| training loss, mean of first 20 → last 20 steps | 2.917 → 2.925 | 3.092 → 3.121 | 3.032 → 3.071 |
| gate (Δ mAP > 0, U up, pair down, own ≥ −5 %, ΔS4 ≥ 0, validity) | PASS | FAIL (U) | FAIL (mAP, S4) |

**Reading.** Seed-42 gate 1 / 3 → seeds 43 / 44 not run.
- The stage moved the global codeword of 8–29 % of the DB images. Every local code stayed the same; the BIOG local bases changed on ≤ .3 % of rows.
- Retrieval stayed within ±.001 on every dataset.
- Flickr gained unique codes (+.017 U/N, tuple U_K +.015) with a slight retrieval and S4 loss. NUS lost unique (−.002).
- The online training loss, averaged over the first 20 and the last 20 steps (different batches and augmentations), did not fall. This does not show that the hard objective could not be lowered (corrected 21:38 per supervision; see the GD-MECHANISM entry for a same-bank reading). The gradient reached the assignment (8–29 % of global codewords changed). Candidate causes, none tested: the frozen 64-codeword codebook, the 3-of-15 positions the global controls, the LR, and a mismatch between the instance objective and the goal.
- On COCO, the one "pass" is a Δ of +.00003.
- These numbers do not show that a longer, larger or differently parameterised global stage would fail. No such setting was run. Nothing adopted; the working selection is unchanged. No test access, no terminal or pin change.

---

## 2026-11-02 [CPU only, no training; 9 working parents + 3 identity controls] Addendum RCP-R0: recentring the local codewords on deployment tokens with the caption-routed (teacher) membership does NOT bring the deployment assignment closer to the teacher's — agreement (seed means) falls on 11 of 12 dataset-slots, pre-registered R0 gate FAIL (0 / 3); retrieval rises on the unfitted half (+.013 / +.015 / +.018) together with more merging (U/N −.014 … −.052, more codewords per codon), the same pattern as RC-D

**Status:** 🔴 negative (pre-registered gate). Prereg `stageV6/PREREGISTRATION.md` "Addendum RCP-R0" (2026-11-02 13:46:34 KST, before any code or
number); design `docs/research_supervision_20261031/design_rcp_20261102.txt` r1 (9f81b035...); supervision review_rcp_design_20261102 (continue_validation)
and review_rcp_implementation_20261102 (PASS after two summary fixes), within the user-delegated supervision scope. Code (new, analysis only; rcd.py and
core untouched): `stageRA/rcp.py` 9ac10972 (selftest 6 / 6; sandbox mutants self-membership / moving target / empty cell caught 3 / 3),
`stageRA/run_rcp_r0.sh` 52f8ac31, `stageRA/summarize_rcp_r0.py` d61c4cec (synthetic 10 / 10; mutants without fin() / without the report check caught).
Precheck tmux `rcp_precheck` rc 0 (376 s): identity codes == CURRENT 3 / 3, collapsed-centre negative changes the codes 3 / 3, CURRENT with DB = all
opt_train == the existing BIOG offline_mideval value 3 / 3. R0 tmux `rcp_r0` rc 0 (887 s, 14:11:17-14:26:04 KST; 9 of 9 outputs; [rcp] line in every
log; required report values complete) → `stageRA/SUMMARY_RCP_R0.md` (+ `summary_rcp_r0.json`). Validation only, seeds 42-44, descriptive, no test.

**Delta (post hoc, frozen parent):** parent + one euclidean mean step of the local codewords: new centre k = mean of the deployment tokens (eval, no
captions, plain view; quantizer_input) of opt_train half-A rows whose caption-routed index (train mode, captions, plain view) on the ORIGINAL codebook
C0 is k; empty cell keeps C0[k]; global slot and codon-head weights unchanged, codons re-computed from the moved centres. Measured on half B against the
FIXED target k_T0(B) on C0 (half-B captions build only that target). RC-D ref = the same step with the deployment tokens' own C0 index (no gate).
Parents: COCO T10W15 N44 e044, NUS base N9 e009, Flickr base N9 e009. Not an independent generalisation test (the model trained on A and B).

| dataset | agreement with teacher target, slots 1-4: CURRENT / RC-P / RC-D ref | val mAP@R, DB = half B: CURRENT → RC-P (per seed Δ) / RC-D ref | U/N half B: CURRENT / RC-P / RC-D | pair collision half B | codons changed (RC-P) | codewords per codon, used: CURRENT → RC-P |
|---|---|---|---|---|---|---|
| COCO T10W15 | .674 .552 .571 .719 / .677 .540 .561 .711 / .669 .536 .550 .701 | .5782 → .5914 (+.0106 / +.0188 / +.0103) / .5915 | .541 / .490 / .491 | 1.57e-3 → 2.48e-3 | .25 / .36 / .41 / .29 | 1.26 1.29 1.66 1.28 → 1.40 1.48 1.77 1.49 |
| NUS base | .709 .634 .585 .719 / .697 .619 .578 .702 / .692 .613 .574 .703 | .6460 → .6612 (+.0143 / +.0148 / +.0163) / .6567 | .618 / .566 / .585 | 1.22e-3 → 1.37e-3 | .26 / .46 / .47 / .31 | 1.42 1.80 1.58 1.50 → 1.52 1.96 1.87 1.70 |
| Flickr base | .743 .640 .634 .726 / .708 .602 .610 .690 / .710 .609 .606 .691 | .7380 → .7557 (+.0193 / +.0158 / +.0179) / .7506 | .629 / .615 / .607 | 1.93e-3 → 2.05e-3 | .29 / .47 / .45 / .32 | 1.45 1.98 1.75 1.63 → 1.64 2.40 2.03 1.70 |

Teacher support on half A: no empty and no single-member teacher cell was observed on any slot (cells with < 5 members only on Flickr slot 3, 0.3 on
average); this does not rule out sampling noise or group geometry (wording narrowed per supervision decision_rcp_completed_20261102).

**Reading.** (1) The mechanism did not appear. Class means of the deployment tokens per teacher cell did not make the deployment assignment reproduce
the teacher index: the seed-mean agreement fell on 11 of 12 dataset-slots (COCO slot 1 +.003 the only rise; not 11 of 12 individual seeds) and by about as much as with RC-D's self membership. So
fixing the membership to the caption-routed index during the fit is not enough to carry it into the deployment codes; the reading that motivated RC-P
(RC-D's losses come from the deployment tokens re-deciding membership) is not supported by this endpoint. S4, own lift, decoding and near-codon
readings were not measured (R1 not run), so nothing is said about them. (2) Retrieval on the unfitted half rose on 9 / 9 checkpoints (+.010 … +.019),
more than RC-D on NUS (+.015 vs +.011) and Flickr (+.018 vs +.013), equal on COCO — and again together with merging: U/N down (−.051 / −.052 / −.014),
pair collisions up, more codewords per codon, and a quarter to a half of the codewords change codon. This is one more attempt in which a retrieval gain
co-occurs with merging (RC-D, G6c, DW, now RC-P; an observation, not a causal claim). (3) The numbers fit the failure hypothesis written in the design
(the means of overlapping deployment-token groups move toward each other), but overlap was not measured directly.
**Decision (by rule):** this fixed candidate ends at this cost; R1 and the training analogue DW-P are not run. Not a refutation of the EMA or the
teacher-membership family. Scope note: the Tp forward can update the text-prototype buffer, which these parents do not use at inference; no claim that all
model state was frozen / restored.

## 2026-11-02 [record of 2026-11-01 results; 3 cells + existing outputs] Addendum CTLW and the bidirectional absolute rates: the COCO working recipe T10W15 beats a Wasserstein-matched OFF system control on every BIOG reading (retrieval +.0965, S4 +.572, codon-only AP +.086 … +.135, U/N +.241) and passes P1-P4 on 3 / 3 seeds; on all three working recipes, element-sharing pairs land on the same or a distance-1 codon more often than under OFF (P(d<=1 | share) .35-.53 vs .19-.33), but only for about a third to a half of them

**Status:** 🟢 recorded (pre-registered addendum CTLW, before any command; supervision directive_coco_working_controls / review_ctlw_post / decision_ctlw_completed
/ decision_bidirectional_completed, within the user-delegated scope). Cells: the existing validation OFF commands with only the tag and lambda_wasserstein
.05 → .15 (stageV6/cmds_ctlw; all 10 startup validators passed), seeds 42-44 rc 0 (1,963 / 2,018 / 2,104 s), launched 2026-11-01 19:47; scoring
`stageRA/run_ctlw_post.sh` rc 0 at 20:25:38 (every scorer 3 / 3; label nMI 6 runs; BIOG applied in every log; amend21 held) → `stageRA/SUMMARY_CTLW.md`
(sha256 b3e6be7e...; `summarize_ctlw.py` c14fadae with P-input / report completeness checks). Bidirectional rates: `stageRA/summarize_bidir.py` run by the
supervision session on existing near outputs (no re-extraction) → `stageRA/SUMMARY_BIDIRECTIONAL_WORKING.md` (sha256 0fe74c7a...; inputs missing: none).
OFF-W15 is a SYSTEM control: no text supervision, no caption-taught student router / distillation, axis_center anchors, s2cap cache, no per-slot
whitening — not "the same architecture minus text". Validation, seeds 42-44, descriptive, no test.

| COCO reading (BIOG) | T10W15 (ON) | OFF-W15 | ON − OFF |
|---|---|---|---|
| val mAP@R (per seed Δ) | .6145 | .5180 | +.0965 (+.107 / +.090 / +.092) |
| U/N; pair collision | .459; 1.58e-3 | .218; 5.42e-3 | +.241 |
| S4 | .563 | −.009 | +.572 |
| codon-only AP primary / other / action / scene | .562 / .664 / .575 / .601 | .453 / .578 / .477 / .466 | +.109 / +.086 / +.098 / +.135 |
| lift at d = 1 | 1.88 / 1.35 / 1.88 / 1.92 | 1.14 / 1.30 / 1.41 / 1.17 | |
P1-P4 (P15B definitions, 3 / 3 each): P1 PASS; P2 PASS (S_obj − OFF +.725 / +.679 / +.737 >= .18); P3 PASS; P4 PASS (label nMI ON − OFF +.054 / +.047 /
+.063). P5 not run. OFF validity 1.000 / 15 nt (ON validity not recorded in the earlier outputs).

| P(d<=1 | share) = P(d=0 | share) + P(d=1 | share), all pairs | primary | slot 2 | action | scene |
|---|---|---|---|---|
| COCO T10W15 / OFF-W15 | .470 / .320 | .371 / .305 | .526 / .334 | .440 / .320 |
| NUS base / OFF | .495 / .326 | .403 / .192 | .487 / .295 | .470 / .281 |
| Flickr base / OFF | .473 / .258 | .433 / .217 | .473 / .301 | .350 / .257 |

**Reading.** (1) The gap "no OFF matched to the COCO working recipe and no P1-P4 for it" is closed at system-control scope: same-BIOG retrieval, codon
decoding, slot specificity and diversity all exceed OFF-W15; this is not a single-factor text effect, and the higher U/N than OFF does not solve the
working model's own unique gap (no validation-DB baseline comparator). (2) The bidirectional table adds absolute rates, not a second independent test:
lift_d = P(share|d)/P(share) = P(d|share)/P(d) is one Bayes identity. 12 / 12 axes have higher P(d<=1|share) than OFF, also in the global-codeword-differs
stratum, but only 35-53 % of element-sharing pairs are at distance <= 1; many sit at distance 2-3. (3) Kept limits: NUS action at d = 1 is below OFF
(P(d1|share) .169 vs .193, P(share|d1) .033 vs .037, lift 1.36 vs 1.53), so PB-NEAR's NUS action failure stands; COCO primary / scene P(d0|share)
(.202 / .183) are below OFF (.218 / .221) while their lift is far higher — OFF's codes merge heavily (P(d=0) .13-.16 vs .035-.036 for ON on primary / scene; .035-.072 over all four ON axes, action .072), so absolute
P(d|share) comparisons across ON / OFF must be read with the base rates; global_differs strata are model-specific conditional populations; pair counts
are not independent samples. Working selection unchanged; the overall contribution remains unmet / unproven where listed in macro_status.

---

## 2026-11-01 [3 cells] Addendum DW (seed-42 screen): writing the local codebook EMA from caption-free tokens during training does NOT pass its cost gate — COCO T10W15 gains retrieval (+.0115) but loses diversity (U/N −.076) and S4 (−.046), NUS loses retrieval (−.010), S4 (−.075) and own lift on every axis, Flickr gains retrieval (+.013) with S4 unchanged but its primary axis falls −7 %; the remaining 6 cells are not run

**Status:** 🔴 seed-42 gate failed (pre-registered addendum DW, written before any code or number; supervision review_dw_design / review_dw_implementation
/ review_dw_post 2026-11-01, within the user-delegated scope). Code (worktree, uncommitted, default off = bit-identical): `--ema_writer {caption,
notext}`; quantizer one-shot `_ema_local_input` + `_dw_local_statistics` (local slots' EMA input and assignment from a no-grad caption-free prepass of
the same view at the teacher's original update point; global slot, teacher read, losses, text-VQ timing, write count, decay and revival schedule
unchanged); trainer `_validate_ema_writer_args`, `_dw_local_tokens`, `_dw_writer`. Checks: tests/test_ema_writer.py 15 passed; 3 sandbox mutants
caught; 25 related test files 679 passed; real Flickr smokes (flag off: epoch-0 train_* identical to the base run in all 21 columns; flag on: finite,
path active); pin amend21 (`stageV6/SOURCE_DIGESTS_amend21.txt`, sha d8bd3b71...). Cells (tmux dw_coco42 / dw_nus42 / dw_flickr42, rc 0, 2,664 / 651 /
341 s), scoring `stageRA/run_dw_post.sh` (rc 0; every scorer 3 / 3; amend21 still held) → `stageRA/SUMMARY_DW_S42.md` (`summarize_dw.py`, core gate
separated from required-report completeness; report complete, DW validity 1.000 / 15 nt). Validation, seed 42 only vs the same-seed parent.

| dataset (parent) | Δ val mAP@R | Δ U/N (pair collision) | Δ S4 | own lift rel. change primary / slot 2 / action / scene | Δ decoding AP per axis | lift at d = 1 parent → DW |
|---|---|---|---|---|---|---|
| COCO (T10W15) | +.0115 | −.076 (1.47e-3 → 2.86e-3) | −.046 | +8.5 / −9.9 / +45.8 / +14.3 % | +.008 / −.012 / −.014 / +.007 | 1.89/1.52/2.03/1.81 → 2.13/1.50/1.63/1.90 |
| NUS (base) | −.0102 | −.029 (1.33e-3 → 1.20e-3) | −.075 | −7.3 / −4.8 / −13.0 / −12.2 % | +.017 / −.009 / −.019 / −.005 | 2.01/1.76/1.09/2.33 → 2.57/1.61/2.21/1.72 |
| Flickr (base) | +.0130 | −.006 (1.96e-3 → 1.97e-3) | +.001 | −7.1 / +8.1 / +1.8 / +5.0 % | +.002 / +.018 / −.003 / −.019 | 1.83/1.44/1.88/1.46 → 2.20/1.54/1.56/1.67 |

**Reading (pre-registered).** Base conditions hold on no dataset (COCO unique, NUS retrieval and three axes, Flickr primary axis); ΔS4 >= 0 with a real
gain on 1 of 3 (Flickr) → FAIL; seeds 43-44 are not run (cost stop; one seed is not a general refutation). Descriptively, the training-time writer
change repeats the post-hoc RC-D pattern on COCO (retrieval up, more merging, S4 down). On NUS retrieval, S4, U/N and the own lift of all four axes
fall, while primary decoding AP (+.017), pair collision (down), coverage and the near-codon lift of primary / action improve. Flickr raises retrieval
(+.013) with S4 +.001 at a small diversity cost (U/N −.006, pair collision slightly up), with primary own −7.1 % and scene decoding −.019. The EMA write source is therefore not a lever that
improves the three datasets together in this recipe. The DW writer used caption-free TRAIN-mode tokens of the augmented views; whether they
reduced the offset / quantisation error with respect to the eval-mode plain-view deployment tokens was not measured, so this is not a result of
"matching the deployment distribution and still failing". Kept: Flickr S4 +.001 and NUS pair collision down (with U/N down); COCO action own +45.8 %
with action decoding −.014 and lift at d = 1 2.03 → 1.63. One seed: not a general refutation of EMA or co-adaptation. The flag stays in the code
(default off). Nothing else follows automatically.

---

## 2026-11-01 [no training] Addendum RCD: re-centring the local codewords once on deployment-path tokens raises global-first retrieval on every checkpoint (COCO +.029, COCO T10W15 +.014, NUS +.009, Flickr +.014; 12 / 12 seeds positive) but lowers S4 everywhere (−.039 / −.047 / −.016 / −.013), lowers unique and raises pair collision — not eligible on any dataset; codon-only decoding unchanged (−.006 … +.003)

**Status:** 🔴 guard not met on any group (pre-registered addendum RCD, written before any number; disclosed that it was chosen after the half-DB EMA
results). Tool `stageRA/rcd.py` (build: all opt_train images through the deployment path, one euclidean assignment to the original codebook, one mean
update per local cell, empty keeps; score: patched quantizer with the fixed centres, the model's codon heads, global-first projection), runner
`run_rcd.sh` (tmux `rcd` rc 0: fits 15 / 15, jobs 54 / 54, every scorer 12 / 12, COCO T10W15 CURRENT near-codon 3 / 3, patch applied in every log;
positive control: identity centres reproduce the existing base BIOG val mAP@R and unique exactly on s42 of all three datasets), summary
`summarize_rcd.py` (finite / missing handling per supervision, synthetic checks 6 / 6 + mutant) → `stageRA/SUMMARY_RCD.md`. Validation, seed-paired.

| group | Δ val mAP@R (per seed) | Δ S4 | Δ unique (pair collision) | own lift rel. change primary / slot 2 / action / scene | Δ decoding AP (mean) | lift at d = 1 per axis CURRENT → RC-D | guard |
|---|---|---|---|---|---|---|---|
| COCO base | +.0289 (+.031 / +.038 / +.018) | −.039 | −.058 (1.26e-3 → 2.12e-3) | +19 / +14 / +64 / +6 % | −.000 | 1.64/1.21/1.56/1.98 → 1.97/1.41/1.80/2.17 | ✗ (S4, unique) |
| COCO T10W15 | +.0143 (+.013 / +.017 / +.012) | −.047 | −.046 (1.58e-3 → 2.31e-3) | +12 / −12 / +48 / +17 % | −.006 | 1.88/1.35/1.88/1.92 → 1.92/1.55/1.76/1.95 | ✗ (S4, own slot 2) |
| NUS base | +.0093 (+.001 / +.014 / +.012) | −.016 | −.029 (1.13e-3 → 1.24e-3) | +6 / +3 / −1 / +3 % | −.001 | 2.10/1.63/1.36/2.02 → 2.01/1.60/1.73/2.05 | ✗ (S4) |
| Flickr base | +.0140 (+.021 / +.009 / +.012) | −.013 | −.029 (1.86e-3 → 2.06e-3) | +5 / −4 / −5 / −7 % | +.003 | 2.12/1.65/1.74/1.59 → 2.05/1.66/1.75/1.70 | ✗ (S4, own action / scene) |

Validity of the RC-D global-first DNA on the DB rows 1.000, 15 nt (CURRENT validity was not recorded in the earlier outputs). Coverage and the
shuffled-codon control are unchanged (SUMMARY_RCD.md).

**Reading (pre-registered).** No group is eligible: S4 falls in all four, unique falls (COCO base beyond −.05) and pair collision rises in all four; a
collision-improvement claim is not supported. Retrieval recovers in all four (Δ mAP > 0). Re-centring the codewords on deployment tokens therefore
merges more images into shared codes: the own-slot lift rises on most axes (COCO action +48-64 %, NUS action near-codon lift 1.36 → 1.73) but the
other-slot sharing rises more, so exact-match slot specificity falls, while codon-only decoding stays where it was. As a post-hoc step it trades
diversity and S4 for retrieval; it says nothing about what an EMA written from the deployment path DURING training would do (not tested). Nothing
follows automatically (no training, grid, test access, HQT restart or final adoption).

---

## 2026-11-01 [no training] EMA codebook diagnosis (user request) + diagnostics A / B: the EMA codewords sit at the caption-routed TRAINING tokens, the deployment tokens are displaced from them, and re-fitting the centres to deployment tokens on one half of the training images raises retrieval on the other half on 9 / 9 checkpoints (+.024 / +.011 / +.013); exact-code collisions cost little retrieval (oracle reorder ±.01, image-feature reorder +.002-.003)

**Status:** 🟡 diagnostics (pre-registered note "EMA codebook diagnosis" + one disclosed metric deviation; supervision decision_g6c_collision_nus_20261101.txt
items 4-5). Source facts: EMA decay .99; the EMA is written only by the caption-routed training forwards on augmented views; the caption-free training
forwards set `_ema_skip_once` (train_siglip2.py:1881, :1905); deployment = student routing on the plain view. Tools `stageRA/ema_diag.py`
(`run_emadiag.sh`, 9 / 9; control CURRENT full-DB == BIOG offline_mideval 9 / 9; rerun after the offset fix reproduced retrieval / agreement exactly),
`collision_cost.py` (`run_collcost.sh`, 12 / 12, stable == scorer 12 / 12, synthetic self-test), `g6c_split.py` (`run_g6csplit.sh`, 9 / 9; one row per
image, folds disjoint). Summaries `stageRA/SUMMARY_EMADIAG.md`, `SUMMARY_COLLCOST.md`, `SUMMARY_G6CSPLIT.md`. Validation, seed means; no test.

| reading (COCO / NUS / Flickr) | value |
|---|---|
| relative quantisation error, training path Ta → deployment D (slot mean) | .487 → .563; .475 → .501; .450 → .466 |
| centre offset / pooled spread, Ta vs D (noise floor ≈ .08 / .08 / .12) | .09 vs .27-.36; .19 vs .27-.32; .22 vs .27-.30 |
| codeword agreement Ta-D / Tp-D / Ta-Tp | .53-.65 / .55-.68 / .88-.90; .54-.66 / .58-.72 / .82-.84; .57-.68 / .63-.75 / .77-.82 |
| recentre on Ta tokens, Δ val mAP@R (DB = unfitted half) | +.0003 / −.0007 / −.0011 |
| recentre on D tokens, Δ val mAP@R (DB = unfitted half; per seed all positive) | +.0241 / +.0107 / +.0127 |
| A: exact-code group reorder, oracle + / − ; image feature | +.010 / −.010, +.002; +.010 / −.011, +.002; +.008 / −.008, +.002 |
| A: all equal-distance ties, oracle + / − ; image feature | +.057 / −.051, +.022; +.052 / −.050, +.016; +.044 / −.041, +.011 |
| B: G6c HQ / HQ0 centres, Δ on the opposite half (both folds) | +.030-.033 / +.022-.024; +.013 / +.007-.011; +.010-.012 / +.009-.010 |

**Reading.** (1) RC-Ta's mean retrieval change is small (COCO seeds up to +.0037 / −.0053) and Ta's relative offset is smaller than D's; the EMA is written from
the caption-routed, augmented training path; deployment tokens have higher relative error and offset and are assigned differently on a third to
almost half of the images. That the routing is the main reason is a hypothesis (Ta-Tp agreement .77-.90 vs Tp-D .55-.75, but Tp-D also changes
train / eval mode); the .08 / .08 / .12 reference scale is an assumption, not a validated noise floor. (2) Centres fitted to deployment tokens help
retrieval on images not used for the fit, on every checkpoint; the G6c refit gains also persist on the opposite half (18 / 18 positive). This shows
that fitting the centres to the deployment input is useful; it does not prove the EMA algorithm itself unsuitable, and the base model has seen both
halves in training. Interpretability of the recentred codes (decoding / own lift / S4 / near-codon) is not measured. (3) Re-ordering exact-code groups at their
current rank positions moves retrieval little (an upper bound for that re-ordering, not for a new collision-free code); the larger room inside all
equal-distance ties is not a causal decomposition of losses. Nothing started.

---

## 2026-11-01 [no training] Collision decomposition and NUS retrieval diagnosis: 80-91 % of the duplicate DNA already exists as identical 5-codeword tuples (codon-head merging 7-17 %, projection 2-3 %), and 91-97 % of colliding pairs share a dataset label; NUS loses half of its retrieval gap to the anchor recipe inside the v6 run (epoch 4 -> 9), and the projection costs the same at every checkpoint

**Status:** 🟡 diagnostics (supervision collision_review_20261101.txt and directions_20261101.txt item 3, relaying the user's 11-01 requests; metric
definitions and scope pre-registered before any number). Tools `stageRA/collision_decomp.py` (validation DB = opt_train rows, the offline_mideval split;
encode_split codeword indices + RAW codes; BIOG = batch_global_first), runners `run_collision.sh` (12 / 12; control U_B / N == existing BIOG unique and
U_K >= U_R >= U_B on all 12) and `run_collision_g6c.sh` (18 / 18 G6c fits under the patched quantizer; control vs G6c BIOG unique passed), summary
`summarize_collision.py` → `stageRA/SUMMARY_COLLISION.md`; NUS: `run_nusdiag.sh` (15 / 15) → `stageRA/SUMMARY_NUSDIAG.md`. Validation, seed means. No test.

| dataset | setting | N | U_K / U_R / U_B (÷ N) | lost codes: tuple / codon head / projection | pair collision (BIOG) | largest bucket | colliding pairs sharing no label (random pairs) |
|---|---|---|---|---|---|---|---|
| COCO | v6 base | 9,000 | .546 / .504 / .491 | .89 / .08 / .03 | 1.26e-3 | 94 | .034 (.648) |
| COCO | T10W15 | 9,000 | .505 / .467 / .459 | .91 / .07 / .02 | 1.58e-3 | 106 | .044 |
| NUS | v6 base | 9,450 | .612 / .562 / .546 | .86 / .11 / .03 | 1.13e-3 | 133 | .089 (.530) |
| Flickr | v6 base | 4,500 | .647 / .574 / .560 | .80 / .17 / .03 | 1.86e-3 | 79 | .039 (.459) |
| COCO / NUS / Flickr | G6c HQ (frozen tokens) | | .502 / .443 / .435; .622 / .543 / .527; .671 / .568 / .553 | .88/.10/.01; .80/.17/.03; .74/.23/.03 | 2.63e-3; 1.18e-3; 1.84e-3 | 138; 116; 81 | |

NUS (BIOG val mAP@R, same queries / DB / relevance / R / bits; current offline_mideval reproduces every logged RAW value): B0 N4 .7183 → v6 e004 .7061
→ v6 e009 .6930; RAW → BIOG −.0072 / −.0100 / −.0092.

**Reading.** (1) Unique is lost mainly before the codon head: images already share all five codewords. A hard codeword→codon bijection could at most
lift U / N to U_K / N (+.055 / +.066 / +.087) and G7's offline one-to-one maps cost retrieval; not proposed. (2) Colliding pairs are mostly label-
consistent (3-9 % share no label vs 46-65 % of random pairs), so most duplicates join relevant images; how much retrieval the ties cost is not measured.
(3) The G6c refit that raised retrieval made more tuples on NUS / Flickr but merged more in the codon head and lowered U_B. (4) NUS: the projection is
not where retrieval is lost; half of the B0 → v6 final gap arises inside the v6 run between epochs 4 and 9 (while S4 rises); the cross-recipe half is
not separable (54 differing arguments; the v6 epoch-4 checkpoint is mid-anneal). No baseline validation-DB comparator exists (not measured). Nothing started.

---

## 2026-11-01 [offline diagnostic, no network retraining] Addendum G6c: the HQ r1.1 metric does NOT pass its gate — codon-only decoding rises by only +.006 / +.013 / +.007 (bar +.02) — so the HQ path ends; outside every rule, re-estimating the codeword centres on the training tokens raised global-first val retrieval on all three datasets (HQ +.037 / +.016 / +.014; HQ0 +.026 / +.010 / +.013), a gain that may be partly transductive because the validation database IS the fitting set

**Status:** 🔴 gate failed (pre-registered addendum G6c + HQT, written before any command; supervision directions_20261101.txt relaying the user's
11-01 instruction). Tool `stageRA/g6c_hq.py` (metric per design r1.1; quantizer input captured by a hook; anchors = model._local_raw_to_anchor_tokens
on frozen CLIP features of bare vocabulary words; patched quantizer forward returns the fitted centres, the model's own codon heads make the codons,
codebook_distances left unchanged; then postbio BIOG), runner `run_g6c.sh` (tmux `g6c` rc 0: fits 18 / 18, scored 54 / 54, patch applied in every HQ
log; control: CURRENT through the wrapper reproduces the existing base BIOG val mAP@R and unique exactly on seed 42 of all three datasets), summary
`summarize_g6c.py` → `stageRA/SUMMARY_G6C.md`. v6 base finals, validation, per-dataset means over seeds 42-44. Descriptive, no test.

| dataset | variant | Δ val mAP@R (BIOG) | Δ decoding AP (mean) | HQ − HQ0 decoding | own lift primary / slot 2 / action / scene (CURRENT) | S4 (CURRENT) | unique (CURRENT) | codewords per codon |
|---|---|---|---|---|---|---|---|---|
| COCO | HQ | +.0372 | +.006 | +.015 | 7.52 / 4.36 / 7.07 / 5.96 (5.28 / 3.37 / 3.70 / 4.97) | .519 (.555) | .435 (.491) | 1.43 / 1.52 / 1.70 / 1.55 |
| | HQ0 | +.0256 | −.009 | | 6.09 / 3.61 / 5.06 / 5.38 | .429 | .380 | 1.47 / 1.47 / 1.78 / 1.63 |
| NUS | HQ | +.0155 | +.013 | +.016 | 7.87 / 3.32 / 8.28 / 5.70 (6.71 / 3.28 / 7.84 / 5.34) | .742 (.722) | .527 (.546) | 1.47 / 2.13 / 1.87 / 1.62 |
| | HQ0 | +.0104 | −.003 | | 7.11 / 3.05 / 7.98 / 5.19 | .675 | .488 | 1.50 / 1.93 / 1.76 / 1.64 |
| Flickr | HQ | +.0140 | +.007 | +.006 | 5.72 / 2.40 / 4.97 / 3.46 (5.41 / 2.39 / 4.97 / 3.50) | .478 (.480) | .553 (.560) | 1.74 / 2.37 / 1.90 / 1.77 |
| | HQ0 | +.0134 | +.001 | | 5.44 / 2.19 / 4.85 / 3.33 | .463 | .524 | 1.75 / 2.49 / 1.86 / 1.72 |

CURRENT codewords per codon (seed 42): COCO 1.28 / 1.36 / 1.78 / 1.28, NUS 1.42 / 1.78 / 1.73 / 1.56, Flickr 1.41 / 1.94 / 1.67 / 1.51. Fit diagnostics
(SUMMARY_G6C.md): no fallback (64 active codewords on every slot), 60-64 cells used at the end, a few empty-cell steps.

**Reading (pre-registered).** 0 of 3 datasets meet all three conditions; the decoding bar (+.02) fails everywhere (HQ - HQ0 ≥ +.01 on COCO / NUS) →
the HQ r1.1 path ends; no new loss, alpha grid, MAJ / BIJ or cutoff change follows from this. This is a failure of this limited diagnostic, not proof
that every trained hybrid quantiser is impossible.
**Observed outside every rule (not a pass, not a candidate yet).** Re-estimating the codeword centres (10 mean-update steps on the opt_train tokens) and
letting the trained codon heads re-code them raised global-first val retrieval on all three datasets, most of it already without the word block (HQ0),
with own lift up on most axes but more codewords per codon (merging) and lower unique on COCO / NUS. Caveat: in this validation protocol the retrieval
database is the opt_train set — the same images the centres were fitted on — so part of the gain may be transductive and need not hold for an official
database of unseen images. A non-transductive check (fit on one half of opt_train, use the other half as the database) would be needed before treating
it as a deployable post-training step; nothing was started.

---

## 2026-10-31 [36 cells] Addendum LAMD (per-dataset loss weights; user 10-31: common = architecture / training method / loss ON-OFF, weights per dataset): MS-COCO selects text .10 / Wasserstein .15 (val mAP@R on the global-first DNA +.021, S4 +.008, every axis up); NUS-WIDE and Flickr25K keep their base weights — no candidate passes the screen; doubling text_hash_ntxent (THH) raises retrieval on all three datasets (+.008 / +.003 / +.006) but costs one axis on NUS (action −6 %) and Flickr (primary −9 %)

**Status:** 🟢 COCO weights changed to T10W15 (selection rule pre-registered as addendum LAMD + note, before any LAMD number; the LAM points were seen
before the rule was written — disclosed); NUS / Flickr unchanged. Chain `run_vlamd_chain.sh` (pin amend20; three 5-epoch smokes passed 20:54:37; 36 cells
in 12 queues, all rc 0), scoring `post_vlamd.sh` (finiteness 36 / 36; gstrat, slot, decoding, BIOG decoding, post-bio BIO / BIOG, BIOG val mAP@R 36 / 36;
BIOG applied in every log; LAM BIOG val mAP@R 27 / 27 via `run_mideval_biog_lam.sh`; summary rc 0 at 22:55:44) → `stageV6/SUMMARY_LAMD.md`
(`summarize_lamd.py`, finite-input rule checked on synthetic data). Arms (one weight change vs each dataset's v6 base, seeds 42-44): CBH / CBL =
λ_cibhash_ntxent ×1.5 / ×2/3; THH = λ_text_hash_ntxent ×2; TMH = λ_xmodal_commit and λ_text_code_kl ×2; plus the three LAM grid points.
Validation, seed-paired, final checkpoints; descriptive, no test.

| dataset | candidate | own Δ% primary / slot 2 / action / scene | ΔS4 BIOG | val mAP@R BIOG (Δ) | Δ unique | eligible |
|---|---|---|---|---|---|---|
| COCO (base .5935) | **T10W15 (selected)** | +15.3 / +32.9 / +15.3 / +1.7 | +.008 | .6145 (+.0210) | −.036 | ✓ |
| | THH | +20.7 / +42.4 / +16.9 / +1.4 | +.035 | .6016 (+.0081) | +.010 | ✓ |
| | CBL | +23.5 / +17.6 / +3.5 / +1.5 | +.013 | .5909 (−.0025) | +.030 | ✓ |
| | CBH / TMH / T05W05 / T05W15 | — | −.044 / −.077 / −.049 / −.156 | +.0143 / −.0121 / +.0097 / +.0116 | | ✗ |
| NUS (base .6930) | THH | +1.3 / −3.6 / **−6.4** / +7.7 | −.016 | .6957 (+.0027) | −.011 | ✗ |
| | T10W05 | +23.5 / **−11.7** / **−7.6** / +12.0 | +.074 | .6963 (+.0033) | +.019 | ✗ |
| | others (CBH, CBL, TMH, T05W05, T10W15) | action −12 … −35 % | | −.0021 … −.0143 | | ✗ |
| Flickr (base .7382) | THH | **−8.7** / +8.2 / +4.2 / −1.4 | +.029 | .7439 (+.0056) | +.020 | ✗ |
| | T10W05 | **−7.2** / +16.8 / +4.3 / −0.3 | +.055 | .7424 (+.0042) | +.070 | ✗ |
| | others (CBH, CBL, TMH, T05W05, T10W15) | | | −.0009 … −.0125 | | ✗ |

**Reading.** (1) Pre-registered selection: COCO → T10W15 (highest BIOG val mAP@R among eligible ∪ {base}; no other eligible candidate within .003);
NUS and Flickr → base weights (no eligible candidate). (2) Per-dataset loss weights give at most +.003 … +.006 BIOG val mAP@R on NUS / Flickr, and every
such gain costs one axis beyond −5 %; the cibhash weight in either direction and the meaning-side text pair (TMH) lower retrieval on both. (3) Doubling
text_hash_ntxent is the only change that raises retrieval on all three datasets; it fails the screen on NUS / Flickr by one axis each. (4) A
validation gain is not converted into the official-test floor (best 30-bit baseline + .01), which is checked only on the official test of a final
setting. No second-stage combination was started.

**Record of the closed weight search (supervision decision_lamd_20261031.txt).** Fixed comparator = each dataset's v6 base. Selected working weights
(provisional, not a final model): COCO T10W15 (text trio .10, Wasserstein .15), NUS base, Flickr base. T10W15 was a LAM point observed before the
LAMD rule. THH is kept as comparison material only (COCO: S4 +.035, RAW unique +.010, slot cos −.047); the .003 tie rule is not changed after the fact.
No further grid, no T10W15 + THH and no HQ combination started.
**Selected COCO T10W15 on the global-first DNA (existing outputs only; seeds 42-44 means, base → T10W15).** Codon-only decoding AP per axis
primary / other / action / scene .560 / .660 / .569 / .587 → .562 / .664 / .575 / .601 (mean .594 → .601). Exact-codon own lift 5.28 / 3.37 / 3.70 / 4.97
→ 5.77 / 4.46 / 4.14 / 5.09 (+9 / +32 / +12 / +2 %; the screen column above is on RAW codes: +15 / +33 / +15 / +2 %); S4 .555 → .563. BIOG val mAP@R
.5935 → .6145. Diversity on the global-first DNA (val split, offline_mideval unique) .491 → .459 (−.032); RAW unique −.036; deployed slot-token cosine
+.031 (slots more alike). Near-codon sharing: not measured for the LAM / LAMD runs.

---

## 2026-10-31 [offline diagnostic, no network retraining] Addendum G6b: re-quantising the frozen tokens in a VISUAL space keeps retrieval on all three datasets, and an equal-weight visual + word-score space with one-to-one codons (hyb BIJ) keeps retrieval while raising codon decoding on MS-COCO and NUS-WIDE (+.043 / +.051 AP) but not on Flickr25K (retrieval −.031); the visual-space and word-space joint interventions (partition + codon table + projection) gave different retrieval results — no single cause is established

**Status:** 🟡 diagnostic (pre-registered addendum G6b + reading note, both before any number). Tool `stageRA/requant2.py` (= requant.py + `--space`),
runner `run_requant2.sh` (tmux `requant2`: fits 18 of 18, scored 108 of 108, re-quantisation applied in every log; rc 1 only because the written control
failed — see below), summary `stageRA/summarize_g6b.py` → `SUMMARY_G6B.md`. v6 base finals, 3 datasets × seeds 42-44, global-first DNA, validation.
**Control:** the written form (k-means centres bit-identical to G6) FAILED (accepted by the supervision review as a substitute functional control for
this descriptive comparison only; it does not prove identity of every assignment or of BIJ downstream): centres differ by ≤ 2.4e-7 even at G6's own thread count (run-to-run order
of sklearn's multi-threaded reduction); scaler / ridge bit-identical, MAJ / BIJ tables identical on every slot; downstream check: requant2 word-MAJ
val mAP@R and unique identical to G6 on all three datasets (|Δ| = 0). Deviation recorded in the pre-registration before any vis / hyb number was read.

| dataset | variant | Δ val mAP@R vs CURRENT | Δ decoding AP (axis mean) | S4 (CURRENT) | unique (CURRENT) |
|---|---|---|---|---|---|
| COCO | word MAJ / BIJ (G6) | −.043 / −.044 | +.026 / +.057 | .596 / .599 (.555) | .497 / .830 (.491) |
| | vis MAJ / BIJ | **+.012** / +.017 | −.015 / +.008 | .416 / .364 | .351 / .426 |
| | hyb MAJ / **BIJ** | +.004 / **+.018** | +.013 / **+.043** | .517 / .515 | .409 / .513 |
| NUS | word MAJ / BIJ (G6) | −.019 / −.042 | +.036 / +.076 | .932 / .952 (.722) | .642 / .934 (.546) |
| | vis MAJ / BIJ | +.004 / −.017 | −.004 / +.019 | .637 / .379 | .462 / .544 |
| | hyb MAJ / **BIJ** | +.006 / **−.001** | +.017 / **+.051** | .776 / .578 | .510 / .645 |
| Flickr | word MAJ / BIJ (G6) | −.014 / −.077 | +.034 / +.067 | .662 / .756 (.480) | .769 / .985 (.560) |
| | vis MAJ / BIJ | −.004 / −.034 | −.008 / +.015 | .399 / .301 | .507 / .610 |
| | hyb MAJ / BIJ | **+.009** / −.031 | +.014 / +.047 | .535 / .467 | .580 / .732 |

CURRENT val mAP@R (global-first): COCO .5935, NUS .6930, Flickr .7382. Per-axis own lift and decoding per axis are in SUMMARY_G6B.md.

**Reading (pre-registered, narrowed).** (a) vis + MAJ stays within −.008 of CURRENT on 3 of 3 datasets: with a visual partition the re-quantisation
procedure kept retrieval on all three datasets, while the word-space intervention (G6) did not: two joint interventions (partition + codon table +
projection; vis is a standardised-token k-means, not the learned VQ) with different results; this does not establish that the word partition alone
causes G6's loss. (b) hyb BIJ passes both conditions on 2 of 3 datasets (COCO, NUS); by the rule this allows PROPOSING a
trained semantic-hybrid codebook (user decision), not adopting one; no mixing-ratio grid or training was started. Observed, not in any rule:
(1) hyb BIJ lowers exact-match S4 on COCO (.555 → .515) and NUS (.722 → .578) while raising own lift on most axes (other-slot sharing rises too);
(2) hyb MAJ raises retrieval on all three datasets (+.004 / +.006 / +.009) with smaller decoding gains (+.013 … +.017, below the +.02 bar);
(3) a plain visual k-means of the standardised tokens (vis MAJ) already beats the trained EMA codebook on COCO retrieval (+.012) at a lower unique
rate (.491 → .351) — the learned partition is not retrieval-optimal there. Frozen tokens throughout; what a network trained with such a quantiser does
is not tested.

---

## 2026-10-31 [source change, no training] Common evaluator: explicit bio-projection policy (global-first) applied; a compatibility regression in the first version found and fixed; full suite = the 43 known failures, 0 new; source pin amend20

**Status:** 🟢 applied (worktree, uncommitted; commit is the user's decision). Basis: addendum PB decision (global-first projection adopted) and the
second external review (evaluator integration, overwrite protection, validation before the int8 cast, infeasible-input handling).

**Change (one behaviour, opt-in; the DP default is unchanged in keys and values).**
| file | change |
|---|---|
| `dna_utils/bio_constraints.py` | `batch_project_to_valid(..., *, policy="dp_base_hamming_v1")`; new `project_to_valid_global_first` (same constraints and the same minimum edit count as the DP; among minimum solutions, local-base edits are minimised, ties to the first position); `projection_policy` returned only for a non-default policy |
| `dna_utils/__init__.py` | exports |
| `evaluation_siglip2.py` | `--bio_projection_policy`; input validated before the int8 cast; output `..._bioproj.json` for the default, `..._bioproj__<policy>.json` otherwise; `*_projection_policy` stats keys only for a non-default policy |
| `scripts/apply_bio_projection.py` | `--projection_policy`; policy-tagged save names; memo key includes the policy only when non-default |
| `tests/test_bio_projection_global_first.py` (new) | 19 tests: brute-force optimality incl. the (L 6, GC .4-.6, run 1) case and the GTAACG regression; default outputs carry no policy key |

**Timeline and regression check (full suite, CPU, `pytest -q tests`, exit code read from the tmux status).**
| step | time (KST, from run records) | result |
|---|---|---|
| pre-patch suite `suite_pre_full` | 03:19:00-03:30:31 | 43 failed / 1856 passed / 55 skipped (known list `stageRA/postbio/suite/pre_failures.txt`) |
| first version applied | between 03:30:38 (pre list written) and 03:30:48 (next suite start) | — |
| `suite_post_full` | 03:30:48-03:42:34 | 54 failed: the 43 known + 11 NEW (test_seal_cell_analysis 6, test_phase3_select_n 4, test_campaign_ledger 1: sealed-output validators refused `db_projection_policy` / `qy_projection_policy`, which the first version added even for the default policy) |
| fix (staging): policy keys only for a non-default policy; tests assert the default key set | — | the three suites: 209 passed |
| fixed files applied | 03:47:51.10-.12 (file mtimes; live = staging bytes) | — |
| `suite_post2_full` | 03:47:51-03:59:32 | 43 failed (same 43 names as pre-patch; 0 new, 0 gone) / 1875 passed (= 1856 + the 19 new tests) / 55 skipped |

**Pin amend20** = the amend19 list + `tests/test_bio_projection_global_first.py` (192 entries; `stageV6/SOURCE_DIGESTS_amend20.txt`, file sha256
fa92a326...0781). Entries that differ from amend19: exactly the four patched sources; added: the new test. Fixed-version identity = the per-file
sha256 in amend20 (bio_constraints d523a9a2..., __init__ 385d762d..., evaluation_siglip2 72b4d24d..., apply_bio_projection fe03d2b3..., test 11ff5891...);
the earlier reviewed patch hash 97df8c80... identifies the first version and is not reused.

**Reading.** The evaluator can now produce the adopted global-first DNA directly; existing default-policy outputs and validators are untouched. The
first version's regression shows that a limited source review does not establish integration compatibility; the full suite is the check. Runs
scored before this entry used the `stageRA/postbio_score.py` / `stageT/score_test_codes_gf.py` wrappers (same projection function, verified by
brute force), not this evaluator path.

---

## 2026-10-31 [evaluation, no training] Addenda P15B and COMP: P1-P5 hold on the adopted global-first DNA exactly as on the raw bases (COCO / NUS 5 of 5; Flickr all but P4 "sunset"; the axis-permutation control P5 follows on all three, Flickr only at its N4 training checkpoint); the held-out composition test (primary x scene) is inconclusive on all three datasets (7-8 images whose element pairs never co-occur in training captions; minimum 30)

**Status:** 🟢 P15B recorded; 🟡 COMP inconclusive by its pre-registered support rule. Pre-registrations: addenda P15B and COMP (both before any
number; supervision decision_after_lam_evaluation items A and B). P15B: P1-P3 from the existing global-first global_stratified outputs (base:
stageRA/postbio/BIOG; matched OFF: stageRA/postbio/near/gstrat); P4 / P5 through postbio_score.py --mode BIOG around label_code_nmi.py and
slot_axis_matrix.py (tmux `p15b_2` rc 0: label nMI 3 of 3, matrices 9 of 9, BIOG applied in every log). COMP: `stageRA/comp_eval.py` (controls: the
script's primary / scene AP equals the BIOG decoder output exactly, .5566 / .5827 on COCO s42; trainer split = decoder fit rows on all three datasets),
runner `run_comp.sh` (tmux `comp` rc 0, 18 of 18). Summaries `stageRA/SUMMARY_P15B.md`, `SUMMARY_COMP.md`. Validation, seeds 42-44. Descriptive, no test.

| dataset | P1 RAW / BIOG | P2 RAW / BIOG (Δ S_obj per seed, BIOG) | P3 RAW / BIOG | P4 RAW / BIOG | P5 RAW / BIOG (R[slot4, primary] per seed, BIOG) |
|---|---|---|---|---|---|
| coco | PASS / PASS | PASS / PASS (+0.591 / +0.668 / +0.568) | PASS / PASS | PASS / PASS | FOLLOWS / FOLLOWS + slot-2 axis moves (+0.946 / +0.882 / +0.872) |
| nus | PASS / PASS | PASS / PASS (+0.667 / +1.125 / +0.530) | PASS / PASS | PASS / PASS | FOLLOWS / FOLLOWS + slot-2 axis moves (+0.772 / +0.441 / +0.787) |
| flickr25k | PASS / PASS | PASS / PASS (+1.013 / +0.570 / +0.907) | PASS / PASS | fail / fail | FOLLOWS / FOLLOWS + slot-2 axis moves (+0.706 / +0.683 / +0.848) |

COMP held-out classes (identical across seeds): U (every primary x scene pair unseen in the training captions) COCO 8 / NUS 7 / Flickr 8; S (every pair
seen >= 5 times) 485 / 516 / 185; no element-matched element reached 3 U images. Reported only: joint primary+scene recovery (top-5) on S images, ON / OFF:
COCO .757-.777 / .619-.680, NUS .570-.605 / .535-.568, Flickr .627-.670 / .557-.611 (all seeds ON > OFF).

**Reading.** (1) The slot-role evidence of addenda W / X, including the axis-permutation control, carries over unchanged to the final DNA. N44 / N9 / N4 are training checkpoints (--stop_after_epoch), not DNA lengths (all codes are 15 nt); the Flickr P5 reading comes from the N4 permutation arm only and is not a permutation control for the final N9 checkpoint (no new arm trained). [Updated 2026-11-03 by Addendum P5W: the selected COCO T10W15 N44 and Flickr N9 now have their own permutation arms (FOLLOWS 3 / 3 each, slot-2 axis moves); NUS N9 remains this P15B reading. COCO action does not follow.] (2) This
caption set has almost no held-out images whose primary x scene combination is absent from the training captions, so a composition claim cannot be
tested with these captions and splits; per the pre-registration the reading is inconclusive and no threshold is lowered. Caption absence would not
in any case mean absence from the images or from CLIP pre-training. (3) Status: evaluated, inconclusive for lack of support (not "untested", and
neither a success nor a failure of compositional generalisation). The ON > OFF rows on S images concern combinations seen in training and do not
stand in for unseen-combination recovery; a [0, 0] bootstrap interval at zero successes is not evidence of an exact zero effect. Not done: an
independent re-derivation of the row-order pairing and of every arm's caption-filtered fit rows (supervision review 2026-10-31; no mismatch found).

---

## 2026-10-31 [27 cells] Addendum LAM (plan v5 stage B, loss-weight grid): no grid point is acceptable on all three datasets — each dataset keeps its own weights; text .10 / Wasserstein .15 passes the screen on COCO only, and text .10 / Wasserstein .05 raises NUS / Flickr specificity (S4 +.074 / +.055) but loses a weak axis on each

**Status:** 🔴 for a uniform λ set (pre-registered reading, addendum LAM with its 01:28 tie-rule note, before any number). Chain `run_vlam_chain.sh`
(tmux `vlam_chain` rc 0: three 5-epoch smokes passed 01:26:43 — λ values as intended, finite, e004 eval, epoch-0 loss differs from the base; 27 cells in
12 queues at 01:27:21), scoring `post_vlam.sh` (tmux `vlam_post`: 27 runs, finiteness 27/27, gstrat / slot / decoding / BIOG decoding / post-bio 27 of 27;
main summary rc 0 at 03:12:55) → `stageV6/SUMMARY_LAM.md`. "Promising" is a screen mixing RAW own lift / mAP / unique with S4 on the global-first DNA.
n = 3, validation, descriptive, no test.

## coco (anchor recipe − .008 = 0.6276)
| grid point (text v, wasserstein w) | own Δ% primary / slot 2 / action / scene | own Δ% exclusive | ΔS4 raw / BIOG | Δ val mAP@R (mean mAP@R) | Δ unique | Δ slot cos | Δ decoding AP (BIOG, axis mean) | Δ Agreement | guard (나) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| T05W05 V6c1fK64apG0PSLT05W05 | +4.5 / +22.1 / +11.4 / -1.2 | +3.3 / +5.1 / +1.1 / +1.0 | -0.045 / -0.049 | +0.0060 (0.6130) | -0.073 | +0.057 | -0.010 | +0.008 | ✗ | not promising |
| T05W15 V6c1fK64apG0PSLT05W15 | -0.0 / +17.5 / +6.8 / -9.7 | -6.8 / +9.8 / -9.6 / -10.9 | -0.153 / -0.156 | +0.0094 (0.6164) | -0.108 | +0.088 | -0.011 | -0.017 | ✗ | not promising |
| T10W15 V6c1fK64apG0PSLT10W15 | +15.3 / +32.9 / +15.3 / +1.7 | +14.9 / +26.8 / +11.6 / +3.4 | +0.003 / +0.008 | +0.0179 (0.6248) | -0.036 | +0.031 | +0.006 | -0.008 | ✗ | PROMISING |
## nus (anchor recipe − .008 = 0.7175)
| grid point (text v, wasserstein w) | own Δ% primary / slot 2 / action / scene | own Δ% exclusive | ΔS4 raw / BIOG | Δ val mAP@R (mean mAP@R) | Δ unique | Δ slot cos | Δ decoding AP (BIOG, axis mean) | Δ Agreement | guard (나) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| T05W05 V6fK64apG0PSLT05W05 | +7.7 / -13.5 / -34.5 / -0.4 | +17.9 / -11.2 / -37.5 / -1.3 | -0.065 / -0.071 | -0.0032 (0.6990) | -0.014 | -0.003 | -0.009 | -0.010 | ✗ | not promising |
| T10W05 V6fK64apG0PSLT10W05 | +23.5 / -11.7 / -7.6 / +12.0 | +40.7 / -10.7 / +2.4 / +16.0 | +0.063 / +0.074 | +0.0043 (0.7065) | +0.019 | -0.060 | +0.007 | -0.004 | ✗ | not promising |
| T10W15 V6fK64apG0PSLT10W15 | +13.4 / +0.2 / -32.8 / +13.0 | +24.0 / +0.6 / -28.7 / +13.2 | +0.016 / +0.003 | -0.0046 (0.6976) | +0.034 | -0.053 | +0.007 | -0.002 | ✗ | not promising |
## flickr25k (anchor recipe − .008 = 0.7399)
| grid point (text v, wasserstein w) | own Δ% primary / slot 2 / action / scene | own Δ% exclusive | ΔS4 raw / BIOG | Δ val mAP@R (mean mAP@R) | Δ unique | Δ slot cos | Δ decoding AP (BIOG, axis mean) | Δ Agreement | guard (나) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| T05W05 V6fK64apG0PSLT05W05 | -9.0 / +0.6 / -5.1 / -6.6 | -9.8 / -0.9 / -4.2 / -7.5 | -0.054 / -0.027 | -0.0135 (0.7344) | +0.024 | -0.009 | -0.006 | -0.006 | ✗ | not promising |
| T10W05 V6fK64apG0PSLT10W05 | -7.2 / +16.8 / +4.3 / -0.3 | -7.2 / +15.8 / +8.4 / +1.9 | +0.037 / +0.055 | +0.0013 (0.7492) | +0.070 | -0.051 | +0.004 | -0.021 | ✓ | not promising |
| T10W15 V6fK64apG0PSLT10W15 | +1.3 / +11.5 / +6.8 / -28.8 | +2.3 / +11.5 / +8.6 / -27.0 | -0.001 / -0.003 | -0.0085 (0.7394) | +0.042 | -0.050 | +0.013 | -0.022 | ✗ | not promising |

**Reading.** (1) Pre-registered: no grid point is either the base point or promising on all three datasets → keep each dataset's base weights; no grid
extension. (2) Raising the text terms (.05 → .10) is the only direction that raises slot specificity on NUS and Flickr, but it moves specificity between
axes (NUS primary +24 % with condition −12 % / action −8 %; Flickr condition +17 % with primary −7 %). (3) On COCO, text .10 with Wasserstein .15 passes the
screen (every axis +2 … +33 %, S4 +.008, retrieval +.018, still below guard (나)); it is a COCO-only result and not a uniform setting.

---

## 2026-10-31 [official test, read once] Addendum TEST-OFF: on the official test, text supervision beats the matched text-OFF model by +.046 (NUS-WIDE) and +.038 (Flickr25K) BIO mAP@R under the adopted projection, every seed positive (old projection +.043 / +.034); COCO OFF encoded only

**Status:** 🟢 recorded (pre-registered addendum TEST-OFF, before any command; read once). Chain `stageV6/run_refit_off.sh` (tmux `refit_off` rc 0,
18,811 s): three 1-epoch refit smokes passed 21:43:49 (args incl. disable_text_supervision, isolation line, no final-extraction line, finite, weights),
9 of 9 refit cells rc 0, finals 9 of 9 (23:10:12), plain dense encode 9 of 9 DB files (02:19:45), NUS and Flickr scored with the old projection
(02:53:14). Then, as pre-registered under the adoption decision, the same codes re-scored once through `stageT/score_test_codes_gf.py` (tmux
`test_{nus,flickr}_off_gf` rc 0; replacement ran 6 times each); per-run files tagged by policy. Control: raw mAP@R identical between the two scorings.
COCO OFF codes are encoded and not scored (scored together with the COCO final). n = 3, descriptive, no test.

| official test, BIO mAP@R | NUS ON (v6 base) | NUS OFF | ON − OFF per seed (42 / 43 / 44) | Flickr ON | Flickr OFF | ON − OFF per seed |
|---|---|---|---|---|---|---|
| old projection | .8087 | .7662 ± .0029 | +.036 / +.043 / +.048 (mean +.043) | .8430 | .8086 ± .0097 | +.030 / +.030 / +.044 (mean +.034) |
| global-first (adopted) | .8065 | .7605 ± .0021 | +.040 / +.048 / +.051 (mean +.046) | .8438 | .8057 ± .0083 | +.036 / +.035 / +.044 (mean +.038) |

BIO unique (global-first, DB): NUS ON .217 / .215 / .223 vs OFF .094 / .106 / .103; Flickr ON .428 / .412 / .394 vs OFF .336 / .328 / .324.

**Reading.** The validation ON − OFF retrieval gap (+.043 / +.041) holds on the official test (+.046 / +.038 under the adopted projection), with every seed
positive and far fewer duplicate codes. This is the official-test version of the paper's "text ON vs matched OFF" retrieval comparison; the slot-wise
interpretability readings remain validation-only.

---

## 2026-10-31 [supervised offline diagnostic, no network retraining] Addendum GATE G6: re-quantising the trained slot tokens in the word-score space at deployment raises codon decoding (+.026 … +.076), S4 (up to .72 → .95 on NUS) and unique, but costs retrieval on every dataset (−.014 … −.077) — not viable by the pre-registered rule; the gates show a consistent trade-off between a retrieval-shaped and a meaning-shaped 64-state partition

**Status:** 🔴 gate not passed (pre-registered G6, written before any number). Tool `stageRA/requant.py` (fit: StandardScaler + ridge + k-means(64) on
predicted axis-word scores, opt_train rows only; deployment: image-only assignment; codons MAJ = members' most frequent current codon, BIJ = one-to-one
by cell-centre similarity; global slot unchanged; adopted global-first projection), runner `run_requant.sh` (tmux `requant` rc 0: 9 fits, 54 of 54 scored,
re-quantisation applied in every log), summary `stageRA/SUMMARY_G6.md`. v6 base, validation, seeds 42-44. Descriptive, no test.

## coco
| variant | val mAP@R | unique | decoding AP | own lift | S4 |
|---|---|---|---|---|---|
| CURRENT | 0.5935 | 0.491 | 0.560 / 0.660 / 0.569 / 0.587 | 5.28 / 3.37 / 3.70 / 4.97 | 0.555 |
| MAJ | 0.5509 | 0.497 | 0.571 / 0.698 / 0.594 / 0.618 | 3.81 / 1.88 / 3.62 / 4.39 | 0.596 |
| BIJ | 0.5496 | 0.830 | 0.626 / 0.702 / 0.624 / 0.653 | 5.10 / 2.57 / 6.67 / 5.64 | 0.599 |
| MAJ − CURRENT | -0.0425 | | mean +0.026 | | |
| BIJ − CURRENT | -0.0438 | | mean +0.057 | | |
## nus
| variant | val mAP@R | unique | decoding AP | own lift | S4 |
|---|---|---|---|---|---|
| CURRENT | 0.6930 | 0.546 | 0.427 / 0.746 / 0.633 / 0.518 | 6.71 / 3.28 / 7.84 / 5.34 | 0.722 |
| MAJ | 0.6738 | 0.642 | 0.474 / 0.786 / 0.658 / 0.551 | 4.68 / 3.14 / 5.48 / 5.58 | 0.932 |
| BIJ | 0.6512 | 0.934 | 0.534 / 0.819 / 0.683 / 0.594 | 6.24 / 4.10 / 5.89 / 6.56 | 0.952 |
| MAJ − CURRENT | -0.0192 | | mean +0.036 | | |
| BIJ − CURRENT | -0.0418 | | mean +0.076 | | |
## flickr25k
| variant | val mAP@R | unique | decoding AP | own lift | S4 |
|---|---|---|---|---|---|
| CURRENT | 0.7382 | 0.560 | 0.413 / 0.686 / 0.526 / 0.524 | 5.41 / 2.39 / 4.97 / 3.50 | 0.480 |
| MAJ | 0.7240 | 0.769 | 0.439 / 0.733 / 0.531 / 0.582 | 3.34 / 2.58 / 4.75 / 2.65 | 0.662 |
| BIJ | 0.6615 | 0.985 | 0.482 / 0.776 / 0.552 / 0.606 | 3.35 / 3.57 / 5.03 / 3.24 | 0.756 |
| MAJ − CURRENT | -0.0143 | | mean +0.034 | | |
| BIJ − CURRENT | -0.0767 | | mean +0.067 | | |

**Reading.** (1) Pre-registered: neither variant keeps retrieval within −.008 of the current DNA on any dataset → the semantics-aligned partition is not a
viable direction under the current retrieval rule; per the supervision decision no threshold or grid is extended. (2) Across G5-G7 the same pattern
holds: partitions or codon maps shaped by meaning raise decoding, exact-match specificity and code diversity, while the trained (instance-contrastive)
partition and its merged codon map carry retrieval. The trade-off is largest for BIJ and smallest for MAJ on NUS / Flickr (−.019 / −.014 for +.036 /
+.034 decoding AP and +.21 / +.18 S4). (3) Whether a network trained with such a quantiser could keep both is not tested here; launching it would need its
own decision, since this gate did not open it.

**Correction (2026-10-31, supervision review of G6; wording only, no rerun).** (1) "Global slot unchanged" holds before the projection only; with new local
codes the global-first projection may edit different global bases. (2) Reading (2) overstated the pattern: meaning-shaped maps did not raise exact-match
specificity in general — G7 lowered S4, and in G6 decoding AP rose while the own-slot lift fell on some axes (NUS BIJ action AP .633 → .683, own lift 7.84 →
5.89; Flickr BIJ primary likewise); COCO BIJ action improved on both. (3) These are results of frozen tokens + a new partition + a codon layout + the
projection together; they do not establish an unavoidable meaning-retrieval trade-off or its cause (e.g. the instance-contrastive objective). Accurate
statement: the tested post-hoc re-quantisations raised codon-only word AP on the final DNA but did not keep retrieval or meet the full contribution.

---

## 2026-10-31 [supervised offline diagnostic, no network retraining] Addendum GATE G5: the same 64 states partitioned in a text-learned space keep more meaning — k-means on ridge-predicted axis-word scores raises codon-free decoding AP by +.049 / +.063 / +.058 over the trained codeword (3 of 3 datasets), while k-means on the visual token matches the trained codebook (+.000 / +.003 / +.001)

**Status:** 🟡 gate passed (pre-registered G5, written before any number; control: P0 reproduces the decoder's codeword AP exactly, COCO s42
.5712 / .6808 / .5912 / .6007). Tool `stageRA/gate_g5_partition.py` (partitions fitted on opt_train rows only; scored with the decoder's own
`decode_slot`), runner `run_g5.sh` (tmux `g5`, 9 of 9), summary `stageRA/SUMMARY_G5.md`. v6 base, validation, seeds 42-44. Retrieval of the new
partitions was not measured (stated limitation). Descriptive, no test.

## coco (axes primary_object / other_object / action / scene_type)
| partition | AP per axis | mean − P0 |
|---|---|---|
| P0_codeword | 0.576 / 0.668 / 0.592 / 0.613 | +0.000 |
| P1_kmeans_token | 0.581 / 0.665 / 0.578 / 0.627 | +0.000 |
| P2_kmeans_wordscores | 0.627 / 0.711 / 0.634 / 0.676 | +0.049 |
## nus (axes primary_object / condition / action / scene_type)
| partition | AP per axis | mean − P0 |
|---|---|---|
| P0_codeword | 0.450 / 0.757 / 0.651 / 0.552 | +0.000 |
| P1_kmeans_token | 0.459 / 0.755 / 0.654 / 0.556 | +0.003 |
| P2_kmeans_wordscores | 0.537 / 0.824 / 0.691 / 0.609 | +0.063 |
## flickr25k (axes primary_object / condition / action / scene_type)
| partition | AP per axis | mean − P0 |
|---|---|---|
| P0_codeword | 0.422 / 0.704 / 0.547 / 0.558 | +0.000 |
| P1_kmeans_token | 0.420 / 0.719 / 0.543 / 0.554 | +0.001 |
| P2_kmeans_wordscores | 0.488 / 0.782 / 0.565 / 0.626 | +0.058 |

**Reading.** The token -> codeword loss found by G1 (−.06 … −.20 probe AP) is not only the cost of 64 states: the trained EMA codebook is as good as an
offline visual k-means, but a 64-cell partition in a space learned from the training captions (image-only at inference: ridge on the slot token) keeps
.05-.06 more decoding AP on every dataset. This makes a semantics-aligned quantiser a candidate direction, conditional on retrieval (G6, next). It differs
from Stage 7 A' (caption-cluster membership at training, visual nearest-codeword at deployment) in that the assignment space is the same image-only
projection at training and deployment; whether it repeats A's retrieval cost is exactly what G6 tests.

---

## 2026-10-31 [diagnostics, no training] Addendum GATE: none of the three training-free gates opens a full-training direction — the global codon already carries retrieval (removing it costs −.026 / −.011 / −.005), a one-to-one codeword→codon map raises codon decoding on every dataset but costs retrieval (−.018 to −.035), and joint context adds nothing to the slot's own token (action gain ≤ +.005); the largest measured loss is quantisation itself (pre-VQ token → codeword probe AP −.06 … −.20 on every axis)

**Status:** 🟡 diagnostics (pre-registered addendum GATE with notes, each written before its numbers). Gates for the two candidate directions of the
supervision review (critical_review_issues_1_8.txt): #4 global-head retrieval path, #7 codeword→codon map, #1 uniform context reader; plus the loss-location
table. Tools (analysis only, no source change): `stageRA/gate_g3_loss_location.py`, `postbio_score.py --mode BIOG_NOGLOBAL` (G4a), `stageRA/codon_map.py`
(offline tables CURRENT / REPAIR / GEOM, built from the trained codebooks and the training-usage buffer only; control: CURRENT reproduces the BIOG S4 .5034
exactly), `run_codon_map*.sh`, `stageRA/gate_g1_probe.py` (ridge probes fitted on opt_train rows). Summaries `stageRA/GATE_G3_LOSS_LOCATION.md`,
`SUMMARY_GATE.md`, `SUMMARY_G1.md`. v6 base finals, three datasets, seeds 42-44, validation. Descriptive, no test.

| gate | COCO | NUS | Flickr | pre-registered reading |
|---|---|---|---|---|
| G3 decoding AP codeword → RAW codon (axis range) | −.007 … −.018 | −.009 … −.024 | −.007 … −.020 | loss-location table (NUS action own lift rises 6.38 → 7.87: merging is not always harmful) |
| G3 decoding AP RAW → BIOG codon | −.001 … −.015 | −.001 … −.010 | −.001 … −.014 | — |
| G4a Δ BIOG val mAP@R, global codon removed | −.0262 | −.0108 | −.0051 | the global codon carries retrieval information |
| G4b Δ mAP@R, GEOM map on the global slot | −.0012 | +.0014 | −.0012 | does not support the cb0 direction (0 of 3 ≥ +.003) |
| G7 REPAIR-all: Δ decoding AP (mean) / Δ mAP@R | +.010 / −.013 | +.012 / −.034 | +.021 / −.057 | no (decoding passes 3/3, retrieval fails) |
| G7 GEOM-all: Δ decoding AP / Δ mAP@R / Δ unique | +.008 / −.008 / +.047 | +.013 / −.014 / +.054 | +.019 / −.031 / +.069 | no |
| G1 action: CONTEXT − max(OWN, OTHERS) | +.005 | −.009 | −.010 | do not pursue the context reader (0 of 3 ≥ .02) |
| G1 probe OWN − CODEWORD (axis range) | +.074 … +.132 | +.073 … +.198 | +.061 … +.132 | (reported) |

G7 GEOM keeps the near-codon lift (distance-1 lift COCO 1.59 / 1.31 / 1.74 / 1.81, NUS 2.04 / 1.76 / 2.09 / 1.95, Flickr 1.74 / 1.61 / 1.68 / 1.54) and P(share |
same codon) (e.g. Flickr .168 / .251 / .090 / .177 vs CURRENT .155 / .212 / .082 / .146), but exact-match S4 falls (.555 → .435 COCO) because merged
codewords no longer share a codon, and retrieval falls with it.

**Correction (2026-10-31, supervision review; wording only).** REPAIR is the minimum-total-Hamming bijection to the head's map (Hungarian); it does not
guarantee that only colliding codewords move, and the column-index tie term is constant over permutations (no effect). G1 used linear probes on pooled
tokens and G7 a cosine-based arrangement: the negative readings do not exclude a non-linear reader or a learned codon head.

**Reading.** (1) The candidate directions #4 and #1 have no support from their gates; #7 helps decoding only at a retrieval cost the rule does not allow.
(2) The current codeword merging trades decoding for retrieval and exact-match sharing. (3) Every axis on every dataset loses .06-.20 probe AP between
the pre-quantisation slot token and its 64-state codeword; part of this is the inherent cost of 64 states, part may be how the EMA codebook partitions
the token space (visual geometry, not the axis words) — not yet separated. G3 and G1 are per-level refitted readouts and relative lifts; they do not
establish the main cause of the absolute reliability limit (#3).

---

## 2026-10-31 [scoring, no training] Addenda PB-DEC / PB-NEAR: on the adopted global-first DNA, (1) codon-only decoding keeps its accuracy (BIOG − RAW ≥ −.026, scene largest; coverage ≥ .986) and the text model beats its matched OFF on every axis of every dataset; (2) element sharing falls monotonically with the base-Hamming distance between two images' slot codons on 3/3 seeds for every axis, and the "close codons carry meaning" reading holds on 11 of 12 dataset-axes (not NUS action)

**Status:** 🟢 evaluation result (no model change). Pre-registration: addenda PB-DEC (written in the command that started `dec_biog` at 00:59:05) and PB-NEAR (before `near_dist` started at 01:01:16), both before any number beyond
the control cell; prompted by the supervision review (decoding and pair readings had been on RAW bases only). Tools (analysis only):
`stageRA/postbio_score.py --mode BIOG` around the unchanged `stagePD/codon_word_decoding.py` (dictionary on opt_train captions, held-out train rows,
one slot's codon as input; runner `run_decoding_biog.sh`, tmux `dec_biog` rc 0: 45 of 45, BIOG fired in every log) and `stageRA/codon_distance_sharing.py`
(the unchanged `global_stratified.py` on the global-first DNA, plus per slot and distance d ∈ {0..3}: pairs, sharing pairs, P(share|d), lift_d, also in
the global-codeword-differs stratum; runner `run_codon_distance.sh`, tmux `near_dist` rc 0: 18 of 18). Controls: decoding PASS reproduces the RAW
decoding exactly (codon and codeword blocks); the distance scorer's own S4 equals the postbio BIOG S4 exactly (.5034, every axis).
Summary `stageRA/SUMMARY_DECODING_NEAR.md`. n = 3, validation, descriptive, no test.

**Decoding (codon own-slot AP on BIOG, seed means; axes primary / slot 2 / action / scene).**

| | COCO | NUS | Flickr |
|---|---|---|---|
| v6 base | .560 / .660 / .569 / .587 | .427 / .746 / .633 / .518 | .413 / .686 / .526 / .524 |
| matched OFF | .444 / .579 / .471 / .478 | .391 / .638 / .585 / .461 | .375 / .624 / .512 / .494 |
| base − OFF | +.116 / +.081 / +.098 / +.109 | +.036 / +.107 / +.048 / +.058 | +.039 / +.062 / +.014 / +.030 |
| base BIOG − RAW | −.002 / −.001 / −.005 / −.015 | −.001 / −.003 / −.003 / −.010 | −.001 / −.002 / −.001 / −.014 |
| shuffled-label prior | .202 / .297 / .227 / .141 | .131 / .443 / .300 / .159 | .190 / .387 / .258 / .212 |
| SG / P / SGP (primary) | .603 / .564 / .588 | .476 / .435 / .477 | .438 / .411 / .433 |

**Correction (2026-10-31, written about 01:27 by file mtime; supervision review; wording only, no number changes).** In the decoding table the row "shuffled-label prior" is the
shuffled-codon control: the same fitted dictionary applied to held-out codons permuted across images (`codon_word_decoding.py:123`), not a prior-only or
label-shuffle baseline. "coverage ≥ .986" in the title is codon support coverage: the share of held-out queries whose codon has train support ≥
min_support (`heldout_codon_decoding.py:168`), not the share of rows with an element; the AP mean is over queries with a positive word in the
train-selected vocabulary, a different denominator. RAW and BIOG AP each use a dictionary refitted on their own train codons; the small BIOG − RAW gap does
not show that an individual codon means the same before and after projection. P(share | d) is a pair-level sharing rate, not a word-prediction accuracy.

**Codon distance (base, BIOG, all pairs; P(share | d) and lift_d, seed means).** Every axis of every dataset is monotone d0 > d1 > d2 on 3/3 seeds;
lift_1 COCO 1.64 / 1.21 / 1.56 / 1.98 (OFF .97 / 1.07 / 1.41 / 1.06), NUS 2.10 / 1.63 / 1.36 / 2.02 (OFF 1.60 / 1.11 / 1.53 / 1.42), Flickr 2.12 / 1.65 /
1.74 / 1.59 (OFF 1.25 / 1.21 / 1.40 / 1.31); lift_2 is below 1 everywhere. Absolute P(share | same codon): COCO .21 / .08 / .06 / .37, NUS .17 / .47 / .19 / .33,
Flickr .16 / .21 / .08 / .15 (priors .02–.14). The global-differs stratum keeps the same pattern (lift d0 2.4–7.7, d1 1.2–2.2).

**Reading.** (1) The adopted projection costs codon decoding at most .026 AP (the scene slot, as expected from where it edits); interpretability claims
on the final DNA hold. (2) Text supervision raises codon-only decodability over the matched OFF on all 12 dataset-axes (smallest: Flickr action +.014).
(3) Pre-registered PB-NEAR reading: close codons (one base apart) carry the element on 11 of 12 dataset-axes; NUS action supports exact-match association
only (its OFF already has lift_1 1.53). (4) Relative lift is high but absolute reliability of inferring the element from an equal codon is modest
(.06–.47 against priors .02–.14). (5) SG raises primary-object decoding on all three datasets (+.025 … +.049) but not the other axes.

---

## 2026-10-31 [21 cells] Addendum CB2: SG and P do not carry over — no arm is "promising" on all three datasets; both help MS-COCO, both lower NUS-WIDE (action axis −16 … −27 % own lift, S4 −.05 … −.06, 3/3 seeds for SG), and on Flickr25K the combination SGP raises S4 (+.050, global-first DNA +.072) and retrieval (+.0095) but misses the rule on the condition axis (−6.2 %)

**Status:** 🔴 for the uniform-structure question (pre-registered reading: NO arm is promising on all three datasets). Pre-registration: addendum CB2
(2026-10-30 ~23:45, before any command). Chain `run_vcb2_chain.sh` (tmux `vcb2_chain`, rc 0, 585 s): seven 5-epoch smokes passed 23:47:43 (args,
finite, e004 eval, epoch-0 loss differs from the dataset's base), 21 cells in 12 queues 23:48:50; scoring `post_vcb2.sh` (tmux `vcb2_post`: 21 runs,
finiteness 21/21, gstrat / slot / decoding 21 of 21, post-bio BIO / BIOG 21 of 21; main summary rc 0 at 2026-10-31 00:51:29) → `stageV6/SUMMARY_CB2.md`.
COCO SG / P rows are the addendum-CB cells. n = 3, descriptive, no test.

## coco (anchor recipe − .008 = 0.6276)

| arm | own Δ% primary / slot 2 / action / scene | own Δ% exclusive | ΔS4 raw / BIOG | Δ val mAP@R (mean mAP@R) | Δ unique | Δ slot cos | Δ Code-to-Word AP | Δ Agreement | guard (나) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| SG V6c1fK64apG0PSAe15LA02 | +21.1 / +8.0 / +26.9 / -4.6 | +21.4 / +9.9 / +1.8 / -0.6 | +0.033 / +0.024 | +0.0262 (0.6332) | -0.007 | -0.030 | +0.016 | +0.223 | ✓ | PROMISING |
| P V6c1fK64apG0PSKN | +21.7 / +49.9 / +19.7 / +0.3 | +16.9 / +45.7 / +11.8 / +4.4 | +0.032 / +0.019 | +0.0173 (0.6243) | -0.030 | +0.046 | +0.001 | +0.008 | ✗ | PROMISING |
| SGP V6c1fK64apG0PSAe15LA02KN | +16.6 / +2.9 / +29.1 / -13.1 | +19.7 / +1.8 / +4.8 / -11.3 | +0.023 / +0.024 | +0.0275 (0.6345) | -0.025 | -0.019 | +0.010 | +0.223 | ✓ | not promising |

## nus (anchor recipe − .008 = 0.7175)

| arm | own Δ% primary / slot 2 / action / scene | own Δ% exclusive | ΔS4 raw / BIOG | Δ val mAP@R (mean mAP@R) | Δ unique | Δ slot cos | Δ Code-to-Word AP | Δ Agreement | guard (나) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| SG V6fK64apG0PSAe15LA02 | +22.6 / -14.0 / -27.4 / -6.8 | +36.1 / -16.2 / -30.1 / -7.5 | -0.062 / -0.093 | +0.0085 (0.7107) | -0.032 | +0.036 | +0.004 | +0.182 | ✗ | not promising |
| P V6fK64apG0PSKN | +12.7 / -5.7 / -15.7 / -6.6 | +24.1 / -6.6 / -18.4 / -8.6 | -0.046 / -0.062 | +0.0008 (0.7031) | -0.027 | +0.030 | -0.000 | +0.009 | ✗ | not promising |
| SGP V6fK64apG0PSAe15LA02KN | +19.8 / -9.9 / -25.2 / -15.0 | +26.2 / -12.7 / -32.9 / -17.5 | -0.124 / -0.132 | +0.0098 (0.7120) | -0.034 | +0.039 | +0.005 | +0.182 | ✗ | not promising |

## flickr25k (anchor recipe − .008 = 0.7399)

| arm | own Δ% primary / slot 2 / action / scene | own Δ% exclusive | ΔS4 raw / BIOG | Δ val mAP@R (mean mAP@R) | Δ unique | Δ slot cos | Δ Code-to-Word AP | Δ Agreement | guard (나) | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| SG V6fK64apG0PSAe15LA02 | +11.3 / +0.0 / -13.8 / +9.3 | +15.1 / -2.0 / -18.8 / +10.5 | -0.000 / +0.016 | +0.0029 (0.7508) | +0.037 | -0.066 | +0.004 | +0.199 | ✓ | not promising |
| P V6fK64apG0PSKN | -0.9 / +1.4 / +4.4 / -8.0 | -0.5 / -0.2 / +6.1 / -8.8 | -0.048 / -0.044 | +0.0001 (0.7480) | -0.006 | +0.015 | +0.005 | +0.004 | ✓ | not promising |
| SGP V6fK64apG0PSAe15LA02KN | +13.5 / -6.2 / -3.8 / +12.7 | +16.9 / -7.2 / -7.3 / +13.4 | +0.050 / +0.072 | +0.0095 (0.7575) | +0.023 | -0.065 | -0.001 | +0.199 | ✓ | not promising |

Reading (pre-registered): NO arm is promising on all three datasets


Per seed (codon S4): NUS base .704 / .799 / .666, SG .688 / .684 / .610, P .714 / .708 / .610, SGP .590 / .656 / .549; NUS action R base .69 / .87 / .69,
SG .49 / .49 / .33. Flickr base .481 / .459 / .562, SGP .617 / .511 / .523.

**Reading.** (1) The two COCO gains are dataset-specific: on NUS every arm lowers the action axis (and the condition / scene axes) on every seed,
although retrieval rises with the grounded keys (+.009 / +.010, still below guard (나)). (2) On Flickr the grounded keys help the scene axis and
retrieval; SGP is the strongest Flickr arm but loses .06 of the condition axis's own lift. (3) The combination is not additive on COCO (scene
−13 %). (4) Retrieval rises with SG / SGP on all three datasets (+.003 … +.028). The per-epoch readings of these runs are being scored (reported).

---

## 2026-10-30 [12 cells] Addendum CB (cause separation for the external review, MS-COCO N44): relaxing the patch marginal alone does not help (S: S4 −.073; SN without top-p: −.131); grounded keys + relaxed marginal (SG) and text_code_kl on the deployed path (P) are both "promising" — every axis keeps or raises its own-slot lift, S4 +.033 / +.032, val mAP@R +.026 / +.017

**Status:** 🟡 screen passed for SG and P (pre-registered addendum CB; carried to addendum CB2 on all three datasets). Cells: `cmds_cb` (flags only,
pin amend19), chain `run_vcb_chain.sh` → `vcb_chain2` (first SN smoke refused by the validator before training: `postmask` is inert without a
mask, SN uses `premask`; prereg note), four smokes passed 21:38 (args, finite, e004 eval, epoch-0 loss differs from the comparator), 12 cells
vcb_q0-11 rc 0, scoring `post_vcb.sh` (tmux `vcb_post`: finiteness 12/12, gstrat / slot / decoding / d7c 12 of 12, post-bio BIO / BIOG 15 of 15,
router readings 12 of 12; main summary rc 0 at 23:38:03) → `stageV6/SUMMARY_CB_COCO.md`. Primary endpoint (pre-registered): own-slot lift per axis.
G = the existing AA2 finals. n = 3, descriptive, no test.

| arm | own Δ% primary / other / action / scene (all pairs) | own Δ% (axis-exclusive pairs) | ΔS4 pre / BIO / BIOG | Δ val mAP@R | Δ unique | Δ slot cos / Δ slots per patch | Δ Code-to-Word AP | Δ Agreement | Δ top-1 D / entry p / entry o | reading |
|---|---|---|---|---|---|---|---|---|---|---|
| S  (patch marginal relaxed) | -1.8 / +18.4 / +8.6 / -4.3 | -5.4 / +13.7 / +11.2 / -6.9 | -0.073 / +0.014 / -0.075 | -0.0057 | -0.021 | +0.030 / +0.00 | -0.003 | -0.006 | -0.022 / -0.009 / -0.024 | not promising |
| SN (S + no top-p mask) | -6.6 / -11.0 / -17.0 / -18.6 | -10.9 / -12.4 / -19.8 / -19.1 | -0.131 / -0.079 / -0.140 | -0.0171 | -0.071 | +0.144 / +0.80 | -0.010 | -0.024 | -0.013 / -0.083 / -0.031 | not promising |
| G  (AA2 grounded keys, existing) | +8.2 / +9.9 / +11.1 / -2.5 | +8.2 / +10.9 / -8.0 / +1.7 | -0.001 / +0.059 / -0.008 | +0.0237 | -0.050 | +0.017 / -0.61 | -0.004 | +0.224 | +0.190 / +0.183 / +0.153 | not promising |
| SG (AA2 + relaxed marginal) | +21.1 / +8.0 / +26.9 / -4.6 | +21.4 / +9.9 / +1.8 / -0.6 | +0.033 / +0.082 / +0.024 | +0.0262 | -0.007 | -0.030 / -0.76 | +0.016 | +0.223 | +0.129 / +0.081 / +0.150 | PROMISING |
| P  (text_code_kl on the deployed path) | +21.7 / +49.9 / +19.7 / +0.3 | +16.9 / +45.7 / +11.8 / +4.4 | +0.032 / +0.065 / +0.019 | +0.0173 | -0.030 | +0.046 / +0.06 | +0.001 | +0.008 | +0.009 / -0.007 / -0.007 | PROMISING |

**Reading (decision map pre-stated in addendum CB).** (1) Joint patch competition is not the bottleneck by itself: relaxing the patch-side
marginal lowers S4 and retrieval, and removing the top-p mask on top of it collapses the slots (cosine +.14, slots per patch +.8, every axis
−7 … −19 %). (2) Grounded frozen keys (AA2) alone raise retrieval and grounding but not S4 and sit on the unique guard; with the relaxed marginal
(SG) every axis keeps its own lift (scene −4.6 %, the closest to the −5 % line), S4 +.033 (BIOG +.024), val mAP@R +.026 (.633, inside guard (나)),
Agreement +.22. (3) Applying text_code_kl to the caption-free (deployed) forward (P) raises the own lift of every axis, most on the other-object
axis (+50 %), S4 +.032, retrieval +.017, at unique −.030 and no change in agreement. Per-seed spread is large (S4: SG +.039 / −.012 / +.074;
P +.074 / +.059 / −.037). Next (pre-registered addendum CB2): SG, P and their combination SGP on NUS / Flickr N9 and SGP on COCO.

---

## 2026-10-30 [re-scoring, no training] Addendum BP-REPROJ: the 30-bit baseline matrix re-projected with the adopted global-first rule (user principle: the same rule for every method) — controls exact in 81 of 81 cells; baselines move −.004 … +.006; the text path stays above the best baseline on NUS (+.0016) and Flickr (+.0059)

**Status:** 🟢 recorded. Pre-registration: addendum BP-REPROJ (before any re-projected number). Read-only on
`/data/yschoi/gdna_p4baseline/result_baseline/p0_matrix_seeds42-43-44_author_fixed_30b_reseal20260917` (81 cells: 9 methods × Flickr25K / NUS-WIDE /
MS-COCO × s42-44; CIFAR-10 out of scope); `stageRA/reproject_baselines.py` (the original `scripts/apply_bio_projection.py` functions: `get_base`,
`map_at_r` with stable database-order ties, R = 5000, `project_batch_memoized` for the old DP; global-first = `slot_aware_projection.py` r1 with the
first 3 bases as the "global" positions for every method), runner `run_reproject_baselines.sh` (tmux `bp_reproj`, rc 0, 1,972 s, end 23:11:59),
summary `summarize_baseline_reproj.py` → `SUMMARY_BASELINE_REPROJ.md`. Per cell: raw mAP@R and old-DP mAP@R reproduce the recorded
`bio_projection.json` values exactly (|Δ| < 1e-12), global-first edit counts equal the DP's on every DB and query row.

old DP = recorded values (controls exact in every cell); global-first = same codes, adopted rule; Δ = global-first − old. Descriptive, no test.

| method | Flickr25k old DP | Flickr25k global-first | Flickr25k Δ | NUSWIDE old DP | NUSWIDE global-first | NUSWIDE Δ | MSCOCO old DP | MSCOCO global-first | MSCOCO Δ |
|---|---|---|---|---|---|---|---|---|---|
| bihalf | 0.8158 ± 0.0119 | 0.8189 ± 0.0130 | +0.0032 | 0.7533 ± 0.0087 | 0.7529 ± 0.0093 | -0.0004 | 0.7191 ± 0.0037 | 0.7193 ± 0.0030 | +0.0002 |
| cibhash | 0.7242 ± 0.0039 | 0.7224 ± 0.0064 | -0.0017 | 0.7449 ± 0.0085 | 0.7434 ± 0.0096 | -0.0015 | 0.7692 ± 0.0076 | 0.7652 ± 0.0052 | -0.0040 |
| cimon | 0.8141 ± 0.0034 | 0.8169 ± 0.0029 | +0.0028 | 0.7980 ± 0.0046 | 0.7994 ± 0.0049 | +0.0014 | 0.6845 ± 0.0012 | 0.6830 ± 0.0023 | -0.0015 |
| crovca | 0.7715 ± 0.0017 | 0.7723 ± 0.0034 | +0.0008 | 0.8002 ± 0.0041 | 0.8009 ± 0.0038 | +0.0007 | 0.8146 ± 0.0159 | 0.8148 ± 0.0180 | +0.0002 |
| greedyhash | 0.6484 ± 0.0062 | 0.6517 ± 0.0070 | +0.0032 | 0.6504 ± 0.0146 | 0.6527 ± 0.0163 | +0.0023 | 0.5621 ± 0.0060 | 0.5633 ± 0.0067 | +0.0011 |
| hhch | 0.6163 ± 0.0141 | 0.6127 ± 0.0174 | -0.0036 | 0.4064 ± 0.0408 | 0.4124 ± 0.0356 | +0.0060 | 0.4334 ± 0.0096 | 0.4330 ± 0.0131 | -0.0004 |
| mls3rduh | 0.7507 ± 0.0081 | 0.7490 ± 0.0106 | -0.0016 | 0.7590 ± 0.0026 | 0.7585 ± 0.0035 | -0.0005 | 0.6301 ± 0.0061 | 0.6301 ± 0.0057 | +0.0000 |
| oh | 0.8366 ± 0.0057 | 0.8379 ± 0.0072 | +0.0012 | 0.8053 ± 0.0019 | 0.8049 ± 0.0022 | -0.0004 | 0.7653 ± 0.0103 | 0.7669 ± 0.0123 | +0.0016 |
| sdc-paper | 0.7267 ± 0.0034 | 0.7303 ± 0.0030 | +0.0037 | 0.7692 ± 0.0031 | 0.7698 ± 0.0042 | +0.0006 | 0.8114 ± 0.0031 | 0.8106 ± 0.0034 | -0.0008 |
| **text path (v6 base)** | 0.8430 ± 0.0029 | 0.8438 ± 0.0034 | +0.0008 | 0.8087 ± 0.0034 | 0.8065 ± 0.0037 | -0.0022 | sealed | sealed | — |

controls (raw and old-DP mAP@R reproduce the recorded values exactly): 81 of 81 cells

- NUSWIDE: best baseline old DP oh 0.8053 (text path 0.8087, +0.0034); global-first oh 0.8049 (text path 0.8065, +0.0016)
- Flickr25k: best baseline old DP oh 0.8366 (text path 0.8430, +0.0063); global-first oh 0.8379 (text path 0.8438, +0.0059)

**Reading.** The rule change moves every method by a few thousandths in either direction (largest |Δ| .006, HHCH NUS), comparable to its effect on
the text path. Under the same rule for every method the text path stays above the best 30-bit baseline on NUS-WIDE (+.0016 vs OH) and Flickr25K
(+.0059 vs OH); the NUS margin narrows from +.0034. MS-COCO stays sealed for our model. n = 3, descriptive, no test.

---

## 2026-10-30 [official test, re-scored under the adopted projection] NUS-WIDE / Flickr25K ON codes (encoded 10-29) with the global-first projection: BIO mAP@R .8065 ± .0037 / .8438 ± .0034 (old projection .8087 / .8430); raw mAP@R identical to 10-29 (control)

**Status:** 🟢 recorded (addendum PB decision (c)). `stageT/score_test_codes_gf.py` (the unchanged scorer, projection swapped; the replacement ran
6 times per dataset: NUS 587,502 rows, Flickr 75,000 rows), tmux `test_nus_gf` rc 0 (708 s, end 22:08:00) / `test_flickr_gf` rc 0 (138 s, end
21:58:31). Outputs `stageT/out/test_{nus,flickr}_refit_v6base_gf.json`; the 10-29 files are unchanged.

| official test, BIO mAP@R | s42 | s43 | s44 | mean ± SD | raw mAP@R (control) |
|---|---|---|---|---|---|
| NUS old projection (10-29) | .8059 | .8078 | .8124 | .8087 ± .0034 | .8135 / .8126 / .8175 |
| NUS global-first | .8025 | .8072 | .8098 | .8065 ± .0037 | identical |
| Flickr old projection (10-29) | .8412 | .8463 | .8415 | .8430 ± .0029 | .8519 / .8505 / .8486 |
| Flickr global-first | .8454 | .8461 | .8399 | .8438 ± .0034 | identical |

**Reading.** The adopted projection moves test retrieval by −.0022 (NUS) and +.0008 (Flickr), the same size as on validation. Against the 30-bit
baselines (old projection; best OH .8053 NUS / .8366 Flickr) the text path stays above on both, NUS by .0012; that table is not yet like-for-like
until the baselines are re-projected with the same rule (open item). n = 3, descriptive, no test.

---

## 2026-10-30 [decision] The global-first projection is adopted as our model's bio projection (user: "이 수정을 채택하자")

**Status:** 🟢 decision. What changes: among the solutions with the minimum number of edited bases, the projection now edits the global slot
(bases 1–3) first; constraints (GC 6–9 of 15, no run > 3) and the edit count are those of the evaluator's DP. Verified before adoption
(`stageRA/verify_slot_aware_projection.py`, rc 0): on 4,050 deployed codes (COCO / NUS / Flickr base s42) and 20,000 random 15-mers every output is
valid, the per-row edit count equals the DP's, global-slot edits are never fewer, and on all 9,489 rows needing 1–2 edits a brute-force search over
every minimum-edit valid sequence finds no solution with more global-slot edits. Random codes show the same end-of-code bias under the old DP
(last slot 27 % changed), so the bias is the algorithm's, not the model's. Applied as pre-registered (addendum PB decision): post-projection readings
and our val BIO mAP@R use it; the NUS / Flickr ON test codes and the TEST-OFF codes are re-scored through `stageT/score_test_codes_gf.py`, with
the 10-29 old-projection values kept and reported; COCO stays sealed. Open: the 30-bit baselines were projected with the old DP and their codes
are not located; a like-for-like table needs them re-projected.

---

## 2026-10-30 [scoring, no training] Addendum PB: every interpretability reading so far was taken on the raw bases, not on the bio-projected DNA the paper reports; the evaluator's DP projection puts its tie-broken edits at the END of the code, so the last local slot (scene / condition) loses 25–28 % of its codons and codon S4 falls .06–.08; a global-first tie-break (same constraints, same edit count) restores S4 at a val retrieval cost of −.003 / +.001 / −.002

**Status:** 🟡 finding + candidate fix (user decision needed: it changes the evaluation of our model). Pre-registration: addendum PB in
`stageV6/PREREGISTRATION.md` (before any command). Prompted by the external review (2026-10-30): `a3_v2.py` / `global_stratified.py` read
`base_indices_per_codebook` from the model output; the DP projection (`dna_utils.bio_constraints.batch_project_to_valid`, GC .40–.60, run ≤ 3) is
applied only in `evaluation_siglip2.py:548` (retrieval). Tools (analysis only, no trainer source change): `stageRA/postbio_score.py` (runs an
unchanged scorer with the deployed bases replaced by their projection: PASS / BIO = current DP / BIOG = global-first),
`stageRA/slot_aware_projection.py` (same DP; an edit at a global-slot base costs 999, at a local base 1000, so the minimum edit count is unchanged
and ties go to the global slot), `stageRA/run_postbio_base.sh`, `run_postbio_mideval.sh`, `summarize_postbio.py` → `SUMMARY_POSTBIO.md`.
Positive control: PASS reproduces the existing gstrat file exactly (S4 .5125, every axis's own / other lift) and the logged val mAP@R (.60286).

**Cause (COCO base s42, 1,000 validation rows).** 41 % of the codes are invalid before projection; mean 0.62 edited bases of 15. Forward DP (the
evaluator's): codons changed per slot global / 1 / 2 / 3 / 4 = .002 / .088 / .068 / .101 / .278. The same DP on the reversed sequence: .279 / .167 /
.060 / .036 / .011 at the identical edit count — the concentration is the DP's first-minimum tie-break, not the codes.

**v6 base finals (deployed codes, codon level, seed means 42–44; val split).**

| | COCO N44 | NUS N9 | Flickr N9 |
|---|---|---|---|
| codon S4: raw / current DP / global-first | .553 / .472 / .555 | .723 / .667 / .722 | .501 / .443 / .480 |
| scene own lift: raw / current / global-first | 5.26 / 4.06 / 4.97 | 5.49 / 4.68 / 5.34 | 3.58 / 2.96 / 3.50 |
| scene R: raw / current / global-first | +.904 / +.600 / +.828 | +.637 / +.494 / +.625 | +.530 / +.347 / +.509 |
| local codons changed, slots 1–4: current | .044 / .053 / .137 / .280 | .037 / .049 / .122 / .250 | .067 / .066 / .111 / .279 |
| local codons changed, slots 1–4: global-first | .012 / .022 / .051 / .074 | .003 / .033 / .037 / .051 | .002 / .052 / .034 / .063 |
| mean edited bases (both) | .598 | .509 | .584 |
| val mAP@R: raw / current DP / global-first | .6070 / .5968 / .5935 | .7022 / .6917 / .6930 | .7479 / .7399 / .7382 |
| global-first − current, per seed | −.0015 / −.0023 / −.0061 | +.0018 / −.0003 / +.0023 | +.0032 / −.0044 / −.0038 |
| unique: raw / current / global-first | .504 / .490 / .491 | .562 / .552 / .546 | .574 / .565 / .560 |

**Reading.** (1) The paper's DNA (post-projection) is less slot-specific than every number reported so far; the loss sits mostly in the last slot
(scene on COCO / NUS / Flickr) because of where the DP breaks ties. (2) Moving the tie-break to the global slot keeps the constraints and the
number of edits and restores codon S4 to the raw level on COCO and NUS (Flickr −.021 vs raw), for a val BIO mAP@R change of −.003 / +.001 / −.002
(guard −.008). (3) The earlier COCO "action-axis" and "scene-axis" verdicts were all read on raw codes; nothing is re-judged here. Adopting the
global-first projection changes the evaluation of our model only (baselines have no slots); it is a user decision. n = 3, descriptive, no test.

---

## 2026-10-30 [note] The sealed COCO test result was partly exposed to an outside review agent; contents unchanged, values not passed to this line

**Status:** 🟡 integrity note. An external code review (pasted by the user, 2026-10-30 evening) states that one of its sub-agents, while
searching the tree recursively for where the bio projection is used, printed some metric lines of the sealed
`stageT/out/test_coco_refit_pds_q10.json`; it then stopped, and says it did not pass on, cite or use the values. Nothing from that file reached
this session. Checked here (hash only, no values read): sha256 of the result is still `4952b7c9…fa493` and of `test_coco3.log` still
`04ff3ca9…5bec`, as recorded in `stageT/SEALED_COCO_TEST_20261030.txt` (mtime 2026-10-30 03:35:58, unchanged). Consequence: the result can no
longer be called "unread by any agent"; it is described as "sealed, partly exposed to a review agent, not used for any selection". It stays
out of every structure or hyperparameter decision, as before.

---

## 2026-10-30 [scoring, no training] Addendum UA (plan v5 stage A): no single training + deployment choice passes all three datasets — the retrieval guard (나) blocks all 7 candidates on MS-COCO and NUS-WIDE, and the COCO action axis blocks 6 of 7; Flickr25K passes all 7

**Status:** 🔴 negative (pre-registered reading: "NO (t, m) passes all three datasets"). Pre-registration: addendum UA in `stageV6/PREREGISTRATION.md`
(2026-10-30 ~14:55 KST, before any job). Runner `stageRA/run_qot_uniform.sh` (tmux `qot_uniform`, started 14:47, `.status` rc=0 end 2026-10-30
19:07:03, 15,562 s; scored mideval / gstrat / slot / decoding 45 of 45 each; patched-mode logs where the patch did not fire: 0). Judge
`stageRA/judge_uniform.py` → `stageRA/SUMMARY_UNIFORM.md`, `summary_uniform.json`. Positive control (D3 under mode D reproduces its logged eval
mAP@R / unique and its existing S4 / slot cosine within 1e-6, 9 of 9 runs): PASS. n = 3, descriptive, no test.

**Candidates.** Training t ∈ {v6 base, v6 base + Selective Plan Distillation (D3)} × deployment m ∈ {D (as trained), Deploy-time Sparse OT γ 10 / 20 / 40},
the same (t, m) on all three datasets, seed-paired against each dataset's v6 base D. Guard (나) thresholds (anchor recipe − .008): COCO .6276,
NUS .7175, Flickr .7399.

| (t, m) | MS-COCO ΔS4 / Δ val mAP@R (mean mAP@R) | NUS-WIDE | Flickr25K | failed items |
|---|---|---|---|---|
| base + Q10 | +.063 / +.0025 (.6095) | +.014 / +.0014 (.7036) | +.054 / +.0035 (.7514) ✓ | COCO (나), action; NUS (나) |
| base + Q20 | +.053 / +.0038 (.6108) | +.006 / +.0013 (.7035) | +.044 / +.0024 (.7503) ✓ | COCO (나), action; NUS (나) |
| base + Q40 | +.031 / +.0036 (.6105) | −.013 / +.0005 (.7027) | +.022 / +.0016 (.7495) ✓ | COCO (나); NUS S4, (나) |
| D3 + D | +.060 / +.0114 (.6183) | −.003 / +.0038 (.7060) | +.047 / +.0019 (.7498) ✓ | COCO (나), action; NUS S4, (나) |
| D3 + Q10 | +.093 / +.0102 (.6172) | +.003 / +.0042 (.7064) | +.061 / +.0055 (.7534) ✓ | COCO (나), action; NUS (나) |
| D3 + Q20 | +.094 / +.0107 (.6177) | +.002 / +.0045 (.7067) | +.061 / +.0043 (.7522) ✓ | COCO (나), action; NUS (나) |
| D3 + Q40 | +.083 / +.0126 (.6196) | −.010 / +.0041 (.7063) | +.050 / +.0023 (.7503) ✓ | COCO (나), action; NUS S4, (나) |

Unique (≥ −.05), slot cosine (≤ +.05), P1 and P2 hold for every candidate on every dataset. COCO action-axis mean ΔR: base Q10 / Q20 / Q40
−.234 / −.176 / −.099 (Q40: one seed below −.09), D3 D / Q10 / Q20 / Q40 −.196 / −.232 / −.228 / −.200 (3/3 seeds below −.09 in each failing
candidate). On COCO every candidate raises the primary and other-object axes (+.13 … +.30). On NUS the D3 candidates lose the primary and
condition axes on seed 43 only (−.17 … −.22, −.12 … −.15). On Flickr no axis falls below −.06 on any seed.

**Reading.**
1. Flickr25K passes with every candidate; the largest gains are D3 + Q10 / Q20 (S4 +.061, retrieval +.0055 / +.0043).
2. MS-COCO: every candidate raises S4 (+.031 … +.094) and retrieval (+.003 … +.013), but the action axis falls past its guard in 6 of 7; only
   base + Q40 keeps it, at the smallest gain. All 7 stay below guard (나) (best .6196 vs .6276): the v6 base starts .029 below the anchor
   recipe and the largest gain here (D3, +.011) closes about a third of that.
3. NUS-WIDE has almost no headroom for these changes (S4 −.013 … +.014, retrieval +.0005 … +.0045); all 7 stay below guard (나) (best .7067 vs .7175).
4. Descriptive, not a pre-registered reading: taking guard (나) out would not change the outcome — the only candidate that keeps the COCO action
   axis (base + Q40) fails NUS S4 (−.013).
5. Same pattern as the earlier COCO arms (D3, Sparse OT, Plan Detach): a sharper deployed plan raises slot specificity and retrieval and costs
   one weak axis (here COCO action).

**Next.** Per addendum UA, stage B / C are planned from these failing items; the choice of direction is with the user (plan v5 directions
①–⑤ reported 2026-10-30).

---

## 2026-10-30 [3 cells, reported] Addendum PDSTC: Centered-Caption Temperature on top of PDS adds nothing — Code-to-Word AP −.001 (its own mechanism), retrieval −.0097 vs PDS (guard −.008 missed), primary axis below on 2 of 3 seeds; against the v6 base the scene axis still fails (2 of 3 seeds) → not carried forward

**Status:** 🔴 negative (reported only; the COCO final was fixed separately). Pre-registration: addendum PDSTC in `stageV6/PREREGISTRATION.md`
(2026-10-29, before any command). Chain `stageV6/run_vpdstc_chain.sh` (tmux `vpdstc_chain2`: pin amend19, 5-epoch smoke passed — args, finite,
kept fraction, e004 eval; cells `vpdstc_q0-2` rc 0 on GPUs 1–3), post `stageV6/post_vpdstc.sh` (tmux `vpdstc_post`, rc 0 at 2026-10-30 00:27:
finiteness 3/3, gstrat 27 of 27, decoding 3 of 3, R2 probe 3 of 3, Slot CLIPScore 3 of 3, Deploy-time Sparse OT 9 of 9 per scorer with the patch
firing in every log). Summaries `stageV6/SUMMARY_PDSTC_COCO.md` (vs base), `SUMMARY_PDSTC_VS_PDS_COCO.md` (vs PDS), `stageRA/SUMMARY_CWM_PDSTC.md`.
The summarizer copy `summarize_pdstc.py` replayed on PDS reproduced `summary_pds_coco.json` (440 of 440 values). n = 3, descriptive, no test.

| COCO N44, seed-paired | PDSTC − PDS | PDSTC − v6 base | PDSTC + Q10 − v6 base |
|---|---|---|---|
| val mAP@R | **−.0097** (PDSTC .620) | +.0130 | +.0126 |
| Mean Slot Specificity (codon S4) | +.003 | +.039 | +.045 |
| Code-to-Word AP | **−.001** (mechanism) | −.005 | −.008 |
| Unique Code Rate | +.003 | −.028 | +.001 |
| Slot Similarity | +.004 | −.041 | −.131 |
| deployed slots per patch | — | −.49 | −1.41 |
| R primary / other / action / scene | −.106 / −.056 / +.142 / +.033 (primary: 2 seeds < −.09) | −.048 / +.098 / +.275 / **−.169** (scene: 2 seeds) | +.047 / +.067 / +.198 / −.132 |

**Reading.** On top of PDS, the caption-centred temperature changes almost nothing that it was meant to (Code-to-Word AP −.001) and costs
retrieval (−.0097). It is the same pattern as TC on the base (addendum TC: mechanism −.003, scene −.20). Not carried forward.

---

## 2026-10-30 [note] The COCO official test of "PDS + Deploy-time Sparse OT" was scored automatically before the user's 10-29 decision could stop it; its values are sealed unread

`test_coco3` (addendum TEST-COCO; encode on three GPUs 22:13–03:19, code counts and shapes verified 5,000 / 107,218 × 15 bases for all three
runs, patch fired 1,755 times per run) scored the three runs at 03:35:59 (rc 0). The user's decision of the night of 10-29 ("explore further;
decide one structure for all three datasets later") was approved at ~14:45 on 10-30, after that. The values were not opened by the agent;
`stageT/out/test_coco_refit_pds_q10.json` and the run log are sealed by sha256 in `stageT/SEALED_COCO_TEST_20261030.txt` until the unified
structure is fixed on val only. Recorded so that the later report states that a COCO test read of this setting exists.

---

## 2026-10-29 [official test, read once] Addendum TEST-FLICKR: the text-path Flickr25K final (refit v6 base) reaches BIO mAP@R .8430 ± .0029 — level with the anchor model (.8434 ± .0066, −.0004) and above every 30-bit baseline (best: OH .8366 ± .0057, +.006)

**Status:** 🟢 final test result for this Flickr setting (one-time read; user decision 2026-10-29 ~21:10). Pre-registration: addendum TEST-FLICKR
in `stageV6/PREREGISTRATION.md` (before scoring). Scorer `stageT/score_test_codes.py --i_have_the_users_go` (tmux `test_flickr`, CPU, 21:42–21:46,
rc 0) → `stageT/out/test_flickr_refit_v6base.json`. Codes of `td1_flickr_V6fK64apG0PSRF_N9_s42-44` (e009; entry RF-NF), query 2,000 / DB 23,000,
R = 5000, base distance, codebook 64, DNA projection (GC .40–.60, homopolymer ≤ 3; 0 projection failures). No change after reading. n = 3,
descriptive, no test; not audit-recomputed.

| Flickr25K official test, 30 bit (15 bases) | BIO mAP@R (paper metric) | raw mAP@R | BIO mAP | unique code ratio (DB, BIO) |
|---|---|---|---|---|
| **text path, v6 base refit (seeds 42 / 43 / 44)** | **.8430 ± .0029** (.8412 / .8463 / .8415) | .8503 ± .0017 | .7306 ± .0016 | .416 ± .018 |
| anchor model full T (seeds 42 / 43 / 44) | .8434 ± .0066 (.8476 / .8358 / .8469) | .8486 ± .0039 | — | .328 |
| OH (best baseline) | .8366 ± .0057 | | | |
| Bi-half / CIMON | .8158 ± .0119 / .8141 ± .0034 | | | |
| CroVCA / MLS³RDUH | .7715 / .7507 | | | |
| SDC / CIBHash | .7267 / .7242 | | | |
| GreedyHash / HHCH | .6484 / .6144 | | | |

**Reading (plain words).**
1. On Flickr the text-path model matches the anchor model on the paper metric (−.0004; seed spread .003–.007) and is +.006 above the best
   baseline, about one baseline SD.
2. Its codes are clearly more distinct: unique code ratio on the DB .416 vs the anchor model's .328.
3. As expected from val (the v6 base equalled the anchor recipe on Flickr val, .000).

---

## 2026-10-29 [housekeeping] COCO val2014 restored: the 16 unreadable DB images replaced from the identical remote copy; the folder swapped, the damaged one kept

**Status:** 🟢 done (user decision "1번 복원을 해야 해"). Without root the damaged directory entries cannot be unlinked or overwritten, so
`restore_coco_val2014.py` (main tree `result/analysis/data_cleanup_20261029/`, tmux `coco_restore`, rc 0) built `val2014_new` on the same disk:
the 16 files copied from `remote_data_ailab/MSCOCO/images/val2014` (40/40 randomly sampled files sha256-identical to the local copy, same
40,504 count) and the other 40,488 as hard links to the originals (same bytes, no extra space). Checks before the swap: same name list as the old
folder, 40,504 entries, every entry stat-able, the 16 files byte-equal to the remote. Then `val2014` → `val2014_broken_20261029` and
`val2014_new` → `val2014` (reversible by renaming back). After: all 122,218 entries of the COCO setting1 lists (test / database / train) are
readable. A filesystem check (fsck, root) is still advisable; the damaged inode block now sits only under `val2014_broken_20261029`.

---

## 2026-10-29 [scoring, no training] Addendum PDSQ-R: "PDS training + Deploy-time Sparse OT (γ 10)" passes every item against the v6 base — it replaces PDS as the MS-COCO final (user decision 1); val mAP@R .6293 (+.022 vs base, −.006 vs the anchor recipe), Mean Slot Specificity +.058, Slot Similarity −.131, unique −.004, and the scene axis now fails on only 1 of 3 seeds

**Status:** 🟢 COCO final setting (by the rule fixed with user decision 1, 2026-10-29). Pre-registration: addendum PDSQ-R in `stageV6/PREREGISTRATION.md`
(~19:40 KST, while `qot_pds2` was running and before any of its numbers existed). Scoring: `stageRA/run_qot_pds2.sh` (tmux `qot_pds2`, rc 0, one
sparse-OT process per GPU; 9 of 9 per scorer; the patch fired in every Q log; D control PASS against the PDS scores and the logged e044 mAP@R),
summary `stageRA/SUMMARY_CWM_PDS.md`; judgement `stageRA/judge_pdsq_r.py` → `stageRA/SUMMARY_PDSQ_R.md` (its mean deltas equal the summary's
"PDS + Q10 − base D" column). n = 3, descriptive, no test.

**Q10 on top of PDS (addendum PDS, reported):** S4 +.022, unique +.027, slot cosine −.085, slots per patch −.90 (all 3/3), mAP@R −.0004; axes
+.042 / +.015 / −.008 / +.040 → adds on top.

| COCO N44 e044 | v6 base D (42 / 43 / 44) | PDS + Q10 (42 / 43 / 44) | Δ per seed | mean Δ |
|---|---|---|---|---|
| val mAP@R | .603 / .604 / .614 | .628 / .630 / .630 | +.025 / +.026 / +.016 | **+.0223** |
| Unique Code Rate | .502 / .499 / .510 | .505 / .503 / .490 | +.003 / +.004 / −.020 | −.0042 |
| Mean Slot Specificity (codon S4) | .512 / .593 / .555 | .545 / .605 / .685 | +.032 / +.012 / +.130 | **+.0581** |
| Slot Similarity (deployed slot cosine) | .741 / .731 / .746 | .610 / .617 / .600 | −.131 / −.114 / −.146 | −.1305 |
| deployed slots per patch | 2.79 / 2.73 / 2.78 | 1.36 / 1.35 / 1.37 | −1.43 / −1.37 / −1.42 | −1.404 |
| R primary object | .659 / .856 / .996 | .899 / .936 / .978 | +.240 / +.080 / −.018 | +.100 |
| R other object | .462 / .482 / .121 | .747 / .400 / .424 | +.285 / −.083 / +.303 | +.168 |
| R action | .096 / −.134 / .391 | −.231 / .454 / .504 | −.327 / +.588 / +.113 | +.125 |
| R scene type | .834 / 1.166 / .713 | .764 / .631 / .834 | −.070 / **−.535** / +.120 | −.161 |

**Pre-registered reading: EVERY ITEM HOLDS.** Mechanism (slots per patch −1.40) ✓; claim S4 +.058 ✓ and P1 + P2 + P3 3/3 (carried from PDS) ✓;
mAP@R +.022 ✓; unique −.004 ✓; slot cosine −.131 ✓; retrieval guard (나) .6293 ≥ .6276 ✓; axis rule (b) at −.09: primary 0, other 0, action 1
(s42), scene 1 (s43) seeds below ✓.

**Reading (plain words).**
1. PDS alone failed only the scene axis (seeds 42 and 43 below −.09: −.100, −.578). Sharpening the deployed plan raised scene on every seed
   (+.03 / +.04 / +.05), which lifts seed 42 to −.070, so only seed 43 stays below. Seed 43's base scene value is the high outlier (1.166).
   The scene mean is still −.16 below the base; the pass is by the 2-of-3 rule, not because the scene loss is gone.
2. Against the base, the final COCO setting improves retrieval (+.022, 3/3) and Slot Specificity (+.058, 3/3), and the slots are far less alike
   (cosine −.13); unique is unchanged.
3. The change at deployment needs no retraining: the refit PDS models (entry RF-C) are kept, and their official codes must be produced with the
   same deployment patch — a new encode path that needs its own positive control and smoke (pre-registered), and the 16 unreadable COCO DB images
   must be restored first.

---

## 2026-10-29 [housekeeping] /data cleanup: 42 unused cache directories deleted (1,093 GB), user decision

`/data` (sdb1) had 34 GB free. Deleted, after the user chose "삭제" for tier 1 and "남기기" for tier 2: 14 SigLIP2-era caches (381 GB), 6
FAIRrank/local token-selection caches (502 GB), 22 CUB200 cache directories (183 GB; the CUB caption jsonl files kept). None read since
2026-08-04 (atime), none referenced by path in the anchor / baseline / text-path / main trees (only old training scripts and docs name them).
Kept: every v6prov cache and every cache those trees reference, plus the four older paper-dataset token caches (tier 2, 94 GB). Record (path,
GB, files, mtime) and runner: main tree `result/analysis/data_cleanup_20261029/`. Result: `/data` 1.1 TB free (69 %). The whole-tree size scan
hit EIO only on the 16 COCO DB images already recorded (entry RF-C).

---

## 2026-10-29 [refit] Addendum RF-C: MS-COCO PDS (Plan Detach + Selective Plan Distillation, N44) refit on the full training split — 3 of 3 cells rc 0; official query codes written, the DB encode stopped on 16 unreadable images (disk/filesystem fault on /data)

**Status:** 🟡 refit done, DB codes blocked. User decision 2026-10-29 (COCO refit with the step-4 setting for now; replaced later by any setting that
passes every item). Pre-registration: user decisions + addendum RF-C in `stageV6/PREREGISTRATION.md` (~19:30 KST). Runner
`stageV6/run_refit_coco.sh` (tmux `refit_coco`, 19:24–20:08, rc 1 at the encode step).

**Refit.** `cmds_refit_coco/` = the cmds_pds N44 commands with the three refit changes and `--eval` removed (diff checked: tag, `--eval`,
`refit`, val 0.0, `+--final_epoch_eval`). Pin amend19 held (191 files). 1-epoch smoke passed (args incl. `routing_plan_detach_pool True`,
`plan_distill_select kl_lowest`, `plan_distill_keep 0.5`, invariants; epochs 0–1; finite; isolation line; no extraction line; weights; smoke weights
deleted and recorded). Cells `rfc_q0-2` rc 0 (2,042–2,064 s; GPUs 0/4/5, one cell each); finals e044 3 of 3, isolation line in each log.

**Encode.** Query 5,000 written for every run (`stageT/codes_refit_coco/*/extract_query.npz`). The DB pass failed: a DataLoader worker hit
`OSError [Errno 5] Input/output error` on `images/val2014/COCO_val2014_000000502557.jpg`. A stat-only sweep of the setting1 lists finds exactly
**16 database images** (test 0 / 5,000, train 0 / 10,000) that return EIO even on `stat` — consistent with one unreadable 4-KB inode-table block
on `/dev/sdb1` (`/data`, ext4). The device's error counter reads 67,277 since boot (2026-08-07) and did not move during the sweep. List:
main tree `result/analysis/textdiag_stageV6_axes_20261021/coco_unreadable_db_images_20261029.txt`. No metric was computed; the COCO test read is
not authorized yet in any case. The NUS and Flickr encodes (entry RF-NF) had read every image (DB 193,734 / 23,000).

**Next (needs the user / an administrator).** Repair the filesystem and restore the 16 files from the official COCO val2014, so the DB stays
identical to the baselines' and the anchor model's; re-encoding is needed anyway if a later setting replaces PDS.

---

## 2026-10-29 [official test, read once] Addendum TEST-NUS: the text-path NUS-WIDE final (refit v6 base) reaches BIO mAP@R .8087 ± .0034 on the official test — above every 30-bit baseline (best: OH .8053 ± .0019, +.003) but below the anchor model (.8220 ± .0040, −.013)

**Status:** 🟢 final test result for this NUS setting (one-time read; user decision 2026-10-29 "NUS test를 읽어보자"). Pre-registration: addendum
TEST-NUS in `stageV6/PREREGISTRATION.md` (~19:30 KST, before scoring). Scorer `result/analysis/textdiag_2026-10/stageT/score_test_codes.py
--i_have_the_users_go` (tmux `test_nus`, CPU, 19:23–19:46, rc 0) → `stageT/out/test_nus_refit_v6base.json`. No re-run, no change of setting
after reading. n = 3 vs 2 seeds, descriptive, no test; not audit-recomputed.

**What was read.** The codes of the three refit finals `td1_nus_V6fK64apG0PSRF_N9_s42-44` (epoch_ckpt/e009; entry RF-NF below), query 2,100 /
DB 193,734 (the same split as the anchor model's full T), scored by the repo's `evaluation_siglip2.evaluation` with the DNA constraint projection
(GC .40–.60, homopolymer ≤ 3; 0 projection failures), R = 5000, base distance, codebook size 64.

| NUS-WIDE official test, 30 bit (15 bases) | BIO mAP@R (paper metric) | raw mAP@R (pre-projection) | BIO mAP | unique code ratio (DB, BIO) |
|---|---|---|---|---|
| **text path, v6 base refit (seeds 42 / 43 / 44)** | **.8087 ± .0034** (.8059 / .8078 / .8124) | .8145 ± .0026 (.8135 / .8126 / .8175) | .5581 ± .0137 | .221 ± .004 |
| anchor model full T (seeds 42 / 43 only) | .8220 ± .0040 (.8192 / .8249) | .8281 ± .0053 | — | .197 |
| OH (best baseline) | .8053 ± .0019 | | | |
| CroVCA | .8002 ± .0041 | | | |
| CIMON | .7980 ± .0046 | | | |
| SDC | .7692 ± .0031 | | | |
| MLS³RDUH | .7590 ± .0026 | | | |
| CIBHash | .7449 ± .0085 | | | |
| GreedyHash / HHCH | .6504 / .3844 | | | |

Sources: anchor model `artifacts/anchor_confirmation/refit_v9/full_t_ancT9/t_cells_evidence.json` (branch arch-exp-2026-09-anchor-refit-r6;
NUS seed 44 was stopped by the budget rule); baselines `docs/baseline_p0_matrix_seeds42-43-44_author_fixed_30b.json` (Bi-half has no NUS cell).

**Reading (plain words).**
1. The text-path NUS model is above every baseline on the paper metric, but only by +.003 over OH; the difference is about one seed SD, so it is
   not a margin that can be claimed as a win.
2. It is .013 below the anchor model on the same seeds (s42 −.013, s43 −.017). The val gap to the anchor recipe was −.023; the risk flagged
   before reading showed up, at about half the size.
3. Unique code ratio is higher than the anchor model's (.221 vs .197).
4. Val → test: val mAP@R .7022 (10 % split, opt-train) vs test .8087; the scales differ (DB size and relevance), so only the ordering is comparable.

---

## 2026-10-29 [refit + test path] Addendum RF-NF: NUS-WIDE and Flickr25K finals (v6 base, N9) refit on the full training split; official codes written by a validated dense-feature encode path (codes only); the scorer validated by a positive control

**Status:** 🟢 done. User decision "NUS와 Flicker25k 에 대해서 refit을 시작하자" (2026-10-29). Pre-registration: addendum RF-NF and its encode step in
`stageV6/PREREGISTRATION.md` (~17:38 and ~18:05 KST). Records in the main tree `result/analysis/textdiag_stageV6_axes_20261021/`.

**Refit.** `cmds_refit_nf/` = the cmds_v6f N9 commands with exactly three changes (`--val_split_ratio 0.0`, `--selection_mode refit`,
`+ --final_epoch_eval`) and `--eval` removed. Runner `stageV6/run_refit_nf.sh` (tmux `refit_nf_chain`, rc 0): pin amend19 held (191 files); two
1-epoch smokes passed (args as intended, epochs 0–1, finite losses, the trainer's `[p0-stage2] OFFICIAL TEST ISOLATED` line present, no
final-extraction line, final weights saved; smoke weights deleted and recorded); 6 cells `rfnf_q0-5` rc 0 (Flickr 484–507 s, NUS 744–774 s,
two per GPU). Best-checkpoint copies pruned (`pruned_best_checkpoints_20261029_refit_nf.txt`).

**Encode path (`stageT/dense_test_codes.py`).** The v6 dense cache exists only for training rows, so official query/DB tokens are recomputed from
images by the same frozen-CLIP forward ([residual | ClearCLIP-style dense] tokens + global). Validation before use:
- PC1 (64 training rows): recomputed tokens equal the dense cache bit for bit (residual and dense halves max |Δ| 0; global max |Δ| 2.4e-4 / 4.9e-4).
  A first version that took the residual half from the source cache failed (max |Δ| .031: the v6 cache recomputed it from images) and was replaced.
- PC2: the tool's val mAP@R and unique on base finals equal the logged values exactly (COCO s42 e044 .60286 / .5021; NUS s42 e009 .70102 / .5658).
- Encode (codes only, no metric): `te_enc_flickr` rc 0 (query 2,000 / DB 23,000), `te_enc_nus` rc 0 (query 2,100 / DB 193,734); every file 15
  bases (values 0–3), 30 bits, 5 codebook indices; no unlabelled row. Output `stageT/codes_refit_nf/{nus,flickr}`.

**Scorer (`stageT/score_test_codes.py`).** Refuses without `--i_have_the_users_go`; calls `evaluation_siglip2.evaluation(bio_project=True,
map_at_r=resolve_map_at_r(dataset), dataset_name)`. Positive control: on a copy of an already-scored CIFAR-10 run's codes it reproduced the stored
BIO JSON exactly (mAP@R .89161, mAP .80536, unique .15376, pre-projection mAP .83356). The NUS codes were scored once (entry above); the Flickr
codes are not scored (no decision yet).

---

## 2026-10-29 [scoring, no training] Addendum PDNQ (reported): Deploy-time Sparse OT on the NUS Plan Detach finals also adds on top — Mean Slot Specificity +.011, Unique Code Rate +.011, Slot Similarity −.027 (3/3 seeds each), retrieval +.001, every item passes; but the combination stays below the v6 base on Slot Specificity (−.036) and on the action axis (−.135, 3/3), so it does not rescue Plan Detach on NUS

**Status:** 🟡 analysis (reported). Plan v4 §000 step 1 applied to the step-3 checkpoints. Pre-registration: addendum PDNQ in
`stageV6/PREREGISTRATION.md` (~17:05 KST, before any job). Runner `result/analysis/textdiag_2026-10/stageRA/run_qot_pdn.sh` (tmux `qot_pdn`,
17:08–19:01, rc 0, one process per GPU on GPUs 3–5), summary `stageRA/SUMMARY_CWM_PDN.md` (`summarize_cwm_pdn.py`). Unchanged post scorers through
`stageRA/cwm_score.py`; no source change, no training, official test not read. n = 3, descriptive, no test.

**Checks.** Scored 9 of 9 for each of the four scorers (mideval, gstrat, slot, decoding). D control PASS: the wrapper's unpatched scores equal the
existing Plan Detach scores (`stageV6/vpdn_nus`) and the logged e009 eval mAP@R. The patch fired in 24 of 24 Q10/Q40 logs (165 deployment router
calls per mideval/decoding, 21 per gstrat/slot); the only unpatched router calls are the slot scorer's caption-routed passes (42 per log), as in
the COCO run (addendum PDQ). No error lines.

| NUS N9 e009, 3-seed mean | Plan Detach (D) | + Q10 | Δ Q10 − D, Plan Detach finals | Δ Q10 − D, v6 base finals (step 3b) | Plan Detach + Q10 − v6 base D |
|---|---|---|---|---|---|
| val mAP@R | .7106 | .7116 | +.0010 (3/3) | +.0014 (3/3) | +.0094 (2/3) |
| Unique Code Rate | .525 | .537 | +.011 (3/3) | +.014 (3/3) | −.025 (3/3) |
| Mean Slot Specificity (codon S4) | .676 | .687 | **+.011 (3/3)** | +.014 (2/3) | −.036 (2/3) |
| exclusive S4 | 1.014 | 1.037 | +.023 (3/3) | +.024 (3/3) | −.020 (1/3) |
| Code-to-Word AP | .586 | .587 | +.001 (2/3) | +.001 (1/3) | +.002 (2/3) |
| Slot Similarity (deployed slot cosine) | .744 | .717 | −.027 (3/3) | −.049 (3/3) | +.024 (3/3) |
| deployed slots per patch | 1.86 | 1.46 | −.40 (3/3) | −.46 (3/3) | −.47 (3/3) |
| R primary object | .717 | .752 | +.035 (3/3) | +.035 (2/3) | +.030 (2/3) |
| R condition | .714 | .724 | +.010 (2/3) | −.006 (2/3) | −.056 (2/3) |
| R action | .612 | .617 | +.006 (2/3) | +.006 (2/3) | **−.135 (3/3)** |
| R scene type | .660 | .655 | −.005 (2/3) | +.021 (2/3) | +.018 (2/3) |

Q40 (reported, not chosen): the opposite direction on NUS (S4 −.006, unique −.014, slot cosine +.023, slots per patch +.27; mAP@R −.0006).

| seed | mAP@R D → Q10 | S4 | Unique | slot cosine | R primary / condition / action / scene, D | same, Q10 |
|---|---|---|---|---|---|---|
| 42 | .717 → .718 | .692 → .697 | .522 → .535 | .749 → .720 | .773 / .682 / .664 / .648 | .792 / .692 / .633 / .672 |
| 43 | .702 → .704 | .682 → .692 | .544 → .552 | .743 → .716 | .553 / .682 / .769 / .722 | .589 / .704 / .775 / .702 |
| 44 | .712 → .713 | .654 → .672 | .510 → .523 | .740 → .716 | .825 / .779 / .402 / .609 | .875 / .776 / .444 / .592 |

**Pre-registered reading (Q10, reported): ADDS ON TOP.** S4 > 0 on the mean and 3/3 seeds ✓; mAP@R ≥ −.008 ✓; unique ≥ −.05 ✓; slot cosine
≤ +.05 ✓; axis rule (b) at −.075: no axis has 2 of 3 seeds below ✓.

**Reading (plain words).**
1. As on COCO, sharpening only the deployed plan makes each slot's code a little more specific to its own axis with no retrieval cost. On NUS the
   gain is small (S4 +.011, about a third of COCO's +.038), the same size as on the NUS base (+.014): the NUS deployed plan was already sharp
   (1.86 slots per patch vs COCO 2.52).
2. It does not undo what Plan Detach cost on NUS. Against the v6 base, Plan Detach + Q10 is still lower on Slot Specificity (−.036), unique
   (−.025) and the action axis (−.135, all three seeds), and Slot Similarity is higher (+.024). The NUS final setting stays the v6 base
   (addendum PDN; refit RF-NF already run on it).
3. Q40 goes the wrong way on NUS (a looser plan than the trained one: 2.13 slots per patch), so γ 10 is the only usable value here.
4. Slot CLIPScore was not computed (pre-registered: its scorer loads the model from a frozen snapshot that the patch does not reach).

---

## 2026-10-29 [3 cells] Addendum PDS (Plan Detach + Selective Plan Distillation, MS-COCO N44): every item passes except the scene axis — mechanism (deployed slots per patch −.51), Mean Slot Specificity +.036, retrieval +.023 (.630, .006 below the anchor recipe), unique −.032, slot cosine −.046, and Selective Plan Distillation's action-axis loss is gone (+.13); scene −.20 with 2 of 3 seeds below −.09 (−.100, −.578) → NOT carried forward by rule (b)

**Status:** 🟡 near miss (adoption is the user's decision). Plan v4 §000 step 4 (user decision 2026-10-29). Pre-registration: common block +
addendum PDS (~16:30 KST, before any command). Arm `V6c1fK64apG0PSPDTS_N44` = COCO base V6c1fK64apG0PS N44 + `--routing_plan_detach_pool
--plan_distill_select kl_lowest --plan_distill_keep 0.5`; no model/loss/trainer change; new test `tests/test_plan_detach_with_selective_distill.py`
(4 tests; sandboxed mutants 4/4 killed, real tree untouched); suite21 1863 passed / 38 known / 0 new; pin amend19. Gates G1 (unchanged base command
reproduces `td1_coco_V6c1fK64apG0PS_N44_s42`, 21 columns × 2 epochs) and G2 (smoke; kept fraction .498, e004 .613) passed; cells 16:45–~17:40 rc 0;
args verified. Post `post_vpds.sh coco`: scoring, router readings, R2 probe and Slot CLIPScore complete; summary `stageV6/SUMMARY_PDS_COCO.md`
(`summarize_pds.py`, replay on PDT and SOT identical to their summaries with the old axis rule; rule-(b) positive control: Frozen CLIP Keys' axis
guard flips fail → pass). The post's last stage (Deploy-time Sparse OT on the PDS finals) was stopped by PID at ~18:00 because its free-GPU check
placed two sparse-OT processes per GPU (next to the NUS solver; 13× precedent), so the post's rc is 1; it was relaunched with explicit placement
(`stageRA/run_qot_pds2.sh`). n = 3, descriptive, no test.

| seed | slots / patch arm / base | S4 arm / base | R primary / other / action / scene, arm | same, base | val mAP@R arm / base | unique arm / base | slot cos arm / base | Train-Deploy Agreement arm / base |
|---|---|---|---|---|---|---|---|---|
| 42 | 2.390 / 2.913 | .524 / .512 | .839 / .712 / −.188 / .734 | .659 / .462 / .096 / .834 | .629 / .603 | .476 / .502 | .700 / .741 | .698 / .550 |
| 43 | 2.382 / 2.852 | .591 / .593 | .905 / .418 / .452 / .588 | .856 / .482 / −.134 / 1.166 | .629 / .604 | .476 / .499 | .700 / .731 | .693 / .581 |
| 44 | 2.356 / 2.907 | .652 / .555 | .941 / .395 / .487 / .787 | .996 / .121 / .391 / .713 | .631 / .614 | .465 / .510 | .681 / .746 | .699 / .578 |

| rule item (seed-paired, T .18) | value | result |
|---|---|---|
| mechanism: Δ deployed slots per patch < 0 | −.514 | ✓ |
| claim: Δ S4 ≥ 0; P1 + P2 + P3 3/3 | +.036; hold | ✓ |
| guard Δ val mAP@R ≥ −.008 | +.0227 (3/3) | ✓ |
| guard Δ unique ≥ −.05 | −.032 | ✓ |
| guard Δ slot cosine ≤ +.05 | −.046 | ✓ |
| axis rule (b), seeds below −.09 | primary +.058 (0) / other +.153 (0) / action +.133 (1) / scene −.201 (2: −.100, −.578) | ✗ (scene) |

Reported: Δ exclusive S4 +.045; Δ Train-Deploy Agreement +.127; Δ caption-routed top-1 +.021, deployed +.013; Δ Code-to-Word AP −.003; Slot
CLIPScore Δ object +.123 / other −.005 / scene +.364; val mAP@R − anchor recipe B0 (.6356) = −.006.

| reading (3-seed mean Δ vs base) | PDS | Plan Detach | Selective Plan Distillation (N44) | sum of the two parts |
|---|---|---|---|---|
| S4 | +.036 | +.007 | +.060 | +.066 |
| val mAP@R | +.023 | +.023 | +.011 | +.034 |
| unique | −.032 | −.048 | +.032 | −.016 |
| slot cosine | −.046 | +.008 | −.108 | −.101 |
| slots per patch | −.514 | −.247 | −.461 | −.708 |
| R primary / other / action / scene | +.058 / +.153 / +.133 / −.201 | −.017 / +.125 / +.149 / −.231 | +.230 / +.180 / −.196 / +.024 | +.214 / +.306 / −.047 / −.207 |

Epoch sensitivity (3-seed means, `epoch_sensitivity_pds_coco.txt`): PDS mAP@R e24 .635 / e29 .636 / e44 .630 with S4 .398 / .446 / .589; base
e29 .629 / e44 .607 with S4 .535 / .553.

**Reading (plain words).**
1. The two changes combine without cancelling on retrieval and plan sharpness: retrieval keeps Plan Detach's full gain (+.023), slots per patch
   falls more than either alone, and Plan Detach removes Selective Plan Distillation's action-axis loss (action +.13 vs −.20).
2. Slot specificity gains are smaller than Selective Plan Distillation alone (S4 +.036 vs +.060; primary-object axis +.06 vs +.23), and the scene
   loss of Plan Detach stays (−.20). One of the two failing seeds is −.100, just past the −.09 limit; seed 43's base scene value (1.17) is the
   high outlier noted before.
3. COCO val retrieval comes within .006 of the anchor recipe; the v6 base was .029 below.
4. Plan v4 step 4 result: the best COCO setting so far on every item except the scene axis; whether to use it for the COCO refit is the user's call.

---

## 2026-10-29 [3 cells, reported] Addendum PDF (Plan Detach on Flickr25K N9): the same pattern as NUS — Train-Deploy Agreement +.095 (3/3), retrieval unchanged (+.001), Mean Slot Specificity −.058; condition and scene axes below −.05 on 2 of 3 seeds

**Status:** 🔴 negative (reported only; plan v4: Flickr is reported). Pre-registration: addendum PDF (~17:05 KST, before any command). Arm
`V6fK64apG0PSPDT_N9` = Flickr base V6fK64apG0PS N9 + `--routing_plan_detach_pool` (pin amend19). Chain `run_vpdf_chain.sh`: amend19 pin holds,
G1F (unchanged Flickr base command reproduces `td1_flickr_V6fK64apG0PS_N9_s42` on 21 train columns × 2 epochs) and G2F (smoke e004 .768) passed;
cells 17:10–17:15 rc 0. Post `post_vpdf.sh flickr25k` rc 0 17:22 (gstrat 6/6, decoded 3/3, digests unchanged); `stageV6/SUMMARY_PDF_FLICKR25K.md`
(`summarize_pdf.py`, replay on D3 Flickr N9 identical to `summary_z_flickr25k.json`). n = 3, descriptive, no test.

| item (seed-paired, T .10) | value |
|---|---|
| Δ Train-Deploy Agreement | +.095 (3/3) |
| Δ S4 | −.058 (.348/.481, .439/.459, .541/.562: 3/3 negative) |
| Δ val mAP@R | +.0008 (+.004 / −.012 / +.010) |
| Δ unique / Δ slot cosine | −.009 / +.017 |
| axis rule (b) at −.05 (seeds below) | primary +.013 (1) / condition −.044 (2) / action −.122 (1) / scene −.080 (2) → ✗ |
| val mAP@R − anchor recipe B0 (.7479) | +.0008 |

**Reading.** Plan Detach changes the plan the same way on all three datasets (Agreement +.09 to +.14), but only on COCO does it leave Mean Slot
Specificity intact (COCO +.007, NUS −.047, Flickr −.058); its retrieval gain is COCO-specific (+.023 vs +.008 / +.001).

---

## 2026-10-29 [3 cells] Addendum PDN (Plan Detach on NUS-WIDE N9): the mechanism repeats (Train-Deploy Agreement +.122, 3/3 seeds) and retrieval rises a little (+.008), but Mean Slot Specificity falls (S4 −.047), the slot-cosine guard is missed by .001 (+.051) and two axes fail rule (b) (condition and action, 2 of 3 seeds each) → NOT carried forward

**Status:** 🔴 negative. Plan v4 §000 step 3 (user decision 2026-10-29 "3번과 4번을 진행해줘", axis guard rule (b)). Pre-registration: common block +
addendum PDN in `stageV6/PREREGISTRATION.md` (~16:30 KST, before any command). Arm `V6fK64apG0PSPDT_N9` = NUS base V6fK64apG0PS N9 +
`--routing_plan_detach_pool` (no source change; pin amend19 = amend18 + `tests/test_plan_detach_with_selective_distill.py`). Chain
`run_vpds_chain.sh` (shared with PDS): suite21 1863 passed / 38 known / 0 new; G1N (unchanged NUS base command reproduces
`td1_nus_V6fK64apG0PS_N9_s42` on 21 train columns × 2 epochs) and G2N (PDN smoke, e004 .716) passed; cells 16:45–16:55, rc 0; args verified
(siglip_cos, Gumbel off, 5 slots, flag True, λ_w .15, seeds 42–44). Post `post_vpdn.sh nus` rc 0 17:06 (gstrat 6/6, decoded 3/3, source digests
unchanged); summary `stageV6/SUMMARY_PDN_NUS.md` (`summarize_pdn.py`, replay on D3 N9 identical to `summary_z_nus.json`). n = 3, descriptive, no test.

| seed | Train-Deploy Agreement arm / base | S4 arm / base | R primary / condition / action / scene, arm | same, base | val mAP@R arm / base | unique arm / base | slot cos arm / base |
|---|---|---|---|---|---|---|---|
| 42 | .770 / .634 | .692 / .704 | .773 / .682 / .664 / .648 | .718 / .822 / .695 / .579 | .717 / .701 | .522 / .566 | .749 / .689 |
| 43 | .757 / .645 | .682 / .799 | .553 / .682 / .769 / .722 | .906 / .788 / .870 / .631 | .702 / .706 | .544 / .561 | .743 / .684 |
| 44 | .749 / .630 | .654 / .666 | .825 / .779 / .402 / .609 | .540 / .729 / .693 / .702 | .712 / .700 | .510 / .558 | .740 / .706 |

| rule item (seed-paired, T .15) | value | result |
|---|---|---|
| mechanism: Δ Train-Deploy Agreement > 0 | +.122 (3/3) | ✓ |
| claim: Δ S4 ≥ 0; P1 + P2 + P3 3/3 | −.047 (3/3 negative); P1–P3 hold | ✗ |
| guard Δ val mAP@R ≥ −.008 | +.0084 (+.016 / −.004 / +.012) | ✓ |
| guard Δ unique ≥ −.05 | −.037 | ✓ |
| guard Δ slot cosine ≤ +.05 | +.051 | ✗ (by .001) |
| axis rule (b): fail if ≥ 2 of 3 seeds ΔR < −.075 | primary −.004 (1 seed) / condition −.066 (2) / action −.141 (2) / scene +.022 (1) | ✗ (condition, action) |
| reported: val mAP@R − anchor recipe B0 (.7255) | .7106 − .7255 = −.015 (v6 base −.023) | — |

Per-seed ΔR (primary / condition / action / scene): s42 +.055 / −.140 / −.030 / +.069; s43 −.353 / −.107 / −.101 / +.091; s44 +.285 / +.050 / −.291 / −.093.
Epoch sensitivity (3-seed means, `epoch_sensitivity_pdn_nus.txt`): base e004 mAP@R .716 / S4 .634 / slot cos .753, e009 .702 / .723 / .693;
PDN e004 .713 / .550 / .810, e009 .711 / .676 / .744.

**Reading (plain words).**
1. On NUS, Plan Detach does what it did on COCO to the plan: the deployed student agrees much more with the caption-routed teacher (+.12,
   COCO +.14). Retrieval gains less (+.008 vs COCO +.023); it mainly removes the base's late fall (base e004 → e009 .716 → .702, PDN .713 → .711),
   as on COCO.
2. Unlike COCO (S4 +.007), Mean Slot Specificity falls on all three seeds (−.047) and the slots become more alike (cosine +.051). The losses are on
   the condition and action axes. So Plan Detach is not a slot-specificity-neutral retrieval lever across datasets.
3. NUS val retrieval stays .015 below the anchor recipe.
4. Plan v4 consequence: step 3 does not confirm Plan Detach on NUS. Step 4 (PDS, COCO) and the Flickr report (addendum PDF) are running; the
   NUS Deploy-time Sparse OT check on these finals (addendum PDNQ) is queued.

---

## 2026-10-29 [scoring, no training] Addendum PDQ: Deploy-time Sparse OT adds on top of Plan Detach — on the three Plan Detach finals, replacing only the deployed plan by the quadratic UOT plan (γ 10) raises Mean Slot Specificity +.038 and Unique Code Rate +.039 (both 3/3 seeds) with retrieval unchanged (−.0003) and every guard passing; against the v6 base the combination gives val mAP@R +.022, S4 +.044, Slot Similarity −.106, but the scene axis stays −.17 below the base

**Status:** 🟢 candidate (adoption = user decision). Plan v4 §000 step 1 (user approval of plan v4, 2026-10-29). Pre-registration: addendum PDQ
in `stageV6/PREREGISTRATION.md` (~13:05 KST, before any job). Runner `result/analysis/textdiag_2026-10/stageRA/run_qot_pdt.sh` (tmux `qot_pdt`,
13:11–14:47, rc 0, one process per GPU), summary `stageRA/SUMMARY_CWM_PDT.md` (`summarize_cwm_pdt.py`). Unchanged post scorers through
`stageRA/cwm_score.py`; no source change, no training, official test not read. n = 3, descriptive, no test.

**Checks.** Scored 9 of 9 for each of the four scorers. D control PASS: the wrapper's unpatched scores equal the existing Plan Detach scores
(`stageV6/vpdt_coco`) and the logged e044 eval mAP@R (.6296) within 1e-6. The patch fired in 24 of 24 Q10/Q40 scorer logs (157 deployment router
calls per mideval, 0 other router calls). No error lines.

| COCO N44 e044, 3-seed mean | Plan Detach (D) | + Q10 | Δ Q10 − D, Plan Detach finals | Δ Q10 − D, v6 base finals (step 3b) | Plan Detach + Q10 − v6 base D |
|---|---|---|---|---|---|
| val mAP@R | .6296 | .6292 | −.0003 (2/3) | +.0025 (2/3) | +.0223 (3/3) |
| Unique Code Rate | .456 | .495 | +.039 (3/3) | +.063 (3/3) | −.009 (3/3) |
| Mean Slot Specificity (codon S4) | .560 | .598 | **+.038 (3/3)** | +.063 (3/3) | +.044 (3/3) |
| exclusive S4 | .890 | .958 | +.067 (3/3) | +.099 (3/3) | +.066 (2/3) |
| Code-to-Word AP | .598 | .597 | −.001 (2/3) | +.002 (3/3) | −.003 (2/3) |
| Slot Similarity (deployed slot cosine) | .747 | .633 | −.114 (3/3) | −.168 (3/3) | −.106 (3/3) |
| deployed slots per patch | 2.52 | 1.45 | −1.07 (3/3) | −1.21 (3/3) | −1.32 (3/3) |
| R primary object | .821 | .922 | +.102 (3/3) | +.240 (3/3) | +.085 (2/3) |
| R other object | .480 | .504 | +.024 (3/3) | +.195 (3/3) | +.149 (2/3) |
| R action | .267 | .230 | −.036 (2/3) | −.234 (3/3) | +.113 (1/3) |
| R scene type | .674 | .735 | +.061 (3/3) | +.049 (2/3) | **−.170 (2/3)** |

Q40 (reported, not chosen): same direction, about half the size (S4 +.017, unique +.013, slot cosine −.040, action −.024, scene +.010; mAP@R
−.0001).

| seed | mAP@R D → Q10 | S4 | Unique | slot cosine | R primary / other / action / scene, D | same, Q10 |
|---|---|---|---|---|---|---|
| 42 | .629 → .628 | .526 → .545 | .458 → .501 | .756 → .635 | .706 / .698 / .015 / .683 | .846 / .706 / −.091 / .721 |
| 43 | .630 → .630 | .545 → .603 | .461 → .496 | .751 → .640 | .925 / .313 / .379 / .563 | 1.008 / .372 / .411 / .621 |
| 44 | .630 → .630 | .610 → .645 | .448 → .487 | .734 → .625 | .830 / .429 / .405 / .775 | .913 / .435 / .371 / .862 |

**Pre-registered reading (Q10): ADDS ON TOP.** S4 > 0 on the mean and 3/3 seeds ✓; mAP@R ≥ −.008 ✓; unique ≥ −.05 ✓; slot cosine ≤ +.05 ✓;
every axis ΔR ≥ −.09 ✓ (lowest: action −.036, carried by seed 42, .015 → −.091).

**Reading (plain words).**
1. On top of Plan Detach, sharpening only the deployed plan still makes each slot's code more specific to its own caption axis, with no
   retrieval cost. The gain is about 60 % of what the same change gave on the base (S4 +.038 vs +.063), as expected, because Plan Detach's
   deployed plan was already sharper (2.52 vs 2.77 slots per patch).
2. The action-axis loss that blocked the deployment-only change on the base (−.23) is much smaller here (−.04), and the scene axis rises
   (+.06). Plan Detach's own scene loss is only partly recovered: against the v6 base the combination is still −.17 on scene (2/3 seeds), which
   would fail the addendum-TV scene guard if this combination were judged against the base. Action against the base is mixed (+.11, 1/3 seeds).
3. Code-to-Word AP does not move (−.001), so the gain is in which slot carries which axis, not in how well a code names its words.
4. Slot CLIPScore was not computed (pre-registered: its scorer loads the model from a frozen snapshot that the patch does not reach).
5. What this changes in plan v4: by the plan's own branch, Sparse OT stays a deployment-only option (no training combination needed); step 4
   stays "Plan Detach + Selective Plan Distillation" in training, with Q10 scored on top at deployment. Adoption of "Plan Detach training +
   Sparse OT at deployment" is a user decision.

---

## 2026-10-29 [diagnostic, no training] Addendum WG: the Wasserstein term's gradient share in Sparse OT is ~1/15 of the base's early (e004) but .58 of it at the end (e044) — by the pre-registered rule (≤ .5 at both) no Lower Wasserstein Weight arm is run

**Status:** 🟡 diagnostic. Plan v4 §000 step 2 (user approval of plan v4, 2026-10-29). Pre-registration: addendum WG in `stageV6/PREREGISTRATION.md`
(~13:30 KST, before any measurement). Tool `result/analysis/textdiag_2026-10/stageWG/wgrad.py` (same loading and two-view training forward as
`scripts/audit_loss_gradients.py`; `set_current_epoch` so ε and the Sparse OT γ follow the schedule; first 64 training rows; CPU; no source
change). 12 of 12 measured; summary `stageWG/SUMMARY_WG.md`. One batch per checkpoint, descriptive, no test.

| COCO N44, 3-seed mean | Wasserstein value | gradient share (all params) | gradient share (routing adapters) | cos with the rest of the gradient |
|---|---|---|---|---|
| base e004 (ε .98) | 4.77 | .056 | .061 | −.07 |
| Sparse OT e004 (γ 393) | .43 | .004 | .004 | +.06 |
| base e044 (ε .10) | .61 | .010 | .013 | +.03 |
| Sparse OT e044 (γ 40) | .47 | .006 | .007 | +.03 |

Ratio Sparse OT / base (adapters): e004 .069, e044 .58 (per seed .0038–.0045 vs .0595–.0627 at e004; .0066–.0082 vs .0123–.0132 at e044).
Positive control: the one-batch W is close to the logged epoch means (base 4.81 / .60, Sparse OT .43 / .46).

**Reading (plain words).**
1. Early in training the Wasserstein pull on the routing adapters is about 15 times weaker with Sparse OT; at the end it is about half as strong.
   The pre-registered rule asked for ≤ .5 at both checkpoints; e044 is .58, so no Lower Wasserstein Weight arm.
2. In both models the Wasserstein term is a small part of the gradient (base 6 % early, 1 % late) and nearly orthogonal to the rest. A weaker
   Wasserstein pull alone is therefore an unlikely main cause of Sparse OT's Mean Slot Specificity gain; the plan's shape, which reaches every
   downstream loss through pooling, remains the more likely one (not separated by any arm).

## 2026-10-29 [3 cells] Addendum SOT (quadratic-regularised UOT plan instead of entropic + top-p, MS-COCO N44): the claim holds and retrieval rises (codon S4 +.094 and val mAP@R +.0135, both 3/3 seeds; unique +.028, slot cosine −.086), but the mechanism holds only by sign (deployed slots per patch −.005) and the action-axis guard fails (R −.22; −.46 / +.15 / −.35 by seed) → NOT carried forward by the rule; deployed grounding falls (top-1 −.06, Slot CLIPScore object −.21, scene −.52)

**Status:** 🔴 by the pre-registered rule (one guard), 🟡 the highest Slot Specificity on the v6 base with a retrieval gain, but not through the
predicted mechanism. Pre-registration: addendum SOT in `stageV6/PREREGISTRATION.md` (~03:55 KST, wording corrected ~04:00, both before any SOT
code). Code (uncommitted; pin amend18 = amend17 + `models/sparse_ot.py` + `tests/test_routing_sparse_ot.py`, unchanged through the post):
`--routing_sparse_ot_gamma_per_eps` — the router's downstream plan (`routing_matrix`: pooling, Wasserstein, teacher side of plan distillation,
deployment) becomes the quadratic UOT plan on the same kernel cost and KL marginals, γ = 400 · ε(epoch) (400 → 40); `routing_matrix_premask`
(student side) stays entropic; the student and grounding calls get no γ; validator refuses the top-p mask and every other mask. Tests 38;
sandbox mutants 14/14; suite20 1859 pass / 38 known / 0 new; G1 byte-identical (21 columns × 2 epochs); smoke e004 .595, 139 s/epoch (base
53). Cells `td1_coco_V6c1fK64apG0PSSOT_N44_s42-44` 05:04 – ~06:52 KST (6,420 / 6,277 / 6,448 s; ~130 s/epoch, 2.4× the base), rc 0; args
checked (γ/ε 400, top-p off, `siglip_cos`, Gumbel False, 5 slots). Post `post_vsot.sh` rc 0 07:21 (gstrat 27/27, decoding 3/3, router 3/3,
R2 probe 3/3, Slot CLIPScore 3/3; trainer source digests unchanged). Summary `stageV6/SUMMARY_SOT_COCO.md` (reducer `summarize_sot.py`
with mechanism kD; replay on PDT identical before use); epoch sensitivity `stageV6/epoch_sensitivity_sot_coco.txt`. n = 3, descriptive, no test.

| seed | val mAP@R arm / base | codon S4 | unique | deployed slot cos | deployed slots/patch | caption-routed slots/patch | R primary / other / action / scene, arm | same, base |
|---|---|---|---|---|---|---|---|---|
| 42 | .619 / .603 | .597 / .512 | .528 / .502 | .652 / .741 | 2.881 / 2.913 | 2.042 / 1.965 | 1.08 / .92 / −.37 / .76 | .66 / .46 / .10 / .83 |
| 43 | .625 / .604 | .671 / .593 | .522 / .499 | .654 / .731 | 2.892 / 2.852 | 2.049 / 2.018 | 1.03 / .55 / .02 / 1.08 | .86 / .48 / −.13 / 1.17 |
| 44 | .617 / .614 | .673 / .555 | .544 / .510 | .652 / .746 | 2.882 / 2.907 | 2.043 / 2.017 | .91 / .95 / .04 / .80 | 1.00 / .12 / .39 / .71 |

| reading (Δ vs base, paired by seed) | value | rule |
|---|---|---|
| mechanism: deployed slots per patch (router_probe D, non-zero slots) | −.005 (2 of 3 seeds below 0) | < 0 ✓ (by sign only) |
| codon S4 / P1–P3 | **+.094** (3/3) / hold 3/3 | ✓ |
| val mAP@R | **+.0135** (3/3) | ≥ −.008 ✓ |
| unique | +.028 | ≥ −.05 ✓ |
| deployed slot cos | −.086 | ≤ +.05 ✓ |
| axis R primary / other / action / scene | +.17 / **+.45** / **−.22** / −.02 | ≥ −.09 ✗ (action) |
| reported: caption-routed slots per patch | +.045 | (near the base by the γ choice) |
| reported: deployed / caption-routed top-1 (GT) | −.060 / −.074 | |
| reported: Object Entry primary · other · bg | −.059 · −.022 · −.022 | |
| reported: Train-Deploy Agreement / plan agreement | −.050 / −.032 | |
| reported: exclusive S4 / Code-to-Word AP | +.164 / −.002 | |
| reported: Slot CLIPScore object / other / scene (base → arm) | .34 → .13 / .13 → .07 / .86 → .34 | |
| reported: caption-routed / deployed slot-token cos (router_probe) | .54 → .46 / .74 → .65 | |

Epoch sensitivity (3-seed means, base / SOT): mAP@R e04 .603 / .599, e14 .628 / .612, e24 .624 / .611, e34 .619 / .621, e44 .607 / .621;
codon S4 e04 .16 / .25, e14 .36 / .47, e24 .47 / .57, e44 .55 / .65; slot cos e04 .96 / .87, e24 .82 / .71, e44 .74 / .65. SOT is ahead on
S4 and slot dissimilarity from the first checkpoint; its retrieval trails until e29 and leads from e34 on (the base peaks at e29, .629).
Wasserstein loss value (train, 3-seed): base 6.03 (e0) → .60 (e44); SOT .50 → .46. The quadratic plan carries a different total mass, so the
two values are not comparable as costs, but the term's value (λ .05 on COCO) was ~12× smaller in SOT early and ~1.3× smaller at the end; its
gradient share was not measured. This is a second difference that comes with the change and is not separated by this arm.

**Reading (plain words).**
1. The prediction of H7 was that a sparse OT plan makes the deployed plans sparser (less blurry). It did not: after training, the deployed
   plan reaches 2.88 slots per patch vs 2.89 with top-p (the training-free what-if already predicted little at γ 40: 2.89 → 2.80). The
   pre-registered mechanism passes by sign only.
2. Still, the codes became more slot-specific (S4 +.094, exclusive S4 +.164, other-object axis +.45) and the slots less alike, from the
   first checkpoint on, and retrieval ended higher on every seed. Where this comes from is not separated here: the plan's shape during
   training, or the smaller Wasserstein term.
3. Where the slots look got worse: top-1 and Object Entry fall about .06, codeword agreement −.05, and Slot CLIPScore drops sharply (scene
   .86 → .34). Code content and region grounding moved in opposite directions — the same split seen in TC.
4. The failing guard is the action axis (−.22, 2 of 3 seeds), the same axis the deployment-only what-if hurt (−.23 at γ 10). H9 (action has
   no region of its own) stays open.
5. Cost: 2.4× training time per epoch. Nothing further launched; SOT joins the PDT / TC decision list for the user.

## 2026-10-29 [diagnostic, no training] Stage SOT steps 1–3b: sparse OT fitted to the router (survey, solver, training-free what-if, deployment-only scoring) — replacing the deployed plan by a quadratic-regularised UOT plan (no top-p) on the trained v6 base raises Slot Specificity on all three datasets at γ 10 (S4 +.063 / +.014 / +.054, unique +.063 / +.014 / +.062, slot cosine −.17 / −.05 / −.10) with retrieval unchanged (+.003 / +.001 / +.004); the one loss is the COCO action axis (−.23)

**Status:** 🟡 analysis (no model change adopted). Plan v3 §00.6 steps 1–3 (user decision 2026-10-28: "sparse OT 에 대해서 조사하고 우리
연구에 잘 들어맞도록 하는 과정을 1-3과 B1 뒤에 진행하자"). Files: `result/analysis/textdiag_2026-10/stageSOT/` (LITERATURE.md, DESIGN.md,
qot.py + check_qot.py, qot_fast.py + check_qot_fast.py, qot_whatif.py, out/), `stageRA/cwm_score.py` (modes Q10 / Q40), `stageRA/run_qot_score.sh`
+ `run_qot_mideval_rerun.sh`, summary `stageRA/SUMMARY_CWM_SCORE_Q.md`. No source change for steps 1–3b. n = 3 seeds, descriptive, no test.

**Step 1 — survey (agent, every claim checked against the paper; LITERATURE.md).** The natural sparse counterpart of the entropic plan is
quadratic (L2) regularisation of the plan (Blondel, Seguy & Rolet, AISTATS 2018): P = [f + g − C]₊ / γ, exact zeros, an adaptive number of
slots per patch, no cap. A version with the router's KL-relaxed marginals on both sides is not in a paper (our derivation, checked
numerically). Top-p routing (Huang et al., ACL 2024) is an MoE gate without OT; no MoE work backpropagates through a sparse plan.

**Step 2 — solver.** Dual with KL marginals; rows eliminated exactly, damped Newton in the 4 slot potentials, gradient by one Newton step from
the optimum (= implicit differentiation). Reference `qot.py`: = scipy primal solve to 3e-8, duality gap 4e-16, gradient = finite differences
to 1.6e-9, balanced limit = POT `smooth_ot_dual` to 1.4e-5. Fast version `qot_fast.py` (for training): loop-free exact row solve (sorted
segments + Lambert W) and a parallel line search, no host synchronisation; = qot.py to 1e-15 for γ .5–400, gradient = finite differences to
2e-9; 8 Newton iterations reach 1e-16 at γ ≥ 10; γ .02 (near-unregularised) does not converge (out of range). CPU 0.67 s vs 15.7 s per batch
of 64; GPU 135 ms per call with backward (20 iterations).

**Step 3 — training-free what-if (`qot_whatif.py`, 9 base finals, 1,000 held-out rows; T = caption routing, D = deployment; Tq / Dq = the same
anchors and keys with the sparse plan at γ; 3-seed means).**

| | COCO slots/patch | COCO agreement with T | COCO slot cos | NUS slots/patch | NUS slot cos | Flickr slots/patch | Flickr slot cos |
|---|---|---|---|---|---|---|---|
| T (entropic + top-p) | 2.00 | 1 | .539 | 1.53 | .581 | 2.33 | .729 |
| Tq γ 10 / 20 / 40 | 1.31 / 1.56 / 1.96 | .943 / .953 / .972 | .477 / .489 / .519 | 1.32 / 1.58 / 1.98 | .571 / .582 / .607 | 1.43 / 1.77 / 2.27 | .673 / .686 / .714 |
| D (entropic + top-p) | 2.89 | .570 | .739 | 1.96 | .693 | 3.11 | .856 |
| Dq γ 10 / 20 / 40 | 1.77 / 2.22 / 2.80 | .559 / .563 / .568 | .571 / .610 / .676 | 1.64 / 2.03 / 2.55 | .644 / .669 / .713 | 2.14 / 2.59 / 3.09 | .752 / .781 / .823 |

γ 40 reproduces the COCO teacher's sparsity (1.96 vs 2.00, codeword agreement .97); on NUS the same γ gives a denser teacher than top-p
(1.98 vs 1.53), so the sparsity match is dataset-specific. No slot ever empties (empty-slot rate 0 everywhere). COCO object grounding
(mass ratio on the GT map): caption-routed primary 1.86 → 1.93 (γ 10), deployed primary 1.82 → 2.06, deployed other 1.33 → 1.46.

**Step 3b — deployment-only scoring (unchanged post scorers through `cwm_score.py`; only caption-free forwards patched; D control reproduces the
existing base scores and the logged e044 / e009 mAP@R on all 9 runs).** Δ vs the trained student D, seed-paired (count of seeds with the same
sign):

| reading | COCO Q10 | COCO Q40 | NUS Q10 | NUS Q40 | Flickr Q10 | Flickr Q40 |
|---|---|---|---|---|---|---|
| val mAP@R | +.0025 (2/3) | +.0036 (3/3) | +.0014 (3/3) | +.0005 (3/3) | +.0035 (3/3) | +.0016 (3/3) |
| unique | +.063 (3/3) | +.021 (3/3) | +.014 (3/3) | −.010 (3/3) | +.062 (3/3) | +.019 (3/3) |
| codon S4 | **+.063** (3/3) | +.031 (3/3) | +.014 (2/3) | −.013 (3/3) | **+.054** (3/3) | +.022 (3/3) |
| exclusive S4 | +.099 | +.060 | +.024 | −.014 | +.063 | +.027 |
| Code-to-Word AP | +.002 | +.001 | +.001 | −.000 | +.004 | −.001 |
| deployed slot cos | −.168 | −.063 | −.049 | +.020 | −.104 | −.033 |
| slots per patch (scorer) | −1.21 | −.37 | −.46 | +.25 | −1.13 | −.28 |
| R primary / axis 2 / action / scene | +.24 / +.20 / **−.23** / +.05 | +.13 / +.09 / −.10 / +.01 | +.03 / −.01 / +.01 / +.02 | −.01 / −.01 / −.01 / −.02 | +.09 / +.03 / +.05 / +.05 | +.04 / +.02 / +.02 / +.00 |

(MX / AM columns of the same table: the 1-3 follow-up entry below.) Run note: the first scoring batch (`run_qot_score.sh`) put 2 processes
on each GPU; the sparse solve is many small kernels and time-slicing made it ~13× slower, so 12 mideval jobs hit their 3,600 s timeout
(logs kept in `stageRA/qot_lists/round1_timeout_logs/`); they were re-run one per GPU (`run_qot_mideval_rerun.sh`, rc 0, 18/18 scored, the
patch fired on every scorer log).

**Reading (plain words).**
1. Making the deployed plan sparse inside the OT problem, with no retraining, makes the slots less alike and raises Slot Specificity and
   unique codes on COCO and Flickr, without costing retrieval. This is a training-free effect of the plan alone; the codebooks were trained on
   the blurry student plans.
2. Smaller γ (sparser) helps more on COCO / Flickr. On NUS, whose deployed plans are already the sparsest (1.96 slots per patch), the effect is
   small and γ 40 is slightly worse.
3. The COCO action axis — the weakest axis on the base (R .12) — falls further when the plan is sparse (it has no region of its own, H9).
4. Next step is the pre-registered training arm (addendum SOT, COCO N44 × 3, γ = 400 ε → 40 matching the teacher's sparsity, top-p removed).
   γ 10 at deployment is recorded as the better what-if value but is not the pre-registered training value.

## 2026-10-29 [3 cells] Addendum PDT (OT plan detached in slot pooling, MS-COCO N44): every item passes except the scene-axis guard — retrieval +.023 (3/3 seeds), Train-Deploy Agreement +.14, deployed slots per patch −.25, caption-routed and deployed top-1 +.021, codon S4 +.007; scene axis R −.23 (−.15 / −.60 / +.06 by seed) → NOT carried forward by the rule

**Status:** 🔴 by the pre-registered rule (one guard), 🟡 the strongest single change on the v6 base so far for retrieval and train/deploy
agreement. Pre-registration: addendum PDT in `stageV6/PREREGISTRATION.md` (written ~23:10 KST before any PDT code or cell; user decision
"(1-1)을 SN/TC 다음에 실행"). Code (uncommitted; pin amend17 = amend16 + `tests/test_routing_plan_detach_pool.py`, unchanged through the post):
`--routing_plan_detach_pool` — the default local pooling reads `local_routing_matrix.detach()` (numerator and denominator); router output,
top-p, the Wasserstein term (λ .05 on COCO) and plan distillation unchanged; validator (inside `_validate_routing_space_args`) refuses
non-Sinkhorn routers, λ_wasserstein 0, clip_dense, and the pooling variants it does not cover. Tests 10 (forward values identical; the
pooled-token loss no longer reaches the text adapter while the visual adapter keeps its gradient; Wasserstein gradient identical to the
default path; validator refusals); sandbox mutants 7/7; suite19 1821 pass / 38 known / 0 new; G1 byte-identical (21 columns × 2 epochs);
smoke epoch-0 train loss 6.472 vs 6.592, e004 .613. Cells `td1_coco_V6c1fK64apG0PSPDT_N44_s42-44` 23:27 KST – ~00:10, rc 0; post
`post_vpdt.sh` rc 0 00:23 (gstrat 27/27, decoding 3/3, router 3/3, R2 probe 3/3, Slot CLIPScore 3/3). Summary `stageV6/SUMMARY_PDT_COCO.md`
(reducer `summarize_pdt.py`, replayed on TC and NEG first: identical); epoch sensitivity `stageV6/epoch_sensitivity_pdt_coco.txt`.
n = 3, descriptive, no test.

| reading (Δ vs base, paired by seed) | value | rule |
|---|---|---|
| mechanism: caption-routed top-1 (GT primary / other) | +.021 | > 0 ✓ |
| codon S4 / P1–P3 | +.007 / hold 3/3 | ✓ |
| val mAP@R | **+.0226** (.629 / .630 / .630 vs .603 / .604 / .614) | ≥ −.008 ✓ |
| unique | −.048 | ≥ −.05 ✓ (narrow) |
| deployed slot cos | +.008 | ≤ +.05 ✓ |
| axis R primary / other / action / scene | −.02 / +.13 / +.15 / **−.23** | ≥ −.09 ✗ (scene) |
| reported: Train-Deploy Agreement / plan agreement | **+.142** / +.078 | |
| reported: deployed top-1 / slots per patch / Object Entry primary · other · bg | +.021 / −.25 / +.044 · −.014 · +.028 | |
| reported: exclusive S4 / Code-to-Word AP | −.001 / −.002 | |
| reported: Slot CLIPScore object / other / scene | +.08 / −.01 / +.26 | |

Scene R by seed, arm / base: .683 / .834, .563 / 1.166, .775 / .713 (TC showed the same pattern: .605 / .834, .679 / 1.166, .839 / .713;
the base's s43 scene value is the highest of its three seeds, but 2 of 3 seeds fall in both arms and the median Δ is still below −.09).
R2 probe on the finals: caption-routed slot cos .55 → .66, deployed .75 → .76; residual instance top-1 unchanged (.99 / .83).
Epoch sensitivity (3-seed means, base / PDT): mAP@R e14 .628 / .625, e24 .624 / .635, e29 .629 / .636, e44 .607 / .630; codon S4 e24
.47 / .40, e34 .55 / .51, e44 .55 / .56; slot cos e24 .82 / .90, e44 .74 / .75. PDT's retrieval stays above the base from e19 on; its S4
catches up only at the end (slower specialisation).

**Reading (plain words).**
1. Cutting the downstream losses' path into the plan (the plan then learns only from the Wasserstein term) made the deployed student
   follow the teacher much better (codeword agreement .57 → .71, the largest gain on the v6 base without frozen keys) and raised retrieval
   on every seed, with grounding slightly up. This supports H5d: the pooling-path gradient was blurring the plan / making it harder to imitate.
2. The cost is in the scene axis and a slower build-up of slot specificity (the caption-routed slots are also more alike, .55 → .66),
   while the other-object and action axes improve. Same scene-axis fall as TC.
3. The rule says NOT carried forward. Two decisions for the user: (a) whether the scene-axis guard should be read with the problem-6
   correction (N3: guard on 2 of 3 seeds / paired bootstrap) — it would still fail here (2 of 3 seeds below −.09); (b) whether PDT (and TC)
   are worth a combined arm or a confirmation on NUS / Flickr, given that both raise retrieval and the other / action axes while costing scene.

## 2026-10-28 [scoring, no training] 1-3 follow-up: the codeword-memory routing is NOT adoptable — at the same retrieval it loses a quarter to a third of the Slot Specificity on every dataset (S4 −.15 / −.25 / −.15 with OT; −.15 / −.23 / −.06 with argmax), so the trained student carries axis information the codebooks alone do not

**Status:** 🔴 MX not adopted, AM not adopted (plan v3 §00.4-2; user question "MX는 채택할만한 방법이라고 생각해?"). No training, no source change:
`stageRA/cwm_score.py` runs the unchanged post scorers (offline_mideval, global_stratified, slot_structure, codon_word_decoding) with the deployed
router patched only on deployment forwards (not training, no caption input). Controls: D through the wrapper reproduces the logged e044 eval
mAP@R (.60286) and equals the existing base scores on all three datasets (`summarize_cwm_score.py` D control PASS; a perturbed D value is
reported as FAIL); the patch fired on every MX / AM scorer log. tmux `cwm_score` 22:53–23:05 KST, 27/27 per scorer, rc 0. Table
`stageRA/SUMMARY_CWM_SCORE.md`. n = 3, descriptive, no test; Δ = mean per-seed difference vs D (seeds with the same sign).

| dataset | reading | C (cb mean) | D (student) | MX (memory + OT) | AM (memory argmax) |
|---|---|---|---|---|---|
| COCO | val mAP@R | .583 | .607 | .607 (−.000, 2/3) | .607 (−.000) |
| COCO | codon S4 / exclusive S4 | .13 / .20 | .55 / .89 | .39 / .67 (−.16 / −.22, 3/3) | .40 / .65 (−.15 / −.24, 3/3) |
| COCO | axis R primary / other / action / scene | −.23 / .16 / .54 / .05 | .84 / .36 / .12 / .90 | .55 / .34 / .16 / .53 | .80 / .38 / −.12 / .56 |
| COCO | Code-to-Word AP / unique / slot cos | — / .41 / .66 | .600 / .50 / .74 | .584 / .48 / .73 | .573 / .56 / .56 |
| NUS | val mAP@R / S4 / exclusive S4 | .697 / .07 / .05 | .702 / .72 / 1.06 | .697 / .47 / .70 (−.005 / −.25 / −.36, 3/3) | .689 / .49 / .73 (−.013 / −.23 / −.32, 3/3) |
| Flickr | val mAP@R / S4 / exclusive S4 | .733 / .24 / .31 | .748 / .50 / .60 | .743 / .35 / .43 (−.005 / −.15 / −.18, 3/3) | .730 / .44 / .52 (−.018 / −.06 / −.08, 3/3) |

**Reading (plain words).**
1. Both codeword-memory rules keep retrieval at COCO's level and lose .005–.018 on NUS / Flickr, but they lose Slot Specificity on every dataset
   and seed. The earlier what-if (agreement with the teacher's codes within .02–.04) did not carry over to specificity: which codeword an image
   gets matters less than whether images that share an axis element get the same one, and the student does that better.
2. Why: the student's anchors are predicted per image from the image and distilled toward that image's caption anchors, so they carry
   axis-specific information into routing; the codeword memory is the same for every image (a fixed set of prototypes per slot) and routes each
   patch by visual likeness to prototypes, regardless of which axis content the slot should take.
3. AM (hard pooling) gives the most distinct slots and the highest unique codes (COCO .56, Flickr .72) but loses the COCO action axis (−.23) and
   NUS condition (−.44). Making slots distinct without axis guidance again does not make them axis-specific (same lesson as NEG).
4. The student stays. The answer to "can the student be replaced by a training-free rule" is no for the codebook memory; problem 1 (student
   blur) remains a matter of making the student sharper, not of removing it.

## 2026-10-28 [6 cells] Addenda SN / TC (MS-COCO N44): neither arm is carried forward. NEG (same-image slot negatives in the two-view term) makes the slots nearly orthogonal (slot cosine .74 → .13) but loses retrieval (−.038), Slot Specificity (−.13) and the other-object axis (−.54) — slot dissimilarity is not slot specificity. TC (dynamic temperature on per-slot-centred captions) raises Slot Specificity (+.044, other-object axis +.28) and retrieval (+.007) but fails its own mechanism endpoint (Code-to-Word AP −.003) and the scene-axis guard (−.20, 2 of 3 seeds)

**Status:** 🔴 both NOT carried forward by the pre-registered rule (addenda SN / TC in `stageV6/PREREGISTRATION.md`, written ~21:12 KST before any cell;
rule = addendum TV). 🟡 TC as a direction: claim + P1–P3 + retrieval hold, two items fail. User decisions 2026-10-28: "B1 진행", "3-1. 중심화 한 text
embedding을 기준으로 바꿔보자". Code (uncommitted; pin amend16 = amend15 + `tests/test_cibhash_slot_negatives_centered_tau.py`, unchanged through the
post): `--cibhash_slot_negatives {none,local}` (same-image other local slots, both views, 6 extra candidates per row at the static τ .3; the first draft
used every image's other slots and was corrected before any cell), `--cibhash_dynamic_tau_space centered` (raw caption − per-slot whitening μ; model
output `text_part_centered`). Tests 19; sandbox mutants 9/9; suite18 1811 pass / 38 known / 0 new (suite17 was stopped after the correction; its runner
ignored pytest's exit code — fixed, proven on a killed/ok fixture). Gates: G1 base command byte-identical on 21 train columns × 2 epochs; smokes NEG
(epoch-0 cibhash 3.08 vs 2.72) and TC (2.78), e004 eval .594 / .606. Cells `td1_coco_V6c1fK64apG0PS{NEG,TC}_N44_s42-44`, 21:30–22:16 KST, all rc 0;
post `post_vsntc.sh` rc 0 (gstrat 54/54, decoding 6/6, router 6/6, R2 probe 6/6, Slot CLIPScore 6/6). Summaries `stageV6/SUMMARY_NEG_COCO.md`,
`SUMMARY_TC_COCO.md`; epoch sensitivity `stageV6/epoch_sensitivity_sntc_coco.txt`. n = 3, descriptive, no test.

**Pooled deltas vs the base (paired by seed)**

| reading | NEG | TC |
|---|---|---|
| mechanism | caption-routed slot-token cos −.600 ✓ | Code-to-Word AP −.003 ✗ (per axis −.004 / +.005 / −.022 / +.010) |
| codon S4 (claim ≥ 0) | −.129 ✗ | +.044 ✓ |
| P1 / P2 / P3 | P3 fails 2/3 ✗ | hold 3/3 ✓ |
| val mAP@R (≥ −.008) | −.0376 ✗ (.569 / .573 / .567 vs .603 / .604 / .614) | +.0072 ✓ (.616 / .618 / .610) |
| unique (≥ −.05) | +.059 ✓ | +.004 ✓ |
| deployed slot cos (≤ +.05) | −.612 ✓ (.13 vs .74) | −.007 ✓ |
| axis R primary / other / action / scene (≥ −.09) | +.16 / **−.54** / −.04 / **−.10** ✗ | +.10 / +.28 / −.01 / **−.20** ✗ (scene −.23 / −.49 / +.13 by seed) |
| reported: deployed top-1, slots per patch | −.04, −.60 | −.013, −.04 |
| reported: Train-Deploy Agreement | −.18 | +.015 |
| reported: exclusive S4 | −.17 | +.06 |
| reported: Slot CLIPScore object / other / scene | −.02 / −.03 / −.23 | −.02 / +.01 / −.01 |

R2 probe on the finals (caption-routed tokens, 64-image blocks): NEG same-image other-slot cos .52 → −.07, B1 violation .024 → .001, instance top-1
.99 unchanged; deployed slot cos .75 → .13. TC unchanged from the base on every R2 reading.

Epoch sensitivity (3-seed means, base / NEG / TC): mAP@R e14 .628 / .598 / .627, e24 .624 / .584 / .633, e44 .607 / .569 / .614; codon S4 e24 .47 /
.34 / .54, e44 .55 / .43 / .60; slot cos e24 .82 / .30 / .82. TC is at or above the base on retrieval and S4 at every checkpoint from e19 on; NEG
loses retrieval steadily and its S4 stays below the base after e4.

**Reading (plain words).**
1. NEG did exactly what its mechanism said — the slots became nearly orthogonal (training and deployment) — and that made the codes worse: lower
   retrieval, lower Slot Specificity, the other-object axis lost, the student's codes agree less with the teacher's. Forcing the four slots of an
   image apart is satisfied by splitting the token space into four arbitrary subspaces, not by giving each slot its axis content. So low Slot
   Similarity is not a goal by itself; it was a symptom, and the R2 diagnosis already showed the two-view term was not its cause.
2. TC is the first change on the v6 base to raise both Slot Specificity and retrieval on average (S4 +.044, other-object axis +.28, primary +.10,
   mAP +.007, exclusive S4 +.06) at no slot-similarity cost. Its pre-registered mechanism (Code-to-Word AP) did not move, so the gain is not through
   caption-word decoding; and the scene axis fell on 2 of 3 seeds (base scene R has a seed SD of ≈ .2). By the rule it is not carried forward.
3. Problem 3 (slot similarity) is now reframed: making slots different is easy and harmful (NEG); what matters is what each slot carries.

**Next (plan v3 §00.4):** 1-3 follow-up scoring (MX / AM, running in tmux `cwm_score`), then PDT (1-1). TC's scene-axis fall and the guard's seed
sensitivity bear on problem 6 (N3: guard on 2 of 3 seeds / paired bootstrap) — for the user to decide.

## 2026-10-28 [plan, no results] Plan v3: the hypothesis map (H0–H9 with the experiments that tested each) and the run order SN/TC → 1-3 follow-up → PDT (plan detach in pooling) → sparse OT

**Status:** plan record (user approved 2026-10-28). Full text `docs/TEXT_PATH_PLAN_v3_2026-10-28.md` (= plan file §00). User decisions recorded there:
(1) the plan-detach arm (1-1, "PDT": the OT plan detached in slot pooling only, so it learns from the Wasserstein term alone) runs after SN/TC;
(2) sparse OT is surveyed and fitted to this model after the 1-3 follow-up and B1 (NEG); (3) the hypotheses and the experiments that revise and
test them are kept in the plan document. Order: ▶ SN/TC (running) → ○ 1-3 follow-up (retrieval / Slot Specificity / Code-to-Word AP of the
codeword-memory routing MX and the argmax version AM, no training; `stageRA/cwm_score.py` runs the unchanged scorers with the deployed router
patched) → ○ PDT (COCO N44 × 3; mechanism Δ caption-routed top-1 > 0) → ○ sparse OT (survey → fit conditions → training-free what-if → one
training arm replacing entropic OT + confidence-adaptive top-p). Hypothesis status at this date: H1 caption axes ✓, H2 per-slot anchors ✓,
H3 student blur ◐ (D3 nearest), H4 key grounding ◐ (AA2 nearest), H5a value summary ✗, H5b R2 ✗ (withdrawn), H5c same-image slot negatives ▶,
H5d pooling-path gradient blurs the plan ○, H6 caption-similarity-aware contrast ▶ (TC), H7 sparse OT ○, H8 retrieval–specificity trade-off
accepted by the user, H9 action axis has no region ○.

## 2026-10-28 [diagnostic, no training] 1-3 what-if: routing at inference with each codebook's codewords as a memory (no student) gets within .02–.04 of the trained student's Train-Deploy Agreement; the hard argmax version brings slot similarity down to the caption-routed level and raises COCO object grounding, at lower code agreement

**Status:** 🟡 what-if only (retrieval and Slot Specificity not measured). User request 2026-10-28 "1-3. 학습 없이 바로 재보자": instead of the student
router, score every patch against the codewords stored in each local codebook and send it to the best-scoring slot. No training, no codebook write,
no source change: `stageRA/codeword_memory_whatif.py` calls the deployed router with a cost_bias that turns its kernel cost 1 − cos(patch, anchor)
into 1 − max_k cos(patch, active codeword k of slot m). Snapshot ra_20261028; v6 base finals (COCO N44, NUS / Flickr N9, seeds 42–44); held-out
training rows (COCO / NUS 1000, Flickr 500), plain cached view; tmux `cwm_whatif` (9/9 rc 0, 190 s). Table `stageRA/SUMMARY_CWM.md`, JSONs `stageRA/out_cwm/`.
Modes: T caption routing (teacher), D deployment as trained (student), C codebook-mean anchors (student removed), **MX** = C with the codeword-memory
cost (same ε, UOT, confidence-adaptive top-p), **AM** = argmax of the same score, no OT (one slot per patch). Descriptive, n = 3, no test.

| dataset | reading | T | D (student) | C (cb mean) | MX (memory + OT) | AM (memory argmax) |
|---|---|---|---|---|---|---|
| COCO | codeword agreement with T (Train-Deploy Agreement) | 1 | .570 | .426 | .551 | .519 |
| COCO | plan top-1 agreement with T | 1 | .429 | .258 | .406 | .398 |
| COCO | slots / patch | 2.00 | 2.89 | 2.44 | 2.38 | 1.00 |
| COCO | slot-token cos | .539 | .739 | .657 | .732 | .565 |
| COCO | primary → slot 1 / other → slot 2 mass ratio (chance 1) | 1.86 / 2.18 | 1.82 / 1.34 | .85 / 1.16 | 1.85 / 1.46 | 2.36 / 1.79 |
| NUS | codeword agreement / slots per patch / slot cos | 1 / 1.53 / .581 | .636 / 1.96 / .693 | .454 / 2.04 / .718 | .595 / 1.93 / .758 | .558 / 1.00 / .647 |
| Flickr | codeword agreement / slots per patch / slot cos | 1 / 2.33 / .729 | .674 / 3.11 / .856 | .500 / 2.61 / .693 | .646 / 3.14 / .916 | .557 / 1.00 / .691 |

Empty slots under AM: .2–.5 % of (image, slot) pairs.

**Reading (plain words).**
1. The codewords alone (MX) recover most of what the trained student adds over the codebook mean: codeword agreement C → MX +.13/+.14/+.15,
   ending .02–.04 below the student on every dataset; on COCO the object mass ratios match or exceed the student's (primary 1.85 vs 1.82,
   other 1.46 vs 1.34). So the student's learned anchors add only a little beyond what the codebooks already store.
2. Hard argmax (AM) makes the slots as distinct as caption routing (slot cos COCO .565 vs T .539; D .739) and grounds COCO objects best
   (primary 2.36, other 1.79), but its codes agree less with the teacher's (.52–.56). The codewords were learned on soft pooled tokens
   (~2 slots per patch), so hard pooling shifts the slot tokens away from them.
3. MX keeps OT's soft plans and therefore the slot similarity (COCO .732, NUS .758, Flickr .916 — the highest on Flickr).
4. Not measured: retrieval (needs a DB encode with the patched router) and Slot Specificity / Code-to-Word AP. These decide whether AM's
   distinct, better-grounded slots are worth the lower code agreement. Proposed next (no training): run the post scorers with the patched
   router on the base finals for D / MX / AM.

## 2026-10-28 [diagnostic, no training] Stage R2: the per-slot two-view term (cibhash) is NOT satisfied through the shared slot component — its instance signal is carried by the slot-specific residual alone (9/9 base seeds); dynamic τ spans 1.12–1.30 and is a pure rescaling; the R2 cause statement is withdrawn

**Status:** 🟢 diagnostic complete. Pre-registered in `result/analysis/textdiag_2026-10/stageR2/PREREGISTRATION.md` before any probe ran. No training,
no codebook write, no official test rows. User order (2026-10-28): diagnose R2 first, then B1 → B2 → A.

**Question.** R2 (plan §0.2) said the dominant term — per-slot instance NT-Xent on the pre-VQ slot tokens of the two cached augmented views
(`loss_siglip2.py::_loss_cibhash_visual_per_codebook`; λ 1.5 COCO/NUS, 1.0 Flickr; τ .3; dynamic τ α .3 on the raw axis captions, global slot
skipped) — makes every slot carry the whole-image summary because each slot alone must pick its image out of 127 other rows. Prediction tested:
the instance-identifying information lives in the component the four local slots share.

**Method.** `stageR2/r2_instance_probe.py` (sha256 `51ece7a3…`), frozen snapshot `ra_20261028`. Held-out training rows (train_all − opt_train:
COCO 1000, NUS 1050 → 1000, Flickr 500), both cached aug views, modes T (caption-anchor routing, training mode, quantizer frozen = the tokens the
loss saw) and D (deployment). z_m = `semantic_visual_tokens[:, m]`; c = mean of the 4 local tokens; r_m = z_m − c. Instance top-1 = view-1 token
finds its own image among the view-2 tokens (cosine), among all n and inside blocks of 64 (the 2B = 128-row loss batch). Runs: v6 base
`V6c1fK64apG0PS_N44` (COCO) / `V6fK64apG0PS_N9` (NUS, Flickr) s42–44, text-OFF `S2cK64G0OFF_N44` / `S2cK64G0OFF_N9` / `S2condK64G0OFF_N9`
s42–44 (18 probes, ~25 s each, tmux `r2_instance_probe`). Bundle `result/analysis/textdiag_stageR2_instance_20261028/` (main tree), table
`stageR2/SUMMARY_R2.md`. Descriptive, no test.

**Result — mode T (what cibhash trained on), base runs, mean over the 4 local slots, 3 seeds each**

| dataset | slot cos | energy share c | top-1 b64 full / common / residual | residual_b min over slots | positive cos | other-image same-slot cos | same-image other-slot cos | B1 violation | NT-Xent b64 static / dynamic / residual-only / common-only | pre-declared reading |
|---|---|---|---|---|---|---|---|---|---|---|
| COCO | .539–.558 | .634–.648 | .993–.995 / .991–.993 / .991–.993 | .985 | .931–.932 | .001 | .509–.526 | .016–.036 | 2.02 / 2.61 / 2.16 / 2.00 | **R2 not supported 3/3** |
| NUS | .587–.602 | .676–.686 | .992 / .987–.990 / .982–.985 | .976 | .940–.941 | .004–.006 | .556–.571 | .014–.029 | 2.05–2.07 / 2.63–2.64 / 2.29 / 2.05–2.06 | **R2 not supported 3/3** |
| Flickr | .734–.746 | .783–.793 | .992 / .991–.996 / .963–.970 | .958 | .938–.940 | .007–.010 | .693–.706 | .052–.104 | 2.11–2.12 / 2.68 / 2.56–2.57 / 2.09 | **R2 not supported 3/3** |

Pre-declared reading: "R2 supported" needed residual top-1 ≤ .5 × full on ≥ 3 slots; "not supported" = residual ≥ .8 × full on ≥ 3 slots. Every base
seed is "not supported" on 4/4 slots, at both difficulties (all-n residual top-1 .92–.96).

**Result — mode D (deployment tokens)**

| dataset | arm | routing | slot cos | top-1 b64 full / common / residual | B1 violation | same-image other-slot cos | NT-Xent static / residual-only | reading |
|---|---|---|---|---|---|---|---|---|
| COCO | base | free_router | .743–.756 | .971–.976 / .988–.991 / .788–.807 | .196–.309 | .707–.720 | 2.12 / 2.74–2.80 | not supported 1, partial 2 |
| COCO | OFF | codebook_mean | .948–.950 | .984–.987 / .987–.989 / .906–.922 | .356–.395 | .875–.878 | 2.03–2.04 / 2.77–2.79 | not supported 3/3 |
| NUS | base | free_router | .699–.720 | .963–.965 / .985–.988 / .784–.803 | .172–.268 | .670–.692 | 2.18–2.20 / 2.80–2.84 | not supported 2, partial 1 |
| NUS | OFF | codebook_mean | .958–.962 | .987–.989 / .988–.990 / .882–.890 | .327–.383 | .894–.897 | 2.05–2.07 / 2.92–2.94 | not supported 3/3 |
| Flickr | base | free_router | .856–.883 | .979–.984 / .989–.993 / .787–.814 | .258–.404 | .812–.835 | 2.17–2.18 / 2.86–2.89 | not supported 1, partial 2 |
| Flickr | OFF | codebook_mean | .957–.960 | .993–.996 / .991–1.00 / .908–.921 | .250–.346 | .889–.892 | 2.07–2.08 / 2.93–2.98 | not supported 3/3 |

Cross-slot top-1 (T, base, b64): slot m of view 1 finds its image among slot m′ tokens of view 2 in .50–.69 of cases (COCO/NUS) — the slots are partly
interchangeable identifiers, but each slot's own residual is a far better one (.96–.99). Dynamic-τ multiplier 1 + .3·cos_tt on the raw axis captions
(same rows): p1/p50/p99 = 1.12/1.19/1.26 (primary object), 1.17/1.23/1.30 (other object / condition), 1.20/1.25/1.30 (action), 1.15/1.20/1.28 (scene);
positive pair 1.30. In COCO 27 % (other object) and 70 % (action) of caption pairs have cos_tt > .8, so most negatives in those slots get the positive's
temperature. The dynamic NT-Xent is the static one + .58–.59 on every run (a rescaling of all logits by ≈ 1/1.2), not a reordering.

**Reading (plain words).**
1. In the tokens cibhash actually saw, the other images sit at cosine ≈ 0 and the two views of the same image at ≈ .93. The instance task is
   saturated: NT-Xent ≈ 2.0 ≈ its floor log(1 + 127·e^{−.93/.3}) ≈ 1.9 for orthogonal negatives. What is left of the term's gradient is "make the two
   views' slot tokens identical", not "repel other images".
2. Removing the shared component costs almost nothing: the slot-specific residual alone identifies the image in 96–99 % of 64-image blocks and
   raises the NT-Xent by only .14 (COCO) to .45 (Flickr). The common component alone also identifies it — but the term does not need it. So the
   stated R2 mechanism ("each slot carries the whole-image summary because the term requires it") is **not supported**; it is withdrawn as the cause
   of the slot similarity. The 4-A collapse (removing the local terms kills the local codebooks) still stands — the term's live role is the spreading
   of tokens across images, not the summary.
3. Where then does the .95 OFF similarity come from? Not measured here; the candidates left are the shared visual adapter and the near-uniform
   codebook-mean routing in OFF (the slots pool nearly the same patches), with the text terms pulling the slots apart in the base (slot cos T .54–.75
   vs OFF .95). In deployment tokens the shared component matters more (residual top-1 .79–.81 base, .88–.92 OFF), consistent with the student blur.
4. **B1 outlook.** Same-image other-slot cos .51–.71 (T) vs positive .93: at τ .3 each such negative weighs e^{−(.93−.51)/.3} ≈ .25 of the positive,
   ≈ 5–6× an ordinary other-image negative (e^{−3.1} ≈ .045). Three of them add ≈ 12 % to the softmax denominator — a real, direct gradient against
   slot similarity, which the current term never produces. Violation rate 2–10 % (T), 20–40 % (D). B1's rationale changes from "fix cibhash's pull"
   to "add the one negative that opposes slot similarity directly".
5. **Dynamic τ (user question).** The mechanism works as intended in sign — a caption-similar negative is repelled less — but its range is 1.12–1.30
   with the positive at 1.30, so the most it can do is scale a negative's logit by 1.26/1.12 ≈ 13 % relative to the least similar pair; in the
   other-object and action slots most negatives already sit at the positive's temperature. Two reasons: raw CLIP caption cosines are dominated by the
   shared text direction (p50 .6–.8), and α .3 caps the multiplier. A centred/whitened cos_tt or a soft-target form (X-CLR / `axis_soft`) would be the
   faithful version; `axis_soft` was tried on the old base (bc ≈ no effect, bq dead .49). Not pursued now.

**Defect during the run.** The launcher labelled the NUS and Flickr base runs identically (`V6fK64apG0PS_N9_s4x`); the Flickr JSONs were overwritten by
the NUS ones. Caught by the "scored N of N" count (15 ≠ 18) and the `dataset` field; the three Flickr base probes were re-run under distinct labels
(`r2_flickr_…`), the NUS files renamed `r2_nus_…`, logged in `probe_flickr.log`. No other effect.

**Consequence (per the pre-registration).** R2 not supported → report; B1 can still be tried for its direct effect on slot similarity, but with the changed
rationale. Waiting for the user's go before implementing/launching B1.

## Current state (as of 2026-10-05)

- **Question of this line.** Does the text path make images that share an element in slot *m*
  receive the same slot-*m* codeword/codon, and if not, what change would make it so without
  growing the objective?
- **Answer so far (exploratory checkpoints, Gumbel ON):** caption-similar images share codewords
  4–14× more often than random pairs, but **equally in every slot** and **equally without any text
  supervision**. The claim "텍스트 경로가 유의미하게 관여" cannot be made for the current model.
- **Plan approved 2026-10-05** (entry below): weakest intervention first. Stage 0 CPU diagnostics →
  Stage 1 baseline + text-OFF at the approved recipe → Stage 2 dataset-specific axes and compact
  phrases → Stage 3 cross-image text target X replacing the `text_code_kl` target → conditional
  structural deltas → confirmation. The "text assigns membership" form (A′ family) is NOT approved
  for training; existing A′ checkpoints are only scored on CPU as a ceiling.
- **User decisions in force (2026-10-04):** element = axis nouns / relation words; slot specificity
  from text supervision, separation from the multiple codebooks; one compact phrase per axis (no
  label/detail split); text-OFF = codebook-mean routing in training; CIFAR-10 dropped.
- **Metric of record:** A3 cross-image slot consistency (own-slot lift vs other-slot lift vs
  text-OFF), `result/analysis/textdiag_2026-09-29/a2a3_slot_consistency.py`; A3 v2 to be written
  (Stage 0, D0).

---

## 2026-10-28 [design record, no results] How to describe the AA2 router if it is adopted: a retrieval step with query = caption, key = frozen dense CLIP patch embedding, value = adapter patch embedding, and entropic OT as the retrieval rule; attention-based retrieval reviewed; user view that problem 4 (retrieval vs slot specificity) is a trade-off

**Status:** 🟡 record only (user request 2026-10-28: "미래에 잊어먹지 않도록 문서에 기록"); no cells, no code change. AA2 stays NOT carried forward by its pre-registered rule (entry 2026-10-26); this entry fixes the paper wording for the case that the user adopts it. Mapping checked in this tree (pin amend15) and against the run `261026+mscoco_setting1_td1_coco_V6c1fK64apG0PSAe15_N44_s42…/args.txt`.

**The reading (user).** With AA2 the slot router is a retrieval step. The caption of axis m is the query. The frozen dense CLIP patch embeddings are the keys. The adapter patch embeddings that feed the codebooks are the values. The retrieval weights are an entropic OT plan instead of a softmax.

| role | training forward | deployment forward | where |
|---|---|---|---|
| query Q_m, m = 1..4 (slot 0 = global, not routed) | raw cached CLIP text embedding of the axis-m caption, 512-d joint space, no whitening, no adapter | the student's predicted query: `FreeAnchorRouter` (4 learned vectors, one cross-attention read over LN(keys)), trained only by plan distillation (KL to the teacher's post-mask plan, λ 1) and anchor distillation (1 − cos to the caption, λ 1) | `model_siglip2.py:5040-5045`, `:1873-1902`, `:5201` |
| key K_n, n = 1..196 | `visual_projection(post_layernorm(·))` of the ClearCLIP-style dense half of the packed cache; frozen, no gradient | same | `model_siglip2.py:3189-3199` (`--routing_space clip_dense`) |
| value V_n | `visual_adapter`(residual half = CLIP last-layer residual patch tokens); trainable | same | `model_siglip2.py:4407` (`--patch_value_source residual`) |
| retrieval weights P | entropic unbalanced OT, cost 1 − cos(K_n, Q_m), ε .15 → .015 over `-e 60`, patch marginal balanced, slot marginal relaxed (`sinkhorn_lambda_b 1`), then the confidence-adaptive top-p mask (.6–.95) per patch | same, on the student's queries | `models/semantic_router.py:43-90` |
| read-out | z_m = Σ_n P_nm V_n / Σ_n P_nm (slot token before quantisation) → nearest codeword of codebook m (EMA, K 64) → codon | same | `model_siglip2.py:5638-5642` |

**What the framing makes explicit (for the paper).**
1. *The routing has no trainable input during training.* Q and K are frozen CLIP embeddings, so the teacher plan is a fixed function of (image, caption), and no hashing loss can move it. This is why AA2-DV's deployed plan equals AA2-015's on every seed (entry DV). Grounding comes from CLIP. The model learns what to write (V, through the adapter) and the codebooks.
2. *The key/value split is what makes it work.* Dense keys are grounded (named-object AUC .90 vs .26 for the residual tokens, entry 2026-10-23). Residual values keep the image summary that retrieval uses: dense values cost −.010 to −.024 mAP@R at every checkpoint (entry DV).
3. *The retrieval temperature belongs to the key space.* Raw caption queries are alike (anchor–anchor cos .70 vs .12 in the adapted space). At ε .1 the plan is near-uniform (AA: 3.6 slots per patch); at ε .015 (CLIP scale) it is as sharp as the base (2.26).
4. *Deployment is retrieval with a predicted query.* Under AA2 the student follows the teacher much better than on the base (plan agreement .45 → .67, codeword agreement .57 → .84, entry 2026-10-26), because its keys are the same grounded, frozen keys.
5. *Wording.* Call it "OT-weighted cross-attention pooling" or "transport-weighted pooling". The read-out is the attention read-out with the softmax replaced by an entropic OT plan. The nearest precedent is OTKE (Mialon et al., ICLR 2021: OT pooling of features onto a trainable reference set, related there to attention). Our additions are the key/value split, caption queries, and a predicted query at deployment. SALAD (Izquierdo & Civera, CVPR 2024) is a retrieval precedent for OT aggregation. Keep the naming convention "confidence-adaptive top-p mask".

**Attention-based retrieval, reviewed (no run).**
- *One Sinkhorn half-step is an attention.* Normalising exp(−cost/ε) over the patches, for each query, is cross-attention at temperature ε (Perceiver, DETR). Normalising over the slots, for each patch, is Slot Attention's competition (Locatello et al., NeurIPS 2020). MESH (Zhang et al., ICML 2023) reads that as a single Sinkhorn iteration. Our OT alternates both normalisations to convergence. An attention router is the same computation stopped after one of the two normalisations.
- *Key-softmax lets queries take the same patches.* Nothing in the step stops it; DETR needs a Hungarian-matching loss to prevent duplicates, and DivE (Kim et al., CVPR 2023) measured more redundant sets with key-softmax than with slot-softmax. Our own record: the text-as-query cross-attention router (v146a/b, PROJECT_LOG 2026-06-12) gave one-hot-like routing and 94–98 % dead codewords under the EMA codebooks.
- *Slot-softmax without the slot marginal.* The Slot Attention router (`--router_type slot`, commit `ced8546`) collapsed to 69 % dead codewords.
- *OT's own failure modes.* Near-identical queries split their patches evenly (MESH: entropic OT "cannot break ties"), and a large ε gives a uniform plan (SwAV keeps ε .05; our addendum AA). Both concern the deployment student, whose queries are predicted.
- *A free comparison exists under AA2.* Because Q and K are frozen, the three normalisations (key-softmax, slot-softmax, Sinkhorn) can be compared on existing AA2 checkpoints, without training, on plan-shape readings: slots per patch, Object Entry Rate, slot overlap. Codes are not comparable this way, because the EMA codebooks were trained under the OT plan.
- *Verdict.* Keep OT as the retrieval rule. "Attention" is fine as the paper's intuition ("OT-normalised cross-attention"). A key-softmax router would need slot-axis normalisation or a uniqueness loss to avoid the recorded collapse.

**User view on problem 4 (2026-10-28).** The tension between retrieval and slot specificity is accepted as an inherent trade-off and is not a target of further arms. Every change that raised val mAP@R by more than the seed spread (Y, AA, AB, AA2, LR1) pooled the slots or cost one axis (design record 2026-10-27, item 1). Arms are still reported on both sides.

---

## 2026-10-28 [3 cells] Addendum TV (per-slot t↔v on the residual-value base, MS-COCO N44): NOT carried forward. Without dense values the t↔v term costs little retrieval (−.004) and raises Slot Similarity only +.03 (vs +.07 with DV), but it still moves specificity from the primary object to the other object (−.32 / +.24) and lowers Mean Slot Specificity (−.05); the deployed plans blur by the same amount as with DV (+.22 slots per patch)

**Status:** 🔴 by the pre-registered rule (`stageV6/PREREGISTRATION.md` addendum TV, written after the addendum-DV results and before any TV cell; user decision "DV 손실을 떼어 내고 t↔v만의 효과를 보자"). Arm **TV** = base V6c1fK64apG0PS (`--routing_key_source packed_residual`, residual values) + `--lambda_text_preq_contrastive 0.3 --text_preq_contrastive_skip_global` (τ .07); λ by the addendum-AB rule on the base s42 final (step 0: R 3.53 → .3); comparator: the base. Mechanism endpoint changed from deployed top-1 to mean Δ Code-to-Word AP because step 0 showed the t↔v plan gradient is not grounding-directed on this base (r −.009 / +.028); DV-TV's verdict is the same under either endpoint. No code change; pin amend15 and snapshot ra_20261028 held (`source_digest_recheck_tv_coco.txt`: yes). Smoke (5 epochs, s42, 09:45–09:50 KST): args as planned, finite losses, t↔v loss 2.30 → 1.25, e004 mAP@R .609. Cells 09:50–10:33 KST on GPUs 0–2; post 10:52 (finiteness 3/3, gstrat 27/27, decoding 3/3, router readings 3/3, Slot CLIPScore 3/3). The reducer `summarize_tv.py` replays the DV-TV summary exactly (positive control before the cells). Smoke weights deleted (list + sha in the bundle); 41 GB free.

| COCO N44, seed means | base | TV | Δ (per seed) |
|---|---|---|---|
| mechanism: Code-to-Word AP (> 0) | .600 | .604 | +.004 ✓ (−.004 / +.015 / −.000); per axis −.018 / −.006 / +.028 / +.011 |
| Mean Slot Specificity, codon (claim ≥ 0) | .553 | .501 | −.053 ✗ (.000 / −.127 / −.031) |
| P1 + P2 + P3 | hold | hold 3/3 | — |
| Slot Specificity primary / other / action / scene | .84 / .36 / .12 / .90 | .52 / .60 / .10 / .79 | **−.32** / +.24 / −.02 / **−.11** ✗ (guard ≥ −.09) |
| primary, per seed | | | −.05 / −.45 / −.47 |
| other, per seed | | | −.22 / +.38 / +.58 |
| Exclusive Slot Specificity (mean of 4) | .89 | .82 | −.07; per axis −.35 / +.19 / −.00 / −.12 |
| Train-Deploy Agreement | .57 | .53 | −.04 |
| plan agreement, student vs teacher | .45 | .40 | −.05 |
| deployed top-1 / caption-routed top-1 | .435 / .497 | .408 / .502 | −.027 / +.005 |
| Object Entry Rate primary → 1 / other → 2 / background → 4 (deployed) | .438 / .326 / .307 | .373 / .329 / .303 | −.065 / +.003 / −.004 |
| Mask Hit Ratio (slot 1 on the primary-object mask, chance 1), deployed / caption-routed | 1.81 / 1.81 | 1.45 / 1.72 | −.36 (1.55 / 1.27 / 1.52) / −.09 |
| slots per patch at deployment | 2.89 | 3.11 | +.22 |
| Slot Similarity (guard ≤ +.05) | .739 | .769 | +.029 ✓ |
| Unique Code Rate (guard ≥ −.05) | .504 | .521 | +.018 ✓ |
| dead codes | 0 | .001 | s42 .003 |
| val mAP@R (guard ≥ −.008) | .607 | .603 | −.004 ✓ (−.014 / +.007 / −.005) |
| Slot CLIPScore object / other / scene (deployment, reported only) | .34 / .13 / .86 | .22 / .13 / .78 | −.12 / −.01 / −.09; action gap −.001 |
| t↔v loss, last epoch | — | .58 | (DV-TV .68) |
| verdict | | | **NOT carried forward** (claim and axis guard fail) |

**The same term on two bases** (seed means; reported, not gates; `summary_tv_coco.json` "alongside"):

| reading | TV − base (residual values) | DV-TV − DV (dense values) | TV − DV-TV |
|---|---|---|---|
| Mean Slot Specificity | −.053 | +.111 | −.044 |
| val mAP@R | −.004 | −.014 | +.005 |
| Unique Code Rate | +.018 | +.029 | −.023 |
| Slot Similarity | +.029 | −.003 | −.035 |
| Code-to-Word AP | +.004 | +.009 | +.015 |
| Exclusive Slot Specificity | −.071 | +.180 | −.030 |
| deployed top-1 | −.027 | +.009 | −.030 |
| Slot Specificity primary / other / action / scene | −.32 / +.24 / −.02 / −.11 | −.04 / +.20 / +.19 / +.09 | +.11 / −.08 / −.27 / +.07 |

For reference (addendum DV): DV − base Slot Similarity +.067, axes −.38 / +.13 / +.05 / −.27, slots per patch +.24; DV-TV − base Slot Similarity +.064, axes −.43 / +.33 / +.25 / −.18.

**Epoch sensitivity** (seed means, val mAP@R / codon Mean Slot Specificity / Slot Similarity; `epoch_sensitivity_tv_coco.txt`):

| arm | e4 | e9 | e14 | e24 | e29 | e39 | e44 |
|---|---|---|---|---|---|---|---|
| base | .603 / .16 / .955 | .611 / .24 / .948 | .628 / .36 / .916 | .624 / .47 / .817 | **.629** / .54 / .777 | .615 / **.59** / .746 | .607 / .55 / .739 |
| TV | .611 / .25 / .947 | .624 / .23 / .942 | **.624** / .34 / .919 | .619 / .41 / .837 | .619 / **.51** / .787 | .600 / .47 / .768 | .603 / .50 / .769 |
| DV-TV | .595 / .15 / .984 | .604 / .24 / .971 | **.620** / .33 / .955 | .619 / .47 / .888 | .610 / .50 / .845 | .603 / .56 / .804 | .598 / .55 / .803 |

TV is ahead of the base only early (e4 mAP +.008 and specificity +.09; e9 mAP +.013). From e14 its retrieval is below the base at every checkpoint, its specificity is below or equal at every checkpoint (equal at e19), and from e24 its slots are more alike. No epoch of TV beats the base's e29 (.629 / .54 / .777) on both retrieval and specificity.

**Reading.** (1) Removing DV removed part of the slot-similarity rise but not the primary-object loss. Slot Similarity rises +.03 with t↔v alone vs +.07 with DV, so about half of DV-TV's rise against the base came from the dense keys and values. The primary-object axis falls by about as much as with DV (−.32 vs −.38; 2 of 3 seeds, −.45 / −.47). Every grounding reading agrees: Object Entry Rate −.065, Mask Hit Ratio 1.81 → 1.45, Slot CLIPScore object −.12. The scene drop is smaller than with DV (−.11 vs −.27). (2) The other-object gain carries over to the residual base (+.24, entry +.003; 2 of 3 seeds, s42 −.22). The action gain does not (−.02 vs +.19 on dense values). (3) t↔v blurs the deployed plans on the residual base by about as much as DV did (+.22 vs +.24 slots per patch; plan agreement −.05; deployed top-1 −.03). The caption-routed teacher's top-1 barely moves (+.005), so the blur is in the student router. Mechanism (added 2026-10-28 after reading the code path): during training the slots are pooled with the caption-routed teacher plan, so the term's gradient reaches the teacher plan through the differentiable Sinkhorn and never the student router directly (the student's input is detached; it learns only from plan and anchor distillation). The teacher plan gets slightly sharper (slots kept after the top-p mask 2.01 → 1.88, max weight .61 → .63; `mask_diag` e044, 500 rows, seed means) while the student gets softer (2.90 → 3.11) and agrees with it less (top-1 agreement .42 → .39): the teacher moves where the student cannot follow. Step 0 had already shown that this plan gradient does not point at the named objects (r ≈ 0). On DV, whose plans were already blurred (3.13), the term added only +.06 slots per patch. (4) The retrieval cost seen on DV-TV (−.014) is mostly specific to dense values: on residual values it is −.004. (5) Taken together, the per-slot t↔v term on this recipe moves specificity between axes (primary → other) instead of raising it, and its Code-to-Word AP gain is small (+.004, action +.028). Not tested: t↔v with the routing plan detached (so the term reaches only slot values, not the plan); λ other than .3; other datasets. n = 3, descriptive, no test; the official test was not read. Bundle `RESULT_TV_20261028.md`, `SUMMARY_TV_COCO.md`, `summary_tv_coco.json`, `vtv_coco/`, `epoch_sensitivity_tv_coco.txt`.

---

## 2026-10-28 [9 cells] Addendum DV (dense slot values, MS-COCO N44): none of the three arms is carried forward. DV (dense keys + values) sharpens caption routing (.50 → .60) but not deployment, makes the slots more alike (Slot Similarity .74 → .81) and lowers Mean Slot Specificity (−.12); AA2-DV (grounded frozen routing + dense values) leaves the slots as alike as before (−.002) and costs retrieval (−.012) and the scene axis (−.14); DV-TV (DV + per-slot t↔v contrastive, λ .2) recovers DV's specificity loss (+.11, 3/3 seeds, mostly one seed) and fails only the retrieval guard (−.014)

**Status:** 🔴 by the pre-registered rule for all three arms (`stageV6/PREREGISTRATION.md` addendum DV, written after the step-0 measurement and before any cell; rule = addenda AA / AB / AA2; Amendment DV-1 = Slot CLIPScore pinned after batch 1 started, before any DV run was scored). Arms: **DV** = base V6c1fK64apG0PS + `--routing_key_source packed_dense --patch_value_source dense` (comparator: base); **AA2-DV** = AA2-015 + `--patch_value_source dense` (comparator: AA2-015); **DV-TV** = DV + `--lambda_text_preq_contrastive 0.2 --text_preq_contrastive_skip_global` (τ .07; ONE extra term by user decision; λ by the AB rule on the DV s42 final: R 4.51 → .2; comparator: DV). No code change; pin amend15 held through both posts (`source_digest_recheck_dv_coco.txt`, `…_dvtv_coco.txt`); router tools on snapshot ra_20261028. Smokes (5 epochs, s42): DV e004 .597, AA2-DV .592, DV-TV .595 with the t↔v loss 2.51 → 1.63 over epochs 0–4 (args, finite losses, no skipped mid-eval checked). Cells: DV 3 (done 01:15 KST), AA2-DV 3 (02:34), DV-TV 3 (02:18); posts 02:37 / 03:13 (gstrat 54/54 + 27/27, decoding 6/6 + 3/3, router readings 12/12 + 3/3, Slot CLIPScore 6/6 + 3/3). Disk: with the user's approval, epoch ckpts of rejected arms (540 files, 10.3 GB) and of pre-v6 COCO settings (2,643 files, 27.8 GB) were deleted first, plus the weight files of the 3 smokes (lists with sha prefixes in the bundle); 44 GB free after.

| COCO N44, seed means (comparator → arm) | DV (vs base) | AA2-DV (vs AA2-015) | DV-TV (vs DV) |
|---|---|---|---|
| mechanism | deployed top-1 .435 → .429 ✗ (−.006) | Slot Similarity .756 → .754 ✓ (−.002) | deployed top-1 .429 → .438 ✓ (+.009) |
| caption-routed top-1 | .497 → .603 | .746 → .746 (same plan) | .603 → .621 |
| Object Entry Rate primary → 1 / other → 2 / background → 4 (deployed) | .438 / .326 / .307 → .401 / .316 / .313 | .621 / .479 / .405, unchanged | → .389 / .327 / .315 |
| Mask Hit Ratio (slot 1 on the primary-object mask, chance 1) | 1.81 → 1.65 | 2.73 → 2.73 | 1.65 → 1.60 |
| slots per patch at deployment | 2.89 → 3.13 | 2.26 → 2.26 | 3.13 → 3.20 |
| Slot Similarity (guard ≤ +.05 for DV / DV-TV) | .739 → .806 ✗ | .756 → .754 | .806 → .803 ✓ |
| Mean Slot Specificity, codon (claim ≥ 0) | .553 → .434 ✗ (3/3 lower) | .553 → .523 ✗ | .434 → .545 ✓ (per seed +.04 / +.27 / +.03) |
| P1 + P2 + P3 | hold 3/3 | hold 3/3 | hold 3/3 |
| Slot Specificity primary / other / action / scene, arm | .45 / .48 / .17 / .63 (base .84 / .36 / .12 / .90) | .88 / .38 / .22 / .61 (AA2 .86 / .43 / .16 / .75) | .41 / .68 / .36 / .72 |
| Δ per axis (guard ≥ −.09) | **−.38** / +.13 / +.05 / **−.27** ✗ | +.02 / −.06 / +.06 / **−.14** ✗ | −.04 / +.20 / +.19 / +.09 ✓ |
| Exclusive Slot Specificity (mean of 4) | .89 → .67 | .84 → .75 | .67 → .85 |
| Code-to-Word AP | .600 → .580 | .596 → .590 | .580 → .589 |
| Train-Deploy Agreement | .57 → .67 | .84 → .82 | .67 → .64 |
| plan agreement, student vs teacher | .45 → .41 | .67 → .67 | .41 → .38 |
| Unique Code Rate (guard ≥ −.05) | .504 → .515 ✓ | .454 → .528 ✓ | .515 → .545 ✓ |
| dead codes | 0 → 0 | 0 → 0 | 0 → 0 |
| val mAP@R (guard ≥ −.008) | .607 → .612 ✓ (+.005) | .631 → .619 ✗ (−.012, 3/3 lower) | .612 → .598 ✗ (−.014; per seed .000 / −.024 / −.017) |
| Slot CLIPScore object / other / scene (deployment, reported only) | .34 / .13 / .86 → .31 / .13 / .83 | .71 / .33 / 1.97, unchanged | → .28 / .13 / .82 |
| verdict | NOT carried forward | NOT carried forward | NOT carried forward (retrieval guard only) |

Against the base (reported): AA2-DV Mean Slot Specificity −.030, mAP@R +.012, unique +.024, Slot Similarity +.015, axes +.05 / +.02 / +.10 / −.29; DV-TV Mean Slot Specificity −.009, mAP@R −.0087, unique +.041, Slot Similarity +.064, axes −.43 / +.33 / +.25 / −.18. Slot CLIPScore action gap ≈ .00–.01 in every arm. AA2-DV's deployed plan equals AA2-015's on every seed (its routing has no trainable input), so its router readings and Slot CLIPScore are identical by construction.

**Epoch sensitivity** (seed means, val mAP@R / codon Mean Slot Specificity / Slot Similarity; `epoch_sensitivity_dv_coco.txt`):

| arm | e4 | e14 | e24 | e29 | e39 | e44 |
|---|---|---|---|---|---|---|
| base | .603 / .16 / .955 | .628 / .36 / .916 | .624 / .47 / .817 | **.629** / .54 / .777 | .615 / **.59** / .746 | .607 / .55 / .739 |
| AA2-015 | .605 / .21 / .970 | .627 / .33 / .930 | **.637** / .46 / .851 | .634 / .53 / .806 | .635 / .55 / .763 | .631 / .55 / .756 |
| DV | .594 / .16 / .981 | .618 / .28 / .951 | .619 / .38 / .890 | **.622** / .41 / .855 | .609 / .43 / .807 | .612 / .43 / .806 |
| AA2-DV | .589 / .23 / .961 | .612 / .26 / .927 | .616 / .40 / .851 | .611 / .46 / .811 | **.622** / .51 / .761 | .619 / .52 / .754 |
| DV-TV | .595 / .15 / .984 | **.620** / .33 / .955 | .619 / .47 / .888 | .610 / .50 / .845 | .603 / .56 / .804 | .598 / .55 / .803 |

DV's specificity is below the base at every checkpoint from e9 (equal at e4) and its slots are more alike at every checkpoint; AA2-DV's retrieval is below AA2-015's at every checkpoint (−.010 to −.024); DV-TV's retrieval peaks at e14 and falls after e24 while its specificity rises to the end (at e24 it is close to the base on both, .619 / .47 vs .624 / .47, with more alike slots, .888 vs .817).

**Reading.** (1) Dense values do not make the slots more distinct. With a grounded, sharp, frozen plan (AA2-DV) the slots are exactly as alike as with residual values (.754 vs .756), although their inputs no longer carry the residual stream's image summary; with trainable routing (DV) the deployed plans blur (3.13 slots per patch) and the slots grow more alike (.81) — the third time this pattern appears (S1v, K1dDV). So the residual image summary in every patch (MODI 2026-10-26) is not the main source of slot similarity on this recipe; consistent with, not a test of, cause R2 (the per-slot two-view term asks every slot to identify the whole image). (2) Dense keys help the caption-routed teacher (.50 → .60) but the student router does not follow (plan agreement .45 → .41), the same student-softness limit as the router analysis of 2026-10-22. (3) With the plan fixed, dense values cost retrieval at every checkpoint and raise unique (+.07): the residual summary is part of what retrieval uses. (4) The t↔v term raises specificity on the axes its step-0 gradient pointed at — other object (r +.07 → Slot Specificity +.20, entry +.010) — and on action (+.19), not on the primary object (r ≈ 0 → −.04, entry −.012); the plan barely moves (top-1 +.009), so the gain sits in the slot tokens and codes rather than in the routing. Slot CLIPScore follows the plans (DV −.03, DV-TV −.03 on object, as the Object Entry Rate does) and does not register DV-TV's codon-level gain, as expected of a metric that reads the region a slot pools. Not tested: whether t↔v gives the same per-axis gain on the residual-value base or on AA2-015, and whether its retrieval cost is specific to dense values. n = 3, descriptive, no test; the official test was not read. Bundle `RESULT_DV_DENSE_VALUES_20261028.md`, `SUMMARY_DV_COCO.md`, `summary_dv_coco.json`, `vdv_coco/`, `vdvtv_coco/`.

---

## 2026-10-28 [tool + validation, no training] Slot CLIPScore built and validated on MS-COCO: its ranking of 18 checkpoints follows the GT-based Object Entry Rate (Spearman ρ object .91, other object .87; pre-registered pass ≥ .5), every run separates the GT region from a random one, and the random-router / text-only controls sit at or below zero; on CLIP-space-routed arms its scale is inflated (scene > 1)

**Status:** 🟢 validation PASS by the rule pinned before any run was scored (`stageV6/PREREGISTRATION.md`, addendum DV, Amendment DV-1 and the paragraph after it; user order 2026-10-27: Slot CLIPScore reported with every experiment from now on). Timing deviation recorded there: the definition was pinned after the DV batch-1 cells had started and before any DV run was scored or read; in addendum DV it stays a reported reading, never a decision item. Tool `stageRA/slot_clipscore.py` (sha256 a13677dd…; subcommands scorer / score / validate), queue `stageRA/run_scs_queue.sh`, outputs `stageRA/out_scs/` (scorer cache `scorer_coco_v6c1f.npz` sha256 66b75770…, per-run `val_<arm>_s<seed>.json`, `validation_coco_n44.json`), model source = snapshot ra_20261028 (= amend15).

**Definition.** Scorer SigLIP 2 base-patch16-224 (independent of the CLIP backbone; never used for training or selection): post-layernorm patch tokens through SigLIP's own attention-pooling head applied to each token alone (MaskCLIP-style), images in the cache geometry (224 × 224, no crop), so the 14 × 14 cells match the routing plan and the GT maps; the four v6 axis captions through the SigLIP 2 text tower. Per image and slot: region = normalise(Σ_p w_p z_p) with w the slot's plan column; gap = cos(region, own-axis caption) − mean cos(region, the other three captions of the same image); Slot CLIPScore = (gap − gap of the area-matched random region) / (gap of the GT region − that random gap), means over the 1,000 held-out GT rows with 0.01 ≤ coverage ≤ .80 (object: primary map, other object: other map, scene: 1 − fg); 0 = random region of the same size, 1 = GT region; action: gap − random only. Scorer validity before any run: within-image AUC of the dense tokens against each caption .82 (primary) / .87 (other object) / .72 (background vs scene caption); SigLIP 2's raw patch tokens are inverted (.36 / .43), as CLIP's are.

| COCO N44, 3-seed means, deployment plans | Slot CLIPScore object / other object / scene | Object Entry Rate object / other / background (chance ≈ .25) |
|---|---|---|
| base V6c1fK64apG0PS | .341 / .134 / .864 | .438 / .326 / .307 |
| AB (grounding loss) | .290 / .106 / .793 | .399 / .317 / .302 |
| AA (frozen CLIP routing, ε .1) | .400 / .117 / 1.155 | .428 / .334 / .310 |
| D3 (selective plan distillation) | .412 / .164 / 1.048 | .469 / .344 / .328 |
| AA2-015 | .711 / .325 / 1.966 | .621 / .479 / .405 |
| AA2-010 | .710 / .333 / 1.993 | .626 / .487 / .407 |

| validation item (pre-registered) | result |
|---|---|
| (i) scorer validity AUC ≥ .70 (object, other, scene) | .82 / .87 / .72 ✓ |
| (ii) GT − random gap 95 % CI > 0 on every run (object, other) | 18 / 18 ✓ (e.g. AA2-015 s42 .065 [.063, .068] / .067 [.063, .071]) |
| (iii) Spearman ρ (Slot CLIPScore, Object Entry Rate), 18 runs ≥ .5 | object **.91**, other object **.87** ✓ (scene .90, reported) |
| sanity: random router (Dirichlet plans) | −.01 … +.01 on every run and slot |
| sanity: text-only baseline (one image-independent region per slot) | object ≈ −.18, other ≈ +.05, scene ≈ −.20 |

The tool's Object Entry Rate equals the earlier `router_grounding.py` value on the same plans (base s42 .4196 / .3293, AA2-015 s42 .6216 / .4777). Supplementary, not pre-registered: inside the adapted-space arms only (base, AB, D3; 9 runs) ρ = .97 / .80 / .98; without the AA2 arms (12 runs) .80 / .57 / .69. Caption-routed (T) scores of AA / AA2 are identical across seeds because their caption-routed plan has no trainable input (frozen CLIP keys and captions).

**Reading.** On COCO the score ranks checkpoints the way the ground-truth reading does, also among arms whose routing lives in the adapted space, so it can stand in for grounding where no masks exist (NUS, Flickr, the scene axis) — as a plausibility reading of where a slot looks, not of what its code holds. Its scale is not comparable across routing spaces: arms routed in frozen CLIP space select the patches most similar to the caption in a text–image space, which a second text–image encoder rewards beyond the GT gain (AA2 scene 1.97 vs base .86, while the background entry rises only .31 → .41; scene scores above 1 mean the slot's region matches the scene caption better than the whole non-object area does — the background mask is a loose oracle for "scene"). Report it per arm next to Object Entry Rate; compare arms that route in different spaces by rank, not by size. Adding it to a decision rule stays a user decision. Descriptive, no test; the official test was not read.

---

## 2026-10-28 [analysis, no training] Step 0 for the per-slot text↔visual contrastive (t↔v) on the residual-value COCO base: its plan gradient does not point at the named objects (r ≈ 0, like the two-view term), its adapter gradient at λ 1 is 3.5–3.7× the two-view term's, and the addendum-AB rule gives λ = .3 on this base

**Status:** 🟡 analysis before the DV addendum (user decisions 2026-10-28: the t↔v term is added as ONE EXTRA term, an exception to the fixed term count; its λ is fixed in the pre-registration by the addendum-AB rule). The term exists since v174 (`--lambda_text_preq_contrastive`, `loss_siglip2.py:1461`: per slot, InfoNCE between the adapted caption token and the pre-quantisation slot token, in-batch negatives, t→v and v→t averaged, τ .07; here with `--text_preq_contrastive_skip_global`, local slots only); it is a loss-only term (the model never reads its λ). Tool `stageRA/tv_step0.py` (harness of `router_grad.py` + the t↔v term at λ 1 in the loss only + the gradient norm on every trainable parameter of `visual_adapter` and `text_adapter`), on a new frozen source snapshot `/home/yschoi/gdna_textdiag_snap/ra_20261028` (= the amend15 tree, sha list `ra_20261028.sha256`). COCO V6c1fK64apG0PS N44 finals, seeds 42–44, 10 batches × 64 rows each, codebook EMA frozen, caption-routed paired-view forward as in training; training rows (opt_train) for the λ rule, held-out GT rows (`coco_targets_v6c1f.npz`) for the GT readings. Sum check (per-term gradients vs the total) 0.0 on all six runs. Outputs `stageRA/out_tv/`. The harness reproduces the 2026-10-22 router analysis (Wasserstein r +.121 / +.126 vs +.12 / +.13; text_hash +.058 / +.048 vs +.06 / +.05).

| term (held-out rows, seed mean) | share of plan gradient | share of adapter gradient | common fraction (≈ .25 unrelated) | r primary → slot 1 | r other → slot 2 | r foreground → slot 4 (< 0 = toward background) |
|---|---|---|---|---|---|---|
| **t↔v at λ 1** | .648 | .596 | .150 | **−.009** | **+.028** | **+.022** |
| two-view (cibhash, λ 1.5) | .162 | .149 | .371 | −.005 | +.013 | +.017 |
| text_hash_ntxent (.1) | .110 | .162 | .129 | +.058 | +.048 | +.004 |
| text_code_kl (.1) | .041 | .033 | .150 | +.036 | +.029 | −.011 |
| xmodal_commit (.1) | .008 | .028 | .232 | −.057 | −.029 | +.009 |
| Wasserstein (.05) | .010 | .002 | .166 | **+.121** | **+.126** | −.033 |

t↔v per seed (95 % CI over images): primary → slot 1 −.006 [−.023, .012] / −.024 [−.042, −.008] / +.003 [−.013, .020]; other → slot 2 +.029 / +.039 / +.015; foreground → slot 4 +.017 / +.023 / +.027 (the wrong sign for the background slot). Cosine between the t↔v and two-view gradients: plan −.004…+.061, adapter parameters .03–.05 (orthogonal).

**λ by the addendum-AB rule** (adapter-parameter gradient norm of 1 × t↔v over that of λ_cib × two-view, training rows; λ = 1/R to one significant figure): R = 3.53 / 3.71 / 3.69 → λ = .3 on every seed (ratio at λ .3: 1.06–1.11); against the three text terms together R = 3.95–4.64. Held-out rows give R 3.62–4.23 (λ .2–.3).

**Reading.** On residual slot values the t↔v term behaves like the two-view term on the plan: large, and not directed at the caption's object or at the background (every r within ±.03, one seed's primary reading below zero). This is what the residual stream predicts — every patch token already carries the image summary, so the slot can find its own caption in the batch without reading the named region; the Wasserstein term remains the only plan force aimed at the GT objects. Whether the same term is grounding-directed on DENSE slot values (the reason it was paired with DV) cannot be read on this base; it needs a trained DV checkpoint. The λ value for the DV-TV arm is therefore to be measured, with this tool and rule, on the DV N44 s42 final (the arm's own base, as AB used its own base); .3 is the residual-base reference. Descriptive, no test; the official test was not read.

---

## 2026-10-27 [design record, no results] Where the v6 line stands after addenda U–LR2, what every rejected change had in common, and the next candidates (user request; metric names per METRIC_NAMES.md)

**Status:** 🟡 analysis of existing entries only (2026-10-22 → 2026-10-27); no new cells. Decision recorded the same day: Slot CLIPScore is reported with every experiment from the next one on (built and validated on COCO first; never a decision item before validation).

**Where the adopted recipe stands (val split, 3-seed means, deployed codes, codon level).**

| | NUS N9 | Flickr N9 | COCO N44 |
|---|---|---|---|
| val mAP@R (Text-OFF) | .702 (.660) | .748 (.707) | .607 (.52) |
| Mean Slot Specificity | .72 | .50 | .55 |
| Slot Specificity object / slot-2 / action / scene | .72 / .78 / .75 / .64 | .74 / .31 / .42 / .53 | .84 / .36 / .12 / .90 |
| Unique Code Rate (OFF) | .56 (.35) | .57 (.48) | .50 (—) |
| Slot Similarity (OFF) | .69 (.96) | .86 (.95) | .74 (.94) |
| Train-Deploy Agreement | .63–.66 | .65–.69 | .57 |
| Code-to-Word own-slot advantage (OFF ≈ 0) | +.05–.10 | +.03–.07 | — |
| Object Entry Rate primary → 1 / other → 2 / background → 4 | — | — | .44 / .33 / .31 (chance .25); 2.9 slots per patch |
| open checks | — | Tag check fails on sunset | action axis weakest (+.12) |

**Every change since the base, one line each.**

| addendum | change | retrieval | slot readings | verdict |
|---|---|---|---|---|
| U | per-slot fixed-statistic centering | ±0 | no axis worse than T/2 | ADOPT (in the recipe) |
| Y (D1+D2) | student-routed scheduled sampling | +.013 / +.005 | Train-Deploy Agreement +.17–.22 by collapsing the TRAINING slots (Slot Similarity .58 → .92); Mean Slot Specificity −.23 / −.08; unique −.14 / −.05 | KEEP |
| Z (D3) | selective plan distillation (student only) | +.003 / +.002 | sharper student (slots per patch 1.96 → 1.64 / 3.11 → 2.67), Mean Slot Specificity +.02 / +.03, unique +.02 / +.03, Slot Similarity −.07; Train-Deploy Agreement −.01 / −.02 (the pre-registered mechanism endpoint) | KEEP by rule |
| Z-C (D3, COCO) | same | +.009 | slots per patch −.46, Mean Slot Specificity +.07, unique +.03, Slot Similarity −.11; action −.13 (guard −.09) | NOT CONFIRMED |
| AA / AB | frozen-CLIP routing keys / grounding loss | +.029 / +.032 | Object Entry Rate .44 → .62 / .48 but plans flat (ε mismatch: similarity spread .32 ε vs 1.7 ε), Slot Similarity +.17 / +.08, unique −.14 / −.09 | not carried |
| AA2 | AA + CLIP-scale ε (.15 → .015 / .1 → .01) | +.024 / +.029 | Object Entry Rate .62 / .48 / .41 (+.18 / +.15 / +.10), plans as sharp as base, Slot Similarity ±0, Mean Slot Specificity ±0; scene −.15 / −.22, unique −.050 / −.057 | not carried |
| LR1 | cosine horizon N+1 | +.006 / +.008 / +.011 (9/9) | Mean Slot Specificity −.06 / −.09 / +.02; Slot Similarity +.04 / +.03; NUS action −.27, Flickr scene −.16, COCO scene −.12 | KEEP 60 |
| LR2 | horizon 20 (NUS / Flickr) | +.003 / −.003 | Mean Slot Specificity −.04 / −.07; NUS action −.29 (3/3), Flickr object −.22 | KEEP 60 |

**What the rejected changes had in common.**
1. *Retrieval and slot specificity pull apart.* Every change that raised val mAP@R by more than the seed spread (Y, AA, AB, AA2, LR1) did so while the slots pooled more of the image (Slot Similarity up or unique down) or while one axis lost specificity. The one exception is D3, which raised retrieval, uniqueness and Mean Slot Specificity together on all three datasets — and paid on the action axis on COCO only.
2. *The deployment student is the bottleneck, and only two levers moved it the right way.* The student hedges (≈ 3 slots per patch; Train-Deploy Agreement .57–.69). D3 sharpens it; AA2 points its keys at the right object. Closing the gap from the other side (Y: adapt the downstream modules to the student) collapsed the training slots. Scheduled-sampling / exposure-bias fixes are the wrong side here.
3. *The action axis has no region of its own.* Its slot reads mostly background (.53) plus the primary (.20); a noun-free action phrase names a relation, not a place. It is the weakest axis on COCO (+.12), it is the axis that D3 and LR2 cost, and when AA2 moved action information into the action slot the scene axis fell through action–scene co-occurrence (half of the −.15 removed by Exclusive Slot Specificity).
4. *Axis guards are decided by single seeds.* AA2's scene fall is carried by base seed 43 (1.17); LR1's NUS action fall by seed 44; COCO action R has a seed SD ≈ .2 against a guard of .09. Several "fail" verdicts are one-seed events on the noisiest axis; this is a protocol weakness, not evidence either way.
5. *Code-to-Word AP and Tag NMI barely move* (±.02 across LR1 / LR2) while Slot Specificity moves by .1–.3: the pair-based reading is the sensitive one, and the only one most verdicts have turned on.

**Candidates for the next pre-registration (in order).**
- **N1 — D3 + AA2 on one base (COCO N44, 3 seeds, one arm).** The two levers that improved grounding/sharpness and retrieval together, with costs on different axes (action vs scene). Endpoints: Object Entry Rate and slots per patch (mechanism), Mean Slot Specificity and Exclusive Slot Specificity (claim, both), unique / Slot Similarity / mAP guards; first experiment to carry Slot CLIPScore. Risk: unique (AA2 −.05) and action (D3 −.13) may add.
- **N2 — action-slot region (inference-time what-if first, no training).** Re-route the action slot with the primary slot's plan (or the union of primary + other) on existing COCO checkpoints and re-score action Slot Specificity and Code-to-Word AP; if the action code improves without the scene cost, design the training arm. Alternative to test in the same what-if: action read from a learned mixture of the two object slots' regions.
- **N3 — protocol repair before N1's rule is written:** Exclusive Slot Specificity as a co-endpoint next to Mean Slot Specificity; per-axis guards judged on the seed median or on 2/3 paired seeds rather than the mean; one pre-registered test (paired image bootstrap, seeds pooled) — currently no verdict has a test behind it.
- **Closed:** LR horizon (60 stays; two values tried, no further search), scheduled sampling of the downstream modules (Y), frozen-key routing at the adapted ε (AA), grounding loss at soft ε (AB), PromptHash-style unfreezing (reviewed, not run: supervised, cross-modal, breaks the frozen-backbone invariant).

**Open since the base:** Flickr Tag check on sunset; COCO action axis small; official test unread (one read at the final rebuild); main-line code uncommitted in this tree. n = 3 throughout, descriptive, no test.

---

## 2026-10-27 [6 cells] Addendum LR2: an intermediate cosine horizon (20; LR at the stop = 58 % of the maximum) on NUS / Flickr N9 — the retrieval gain of LR1 disappears (Δ mAP@R +.003 / −.003) while codon S4 still falls (−.044 / −.069) and one axis per dataset falls past its guard (NUS action −.29, Flickr primary −.22) — pre-registered verdict KEEP horizon 60

**Status:** 🔴 by the pre-registered rule (`stageV6/PREREGISTRATION.md` addendum LR2 = the LR1 rule, written before any cell). Arm = adopted v6 recipe + `--lr_schedule_horizon 20` (= 2(N+1)); base = addendum-W runs (horizon 60), OFF reused; COCO not run (its horizon-60 LR at e044 is already 17 %). Commands differ from the base commands only in tag and horizon; args.txt checked on the running cells (horizon 20, ε horizon 10, `siglip_cos`, Gumbel off, 5 slots). Pin amend15 held through both posts. Cells 00:13–00:28 KST, posts end 00:35 / 00:37 (gstrat 6/6 each, decoding 3/3 each); 6 best copies deleted (`pruned_best_checkpoints_20261027_lr2.txt`), 20 GB free after. Reducer `summarize_lr2.py` was replayed on the LR1 arm before any cell and reproduced the LR1 tables exactly.

| per dataset, seed means (arm − base) | NUS N9 (T .15) | Flickr N9 (T .10) |
|---|---|---|
| val mAP@R (≥ −.008) | +.003 ✓ (per seed −.005 / +.002 / +.012) | −.003 ✓ (−.004 / −.011 / +.007) |
| codon S4 (≥ 0) | −.044 ✗ | −.069 ✗ |
| P1 + P2 + P3 | hold | hold |
| unique (≥ −.05) | −.007 ✓ | −.001 ✓ |
| deployed slot-token cosine (≤ +.05) | +.006 ✓ | +.004 ✓ |
| Δ R primary / condition / action / scene (≥ −T/2) | +.05 / −.03 / **−.29** / +.10 ✗ | **−.22** / −.01 / +.06 / **−.10** ✗ |
| Δ axis-exclusive R (reported) | −.01 / −.05 / −.31 / +.05 | −.26 / −.05 / +.07 / −.09 |
| dead codes (reported) | −.001 | −.001 |

Per-seed notes: the NUS action fall is on all three seeds (arm .45 / .53 / .40 vs base .70 / .87 / .69); the Flickr primary fall is on seeds 42 and 44 (.48 / .53 vs .83 / .82; seed 43 .55 vs .58).

**Three horizons, 3-seed means (descriptive; horizon 10 = the LR1 arm, not re-run).**

| reading | NUS h60 / h20 / h10 | Flickr h60 / h20 / h10 |
|---|---|---|
| val mAP@R | .702 / .705 / .708 | .748 / .745 / .756 |
| codon S4 | .723 / .679 / .659 | .501 / .431 / .415 |
| unique | .562 / .555 / .541 | .574 / .573 / .528 |
| deployed slot-token cosine | .693 / .699 / .730 | .856 / .860 / .883 |
| R primary / condition / action / scene | .72 .78 .75 .64 / .78 .75 .46 .74 / .73 .78 .48 .64 | .74 .31 .42 .53 / .52 .30 .48 .43 / .68 .23 .38 .37 |
| codon → word decoding, own-slot AP (primary / condition / action / scene) | .43 .75 .64 .53 / .43 .75 .63 .54 / .42 .75 .63 .54 | .42 .69 .53 .54 / .41 .71 .53 .54 / .41 .69 .53 .52 |
| slot-2 codon label nMI (sky / clouds / sunset [/ night]) | .35 .31 .42 / .36 .31 .41 / .35 .30 .41 | .57 .45 .23 .17 / .59 .47 .24 .14 / .57 .45 .23 .14 |

**Reading.** The retrieval gain of LR1 appears only when the LR approaches its floor at the stop; at 58 % of the maximum it is gone (NUS +.003, Flickr −.003, mixed signs per seed). Codon S4 falls monotonically as the final LR drops (NUS .723 → .679 → .659; Flickr .501 → .431 → .415). Unlike horizon 10, horizon 20 leaves the slot-token cosine and unique codes at the base level, so the slots do not become more alike; the S4 fall comes from one axis per dataset (NUS action, Flickr primary). The word-decoding AP and the slot-2 label nMI stay within ±.02 of the base at every horizon (one exception: Flickr night nMI −.03 at horizon 20), so the pair-based R moves where these two readings barely do — the R falls are seen on the measured word-sharing pairs but not in the other two compositional readings (no test run). Horizon 60 stays; the addendum allowed one horizon value, so no further LR search. n = 3, descriptive, no test; the official test was not read. Bundle `RESULT_LR2_HORIZON_20261027.md` (+ `SUMMARY_LR2_{NUS,FLICKR25K}.md`, `summary_lr2_*.json`).

---

## 2026-10-27 [code fix, no training] args.txt minus sign: every dash-splitting reader read a negative setting back as positive; repaired from the run's `config.pt` in the three readers of this tree; no recorded result changes

**Status:** 🟢 fixed in the worktree (uncommitted). User request 2026-10-27 ("음수 부호 문제를 수정").

**Defect.** `Config.print_info` writes each line as `f"{k:-<30s}{str(v):->70s}"`: the value is right-aligned with `-` as the fill, so `-1` and `1` give the same 100 characters and every reader that splits on the dashes recovers |x|. Only two parser defaults are negative: `codebook_freeze_after_epoch` (−1 → read as 1) and `global_gate_init_logit` (−3.0 → read as 3.0). Across the 683 `.cmd` files of this line the only explicit negative value is `--global_gate_init_logit -3.0` (= the default, 12 files); the v6 recipe uses +4.595 with the gate disabled.

**Fix (no trainer source touched).**

| file | change |
|---|---|
| `dna_utils/args_txt_sign.py` (new) | finds the run's `config.pt` (exact values, written by `Config.save_arg`; an `epoch_ckpt/eNNN[_cb]/args.txt` copy borrows its run's file, no other grandparent); replaces a parsed value by the `config.pt` value only when the two differ by sign alone, keeping the representation (str / int / float); unreadable or missing `config.pt` → nothing changed |
| `scripts/regen_viz_routing._parse_args_txt` | applies the repair (helper loaded by file path from this tree) |
| `scripts/slot_role_probe.parse_args_txt` (scoring path: slot_structure, label agreement, …) | applies the repair on top: this module prepends the MAIN tree, so its `regen_viz_routing` import resolves to the unrepaired main-tree parser; the repair is idempotent on already-repaired values |
| `result/analysis/textdiag_2026-10/build_cmd.build` (command rebuild) | applies the repair; before it, a rebuilt command from a default run carried `--codebook_freeze_after_epoch 1` (codebook frozen from epoch 1); a non-default negative is emitted as `--flag=-N` |

**Did it change any past result?** No.
- Training: no text-path run was launched with a freeze epoch ≥ 0 (653 run directories checked; no `.cmd` file of this line or of the tmux run records carries the flag).
- Scoring: in eval mode the freeze has no effect (the EMA branch requires `self.training`) and the gate logit is a loaded parameter. Re-scoring NUS `V6fK64apG0PS_N9` s42 e009 label agreement with `--set codebook_freeze_after_epoch=-1` gave a byte-identical JSON.

**Verification.** `tests/test_args_txt_sign.py`: 11 tests built with the real writers (`Config.print_info`, `Config.save_arg`), including a stand-in unrepaired main-tree parser for the scoring path and a `sys.path` restore so the main-tree prepend cannot leak into later tests. Sandboxed mutant battery `stageV6/mutants_sign.py`: 8/8 killed (repair off in each of the three readers, no epoch-checkpoint borrow, any grandparent borrowed, sign-only condition removed, int returned as float, unreadable file not caught), worktree untouched. Full suite (suite16): 38 known failures, 0 new, 1,792 passed. Pin amend15 = amend14 + the helper, its test and `build_cmd.py`; changed digests only `regen_viz_routing.py` and `slot_role_probe.py`; model / loss / train / config unchanged.

**Not modified (same hazard, outside this line):** `scripts/build_offprotocol_cmd.py` (main-tree tool; hardcodes `/home/yschoi/GroundedDNA`; emits `--codebook_freeze_after_epoch 1` from a default run) and the main tree's own `scripts/regen_viz_routing.py`. The writer itself is unchanged: `config.pt` remains the exact record.

---

## 2026-10-26 [9 cells] Addendum LR1: cosine LR horizon aligned to the stop (N+1) instead of 60 — retrieval rises on every seed of every dataset (+.006 / +.008 / +.011), but the codon interpretability readings fall on NUS and Flickr (S4 −.06 / −.09, slots more alike) and the scene / action axes fall past their guards — pre-registered verdict KEEP horizon 60

**Status:** 🔴 by the pre-registered rule (`stageV6/PREREGISTRATION.md` addendum LR1, written before any cell). Arm = adopted v6 recipe + `--lr_schedule_horizon N+1` (NUS / Flickr N9 → 10, COCO N44 → 45; the ε horizon was already N+1); base = addendum-W / X runs (horizon 60), OFF reused. No code change (pin amend14 held through the three posts). Cells 21:48 KST, posts 22:38–22:45 (gstrat 6/6, 6/6, 27/27; decoding 3/3 each). Each finished cell's best copy was deleted by the queue (9, list `pruned_best_checkpoints_20261026_lr1.txt`); disk 23 GB free after. LR at the last epoch: horizon 60 → 9.5e-4 (NUS / Flickr N9) and 1.7e-4 (COCO N44); horizon N+1 → 3.4e-5 / 1.1e-5.

| per dataset, seed means (arm − base) | NUS N9 | Flickr N9 | COCO N44 |
|---|---|---|---|
| val mAP@R (≥ −.008) | **+.006** (3/3) ✓ | **+.008** (3/3) ✓ | **+.011** (3/3) ✓ |
| codon S4 (≥ 0) | −.064 ✗ | −.085 ✗ | +.023 ✓ |
| P1 + P2 + P3 | hold | hold | hold |
| unique (≥ −.05) | −.021 ✓ | −.046 ✓ | −.005 ✓ |
| deployed slot-token cosine (≤ +.05) | +.037 ✓ | +.028 ✓ | −.005 ✓ |
| Δ R primary / slot 2 / action / scene (≥ −T/2) | +.01 / .00 / **−.27** / +.01 ✗ | −.06 / **−.09** / −.03 / **−.16** ✗ | −.06 / +.14 / +.13 / **−.12** ✗ |
| Δ axis-exclusive R (reported) | −.08 / −.04 / −.25 / −.03 | −.10 / −.13 / −.06 / −.17 | −.04 / +.07 / +.16 / −.07 |
| dead codes (reported) | +.002 | +.019 | .000 |

Per-seed notes: NUS action R falls mostly on seed 44 (.12 vs .69); COCO scene R again carries the base seed 43's high value (1.17 → .96).

**Reading.** Letting the LR reach its floor at the stopping epoch helps retrieval everywhere, but on NUS and Flickr the codes become less slot-specific (S4 down, slot tokens more alike, unique down on Flickr), i.e. the late low-LR phase moves the codes toward what the dominant instance term rewards. On COCO (where horizon 60 already ends at 17 % of the maximum) the readings are mixed. By rule the protocol's horizon 60 stays. Not tested: whether an intermediate horizon (e.g. 2(N+1)) keeps part of the retrieval gain without the interpretability cost. n = 3, descriptive, no test; the official test was not read. Bundle `RESULT_LR1_HORIZON_20261026.md`.

---

## 2026-10-26 [analysis, no training] Why the scene axis fell under AA2: the scene slot did what it was asked (background share of its input .64 → .79, primary .12 → .03) and kept its own sharing on scene-only pairs; the fall comes from the other slots — mainly the action slot — sharing codes more often for scene-sharing pairs, half of it through action–scene co-occurrence

**Status:** 🟡 analysis of addendum AA2 (user question). Existing scores only: `stageV6/{v6c1f,vaa2,vab}_coco/gstrat` (per-axis own / other lifts, all pairs and axis-exclusive pairs), `…/matrix` (slot × axis R), `stageRA/out/aa2_{gr,rp,t1}_*` (routing readings), COCO N44 finals, seeds 42–44, codon level.

| reading (seed means) | base | AA2-015 | AA2-010 |
|---|---|---|---|
| scene R, all pairs (own lift / other-slot lift) | .90 (5.26 / 2.11) | .75 (5.02 / 2.37) | .69 (4.85 / 2.43) |
| scene R, axis-exclusive pairs (own / other) | .98 (4.42 / 1.64) | .90 (4.39 / 1.78) | .79 (4.14 / 1.86) |
| action R, all pairs / axis-exclusive | .12 / .74 | .16 / .52 | .25 / .57 |
| slot × axis R, scene column, slots 1/2/3/4 | −.41 / −.24 / **−.58** / +.90 | −.39 / −.21 / **−.37** / +.75 | −.45 / −.20 / **−.23** / +.69 |
| slot × axis R, action column, slot 3 / slot 4 | +.12 / **+.25** | +.16 / −.02 | +.25 / +.04 |
| scene slot input share: background / primary | .64 / .12 | .79 / .03 | .79 / .03 |
| action slot input share: primary / other / background | .20 / .13 / .53 | .18 / .11 / .55 | .18 / .11 / .55 |
| raw CLIP caption–caption cos, action vs other / scene / primary (the anchors AA2 routes with) | .78 / .70 / .69 | same | same |
| caption-routed anchor–anchor cos (adapted, base) vs raw (AA2) | .12 | .70 | .70 |

**Reading.** (1) The scene slot's routing changed as intended and its own sharing on scene-only pairs is unchanged at ε .015 (4.42 → 4.39; at ε .01 it narrows, 4.14). (2) The fall is in the other-slot lift, carried mainly by the action slot, whose scene R rises from −.58 to −.37 / −.23. (3) AA2 moves the action information out of the scene slot (its action column +.25 → −.02) into the action slot; COCO actions and scenes co-occur (surfing ↔ sea, skiing ↔ snow), so the better action code also groups scene-sharing images: removing the pairs that share any other axis's word halves AA2-015's scene fall (−.15 → −.08), and the action slot's gain is on co-occurring pairs only (its axis-exclusive R falls .74 → .52). (4) The action slot has no region of its own (its input mix is unchanged), and in the raw CLIP text space AA2 routes with, its caption is the least distinct (cos .78 with the other-object caption). The remaining other-slot rise on axis-exclusive scene pairs (1.64 → 1.78 / 1.86) is not explained by these readings. The base seed 43 has an unusually high scene R (1.17), which carries much of the mean fall. Descriptive, no test.

---

## 2026-10-26 [6 cells] Addendum AA2 (frozen CLIP-space routing with a CLIP-scale epsilon, MS-COCO N44): the prior-work fix works once ε matches the space — the named object's patches now enter the named slot with probability .62 / .48 (base .44 / .33), plans as sharp as the base (2.1–2.3 slots per patch), slot cosine unchanged, mAP@R +.024 / +.029, S4 ≈ base; not carried forward by rule because the scene axis R falls (−.15 / −.22) and unique sits at or just past its guard (−.050 / −.057)

**Status:** 🟡 not carried forward by the pre-registered rule (`stageV6/PREREGISTRATION.md` addendum AA2, written before any cell; rule = addenda AA / AB), but the mechanism the user asked about is fixed. Arms = the addendum-AA arm V6c1fK64apG0PSA (`--routing_space clip_dense`) + ε schedule only: AA2-015 `--sinkhorn_epsilon_init 0.15 --sinkhorn_epsilon_final 0.015` (rule: match the base's sharpness, from `eps_sweep.py`), AA2-010 `0.1 → 0.01` (CLIP's own temperature). No code change; pin amend14 held through the post; snapshot `ra_20261025`. In-process check before the cells: finite losses/gradients/plans at epochs 0 and 44. Disk: with the user's approval the weight files of 39 finished gate/smoke runs were deleted first (24 GB; list with sha prefixes `deleted_gate_smoke_weights_20261026.txt`); 30 GB free after the post. Cells 18:07 KST, post 19:17 (finite-loss gate 6/6, gstrat 54/54, decoding 6/6, router readings 27/27).

| COCO N44, seed means (base → arm) | AA (ε .1, 2026-10-25) | AA2-015 | AA2-010 |
|---|---|---|---|
| mechanism: deployed top-1 (primary → 1, other → 2) | .44 → .62 | .44 → **.63** ✓ | .44 → **.62** ✓ |
| caption-routed top-1 | .50 → .76 | .50 → .75 | .50 → .74 |
| deployed entry primary → 1 / other → 2 / background → 4 | ±.01 | **+.18 / +.15 / +.10** (.62 / .48 / .41) | **+.19 / +.16 / +.10** |
| slots per patch at deployment | 2.89 → 3.59 | 2.89 → 2.26 | 2.89 → 2.08 |
| deployed slot-token cosine (guard ≤ +.05) | +.17 ✗ | +.017 ✓ | +.004 ✓ |
| unique (guard ≥ −.05) | −.144 ✗ | −.050 ✓ (at the limit) | −.057 ✗ |
| codon S4 (claim ≥ 0) | −.147 ✗ | −.001 ✗ | +.009 ✓ |
| P1 + P2 + P3 | ✗ | hold | hold |
| Δ R primary / other / action / scene (guard ≥ −.09) | −.21 / −.17 / +.27 / −.49 | +.02 / +.08 / +.05 / **−.15** ✗ | **−.11** / +.23 / +.13 / **−.22** ✗ |
| val mAP@R | +.029 | +.024 (3/3) | +.029 (3/3) |
| train/deploy codeword agreement | .57 → .91 | .57 → .84 | .57 → .83 |
| plan agreement (student vs teacher) | .45 → .65 | .45 → .67 | .45 → .69 |

Per-seed scene R (arm / base): AA2-015 .79 / .83, .65 / 1.17, .82 / .71; AA2-010 .63 / .83, .66 / 1.17, .78 / .71 — the mean fall is carried mostly by seed 43, whose base scene R (1.17) is the highest of the three. AA2-010's primary-axis fall is carried by seed 44 (.59 / 1.00).

**Reading.** Reading the routing cost from CLIP's attention-only dense tokens and scaling it at CLIP's temperature removes the inversion the router inherited: the caption's object goes to its slot far more often at deployment (+.15 to +.19), without the flattening AA showed, without making the slots more alike, and with retrieval up. What it does not yet deliver is a uniform gain in the codon-level per-axis readings: the object / other-object / action axes rise or hold, the scene axis falls (although background patches now enter the scene slot more often, .31 → .41), and unique codes drop about .05. Not tested: why the scene codes lose specificity when the scene slot reads more background. By rule neither arm is carried forward; adopting AA2 (and at which ε) is a user decision that would accept the scene-axis and unique costs. n = 3, descriptive, no test; the official test was not read. Bundle `RESULT_AA2_CLIP_SCALE_EPS_20261026.md`.

---

## 2026-10-26 [analysis, no training] Why CLIP's last-layer patch tokens point away from the caption's object: the inversion lives in the residual stream (already at layer 6 and growing with depth), where background patches carry the image-level summary; the last layer's attention output alone is grounded, but it is added to that stream

**Status:** 🟡 analysis (user question). `stageRA/clip_layer_decomp.py`, frozen CLIP ViT-B/16 on the 1,000 held-out COCO rows with GT maps (v6c1f order), the last layer split exactly (h_L = h_{L-1} + A_qk + F, reconstruction error 1.5e-5); each part read through the frozen head visual_projection(post_layernorm(·)) against the image's raw caption embeddings. Output `stageRA/out/clip_layer_decomp.json`.

| part | AUC primary / other / background (chance .5) | object-vs-background CLS-likeness AUC (< .5 = background looks more like the whole image) | primary AUC with the CLS direction removed |
|---|---|---|---|
| layer 6 output (residual stream) | .29 / .31 / .39 | .39 | .33 |
| layer 9 output | .22 / .14 / .38 | .32 | .25 |
| layer 10 output | .20 / .13 / .41 | .27 | .23 |
| h_{L-1} = input to the last layer | .18 / .13 / .44 | .29 | .21 |
| A_qk alone (standard attention output) | **.82 / .83 / .72** | .62 | .81 |
| A_qq alone (ClearCLIP dense, the cache's dense half) | **.90 / .92 / .74** | .71 | .88 |
| A_v alone (value only) | .84 / .87 / .67 | .65 | .83 |
| F alone (feed-forward) | .41 / .55 / .57 | .36 | .49 |
| h_{L-1} + A_qk | .27 / .18 / .48 | .33 | .29 |
| h_{L-1} + A_qq | .70 / .66 / .68 | .49 | .70 |
| h_L (the current routing keys) | .26 / .19 / .47 | .33 | .31 |

High-norm patches (> 3× median norm) are 3.6 % of patches, mostly background (13 % on objects vs 29 % of patches), and leaving them out does not change h_L's AUC (.265); the last layer's q-k attention has no strong sink (5.9 % of each patch's attention on the 5 most-attended patch keys, 5.4 % on CLS).

**Reading.** In the residual stream the background patches hold the image-level summary (they are more CLS-like than the object patches at every depth measured), while object patches keep local, part-level content; because a caption describes the image-level object, the background tokens score higher against it than the object's own tokens — the "opposite visualization" of CLIP Surgery (2023). Removing the single CLS direction does not undo it, so the summary is spread over more than one direction. The last layer's attention output, which mixes value vectors of related patches, is grounded on its own (.82–.90); the residual connection adds it to the inverted stream, which dominates (ClearCLIP, ECCV 2024: the residual path is the main noise source of the last layer). The high-norm "register" tokens of Darcet et al. (ICLR 2024) are not the carrier here (few, and removing them changes nothing); the repurposing of background patches as global-information carriers matches their account in spirit. The feed-forward output is weakly inverted too. Descriptive, no test.

---

## 2026-10-25 [6 cells + analysis] Addenda AA / AB (grounded routing, MS-COCO N44): both raise the top-1 grounding (deployed .44 → .62 structural, → .48 loss; caption-routed .50 → .76 / .56) and retrieval (+.029 / +.032), but the plans become near-uniform (slots per patch 2.9 → 3.6 / 3.4), the slots grow alike (cos .74 → .91 / .82), unique −.14 / −.09 and S4 −.15 / −.02 — neither carried forward by rule; cause measured: the frozen CLIP similarities spread 0.4 ε, against 1.7 ε in the trained space

**Status:** 🔴 by the pre-registered rule for both arms (`stageV6/PREREGISTRATION.md` addenda AA / AB, written before the suite, gates and cells). Base = addendum-X V6c1fK64apG0PS N44; AA = + `--routing_space clip_dense`; AB = + `--lambda_ground_distill 0.5` (λ by the pre-set gradient-ratio rule: 2.08× cibhash at λ = 1 → .5). Code (`config.py`, `model_siglip2.py`, `loss_siglip2.py`, `train_siglip2.py`), `tests/test_routing_space.py` 23 pass, mutants `mutants_ab.py` 13/13, suite14 0 new failures, pin amend14 (183 files, unchanged through the post), router-tool snapshot `ra_20261025`. Gates: G1 unchanged X command reproduces `td1_coco_V6c1fK64apG0PS_N44_s42` on 21 train columns × 2 epochs; G2a AA smoke eval e004 .5965; G2b AB smoke eval e004 .6099, ground loss .002 → .008 over epochs 0–4. Cells 01:16 KST, post 02:34 (gstrat 54/54, decoding 6/6, router readings 27/27). Disk 13 GB free after the post (best copies of the 9 runs pruned, list `pruned_best_checkpoints_20261025.txt`).

| N44, seed means (base → arm) | AA structural | AB loss |
|---|---|---|
| mechanism: deployed top-1 of the plan (primary → 1, other → 2) | .44 → **.62** ✓ (+.19, 3/3) | .44 → .48 ✓ (+.05, 3/3) |
| caption-routed top-1 | .50 → .76 | .50 → .56 |
| slots per patch at deployment | 2.89 → 3.59 | 2.89 → 3.42 |
| deployed slot-token cosine (guard ≤ +.05) | .74 → .91 ✗ | .74 → .82 ✗ |
| unique (guard ≥ −.05) | −.144 ✗ | −.085 ✗ |
| codon S4 (claim ≥ 0) | −.147 ✗ | −.017 ✗ |
| P1 + P2 + P3 | P3 fails s42 ✗ | hold |
| Δ R primary / other / action / scene (guard ≥ −.09) | −.21 / −.17 / +.27 / −.49 ✗ | −.14 / +.05 / +.25 / −.23 ✗ |
| val mAP@R | +.029 (3/3) | +.032 (3/3) |
| train/deploy codeword agreement | .57 → .91 | .57 → .73 |
| deployed entry primary → 1 / other → 2 / bg → 4 | ±.01 | −.04 / −.01 / −.01 |

Reducer defect found and fixed after the post, before reading any verdict: `summarize_ab.py` looked up the router files without the `_N44` suffix that `router_ab.sh` writes, so the first summary showed the router readings as missing (its `complete` item read False); the base-vs-base replay had copied fixture files under the same wrong name. Fixed to the arm label; the rule is unchanged; both verdicts are the same before and after the fix.

**Why the plans went flat (measured, `stageRA/eps_sweep.py`, base finals, 1,000 GT rows, 3 seeds identical to ±.01).** The router's cost scale ε = .1 was set for the adapted space, where the anchor–patch similarity spreads 1.70–1.76 ε over the patches; in the frozen CLIP space it spreads only .32 ε (CLIP's own temperature is ≈ .01), so the plan is near-uniform although its order is right. The trained router module run on the frozen dense keys and raw captions:

| ε (frozen space; trained = the base's own operating point) | spread / ε | slots per patch | slot-token cosine of the base's pooled values | top-1 primary / other / background |
|---|---|---|---|---|
| trained (adapted, .1) | 1.70–1.76 | 1.96–2.02 | .53–.55 | .44–.50 / .49–.55 / .29–.30 |
| .1 (= AA) | .32 | 3.60 | .89 | .71 / .80 / .47 |
| .03 | 1.05 | 2.52 | .68 | .70 / .81 / .41 |
| .02 | 1.58 | 2.17 | .63 | .69 / .81 / .39 |
| .015 | 2.10 | 1.95 | .60 | .69 / .81 / .38 |
| .01 | 3.15 | 1.68 | .56–.58 | .68 / .81 / .37 |

The ε = .1 row reproduces what the AA cells produced (3.59 slots per patch, slot cosine .91). At ε ≈ .015 the frozen plan is as sharp as the trained one and keeps the higher top-1 (.69 / .81). Reading: grounding the order is not enough; the cost scale must match the space. The retrieval gain of both arms comes with flatter, more alike slots (each slot pools more of the image). AB's target was computed at the same soft ε, which explains its smaller version of the same pattern. Descriptive, n = 3, no test; the official test was not read.

---

## 2026-10-25 [analysis, no training] Step 0 for grounded routing: the frozen dense CLIP space also grounds the scene caption (background → slot 4: AUC .72, top-1 .47 vs the trained router's .57 / .30); with the older Stage-S1 captions the same space grounds the other-object and scene axes much less (.77 / .40), so part of the headroom comes from the v6 captions; the "training wore the dense grounding down" check is impossible (the S1d final weights are gone)

**Status:** 🟡 analysis before addenda AA / AB. `stageRA/top1_diag.py` (snapshot `ra_20261022`, background = 1 − all instances added as the slot-4 target), COCO N44, seeds 42–44, 1,000 held-out GT rows; outputs `stageRA/out_step0/`.

| space (seed mean) | primary → s1: AUC / top-1 | other → s2: AUC / top-1 | background → s4: AUC / top-1 |
|---|---|---|---|
| v6 base, frozen residual vs raw captions | .26 / .18 | .19 / .13 | .49 / .27 |
| v6 base, frozen dense vs raw captions (top-1 of the trained router's Sinkhorn) | .90 / .71 | .92 / .80 | .72 / .47 |
| v6 base, trained router, caption routing | .68 / .47 | .74 / .52 | .57 / .30 |
| v6 base, trained router, deployment | .64 / .54 | .60 / .33 | .55 / .33 |
| S1b (Stage-S1 base, older captions), frozen dense | .88 / .62 | .77 / .55 | .40 / .33 |
| S1b, trained router, caption routing / deployment | .62 / .37 ; .48 / .28 | .57 / .34 ; .46 / .24 | .53 / .25 ; .46 / .26 |

The Stage-S1 dense-key run (S1d) cannot be re-measured: its run directories keep only args, logs and runtime files (no final or epoch weights). The action axis has no ground truth. Descriptive, no test.

---

## 2026-10-23 [analysis, no training] Why only half of a named object's patches pick the named slot first: the routing keys (CLIP last-layer residual patch tokens) point AWAY from the caption's object in CLIP's own space (AUC .26), the trained adapters recover it only partly (.68), while the ClearCLIP-style dense half of the same cache is grounded out of the box (AUC .90; with the trained router's own Sinkhorn: top-1 .71 / .80 vs the trained router's .47 / .52)

**Status:** 🟡 analysis (user question: what actually limits the top-1 accuracy, and how to fix it). Tool `stageRA/top1_diag.py` (frozen snapshot `ra_20261022`; frozen CLIP head = `visual_projection(post_layernorm(·))` from `stageS0/dense_clip.py`), COCO V6c1fK64apG0PS N44 and the D3 arm, seeds 42–44, 1,000 held-out rows with GT maps (primary → slot 1, other object → slot 2; target patches coverage ≥ .5, non-target 0). Mean ± SD over seeds.

| similarity space | anchor–anchor cos | primary: AUC within image / top-1 by similarity / top-1 of the plan | other object: AUC / top-1 sim / top-1 plan |
|---|---|---|---|
| frozen residual tokens (the current routing keys, in CLIP space) vs raw caption embeddings | .70 | **.26** / .18 / — | **.19** / .13 / — |
| same, mean patch removed | .70 | .23 / .15 / — | .20 / .07 / — |
| frozen dense tokens (same cache) vs raw caption embeddings | .70 | **.90** / .60 / **.71** (trained router's Sinkhorn + mask) | **.92** / .69 / **.80** |
| same, mean patch removed | .70 | .87 / .74 / — | .90 / .80 / — |
| trained router, caption routing (adapted keys and anchors) | .12 | .68 ± .02 / .50 ± .03 / .47 ± .03 | .74 ± .02 / .53 ± .05 / .52 ± .03 |
| trained router, deployment (student anchors) | .71 ± .03 | .64 / .54 / .54 | .60 / .36 / .33 |
| D3 arm, deployment | .56 ± .03 | .70 / .53 / .53 | .61 / .38 / .35 |

Student anchors sit close to the image's mean patch (cos .53 vs .28 for the caption anchors). When the named slot loses, the winner is spread over the other three slots (no single competitor).

**Reading (cause chain).** (1) Features: CLIP's final-layer patch tokens carry the image's global content and, measured against the caption, highlight everything except the named object — the "opposite visualization" reported by CLIP Surgery (2023) and attributed by ClearCLIP/SCLIP (2024) to the last block's residual and FFN paths; the dense (attention-only) tokens of the same layer do not have it. (2) Learning: nothing trains the router toward grounding directly (grounding-directed gradient r ≈ .04–.06, router analysis), and the code-level text losses can be met through the global content every token carries, so the adapters recover only part of the grounding (.26 → .68). (3) The Sinkhorn balancing is not the limit: it costs .03 in the adapted space and adds .11 in the dense space. (4) At deployment the student's anchors collapse toward the image mean (anchor–anchor .71), which is why the other-object slot fails there (.33); D3 makes the student sharper but does not raise its top-1. Earlier Stage S1 (2026-10-09) passed the dense keys through the trainable visual adapter and compared them with adapted anchors (old captions, axis-centred anchors); this analysis suggests the training then wore down a grounding the frozen dense space already has — untested, the S1 checkpoints were not re-measured here.

---

## 2026-10-23 [6 cells] Addendum Z-C (D3 confirmation on MS-COCO): mechanism, claim and four of five guards pass by wide margins (deployed slots per patch −.46, S4 +.07, mAP@R +.009, unique +.03, slot cosine −.11), but the action axis R falls −.13 (guard −.09) — pre-registered verdict NOT CONFIRMED

**Status:** 🟡 not confirmed by the pre-registered rule (`stageV6/PREREGISTRATION.md` addendum Z-C, written after addendum Z and before any COCO D3 cell; mechanism = deployed slots per patch). Arm V6c1fK64apG0PSS = addendum-X base V6c1fK64apG0PS + `--plan_distill_select kl_lowest --plan_distill_keep 0.5`; N44 and N39, seeds 42–44. Source pin amend13 held through the chain and the post. Gates: G1c unchanged X command reproduces `td1_coco_V6c1fK64apG0PS_N44_s42` on 21 train columns × 2 epochs; G2c arm smoke eval e004 .5991, kept fraction .4978 every epoch. Cells 16:50–~18:0x KST, post 18:26 (gstrat 102/102, decoding 6/6, router readings 12/12 + 12/12).

| pooled over both lengths (6 seed pairs) | Δ arm − base | rule |
|---|---|---|
| mechanism: deployed slots per patch (router_probe D) | **−.455** (2.85–2.97 → 2.42–2.54, 6/6) | ✓ |
| claim: deployed codon S4 | **+.069** (6/6 higher) | ✓ |
| P1 + P2 + P3, both lengths | hold (P2 Δ vs OFF .74–.85) | ✓ |
| guard: val mAP@R | +.0091 (6/6 higher) | ✓ |
| guard: unique | +.029 (6/6) | ✓ |
| guard: deployed slot-token cosine | −.107 (6/6) | ✓ |
| guard: Δ R primary / other / action / scene (≥ −.09) | +.166 / +.186 / **−.134** / +.056 | ✗ (action) |
| reported: train/deploy codeword agreement | −.007 | — |
| reported: slot overlap HI | −.134 | — |
| reported: deployed entry primary → s1 / other → s2 | +.026 / +.020 | — |

Action-axis R per seed (arm / base): N44 −.14 / +.10, −.25 / −.13, +.15 / +.39; N39 +.12 / +.21, +.19 / +.40, −.15 / −.24 (lower on 5 of 6; the base's action R is itself small and noisy, mean ≈ +.12).

Follow-up reads (no training; `stageRA/d3_drop_by_slot.py`, `out/zc_gr_*`, `out/zc_rp_*`): the half of the patches that the selection leaves out is spread evenly over the teacher's slots (COCO base: kept share by teacher top slot .54 / .44 / .50 / .52; NUS .47 / .53 / .46 / .53; Flickr .55 / .46 / .49 / .49), so the action loss is not the selection discarding the action slot's patches. The arm narrows every deployed slot (per-slot weight spread .62–.76 → .51–.61) and takes slightly fewer primary patches into the action slot (−.008); a reading consistent with these numbers, not tested: a noun-free action phrase has no region of its own, and the softer base student let the action slot pool broad context that tracked the action word, which a sharper slot no longer does.

**Reading.** On a dataset not used to design D3 the student again routes more sharply and every object/scene reading improves together with retrieval, but the change trades the action axis on MS-COCO. By rule, D3 stays out of the recipe; adopting it would need a user decision that accepts the action-axis cost (NUS −.01 / Flickr +.03 in addendum Z, COCO −.13 here). Bundle `RESULT_ZC_D3_COCO_20261023.md`. n = 3, descriptive, no test; the official test was not read.

---

## 2026-10-23 [analysis, no training] Inference-time what-if for the two routing knobs (COCO s42 N44): relaxing the slot marginal (λ_b 1 → .3 → .1) leaves the slot masses and the grounding essentially unchanged; a sharper top-p window raises the deployed precision a little (primary entry .42 → .47–.48) without changing which slot each target patch prefers

**Status:** 🟡 analysis (user question: would slot-marginal relaxation or top-p adjustment fix the weak selection?). `stageRA/router_grounding.py --set KEY=VALUE` (overrides applied before the model is built; trained weights unchanged), CPU, 1,000 held-out COCO rows, V6c1fK64apG0PS N44 s42; outputs `stageRA/out_whatif/`. Areas: primary .20, other .13, background .54.

| variant (inference only) | T entry primary→s1 / other→s2 / bg→s4 | T input share s1 / s2 | D entry primary→s1 / other→s2 / bg→s4 | D input share s1 / s2 | target patches whose top slot is right, D (s1 / s2) | slot mass shares D |
|---|---|---|---|---|---|---|
| base (λ_b 1, top-p .6/.95) | .42 / .52 / .29 | .30 / .25 | .42 / .33 / .30 | .31 / .17 | .52 / .32 | .25 .26 .24 .26 |
| top-p .3/.7 | .43 / .53 / .29 | .31 / .26 | .47 / .34 / .33 | .33 / .19 | .52 / .32 | .25 .24 .23 .27 |
| top-p .2/.6 | .43 / .53 / .29 | .31 / .26 | .48 / .33 / .34 | .33 / .20 | .52 / .32 | .26 .23 .24 .27 |
| λ_b .3 | .43 / .52 / .29 | .30 / .24 | .42 / .34 / .31 | .31 / .17 | .52 / .34 | .25 .26 .22 .27 |
| λ_b .1 | .44 / .53 / .29 | .30 / .24 | .42 / .35 / .32 | .31 / .17 | .52 / .36 | .25 .27 .19 .29 |
| λ_b .3 + top-p .3/.7 | .44 / .54 / .30 | .31 / .25 | .47 / .35 / .34 | .33 / .19 | .52 / .34 | .26 .25 .21 .28 |

**Reading.** (1) The slot marginal is not the binding limit of the current plan: at ε = .1, λ_b = .1 still gives τ_b = .5, and with the flat anchor–patch cost the freed mass moves from the action slot to slots 1/4, not away from the small-object slot; grounding moves ≤ .02. (2) The top-p mask can only drop a patch's minor slots — it never changes a patch's top slot — so it trims non-target mass at deployment (where the student keeps ~3 slots per patch) and does nothing at training, where the caption plan is already sharper. (3) The limit is the plan's preference itself: only about half of the target patches (.44–.56 T, .32–.52 D) have the named slot as their top slot. Training with either knob could adapt anchors and keys, which an inference what-if cannot show. Prior training records: λ_b was only ever raised (1 → 5/20: mAP −.017 to −.032, 2026-08); top-p .20/.60 helped Flickr codebook health and retrieval but not MS-COCO, and the role metric was flat across seven windows (2026-09-21, Gumbel-ON exploratory runs); no slot starvation on the three multi-label datasets at any window; NUS already trains at .4/.8 and has the lowest slot overlap (.14).

---

## 2026-10-23 [analysis, no training] Router grounding: under caption routing the OT plan does take the patches the slot's caption names — target patches enter the right slot with probability .44–.48 (chance .25), the choice follows the caption when captions are swapped or exchanged — but each slot's input is still mostly other patches (target share .24–.32)

**Status:** 🟡 analysis (user question: does the OT plan select the patches the caption describes, so that they enter that slot with high probability?). Tool `stageRA/router_grounding.py` (frozen snapshot `ra_20261022`), summary `stageRA/SUMMARY_GROUNDING.md`, reducer `summarize_grounding.py`. COCO V6c1fK64apG0PS N44 + text-OFF N44 (GT maps from `build_coco_targets.py`: primary = categories named in the slot-1 caption, other = slot-2 caption, background = 1 − all instances), NUS/Flickr V6fK64apG0PS N9 (caption dependence only); 1,000 held-out rows, seeds 42–44, mean (SD ≤ .04). Modes: T own captions; TS another image's captions (COCO: disjoint primary categories); TX slot-1 and slot-2 captions exchanged within the image; D deployment; OFF.

| COCO (T = training routing) | primary → slot 1 | other object → slot 2 | background → slot 4 |
|---|---|---|---|
| probability target mass enters the slot (chance ≈ .25) | **.44** | **.48** | .30 |
| target patches whose largest share goes to the slot | .47 | .53 | .31 |
| slot's heaviest patch on the target (chance) | .52 (.20) | .40 (.13) | .68 (.53) |
| share of the slot's input from the target (area; ceiling min(1, area / slot share)) | .32 (.20; .77) | .24 (.13; .52) | .63 (.54; 1.0) |
| images with input share above area | .78 | .77 | .71 |
| TS: another image's captions — entry | .24 | .25 | .24 |
| TX: captions exchanged — entry into slot 1 / slot 2 | primary .18 / **.42** | other **.47** / .16 | .31 |
| D (deployed student) — entry | .44 | .33 | .31 |
| OFF — entry | .25 | .25 | .25 |

Caption dependence of the weight maps (histogram intersection with T; 1 = unchanged): TS .39–.41 (COCO), .28–.36 (NUS), .45–.48 (Flickr); TX changes slots 1–2 (.36–.48) and leaves 3–4 near T (.73–.80); after TX, slot 1 reads where slot 2 read under T more than where it read itself on COCO (.51 vs .42) and Flickr (.54 vs .47), not on NUS (.37 vs .41).

**Reading.** The router works as designed in direction: the plan follows the caption content (other captions → chance; exchanged captions → exchanged regions), and the named object's patches go to the named slot about 1.8–1.9× as often as chance. It is not a high-probability selection: about half of the target patches go mainly elsewhere, and 68–76 % of slot 1–2's input comes from outside the object. Part of the ceiling is structural — the (λ = 1) marginal keeps every slot near 25 % of the image's mass, so a small object (other object, area .13) can supply at most about half of its slot's input. The scene slot is the weakest (.30 vs .25). At deployment the student keeps slot 1 (.44) and loses half of slot 2's lift (.48 → .33), as in the router analysis.

---

## 2026-10-22 [12 cells] Addendum Z (D3, selective plan distillation): the student routes more sharply at deployment and every claim/guard item moves the right way (S4 +.02/+.03, deployed slot cosine −.07, unique +.02/+.03, mAP@R ±.003), but the pre-registered mechanism endpoint (train/deploy codeword agreement) falls −.01/−.02 — verdict by rule KEEP the v6 recipe

**Status:** 🟡 negative by the pre-registered rule (prereg `stageV6/PREREGISTRATION.md` addendum Z, rule copied from addendum Y). Base = adopted v6 recipe V6fK64apG0PS (addendum W runs); arm V6fK64apG0PSS = base + `--plan_distill_select kl_lowest --plan_distill_keep 0.5` (per caption row the plan KL averages only over the half of the patches with the smallest detached teacher–student KL; C2KD-style selection). NUS N9/N14, Flickr N4/N9, seeds 42–44. Code: `config.py`, `loss_siglip2.py` (selection + `plan_distill_kept_frac`), `train_siglip2.py` (validator + log column); `tests/test_plan_distill_select.py` 17 pass; `mutants_z.py` 11/11 (the first run's Z6 survivor showed a fixture with no invalid entries — fixture extended, marker from the observed failure); suite13 0 new failures; pin amend13 (182 files, unchanged through both posts). Gates: G1 unchanged base command reproduces `td1_nus_V6fK64apG0PS_N9_s42` on 21 train columns × 2 epochs; G2 arm smoke eval e004 .7131, kept fraction .4978 every epoch (= .5 × 9,408 / 9,450: the trainer divides batch sums by the dataset size while the last partial batch is dropped — same factor on every train column).

| pooled over both lengths (mean Δ arm − base, 6 seed pairs) | NUS | Flickr | seeds in favour |
|---|---|---|---|
| mechanism: train/deploy codeword agreement (d4d6) | −.013 ✗ | −.020 ✗ | 0/12 |
| claim: deployed codon S4 | +.019 ✓ | +.027 ✓ | 10/12 |
| P1 + P2 + P3, both lengths | hold ✓ | hold ✓ | 12/12 |
| guard: val mAP@R | +.003 ✓ | +.002 ✓ | — |
| guard: unique | +.015 ✓ | +.033 ✓ | 12/12 |
| guard: deployed slot-token cosine | −.067 ✓ | −.063 ✓ | 12/12 lower |
| guard: Δ R primary / condition / action / scene | +.06 / −.03 / −.01 / +.05 ✓ | +.02 / −.02 / +.03 / +.07 ✓ | — |
| reported: plan agreement (all patches, last epoch) | −.010 to −.020 | −.006 to −.015 | — |

Router readings at deployment (`stageRA/router_probe.py`, N9 finals, 1,000 held-out rows; base → arm, seed mean, every seed the same sign): slots per patch NUS 1.96 → **1.64**, Flickr 3.11 → **2.67** (caption routing 1.53 / 2.33); one-slot patches .24 → .44 / .03 → .11; slot overlap .26 → .17 / .58 → .45; slot-token cosine .69 → .63 / .86 → .79; centroid distance 2.29 → 2.62 / 1.38 → 1.79. Caption routing (T) identical to the base on every reading.

**Why T is identical:** the state dicts of arm and base differ only in the five `free_router.*` tensors (1,250 of 1,255 tensors bit-identical, NUS and Flickr s42): plan and anchor distillation reach only the student, and the student routes no training forward. D3 is therefore a pure student change; every deployment difference above comes from the student's sharper plans.

**Reading.** D3 did what the router analysis asked for — the student no longer hedges (fewer slots per patch, closer to caption routing), and the deployed slots are more distinct, more unique and slightly more slot-specific — but it did not raise the student's agreement with the teacher's argmax, so the borrowed mechanism endpoint (codeword agreement with the caption-routed codes) falls slightly. By the pre-registered rule the v6 recipe stays. The flag remains in the tree (default `all` = unchanged path). A confirmation would need its own pre-registration with endpoints fixed before the cells (e.g. MS-COCO, not used here). n = 3, descriptive, no test; the official test was not read. Bundle `RESULT_Z_D3_20261022.md`.

---

## 2026-10-22 [analysis, no training] Router analysis: the OT does not keep only a few "primary" patches — every patch carries equal mass and caption routing splits the image into distinct, grounded regions; the blur appears at deployment, where the student router sends each patch to ~3 of 4 slots

**Status:** 🟡 analysis (user question: does the dominant per-slot instance term `cibhash` pull every slot toward the primary so that the OT routes only similar patches?). Tools `result/analysis/textdiag_2026-10/stageRA/` (`router_probe.py`, `router_grad.py`, `build_coco_targets.py`, `summarize_ra.py`, `make_fig.py`), run on a frozen source snapshot `/home/yschoi/gdna_textdiag_snap/ra_20261022` (sha256 list next to it; identical to the tree at that time). Final checkpoints of the adopted v6 recipe (NUS/Flickr V6fK64apG0PS N9, COCO V6c1fK64apG0PS N44) + matched text-OFF; 1,000 held-out rows per run; seeds 42–44; e004 checkpoints as well. Full tables `stageRA/SUMMARY_RA.md`, figure `stageRA/fig_coco_s42.png`. Descriptive, no test.

Modes: T = caption-anchor routing (what every loss saw in training), D = deployment (student router; OFF = codebook mean), C = same checkpoint with the student removed. The recipe uses **unbalanced** Sinkhorn (λa = λb = 1) + the confidence-adaptive top-p mask, so a subset of patches *could* take most of the mass.

| reading (seed mean) | NUS T / D / OFF | Flickr T / D / OFF | COCO T / D / OFF |
|---|---|---|---|
| patch-mass spread exp(H)/196 (1 = all equal) | .994 / .995 / 1.000 | .997 / .992 / 1.000 | .992 / .991 / 1.000 |
| slots per patch after the mask (of 4) | 1.53 / 1.96 / 2.45 | 2.33 / 3.11 / 3.05 | 2.00 / 2.89 / 3.09 |
| slot overlap, histogram intersection | .14 / .26 / .40 | .33 / .58 / .53 | .24 / .50 / .55 |
| slot-token cosine | .58 / .69 / .96 | .73 / .86 / .95 | .54 / .74 / .94 |
| same patches split by k-means / at random | .23 / .96 | .18 / .96 | .15 / .93 |
| patch homogeneity raw CLIP → adapted (untrained adapter) | .63 → .45 (.58) | .63 → .51 (.58) | .62 → .32 (.57) |

COCO GT maps (mass ratio, chance 1; 821 / 292 rows): primary object — T slot 1 **1.86**, slot 4 .57; D slot 1 **1.82**, slot 4 .54; OFF ≈ 1 everywhere; C slot 1 .85. Other object — T slot 2 **2.18**, D slot 2 **1.33**, OFF 1.00. All patches together on the primary: 1.00–1.04 in every mode.

Gradients (training forward, 10 × 64 held-out rows, sum-check error 0): `cibhash_ntxent` has the largest share on the plan (.46–.52) and on the adapted patches (.49–.58); its desired mass maps are more shared across slots (common fraction .34–.42 final, .39–.50 at e004; ≈ .25 = unrelated) than the summed text terms (.14–.15 = pushed apart); cos(cibhash, text) ≈ 0. On COCO the shared cibhash direction does **not** point at the primary object (r with the primary map −.005…+.019 for all slots); the text terms pull slot 1 toward the primary (r +.06 text_hash, +.04 text_code_kl) and slot 2 toward the other object (+.05 / +.03); Wasserstein does the same (+.12 / +.13).

**Reading.**
1. The hypothesis "only a few similar (primary) patches pass the OT" does not hold: patch mass is near uniform in every mode, and the total mass on the primary object is at chance.
2. Under caption routing the slots read different, grounded regions (overlap .14–.33; COCO slot 1 primary 1.9×, slot 2 other object 2.2×, slot 4 background), and similar patches go to the same slot (within .65 vs across .38 on NUS).
3. `cibhash` does push the slots toward common content (the part of the hypothesis that holds), but not toward the GT primary, and training makes patches *less* alike (homogeneity .63 → .32–.51), not more. The features allow far more separation (k-means split .15–.23) than any routing uses.
4. The ambiguity is a deployment property: the student's plans are soft, the top-p mask then keeps ~3 slots per patch (vs 1.5–2.3), overlap doubles, slot tokens become more alike (+.11 to +.20). The student keeps slot 1 on the primary (1.82×) and slot 4 off the objects, but loses slot 2's other object (2.18× → 1.33×). Which pairs merge most differs by dataset (COCO other object ↔ scene .61, Flickr primary ↔ action .75, NUS primary ↔ action/scene .36–.38).
5. At epoch 4 every routing is still overlapped (Flickr T overlap .90, COCO .93; ε not yet annealed); the split forms late.
6. Consequence for the next step: the gap to close is student sharpness on the caption-specific slots. This is what D3 (selective plan distillation, addendum Z) targets — the full-patch KL lets the student hedge over teacher assignments it cannot predict from the image.

---

## 2026-10-22 [12 cells] Addendum Y (D1 + D2): student-routed scheduled sampling closes the train/deploy codeword gap (+.17–.22) but by making the TRAINING slot tokens collapse (slot cosine .58 → .92 on NUS); codon S4 falls, unique −.05…−.14 — pre-registered verdict KEEP the v6 recipe

**Status:** 🔴 negative (rule outcome KEEP). Pre-registration addendum Y (before the code was tested and before any cell). Change on the adopted recipe:
`--anchor_ss_source free_router --anchor_ss_p_start 0 --anchor_ss_p_end 0.5` — on a Bernoulli(p) subset of training rows the router is fed the student's
anchors (detached), all downstream modules and losses run on that forward, the EMA codebook update sees those tokens (D2), plan distillation is computed on
caption-routed rows only, anchor distillation keeps its caption target. Code (uncommitted): `config.py`, `model_siglip2.py` (swap in the student block,
`student_routed_mask`, plan-agree NaN on student rows), `loss_siglip2.py` (plan distillation excludes student rows; `student_routed_frac`), `train_siglip2.py`
(validator, log columns); `tests/test_student_ss.py` 15 pass; sandboxed mutants `mutants_d.py` 8 / 9 (D4 "swap also in eval" unreachable by design:
caption routing requires training mode); suite12 1,741 passed, the 38 known failures, 0 new; pin amend12. Gates: G1 the unchanged W command reproduces
`td1_nus_V6fK64apG0PS_N9_s42` (21 / 21 train columns, epochs 0–1); G2 arm smoke (eval .7071 at e004; p by epoch 0 / .055 / .111 / .166 / .221, realised
student-routed fraction 0 / .059 / .113 / .159 / .221). Cells 17:24–17:5x KST, 12 / 12 rc 0; `post_vy.sh` (trainer digests unchanged since amend12) →
`SUMMARY_Y_NUS.md`, `SUMMARY_Y_FLICKR25K.md`, `summary_y_verdict.json` (summarizer replayed first on the base runs: zero deltas, verdict KEEP). n = 3, no test.

| rule item (both lengths pooled) | NUS (T .15) | Flickr (T .10) |
|---|---|---|
| mechanism: Δ train/deploy codeword agreement (d4d6, 4 slots) | **+.224** (.63–.66 → .85–.87) | **+.166** (.65–.69 → .82–.85) |
| claim: Δ codon S4 | −.228 | −.083 |
| claim: P1 + P2 + P3 3/3 at both lengths | fails (N14 P2 s44 +.087 < .15) | holds |
| guard Δ val mAP@R (≥ −.008) | +.013 | +.005 |
| guard Δ unique (≥ −.05) | **−.136** | **−.052** |
| guard Δ deployed slot cosine (≤ +.05) | **+.231** | **+.052** |
| guard Δ R per axis (≥ −T/2) primary / condition / action / scene | −.31 / −.14 / −.24 / −.23 | −.01 / −.06 / −.13 / −.13 |
| verdict | fail | fail → **KEEP** |

**How the gap closed.** Slot-token cosine train → deploy: base NUS .56–.59 → .67–.71, arm .92 → .92; base Flickr .72–.77 → .84–.89, arm .90–.91 → .92–.93. The
student's plan agreement with the teacher did not improve (NUS .50–.53 in both; Flickr .45–.48 vs .41–.45). So the codes now agree between training and
deployment because the training-time slot tokens became as alike as the deployment ones — every slot carries the whole image regardless of routing — not
because the deployment path became more like the caption-routed one. Retrieval rises a little (as with PD2: whole-image slots help instance retrieval) while
slot specificity and code diversity fall (the PD2 failure mode, here at p ≤ .5 and with the anchor term on).

**Reading.** Adapting the downstream modules (visual adapter, codon heads, EMA codebooks) to the student's routing is the wrong side of the gap: the
cheapest way for them to serve both routings is to ignore routing; the mixed view pairs (caption-routed vs student-routed view of one image) reward exactly
that. In Learning by Cheating stage 2 and DAgger only the LEARNER is updated on its own states. The next candidate therefore keeps the downstream modules
caption-trained and improves the student itself (task-level gradient into the student on its own routing, and/or selective plan distillation, D3).

---

## 2026-10-22 [9 cells] Addendum X: MS-COCO with the chosen C1 slot 2 on the filled cache — P1–P5 pass at both lengths (N44, N39), the permutation control follows

**Status:** ✅ result. Pre-registration addendum X (before any cell). The one C1 row lost to a dropped brace repaired (method A); cache
`mscoco_clip_tokens_s1_v6c1f` (has_text 10,000 / 10,000, PC1–PC6 pass), per-slot whitening (pooled check). Gates: COCO text-OFF smoke on v6c1f =
`td1_coco_S2cK64G0OFF_N44_s42` (17 / 17 train columns, epochs 0–1) → OFF N44 reused (N39 read against its e039); C1 5-epoch ON smoke (eval .5988 at e004,
per-slot flags). Cells 14:46–15:3x KST (adopted recipe; V6c1fK64apG0PS N44 / N39, permutation V6c1fK64apG0PSP N44; seeds 42–44), 9 / 9 rc 0. Scoring
`post_c1f.sh coco` (gstrat 129, matrices 39, decoding 12 / 12, label nMI; trainer digests unchanged since amend11) → `SUMMARY_C1F_COCO.md` (summarizer replayed
first on the addendum-V C1 runs: reproduced their readings; one guard added for an empty arm). n = 3, no test.

| COCO C1 (T .18) | P1 | P2 Δ S_obj vs OFF | P3 R(slot 2) text / OFF | P4 slot-2 nMI (80 categories) text / OFF | P5 | mean R primary / slot 2 / action / scene | val mAP@R (OFF) | max off-diagonal |
|---|---|---|---|---|---|---|---|---|
| N44 | 3/3 | +.49 / +.66 / +.58 | +.46 / +.48 / +.12 vs +.11 / −.01 / −.11 | .225 / .216 / .227 vs .178 / .187 / .174 | primary FOLLOWS (R[slot 4, primary] +.84 / +1.00 / +.90), slot 2 moves | +.84 / +.36 / +.12 / +.90 | .603 / .604 / .614 (.52) | +.25 |
| N39 | 3/3 | +.71 / +.60 / +.74 | +.71 / +.43 / +.34 vs −.11 / −.10 / +.05 | .227 / .225 / .218 vs .185 / .172 / .175 | — | +.90 / +.49 / +.12 / +.85 | .628 / .620 / .607 (.52) | +.17 |

Against the unfilled addendum-V C1 runs (N44, same seeds; one caption row differs): slot-2 R +.36 vs +.70 and val mAP@R .607 vs .608 — the slot-2 R moves by as
much as the seed spread (s44 +.12 here, +.36 there), as on NUS / Flickr in W. Unique codes .49–.50, slot cosine .74–.75 (OFF .94).

**Reading.** On COCO the v6 axes with the C1 slot 2 meet every pre-registered reading at both lengths, including the label reading P4 over all 80 categories and
the permutation control; the action axis is the weakest (mean R +.12, positive but small). With W this completes the v6 line on all three datasets (official
test not read, decision (b)).

---

## 2026-10-22 [fill + 18 cells] Addendum W: no empty caption rows (cause: a dropped closing brace and empty fields), NUS-WIDE / Flickr25K rerun on the filled caches with the adopted recipe — NUS passes P1–P5 at both lengths, Flickr P1–P3 + P5 (P4 sunset fails as before)

**Status:** ✅ result. User order: find why rows had no captions, leave none empty, then NUS / Flickr first. Pre-registration addendum W (before any cell).
**Cause:** (1) the VLM wrote all four fields but dropped the final `}` — json.loads failed on the first attempt and on the sampled retry alike (NUS 8 / 8
failing rows, Flickr 2 / 3, COCO C1 1 / 1); (2) an empty / "none" field (Flickr 1: a textureless teal image; COCO C2 45 `C_used_object`). **Fill**
(`tools/qwen3_axes_v6_fill.py`, inputs untouched): A brace repair of the stored raw output; B up to 6 sampled retries with the same prompt; C the same
prompt plus one sentence naming the field. NUS 8 × A; Flickr 2 × A + 1 × C (im4953 → "plain backdrop / dim light / still / plain backdrop", checked by eye).
The generator's parser now applies the same brace repair (`close_braces`). Caches `nuswide_clip_tokens_s1_v6f` (has_text 10,500 / 10,500),
`flickr25k_clip_tokens_s1_v6f` (6,500 / 6,500), PC1–PC6 pass, per-slot whitening (pooled check). Gates: text-OFF smokes on both v6f caches = the matched OFF
runs (17 / 17 train columns, epochs 0–1) → reused; NUS 5-epoch ON smoke (eval .7113 at e004, per-slot flags). Cells 13:26–13:5x KST: V6fK64apG0PS NUS N9 /
N14, Flickr N4 / N9 + permutation V6fK64apG0PSP NUS N9 / Flickr N4, seeds 42–44, 18 / 18 rc 0. Scoring `post_vf.sh` (gstrat 45 / 45 and 27 / 27, permuted
matrices 6 / 6 and 3 / 3, decoding 12 / 12 each; trainer digests unchanged since amend11) → `SUMMARY_V6F_NUS.md`, `SUMMARY_V6F_FLICKR25K.md` (summarizer
replayed first on the addendum-U runs: reproduced their readings). n = 3, no test.

| dataset, length (T) | P1 | P2 Δ S_obj vs OFF | P3 R(condition) text / OFF | P4 | P5 | mean R primary / condition / action / scene | val mAP@R (vs OFF) | max off-diagonal |
|---|---|---|---|---|---|---|---|---|
| NUS N9 (.15) | 3/3 | +.63 / +1.04 / +.51 | +.78 / +.01 | pass | primary FOLLOWS, condition moves | +.72 / +.78 / +.75 / +.64 | .702 (+.04–.05) | +.015 |
| NUS N14 | 3/3 | +.84 / +.59 / +.46 | +.65 / −.05 | pass | — | +.71 / +.65 / +.47 / +.74 | .690 (+.05–.06) | +.071 |
| Flickr N4 (.10) | 3/3 | +.53 / +.80 / +.62 | +.21 / +.01 | fail (sunset, night 2/3) | primary FOLLOWS, condition moves | +.58 / +.21 / +.47 / +.47 | .755 (+.02–.03) | +.342 |
| Flickr N9 | 3/3 | +1.04 / +.60 / +.94 | +.31 / −.04 | fail (sunset 1/3) | — | +.74 / +.31 / +.42 / +.53 | .748 (+.04–.05) | +.378 |

Decoding own-slot advantage text / OFF: NUS +.06–.11 / ≈ 0 on all four axes (3/3 text > OFF everywhere); Flickr +.03–.09 / ≈ 0 (action and scene 2/3 at N4,
otherwise 3/3). Slot-2 label nMI text / OFF: NUS sky .350 / .222, clouds .313 / .215, sunset .417 / .201 (N9); Flickr sky .569 / .360, clouds .454 / .332,
sunset .234 / .233, night .171 / .094 (N9). Against the unfilled addendum-U runs (same recipe and seeds; 8 / 3 caption rows and the whitening fit differ):
val mAP@R −.001 / −.005 (NUS N9 / N14), +.008 / −.004 (Flickr N4 / N9); mean R moved by up to ±.38 per axis (NUS N9 action +.75 vs +.37, Flickr N4 primary
+.58 vs +.74) — the size of the seed-to-seed spread already seen (NUS N9 primary +.37…+1.24 across seeds in U), i.e. the trajectories react strongly to tiny
input changes; no test was run.

**Reading.** With complete captions the adopted v6 recipe keeps every pre-registered reading on NUS and every reading but P4 (sunset) on Flickr, with all
four axis R positive on all 12 runs and the permutation control following. NUS's slot × axis matrix is nearly diagonal (off-diagonal ≤ +.07); on Flickr the
primary and action slots still share (+.30–.38 off-diagonal between slot 1 / 3 and the action / primary axes). These runs are the NUS / Flickr result of the
v6 line (official test not read, decision (b)).

---

## 2026-10-22 [6 cells + rebuild] Addendum V: MS-COCO slot 2 as one object — C1 (largest other thing) and C2 (object the primary uses) both pass P1–P4 at N44; the pre-registered rule chooses C1 (mean slot-2 R +.70 vs +.52); the list it replaces had R +.08 and failed P3

**Status:** ✅ result (rule outcome: C1). User decision "둘 다 학습하고 P3을 고르자". Pre-registration addendum V (before any cell). Full generation of both S-3
prompts (12 shards 10:57–11:3x KST, 10,000 rows each; still failing after the retry: C1 1, C2 46 — causes and the fill in the next entry); caches
`mscoco_clip_tokens_s1_v6c1` / `_v6c2` (`build_v6_cache.py`, PC1–PC6 pass) with per-slot whitening (pooled check). Scorer `a3_v2_v6o` checked first
(`pc_scorers_v6o.sh`: default and relabelled modes reproduce the stored COCO P outputs, 6 / 6). Gates: G1 COCO text-OFF smoke on the C1 cache = 
`td1_coco_S2cK64G0OFF_N44_s42` (epochs 0–1) → addendum-L OFF N44 reused for both arms; G2 C1 5-epoch smoke. Cells 11:44–12:3x KST (recipe = addendum-U
v6 recipe: per-slot whitening + `--axis_center none`, MLP adapters; N44, seeds 42–44), all rc 0. Scoring `post_v6coco.sh c1|c2` (each arm and the OFF
runs against that arm's captions; gstrat 81 / 81 each, matrix 9 / 9, decoding 9 / 9; trainer digests unchanged since amend11) → `SUMMARY_V6COCO_C1.md`,
`_C2.md`, `SUMMARY_V6COCO_CHOICE.md`. The summarizer was replayed first on the addendum-P list arm and reproduced its readings (P1 fail, P2 pass, P3
fail, P4 pass) after one fix (labels without positives give None nMI). n = 3, no test.

| COCO N44 (T .18) | P1 | P2 Δ S_obj vs OFF | **P3 R(slot 2) text / OFF** | P4 slot-2 nMI text / OFF | R primary / slot 2 / action / scene (means) | val mAP@R | unique |
|---|---|---|---|---|---|---|---|
| C1 `C_other_object` | 3/3 | +.85 / +.80 / +.58 | **+.85 / +.88 / +.36** vs +.11 / −.01 / −.11 | .253 / .231 / .224 vs .178 / .187 / .174 | +.83 / **+.70** / −.08 / +.89 | .612 / .603 / .610 | .49–.50 |
| C2 `C_used_object` | 3/3 | +.63 / +.82 / +.67 | **+.41 / +.57 / +.57** vs −.02 / −.06 / −.08 | .253 / .250 / .264 vs .178 / .187 / .174 | +.90 / **+.52** / −.18 / +.89 | .614 / .601 / .608 | .47–.48 |
| list (addendum P, old recipe) | fail (s42) | +.19 / +.29 / +.32 | −.10 / +.24 / +.10 vs −.02 / −.06 / −.03 | .261 / .267 / .263 | +.46 / +.08 / −.03 / +.32 | .621 / .602 / .622 | .41 |

Choice by the rule: both arms are candidates; C1's mean slot-2 R exceeds C2's by .18 (> .02) → **C1**. Val mAP@R vs the old S2list K64apG0 N44 runs (old
recipe, old captions; descriptive): C1 −.009 / +.001 / −.012, C2 −.007 / −.001 / −.014; vs OFF +.08–.10. Slot-token cosine .740–.749 (C1 / C2 within .001),
OFF .94. The action axis stays the weakest on COCO (negative R on 2 of 3 seeds in C1, 3 of 3 in C2).

**Reading.** Replacing the scene-like list with a single object makes COCO slot 2 slot-specific for the first time (P3 3/3 in both arms, OFF ≈ 0), and the
whole code gains axis structure (primary +.83–.90, scene +.89 vs +.46 / +.32 with the list). The cleaner single object (C1, GT precision .98 in the pilot)
gives the larger slot-2 R; C2's interaction objects are less often scene-like but noisier. Next for COCO: fill the C1 failing row, rebuild, then the
second length (N39) and the permutation control for C1 — after NUS / Flickr (user order).

---

## 2026-10-22 [12 cells] Addendum U: per-slot fixed-statistic centering (each slot's anchor from its own caption only) replaces the per-image axis centering — pre-registered verdict ADOPT on both datasets (retrieval unchanged, no axis worse by more than T/2)

**Status:** ✅ result (rule outcome ADOPT). User decision 2026-10-22: base first, then this arm. Pre-registration `stageV6/PREREGISTRATION.md` addendum U
(before any arm cell). Change on the v6 base: `--text_whiten_per_slot` with `text_whiten_v6_perSlot_optTrain.npz` (one partial-whitening (mu_m, W_m) per
text_part column from that column's opt-train rows; `build_per_slot_whiten.py`; pooled over the four columns the same code reproduces the shared
whitening, W within 3e-8) and `--axis_center none`. Code (uncommitted): `config.py` flag, `model_siglip2.py` per-slot loader with refusals,
`_whiten_slots`, per-slot branches in the main / anchor / token-evidence / foil paths (defaults byte-identical); `tests/test_text_whiten_per_slot.py`
10 pass (with per-slot whitening and `--axis_center none` a change of slot 2's caption moves slot 2's routing anchor only; with `--axis_center anchors`
all four); sandboxed mutants `mutants_w.py` 9 / 9; suite11 1,726 passed, the 38 known failures, 0 new; pin amend11 (180 files, unchanged at the end
of scoring). Gates: G1 the unchanged base command reproduces `td1_nus_V6K64apG0_N9_s42` (42 / 42 values of epochs 0–1), G2 arm 5-epoch smoke (eval
.7095 at e004, args `text_whiten_per_slot True`, `axis_center none`). **Checker defect, caught by the gate design:** the first chain's G1 checker
keyed `eval_runs.txt` by arm only, kept the last of three seeds and compared the s42 gate with the s44 base → a false "not reproduced"; the chain
stopped before any cell; fixed to (dataset, arm, seed), gate cells not rerun. Cells 02:56–03:2x KST (V6K64apG0PS NUS N9 / N14, Flickr N4 / N9, seeds
42–44, all rc 0); `post_u.sh` (gstrat 18 / 18 each, matrix and decoding 6 / 6, label nMI) → `SUMMARY_U_NUS.md`, `SUMMARY_U_FLICKR25K.md`,
`summary_u_verdict.json`. n = 3, no test.

| rule (per dataset, both lengths, paired by seed) | NUS (T .15) | Flickr (T .10) |
|---|---|---|
| (a) P1 + P2 3/3 at both lengths | holds (P2 Δ vs OFF +.51…+1.15) | holds (+.70…+1.15) |
| (b) mean Δ val mAP@R arm − base | +.0004 | +.0008 |
| (c) mean Δ codon R primary / condition / action / scene | +.016 / +.028 / −.057 / +.152 | +.166 / +.099 / +.136 / −.031 |
| verdict | pass | pass → **ADOPT** |

Outside the rule: slot × axis matrix diagonals arm / base (codon, means): NUS N9 +.74 / +.72 / +.37 / +.70 vs +.70 / +.67 / +.55 / +.59, N14 +.83 / +.68 /
+.54 / +.74 vs +.85 / +.67 / +.48 / +.55; Flickr N4 +.74 / +.26 / +.34 / +.47 vs +.47 / +.21 / +.22 / +.42, N9 +.81 / +.40 / +.46 / +.41 vs +.74 / +.26 /
+.31 / +.52; largest off-diagonal arm / base NUS +.09 / +.04 (N9), +.09 / +.23 (N14), Flickr +.35 / +.23 (N4), +.26 / +.24 (N9). Slot-2 label nMI (mean of
both lengths) arm / base: NUS sky .329 / .318, clouds .296 / .288, sunset .417 / .367; Flickr sky .589 / .502, clouds .470 / .461, sunset .267 / .217,
night .128 / .133. Slot-token cosine is HIGHER without per-image centering (NUS .67–.70 vs .58–.63, Flickr .84–.90 vs .80–.87) and unique codes are
mixed (per seed NUS −.02…+.02, Flickr −.05…+.01). Seed spread stays large (NUS N9 primary R +.37 to +1.24 across seeds).

**Reading.** Making every slot's anchor depend on its own caption only (fixed per-field statistics instead of subtracting the image's other captions)
costs no retrieval and keeps or raises the axis-specific sharing on most axis × dataset cells (Flickr primary / condition / action +.10–.17, NUS scene
+.15; NUS action −.06 and Flickr scene −.03 are the two decreases, both inside T/2), and the condition codon carries a bit more label information.
The per-image centering was therefore not needed to separate the axes once the captions themselves share no nouns; the pre-VQ slot tokens are more
alike without it, while the codes are not. By the rule, the v6 recipe adopts `--text_whiten_per_slot --axis_center none` (arm V6K64apG0PS).

---

## 2026-10-22 [caption pilot, no training] MS-COCO slot 2 as one object: C1 (largest other thing) and C2 (the object the primary uses) both pass G1–G6; C2 is further from the scene (noun overlap .036 vs .068) and names held / used / ridden things twice as often, C1 is more often right against COCO GT (.98 vs .82)

**Status:** 🟡 result; the C1 / C2 choice is the user's. Amendment S-3 (before generation; user decision "C1 C2 함께 비교"): `make_prompts_v6r3.py` replaces only the
slot-2 clause of the r2 COCO prompt (r2 person rule for the primary kept). C1 `C_other_object` = the largest other countable kind; C2 `C_used_object` =
the object the primary holds / uses / rides / eats / plays with / carries, otherwise exactly the C1 rule. Same 500 images, greedy + sampled;
`pilot_v6_eval.py --slot2_field` (slot-2 element = head noun), `s3_object_checks.py`, `s2_person_checks.py`. The edited eval script with default
arguments reproduced `eval_r2b_coco.json` in every metric; the only difference was the order of two tied entries (fence / grazing, equal counts) in a
reported top-15 list of the v3 activity reference — set iteration order varies with Python's hash seed; tied element selection for the AUC probe could
in principle vary the same way (it did not here). n = 500, no test.

| COCO slot 2 | G1–G6 | top phrase | G3 largest pair | G4 Jaccard (≥ .846) | G5 AUC (elements) | GT recall of other categories | named-category precision (eval-only) | held / used / ridden share | person share |
|---|---|---|---|---|---|---|---|---|---|
| list r2 + (b) | G3, G4 fail | .010 | list~scene .138 | .816 | .860 (15) | .46 | .95 | — | — |
| **C1** r3a | all pass | .120 | slot 2~scene .068 | .898 | .820 (6) | .23 | **.98** | .156 | .122 |
| **C2** r3b | all pass | .128 | slot 2~scene **.036** | .898 | .946 (6) | .23 | .82 | **.308** | .128 |

Other fields (C1 / C2): primary Jaccard .923 / .937, action .914 / .940, scene .836 / .806; pose-only .348 / .372; person primaries with an age-sex noun
.870 / .834 (r2 .822). C1 and C2 name the same head noun on only .27 of the images although C2's fallback is the C1 rule: the whole JSON is regenerated
under a different instruction, and on the 365 differing images C2's object is a held / used / ridden category on .26 and the action has an interaction
verb on .21 — the rest are different picks of "the" other thing (jetway vs jet bridge, pillows vs bed) and parts / surfaces (leash, collar, tracks,
grass 9, water 5). C1 objects are often scene furniture (building, wall, tree, car, plant), the content that made the list scene evidence in addendum P.

**Reading.** Both single-object fields fix the list's consistency and overlap failures (G3, G4) at the cost of half the GT-category recall (one object vs
2.8 categories per image). The deciding question — does slot 2 become slot-specific after training (P3, which the list failed) — is not answered by a
caption pilot; C2's content is less scene-like (the list's failure mode) but noisier against GT.

---

## 2026-10-22 [18 cells + rebuild] axes_v6 base on NUS-WIDE and Flickr25K: unified captions + rebuilt caches; P1–P3 and P5 pass at both lengths on both datasets, P4 passes on NUS (fails on Flickr, sunset); every axis R > 0 on all 12 runs, retrieval within ±.011 of the old mixed-version captions

**Status:** ✅ result (v6 base). Pre-registration `stageV6/PREREGISTRATION.md` addendum T (before any cell). Full generation r1 (`tools/qwen3_axes_v6.py
--split full --revision r1`, 12 shards): NUS 10,500 rows / 8 still failing after the retry, Flickr 6,500 / 3; one prompt sha per dataset. Caches
`build_v6_cache.py` → `nuswide_clip_tokens_s1_v6` (has_text 10,492), `flickr25k_clip_tokens_s1_v6` (6,497): column 0 = zeros (no global caption),
columns 1–4 = primary / condition / action / scene, new leak-free whitening on the opt-train local fields; PC1–PC6 pass. Gates: Z0 (NUS s2cond with
column 0 zeroed reproduces `td1_nus_S2condK64apG0_smoke_s42` on 21 / 21 train values of epochs 0–1), Z1 positive control (column 1 zeroed changes 42 / 42),
scorer checks 6 / 6 (`pc_scorers_v6.sh`: default modes reproduce stored outputs; v6 modes on relabelled inputs with the old action rule reproduce them
exactly), OFF smokes on both v6 caches bit-identical to the old matched OFF (epochs 0–1, 17 train columns) → old OFF reused, ON 5-epoch smoke (eval at
e004, epoch checkpoint, no skipped eval). Cells 2026-10-22 01:21–01:5x KST (`run_v6_cells.sh`, 6 queues): V6K64apG0 NUS N9 / N14, Flickr N4 / N9,
V6K64apG0P NUS N9 / Flickr N4, seeds 42–44, all rc 0. Scoring `post_v6.sh` (gstrat 45 / 45 and 27 / 27, permuted matrices 6 / 6 and 3 / 3, decoding
12 / 12 each, label nMI; trainer digests unchanged since pin amend10) → `SUMMARY_V6_NUS.md`, `SUMMARY_V6_FLICKR25K.md`. Recipe unchanged except the
caption cache (K64apG0, MLP adapters, `--axis_center anchors`). n = 3, no test; the official test is not read.

| dataset, length | P1 | P2 Δ S_obj vs OFF (≥ T) | P3 R(condition) text / OFF | P4 slot-2 label nMI > OFF | P5 | val mAP@R v6 / old S2cond / OFF | slot cos v6 / OFF | unique v6 / OFF |
|---|---|---|---|---|---|---|---|---|
| NUS N9 (.15) | pass | +.77 / +.86 / +.49 pass | +.68 / +.01 pass | sky, clouds, sunset 3/3 pass | primary FOLLOWS, condition moves | .700 / .706 / .660 | .62 / .96 | .55 / .35 |
| NUS N14 | pass | +.68 / +.94 / +.69 pass | +.67 / −.05 pass | 3/3 each, pass | — | .697 / .701 / .635 | .59 / .96 | .55 / .32 |
| Flickr N4 (.10) | pass | +.33 / +.70 / +.61 pass | +.21 / +.01 pass | sunset 2/3, night 2/3 → fail | primary FOLLOWS, condition moves | .753 / .756 / .732 | .86 / .95 | .53 / .44 |
| Flickr N9 | pass | +.90 / +.76 / +.92 pass | +.26 / −.04 pass | sunset 1/3 → fail | — | .744 / .740 / .707 | .81 / .95 | .62 / .48 |

Mean codon R per axis (primary / condition / action / scene), v6 vs the old S2cond runs (descriptive: the old runs are scored against their own
mixed-version captions and the old activity column uses the verb rule): NUS N9 +.70 / +.68 / +.55 / +.59 vs +.72 / +.43 / +.20 / +.52; N14 +.85 / +.67 /
+.48 / +.55 vs +.59 / +.49 / +.14 / +.41; Flickr N4 +.47 / +.21 / +.22 / +.42 vs +.21 / +.13 / +.16 / +.13; N9 +.74 / +.26 / +.32 / +.52 vs +.53 / +.27 /
−.07 / +.24. Every axis R > 0 on all 12 v6 runs (action included, for the first time on both datasets). Slot × axis matrix (codon, N9 mean): NUS diagonal
+.70 / +.68 / +.55 / +.59 with every off-diagonal ≤ +.04 (OFF matrix within ±.10); Flickr diagonal +.74 / +.26 / +.32 / +.52. Decoding own-slot advantage
text / OFF: NUS +.05–.10 / ≈ 0 on all four axes (3/3 text > OFF on every axis); Flickr +.03–.07 / ≈ 0 (text > OFF on own-slot decoding: action 2/3 at both lengths, scene 2/3 at N4, the rest 3/3). Retrieval vs the old
captions per seed: NUS N9 −.007 / +.001 / −.011, N14 −.011 / −.007 / +.005; Flickr N4 −.000 / −.008 / −.001, N9 +.007 / +.005 / −.000; vs OFF +.01–.07.
Epoch curves: NUS mAP@R highest at e004 (.711 N9, .712 N14) with codon S4 still rising to e009–e014; Flickr N9 S4 +.23 → +.46 from e004 to e009.

**Reading.** With one prompt version, no shared nouns across fields and a noun-free action field, the deployed codes of the text model carry every axis
in its own slot on both datasets (all four diagonal R positive, NUS off-diagonals ≤ .04), the permutation control follows, and text-OFF stays flat;
retrieval costs nothing measurable against the old captions. Flickr P4 fails on the sunset label as in addendum Q (the condition codon carries sky /
clouds / night label information above OFF but not sunset at N9). Next (user decision 2026-10-22): the per-slot fixed-statistic centering arm on
this base; COCO slot 2 is under discussion (C).

---

## 2026-10-22 [decision + caption pilot] NUS-WIDE / Flickr25K axes fixed at r1 (full generation started); MS-COCO r2 (person primaries by age group and sex, list clean-up (b)) meets the person checks, list still fails G3 (list~scene .138) and G4 (.816)

**Status:** 🟡 result + decision. User decisions 2026-10-22: (1) per-slot fixed-statistic centering replaces `axis_center anchors` only as an arm AFTER
the v6 base on the v6 caches (plan §0.9); (2) COCO: a person as the primary thing is named by age group and sex + one appearance feature, and the list
gets clean-up (b); (3) "NUS/Flickr은 방금 그것으로 확정하자" — r1 prompts final for NUS-WIDE and Flickr25K. Pre-registration `stageV6/PREREGISTRATION.md`
amendment S-2 (before the r2 generation) and the confirmation note. Prompt `prompt_v6r2_coco.txt` (one replacement in the primary clause); list
clean-up `clean_coco_list.py` (reproduces the reported option (b) on 500 / 500 rows of both r1 files before use); extra checks
`s2_person_checks.py`. Same 500 images, greedy + sampled; n = 500, no test.

| COCO person primaries (n person / 500) | age-sex or group noun | "person" fallback | GT person precision (eval-only) | primary Jaccard / AUC (noun rule) | head-term AUC / agreement |
|---|---|---|---|---|---|
| r1 (169) | .385 | .515 | .994 | .904 / .941 | .958 / .938 |
| r2 (185) | **.822** (X1 ≥ .80 pass) | .178 | .995 (X2 pass) | .916 / .933 (X3 pass) | .951 / .942 |

r2 person terms: man 63, person 33, woman 24, young woman 17, young man 15, boy 10, girl 8, group of adults 7, elderly man 4, elderly woman 3.

| COCO list (slot 2) | G3 largest pair | G4 Jaccard (≥ .846) | GT recall of non-primary categories |
|---|---|---|---|
| r1 raw / r1 + (b) | primary~list .124 / .082 | .824 / .836 | .49 / .47 |
| r2 raw / **r2 + (b)** (registered) | list~scene .146 / **.138** | .811 / **.816** | .48 / .46 |
| post hoc only: r2 + (b) + drop list items the scene names | list~scene .024 (pass) | .794 | .46 |

Other gates on r2 + (b): G1, G2, G5, G6 pass (pose-only .342). The list~scene overlap is mostly "table" (13 of 69; close views where the scene is a
table top), tree, fence, mountain, grass; it moved from .100 (r1) to .146 (r2) with a change confined to the primary clause, i.e. regeneration
noise of about ±.04. The list's greedy-vs-sampled Jaccard has stayed .79–.84 in all seven COCO variants scored, always below the G4 bar (.846 = v3
secondary + .10) and always above the v3 secondary (.746).

**Reading.** The person rule works as specified (age-sex named for 82 % of person primaries, GT precision unchanged, primary consistency up). The COCO
list remains the one field short of the registered consistency bar; the bar was set for single-phrase fields, and a multi-item list varies by
its item set. COCO list handling is the user's call. NUS-WIDE / Flickr25K full generation: 12 shards started 2026-10-22 00:4x KST (`stageV6/full/`).

---

## 2026-10-21 [caption pilot, no training] axes_v6 unified per-dataset captions: after the one allowed revision (r1) NUS-WIDE and Flickr25K pass all six gates; MS-COCO fails G3 (primary~list .124, half of it "person") and G4 (list self-consistency .824 vs .846)

**Status:** 🟡 result; user confirmation pending (the user confirms the axes before full generation). Pre-registration `stageV6/PREREGISTRATION.md`
addendum S (before any generation) and amendment S-1 (after round 0, before r1). Tool `tools/qwen3_axes_v6.py` (new; `--revision r1`; the pinned
`tools/qwen3_s2_axes.py` untouched). Prompts `stageV6/prompt_v6_{nus,flickr,coco}.txt` (round 0) and `prompt_v6r1_*.txt` (r1, by
`make_prompts_v6r1.py`, exact replacements). Fields: C_primary_object, C_condition (NUS, Flickr) / C_other_things (COCO), C_action (noun-free),
C_scene_type; no global caption. Same 500 train images as every S2 pilot (seed 20261009), greedy + `--sample_seed 1`; references: greedy v3
captions and the v3 sampled rerun. Script `stageV6/pilot_v6_eval.py` (positive control before use: the v5d / v5p pilot files relabelled to the v6
field names reproduce 10 / 10 stored `eval1` values; the mixed-version captions fail G3). n = 500, no test.

| dataset, round | G1 | G2 top phrase (slot 2 / action / scene) | G3 largest pair | G4 Jaccard slot 2 (v3 sec + .10) | G5 AUC slot 2 (v3 sec) | G6 pose-only | all |
|---|---|---|---|---|---|---|---|
| NUS r0 | ok | .188 / .254 / .028 | primary~scene .048 | .876 (.788) | .861 (.769) | .388 | **pass** |
| NUS r1 | ok | .178 / .190 / .096 | primary~scene .042 | .908 | .876 | .256 | **pass** |
| Flickr r0 | ok | .176 / .196 / .016 | primary~scene .032 | .848 (.810) | .836 (.767) | **.550** | fail |
| Flickr r1 | ok | .190 / .156 / .254 | primary~slot 2 .018 | .874 | .830 | .320 | **pass** |
| COCO r0 | ok | .006 / .280 / .030 | **primary~list .148** | **.835** (.846) | .859 (.795) | **.514** | fail |
| COCO r1 | ok | .010 / .166 / .040 | **primary~list .124**, list~scene .100 | **.824** | .871 | .322 | fail (G3, G4) |

Against v3 on the same images (r1): cross-field noun overlap fell from up to .44–.48 (v3 secondary~activity; activity~scene .15–.23) to ≤ .05 on
NUS / Flickr; the action field lost its nouns (phrases with a preposition: v5d activity field .83–.88 → .03–.04) and is far more repeatable (Jaccard .84–.89 vs v3
activity .56–.63) and as image-predictable (AUC .86–.89 vs .80–.85); the condition field names the sky on .85–.93 of sky-labelled images
(evaluation-only). Reported checks (no gate), r1: colour words outside the primary on .09–.11 of rows (> .05; mostly scene "green grass"); primary
AUC below v3 on Flickr (.876 vs .931) and COCO (.941 vs .965) — the lowest elements are clothing words from the appearance modifier ("shirt" .65,
"clothe" .69 on Flickr), not the head nouns; Flickr scene is "plain backdrop" on .254 of images (portraits / close-ups), NUS .096.

COCO residue: of the 62 primary~list overlaps, 31 are "person" (a person as the primary and other people listed); 81 lists still exceed 4 items.
Post hoc only (not registered, labelled as such): a deterministic clean-up of the list (drop the primary kind, one item per kind, first 4) gives
G3 .022 (dropping "person" too) or .082 (keeping "person"), but G4 stays .832 / .836 < .846; recall of the non-primary GT categories .47 vs .49.

**Reading.** The approved axes can be generated as specified: one prompt version, dataset-specific fields, almost no shared nouns, a noun-free and
repeatable action field. NUS and Flickr pass every gate at r1; COCO's list is the one field that does not meet the registered consistency bar,
and its remaining overlap is mostly the "other people" case. Per S-1, r1 is the last revision; the COCO choice and the axes confirmation go to the
user.

---

## 2026-10-21 [9 cells] Addendum R2: per-slot projections (CAS) for the CLIP-style text adapters — pre-registered choice for the rebuild is the MLP adapters (neither CLIP-style form keeps the scene axis on 2 of 3 datasets), although CAS improves retrieval on all three

**Status:** 🟡 result (rule outcome: keep the MLP adapters). Pre-registration addendum R2 (before any cell; choice rule fixed there). Code: `--text_adapter_proj
{shared,per_slot}` (`models/adapters.py` `build_clip_style_text_adapters(shared=False)`: one Linear 512 → 768 per slot, the rest as addendum R); tests
`tests/test_text_adapter_form.py` 18 pass; sandboxed mutants R1–R11 11 / 11 killed; suite10 1,716 passed, 0 new failures; pin `SOURCE_DIGESTS_amend10.txt`
(180 files, unchanged at the end of scoring); gates G1 (default command = addendum-P smoke) and G2 (5-epoch smoke) pass. Cells 2026-10-21 22:40–23:2x KST:
NUS N9, Flickr N9 (s2cond), COCO N44 (s2list), seeds 42–44, all rc 0. Scoring `post_pd_r2.sh` (gstrat 6 / 6, 6 / 6, 27 / 27; matrix and decoding 3 / 3;
label nMI), reducer `summarize_pd_r2.py` → `SUMMARY_R2.md`. Deployed codes, codon level; n = 3, no test.

Rule (addendum R2): an arm is chosen if (a) P1 and P2 hold 3/3 on every dataset and (b) mean Δ mAP@R ≥ −.008, (c) mean Δ S_obj and Δ R(slot-2 axis) ≥ −T/2,
(d) mean Δ R(scene) ≥ −T/2 hold together on ≥ 2 of 3 datasets; CAS is checked first, then CA; otherwise the MLP adapters.

| dataset (T) | arm | (a) | Δ mAP@R per seed (mean) | Δ S_obj | Δ R slot 2 | Δ R scene per seed (mean) | (b)(c)(d) |
|---|---|---|---|---|---|---|---|
| NUS N9 (.15) | CAS | ok | −.002 / +.008 / +.012 (+.006) | −.040 | +.071 | −.005 / −.274 / −.210 (−.163) | (d) fails |
| | CA | ok | (−.001) | −.134 | +.088 | (−.191) | (c)(d) fail |
| Flickr N9 (.10) | CAS | ok | +.026 / +.005 / +.014 (+.015) | +.048 | −.016 | +.060 / −.139 / −.089 (−.056) | (d) fails by .006 |
| | CA | ok | (+.011) | +.221 | −.003 | (−.039) | pass |
| COCO N44 (.18) | CAS | ok | +.008 / +.027 / −.011 (+.008) | +.040 | −.025 | −.145 / +.160 / +.133 (+.049) | pass |
| | CA | ok | (+.006) | +.106 | +.083 | (−.146) | (d) fails |

Mean R per axis (primary / slot 2 / activity / scene), MLP base → CA → CAS: NUS +.72/+.43/+.20/+.52 → +.59/+.52/+.31/+.33 → +.68/+.50/+.44/+.35;
Flickr +.53/+.27/−.07/+.24 → +.75/+.26/+.06/+.20 → +.58/+.25/+.09/+.18; COCO +.46/+.08/−.03/+.32 → +.59/+.16/+.09/+.17 → +.57/+.06/−.01/+.37. Mean val
mAP@R base / CA / CAS: NUS .7060 / .7053 / .7122; Flickr .7402 / .7509 / .7549; COCO .6149 / .6206 / .6231. Unique codes CAS .530 / .584 / .413; slot-token
cosine CAS vs base NUS .612 / .625, Flickr .772 / .826, COCO .712 / .700.

Per epoch (CAS / base, means of 3 seeds; val mAP@R, codon S): NUS e004 .7142 / .7195, +.40 / +.34; e009 .7122 / .7060, +.49 / +.47. Flickr e004 .7540 /
.7495, +.10 / +.12; e009 .7549 / .7402, +.27 / +.24. COCO: base peaks at e019–e024 (.6285) and falls to .6149 at e044; CAS stays .621–.623 from e014 on,
below the base at e014–e034 and above it at e039–e044; codon S CAS ≥ base from e024 on (+.245 vs +.204 at e024, +.246 vs +.207 at e044). The COCO
retrieval gain at N44 is therefore the base's late decline, not a higher peak.

**Reading.** The per-slot projection recovers the scene axis on COCO (+.20 over CA) but not on NUS (−.16 vs base, two of three seeds near −.2 to −.3) and only
partly on Flickr; scene R moves by ±.15–.27 between seeds, the same size as the arm differences, so this n = 3 comparison cannot separate a real scene cost
from seed noise on NUS / Flickr. Retrieval is the one consistent difference (CAS ≥ base on all three datasets at the registered N; 7 of 9 seeds). By the rule,
the rebuild keeps the MLP adapters (`--text_adapter_form mlp`, the default). The v6 rebuild changes every caption field, including the scene; the adapter
form can be re-checked on the rebuilt caches if the user wants the retrieval gain.

---

## 2026-10-21 [decision] Final per-dataset axes approved for the unified (v6) caption rebuild

User approval 2026-10-21 ("이 표를 승인할게"), after correcting my merged table (slot 3 differs by dataset):

| slot | NUS-WIDE | Flickr25K | MS-COCO |
|---|---|---|---|
| 0 | no global caption (placeholder column) | same | same |
| 1 | primary object (appearance modifiers only; no verbs, no held objects) | same | same |
| 2 | condition (sky / weather / time / light; v5d rules) | condition | list of the other things (no surfaces, ≤ 4 largest) |
| 3 | state / motion of the primary thing, noun-free verb phrase | action / pose, noun-free | action, noun-free |
| 4 | scene (place + ground surfaces; no countable objects, no sky / weather / time / light, no brightness words) | same | same |

Common rules: each field uses only its own word type; no noun of another local field repeated; ≤ 1 colour word, primary only; no mood / camera
words; no "none". Dropped: NUS composition / viewpoint (few states → code collision), COCO count (primaries are singular: 6.4 % plural), COCO colour
/ relation (weak evidence). Next (after the running addendum-R2 experiment): v6 prompts + pre-registration (gates G1–G6 incl. a cross-axis noun
overlap ceiling and an action pose-only ceiling) → 500-image pilot per dataset → user confirmation → full generation, caches, cells, official test once.

---

## 2026-10-21 [diagnostic, no training] Step 0 for R3: at the slot tokens the visual instance term and the text terms are of similar size and ORTHOGONAL (no conflict); the visual instance term dominates the shared visual adapter, most at epoch 4

**Status:** 🟡 diagnostic (user decision 2026-10-21 "진단부터"). Described in addendum R2 before the full run. `diag8/grad_share_probe.py` (harness of
`gate_grad_probe.py`: real model + real DNACodonHashLoss on 10 training batches, view 1 + view 2 with captions, EMA frozen); 18 probes = {MLP base,
addendum-R shared adapter} × {NUS N9, Flickr N9, COCO N44} × seeds 42–44, each at epoch 4 and the final checkpoint; sum of per-term gradients = total
gradient (max relative error 0.0). Outputs `diag8/out/*.json`, `diag8/step0_summary.json`. Seed means.

| run | local slots: visual instance (cibhash) / text terms share (text_hash_ntxent / xmodal_commit / text_code_kl) | global slot cibhash | cos(cibhash, text) per local slot | visual adapter: cibhash / text norm |
|---|---|---|---|---|
| NUS base e004 → final | .58 → .56 / .34 → .36 (.27–.29 / .01 / .06) | .73 → .71 | −.000 … +.020 | 4.3× → 3.0× |
| NUS shared adapter e004 → final | .57 → .56 / .36 → .36 | .74 → .70 | +.002 … +.019 | 4.2× → 2.9× |
| Flickr base e004 → final | .50 → .47 / .44 → .44 (.37–.38 / .01 / .05–.06) | .76 → .70 | −.000 … +.012 | 5.4× → 3.2× |
| Flickr shared adapter | .49 → .47 / .44 → .44 | .76 → .70 | −.020 … +.007 | 3.8× → 3.0× |
| COCO base e004 → final | .42 → .42 / .53 → .48 (.38–.43 / .02 / .07) | .75 → .70 | −.020 … +.010 | 3.0× → 1.4× |
| COCO shared adapter | .41 → .41 / .54 → .50 | .74 → .70 | −.026 … +.004 | 2.9× → 1.3× |

The remaining local-slot share is codon terms (dna + codon_joint + quant .04–.09) and VQ commitment (.01–.02). The text adapter is driven by the text
terms (cibhash ≤ .03 of its norm); codon heads by text_hash_ntxent and the codon terms.

**Reading.** (1) No gradient conflict: on every dataset, epoch and slot the visual instance and text gradients at the slot tokens are orthogonal
(|cos| ≤ .026), so a conflict-projection method (PCGrad) would change nothing. (2) At the slot tokens the visual term is not overwhelming: it is the
larger share on NUS (.56–.58) and Flickr (.47–.50) but smaller than the text terms on COCO (.41–.42 vs .48–.54); the "54 % of the gradient" figure
(2026-08-12, older recipe) does not describe the current recipe at this tensor. (3) The imbalance is in the shared visual adapter: the visual
instance term's gradient norm there is 2.9–5.4× the text terms' at epoch 4 and 1.3–3.2× at the final checkpoint. (4) Among the text terms only
text_hash_ntxent carries weight (.27–.43); xmodal_commit is .01–.02 of the slot-token norm. (5) The adapter form does not change these shares.
Consequence for R3: a magnitude-balancing lever (OGM / GradNorm style) has a target only in the visual adapter and mostly early in training;
balancing at the slot tokens or projecting conflicts has none. No R3 arm is designed yet (user: discuss after Step 0).

---

## 2026-10-21 [9 cells + gates] Addendum R: CLIP-Adapter-style text adapters — pre-registered verdict ADOPT (P1 / P2 hold everywhere; retrieval and interpretability not worse on Flickr and COCO), but the scene-axis R falls on 8 of 9 seeds and NUS loses primary-object R

**Status:** ✅ result. Pre-registration addendum R (before any cell). Code `models/adapters.py` (`ClipStyleTextAdapter`: per slot y = P((1 − α) x + α A(x)),
A = 512 → 128 → 512 with the second layer zero-initialised, P = one shared Linear 512 → 768, α .2), `model_siglip2.py` wiring (legacy adapters built
first, new modules from a dedicated seed: arm and base paired by seed), `config.py` (`--text_adapter_form`, `--text_adapter_bottleneck`,
`--text_adapter_alpha`); `tests/test_text_adapter_form.py` 14 pass; sandboxed mutants `mutants_r.py` 8 / 8 killed; full suite suite9 1,712 passed, the
38 known failures, 0 new; pin `SOURCE_DIGESTS_amend9.txt` (180 files). Gates: G1 the unchanged default command reproduces
`td1_nus_S2condK64apG0_smoke_s42` (every train column, epochs 0–1); G2 arm 5-epoch smoke (eval columns, e004, reloads with no non-backbone key
missing). Cells 2026-10-21 20:40–21:1x KST: NUS N9, Flickr N9 (s2cond), COCO N44 (s2list), seeds 42–44, all rc 0. Scoring `post_pd_r.sh` (gstrat 6 / 6,
6 / 6, 27 / 27; matrix and decoding 3 / 3 each; label nMI), reducer `summarize_pd_r.py` → `SUMMARY_R.md`. n = 3, no test.

| dataset (T) | (a) P1 / P2 arm | (b) mean Δ val mAP@R | (c) mean Δ S_obj / Δ R(slot-2 axis) | per-axis R arm / base (primary, slot 2, activity, scene) |
|---|---|---|---|---|
| NUS N9 (.15) | 3/3 / 3/3 (Δ vs OFF +.38 / +1.12 / +.32) | −.0007 (−.015 / −.002 / +.014) | −.134 (−.47 / +.30 / −.24) **worse** / +.088 | +.59 / +.72, +.52 / +.43, +.31 / +.20, +.33 / +.52 |
| Flickr N9 (.10) | 3/3 / 3/3 (+.85 / +.70 / +.98) | +.011 (3/3 > 0) | +.221 / −.003 not worse | +.75 / +.53, +.26 / +.27, +.06 / −.07, +.20 / +.24 |
| COCO N44 (.18) | 3/3 / 3/3 (+.26 / +.44 / +.41) | +.006 | +.106 / +.083 not worse | +.59 / +.46, +.16 / +.08, +.09 / −.03, +.17 / +.32 |

Verdict by the registered rule ((a) on all three, (b) + (c) on ≥ 2 of 3): **ADOPT** (Flickr and COCO; NUS fails (c) on the primary axis).
Outside the rule: scene-axis R per seed arm − base: NUS −.12 / −.16 / −.29, Flickr −.06 / +.06 / −.12, COCO −.30 / −.10 / −.04 (8 of 9 lower); activity R up
on average everywhere (+.12 / +.12 / +.12, seed-level mixed); slot-2 label nMI arm / base: NUS sky .325 / .305, clouds .289 / .290, sunset .357 / .366;
Flickr sky .550 / .516, clouds .502 / .470, sunset .249 / .234, night .116 / .182. Slot-token cosine: Flickr .76 vs .83 (less alike), NUS and COCO within
±.03. Final training values: `text_hash_ntxent` higher in the arm on all three (weaker caption–image codon fit), `xmodal_commit` lower on NUS / Flickr.

**Reading.** Replacing six 2 M-parameter MLPs by one shared linear map plus 128-d residuals keeps retrieval and every pre-registered reading, and
improves the object axes on Flickr / COCO and the slot-2 axis on NUS / COCO. The consistent cost is the scene axis. A plausible cause (not tested):
with one shared projection, the scene caption's anchor can only differ from the other slots' anchors by its CLIP content and a small residual, and
CLIP's scene and object caption embeddings are close (axis captions .58–.62 apart), whereas the per-slot MLPs could stretch scene-specific
directions. A per-slot projection P_m (CLIP-Adapter form kept, no sharing) is the direct check. Decision for the rebuild: by the rule, the CLIP-style
adapter; the scene loss is flagged for the user.

---

## 2026-10-21 [analysis, no training] Prompt questions (global caption unused by the recipe; COCO primary captions are singular; a viewpoint axis would be a few-state slot) and an architecture review against the cross-modal transfer literature

**Status:** 🟡 analysis (user questions 2026-10-21). Code read at the current tree (pin amend8); no run.

**Global caption.** With the recipe's flags the slot-0 caption column is consumed by no active term: `--text_code_kl_skip_global`,
`--text_hash_ntxent_skip_global`, `--xmodal_commit_skip_global`, `--cibhash_dynamic_tau_skip_global` and `ntxent_dynamic_tau_skip_global` start every
text term at m = 1 (`loss_siglip2.py` 1288 / 1397 / 3072 / 3136 / 1665); `route_global_text` is off, so routing anchors are `text_part_tokens[:, 1:]`
(`model_siglip2.py` 4649–4720); the student imitates local anchors only; `lambda_codon_text_anchor` 0; whitening is fitted on local fields only.
Remaining dependencies: the cache keeps a 5-column `text_part` (slot 0 must exist as a column) and `has_text` requires all five fields. Dropping the
global caption therefore needs a builder change (placeholder column, has_text over the four local fields) and one bit-identity gate (zero the slot-0
column of the NUS s2cond cache → 1-epoch smoke identical to `td1_nus_S2condK64apG0_smoke_s42`). Not yet run.

**COCO plurality** (S2 v3 primary captions, train rows; GT instances via `instances_train2014.json`): the primary phrase is plural-looking in 6.4 %
of COCO images (NUS 11.8 %, Flickr 11.3 %; heads man / woman / person / cat / dog), while the largest GT category has 1 instance in 53.5 %, 2 in
15.7 %, 3–5 in 15.1 %, 6+ in 15.7 % (median 4 instances, 2 categories per image). The VLM names a singular primary even when several instances exist.

**Viewpoint / composition axis (NUS alternative).** Dropped before any pilot: a handful of states (close-up / wide / aerial / reflection) over a 64-
codeword, 64-codon slot gives most images the same codon in that slot (collision), lowers the DNA unique ratio and lets the balance terms
(`codon_joint`, base balance) split a few-state input into arbitrary codes. Our own record points the same way: the removed 6th slot (2026-08-10) was
the lowest-dimensional one; the condition axis worked at eff. rank 66–83 but with a .17 top phrase. The NUS slot-3 rule stays "state / motion of the
primary thing" with the pose-only ceiling as the gate; if it fails, slot 3 stays an action / state axis reported outside the claim.

**Architecture review vs cross-modal transfer (verified in code).** Frozen CLIP ViT-B/16 both towers; per-slot caption features (512-d projected)
→ partial whitening (γ .25, train local fields) → six separate 2-layer MLP adapters 512 → 1536 → 768 (`models/adapters.py`: the residual branch is
disabled when in ≠ out, so these are full non-linear maps, ≈ 2.0 M parameters each) → per-image axis centring → routing anchors; patch tokens =
the residual-stream last hidden state (768-d, pre-projection; `--routing_key_source packed_residual` = residual keys, the dense keys of S1 were not
adopted) → visual adapter → UOT routing → EMA k-means codebooks (visual tokens only) → linear codon heads (gate removed); text codons come from
passing the adapted text tokens through the same (EMA-frozen) quantizer. Risks with their grounding: (R1) the router compares text-derived anchors
with pre-projection visual tokens, a space CLIP never aligned (MaskCLIP ECCV 2022, ClearCLIP ECCV 2024; our D7: residual keys point away from the
named object, mass ratio .37 vs 8.33); (R2) six large non-residual text MLPs + a visual MLP re-learn the image–text alignment from ≈ 10 k captions
instead of inheriting CLIP's (CLIP-Adapter keeps a small residual bottleneck with a mixing ratio to stay in CLIP space; the survey's aligned-transfer
premise), and the "teacher" (text path) is trained by the same losses as the student path — bidirectional transfer without the safeguards of
C2KD / SUMMIT; (R3) the dominant per-slot instance-contrastive term (54 % of the gradient) competes with slot specialisation (Huang et al. ICML 2022
modality competition; our OFF slot cosine .96 and the gate shortcut) and the text terms are not modulated (OGM-GE / PMR); (R4) codebooks are fitted on
caption-routed visual tokens and text codewords are nearest neighbours in that visual codebook, so text supervision targets drift with the codebook
(codewords move ≈ 20 % per 5 epochs, addendum K) — unlike unified-codebook methods that train the codebook from both modalities (DCID, NeurIPS 2023);
(R5) deployment tokens come from the student router while the codebooks were fitted on teacher-routed tokens (train / deploy token shift beyond the
routing agreement .52), the Learning-by-Cheating exposure problem that PD2 showed cannot be fixed by training everything on the student. Not a risk:
the modality gap on the text side (whitening + centring, C3-style) and the privileged-information framing itself.

---

## 2026-10-21 [decision] Official test once, after the unified rebuild; axes to be fixed soon

User decision 2026-10-21: the 30-bit DNA baseline comparison waits for option (b) — one official-test evaluation of the final checkpoints after
the axes are fixed and the captions / caches are rebuilt with one prompt version (plan §0.9 step 7). No official-test evaluation of the current
exploratory checkpoints. Goal: fix the per-dataset axis set soon.

---

## 2026-10-20 [15 cells, Flickr25K] Addendum Q: the condition axis on Flickr passes P1, P2, P3 and the permutation at N4 and N9; P4 misses only on sunset (and sky at N4)

**Status:** ✅ result (reported dataset). Pre-registration addendum Q (before any cell); cache `flickr25k_clip_tokens_s1_s2cond` (option B by user
decision); 15 cells `cmds_p_flickr/` (K64apG0 N4 / N9, K64apG0P N4, K64G0OFF N4 / N9 on the same cache; seeds 42–44), first cell gated (eval
columns, e004) before the other 14; all rc 0 (2026-10-20 22:24–22:37). Scoring `post_pd_p.sh flickr25k` (A3 on 500 held-out + 1,500 captioned
eval-DB rows): gstrat 27 / 27, permuted matrices 3 / 3, decoding 12 / 12, pin amend8 unchanged. `SUMMARY_P_FLICKR25K.md`. T = .10. n = 3, no test.

| reading (codon, deployed student codes) | N4 (seeds 42 / 43 / 44) | N9 |
|---|---|---|
| P1 P-A3 (S4 [CI], axes R > 0) | +.11 [.07, .16] 4; +.25 4; +.11 4 → **pass** | +.19 3; +.26 3; +.27 4 → **pass** |
| P2 Δ S_obj (primary) text − OFF | +.227 / +.436 / +.134 → **pass** | +.755 / +.615 / +.503 → **pass** |
| P3 condition R text / OFF | +.09 / +.27 / +.04 vs +.01 / −.10 / −.02 → **pass** | +.21 / +.33 / +.25 vs −.02 / −.05 / −.04 → **pass** |
| P4 slot-2 nMI text / OFF (seeds text > OFF) | sky .435 / .387 (2/3), clouds .424 / .328 (3/3), sunset .210 / .200 (1/3), night .163 / .102 (3/3) → **fail** | sky .516 / .360 (3/3), clouds .470 / .332 (3/3), sunset .234 / .233 (2/3), night .182 / .094 (3/3) → **fail** (sunset only) |
| P5 permutation (N4) | primary **FOLLOWS** (R[slot 4, primary] +.61 / +.52 / +.33 vs R[slot 1] −.31 / −.58 / −.78); condition **moves** (R[slot 1] +.23 / +.24 / −.00 vs R[slot 2] −.04 / −.18 / −.06) | — |
| val mAP@R text / OFF | .759 / .729; .765 / .734; .744 / .732 | .734 / .706; .744 / .714; .742 / .702 |
| unique text / OFF | .50–.55 / .44 | .59–.60 / .46–.48 |

Per-axis R (N4 / N9 means): primary +.21 / +.53, condition +.13 / +.27, activity +.16 / −.06 (N9 seeds −.22 / −.14 / +.16), scene +.13 / +.24. Matrix (N9
mean) slot 2 row −.52 **+.27** −.15 −.25. Decoding own slot text / OFF: condition .63 / .61 (N4), .65 / .61 (N9, 3/3), primary .52 / .50 (N9 3/3), activity
no advantage. Epoch curve (N9): mAP@R .749 → .740 (e004 → e009), S4 +.12 → +.24, condition R +.11 → +.27, slot cosine .91 → .83 (OFF .98 → .95). For
reference, the approved anchor recipe B0 at N4 had val mAP@R .748 ± .015 (2026-10-07); no K64apG0 secondary-axis Flickr cell exists.

**Reading.** Flickr repeats the NUS pattern at a smaller size: the condition slot is learned and moves with its caption, the primary-object P-TXT
holds at both lengths, retrieval stays above OFF (+.013..+.040). P4 fails on the registered all-labels rule because of sunset (≈ 25 sunset images
among the 500 held-out rows; text ≈ OFF) and, at N4, one sky seed; sky, clouds and night rise in slot 2 at N9 on 3 / 3. The activity axis is
negative on two N9 seeds, consistent with the 2026-10-20 activity diagnosis.

---

## 2026-10-20 [analysis, no training] Cross-axis noun overlap in the current captions, and what a noun-free activity / relation field would keep

**Status:** 🟡 analysis (user proposal 2026-10-20: the activity / relation field should state only the action or relation of the primary thing,
never the primary or other objects' nouns; other axes likewise should not name each other's nouns). Script `stagePD/diag7/caption_overlap_diag.py`
(`overlap_{nus,flickr,coco}.json`), train_all rows of the caches the cells train on (NUS / Flickr s2cond, COCO s2list) plus the v3 secondary field
that the v3 activity prompt refers to. Noun = the scorer's noun rule + head noun (list items for other_things). The noun-free field is SIMULATED by
deleting every dataset noun from the current phrases (a lower bound for a prompt that asks for it).

| field mentions a noun of … (share of images) | NUS | Flickr | COCO |
|---|---|---|---|
| activity → secondary / scene / primary | .50 / .31 / .12 | .49 / .25 / .16 | .50 / .17 / .20 (other things .53) |
| scene → activity / secondary / primary | .31 / .27 / .09 | .24 / .25 / .07 | .16 / .12 / .06 (other things .37) |
| primary → secondary / activity / scene | .21 / .13 / .09 | .21 / .17 / .07 | .21 / .21 / .06 (other things .23) |
| condition → any other field | .02–.05 | .02–.11 | — |
| primary phrases with holding / wearing / with / carrying / riding; with ≥ 2 nouns | .34; .61 | .42; .67 | .37; .69 |

**Noun-free activity (deletion simulation).** Distinct phrases 6,704 → 1,219 (NUS), 4,218 → 1,117 (Flickr), 6,979 → 1,452 (COCO); 74–83 % of the residuals
are a pose or a bare preposition ("stands beside", "on", "in", "beside", "standing near"; top-10 residuals = 36–48 % of rows); 6–7 % empty; effective
rank of the CLIP embeddings 323 → 183, 349 → 241, 336 → 225. Same-image CLIP cosine with the secondary phrase falls only a little (.78 → .74, .77 → .73,
.75 → .72) and rises with the condition phrase (.70 → .73 NUS), because bare prepositions are generic.

**Reading.** The overlap the user points to is real and concentrated in three places: the activity phrase names the other object (half of the
images; H-A3), the primary phrase carries an action or a held object (a third), and the scene phrase lists countable objects (a quarter; COCO
.37 with the list). Removing the nouns removes that overlap, but a relation without its object keeps little content: what survives in the
current phrases is mostly a pose or a preposition, the field's diversity falls by a third to a half, and bare prepositions sit close to every
other caption in CLIP space. The action part (verbs, AUC .83–.93) is what a noun-free field can carry; relations need a form that means something
without the object (verb-like relations: holding, riding, leaning, carrying) and scenery images need a rule for "no action" (pose / state words
such as upright, lying, flowing, moving) to avoid a few-state axis. Proposed rules for the unified prompt (plan §0.9): primary = one countable thing
+ appearance modifiers, no verbs or held objects; activity = verb phrase of the primary thing without nouns; scene = place + spread-out surfaces,
no countable objects; condition = sky / weather / time / light (already clean). Pilot gates should add a cross-axis noun-overlap ceiling and a
pose-only ceiling to the addendum-O gates.

---

## 2026-10-20 [analysis] 30-bit DNA baselines located (user request): they exist only under the official-test protocol; no record pairs with our validation numbers

**Status:** 🟡 analysis. Searched `main`, `arch-exp-2026-09`, the main tree, the Phase 4 baseline tree `/data/yschoi/gdna_p4baseline`
(branch phase4-baseline-selftransition, last 2026-09-09) and the anchor worktrees. 30-bit = 15-base DNA baseline records:
(1) `docs/baseline_p0_matrix_seeds42-43-44_author_fixed_30b.md` (Phase 4 strict matrix, 2026-09-09; `author_fixed_final`, validation_ratio 0, full
train, author horizon, official test, common DNA projection, 3 seeds; 105 / 108 cells, Bi-half NUS missing): NUS OH .8053, CroVCA .8002, CIMON .7980,
SDC .7692, MLS³RDUH .7590, CIBHash .7449, GreedyHash .6504, HHCH .3844. (2) `main:docs/newmodel_analysis/baseline_30b_3seed.json` (2026-08-13,
earlier 3-seed aggregate, official test): NUS OH .8011, CroVCA .7995, CIBHash .7977, CIMON .7923, MLS³RDUH .7586, SDC .7575, Bi-half .7532, GreedyHash
.6504, HHCH .3746 (CIBHash differs from (1) by .05 — different protocol version). (3) `docs/baseline_p0_matrix_seeds42_legacy_cache.md` (seed 42, E*
chosen on the validation split, refit, official test; diagnostic only, SHA drift): NUS CIBHash .799, CIMON .789, Bi-half .746 — the per-epoch
validation values are not stored and the run directories were moved. `docs/baseline_p0_stage2.md` / `baseline_val_select/` hold validation values
at 36 bits only. Our text-path models have validation numbers only. A 30-bit DNA comparison therefore needs one official-test evaluation of our
final checkpoints with the same DNA projection (plan §0.9 step 7 schedules it once, after the unified rebuild) — a user decision.

---

## 2026-10-20 [plan] Future task recorded: once the axis set is fixed, regenerate every caption field with ONE prompt version and rebuild the caches in one pass

User decision 2026-10-20. Written into the plan (`/home/yschoi/.claude/plans/hidden-tinkering-pine.md` §0.9): today's caches splice fields from
different prompt versions (S2 v3 global / primary / activity; v5d condition and scene for Flickr / NUS; v5p list for COCO) and the v3 activity
definition still refers to a secondary object that Flickr / NUS no longer have. Steps after the axes are final: one prompt version → 500-image pilot
with pre-registered gates (addendum O gates + cross-axis noun overlap) → full generation → caches with refitted leakage-free whitening and PC1–PC5 →
scorer tables in the same version → final cells (K64apG0, matched OFF reused after a bit-identity check, permutation; two lengths × 3 seeds) → on the
user's decision, one official-test evaluation against the 30-bit DNA baselines. Not started.

---

## 2026-10-20 [analysis, no training] Activity / relation axis: half of its captions carry no action (static "stands beside X"), the verbs that exist follow the primary object, and the phrase embedding is dominated by the other object it names

**Status:** 🟡 analysis (user request 2026-10-20). Script `stagePD/diag7/activity_axis_diag.py` (outputs `activity_{nus,flickr,coco}.json`), on the
S2 v3 `C_activity_or_relation` field that every slot-3 cache uses (prompt: "what the primary thing is doing, or how it relates to the secondary
thing, verb phrase of 2 to 6 words"), A3 validation rows (NUS 1,050 / Flickr 500 / COCO 1,000), the scorer's verb rule.

| measure | NUS | Flickr | COCO |
|---|---|---|---|
| rows with a relation preposition | .87 | .82 | .81 |
| first word "standing / stands" | .28 | .15 | .10 |
| rows with ≥ 1 verb element (scorer rule) | .47 | .51 | .61 |
| rows with no pair-defining element | .53 | .49 | .39 |
| activity phrase names the secondary object's head noun / the primary's | .35 / .04 | .38 / .05 | .40 / .06 |
| same-image CLIP cosine activity~secondary / ~primary / ~scene | .78 / .72 / .70 | .77 / .71 / .70 | .76 / .71 / .68 |
| NMI(activity element, primary head noun) | .45 | .49 | .43 |
| activity element predicted from the primary noun / from the overall top element | .16 / .04 | .15 / .05 | .18 / .05 |
| self-consistency (pilot 500, element Jaccard): activity / primary / secondary | .78 / .80 / .69 | .77 / .83 / .71 | .79 / .86 / .75 |
| image probe AUC (15 elements): activity / primary / scene | .93 / .96 / .94 | .83 / .96 / .90 | .93 / .97 / .94 |

Top phrases: NUS "stands beside the water", "moored beside the dock", "reflected in still water", "standing beside the rock"; Flickr "smiling at camera",
"resting on the surface"; COCO "sit beside the sink", "riding wave", "swinging racket to hit ball". Top elements: parked, resting, walking, floating,
"building" (a noun caught by the -ing rule), flying (NUS); holding, resting, walking (Flickr); holding, walking, riding, eating (COCO). The scorer's
stop list removes standing / sitting / lying / placed / positioned and the prepositions by design; participles such as moored, reflected,
mounted, arranged are not elements. Trained results for reference: NUS activity R +.20 / +.14 (N9 / N14; one seed < 0), its sharing lands in slot 1
as much as slot 3 (matrix slot 1 +.36, slot 3 +.20); COCO R −.03 / +.06.

**Hypotheses (not tested).** H-A1 *no action to describe*: NUS / Flickr are mostly scenery and objects; the VLM fills the field with a static
placement, so half of the images have no action element and add nothing to the axis. H-A2 *the verb follows the object*: where a verb exists it is
largely fixed by the primary category (car → parked, boat → moored / floating, bird → flying; NMI .43–.49), so the content is image-predictable
(AUC .83–.93) but not distinct from slot 1 — the same failure type as the COCO list axis (modality-general, not distinct). H-A3 *the relation
object dominates the text*: 81–87 % of phrases are relations and 35–40 % name the secondary object; in CLIP text space the activity phrase sits
closest to the secondary phrase, so the slot-3 anchor mostly encodes "the other object" — on NUS / Flickr an object no slot represents any more,
chosen by the VLM (the secondary-object problem re-enters through slot 3); relation words themselves are near chance inside frozen CLIP. H-A4
*measurement*: the verb rule sees only dynamic verbs, so static poses, participles and relations that slot 3 may encode are invisible to A3.
Ruled out as the main cause: VLM inconsistency (activity self-consistency .77–.79 ≥ secondary .69–.75). Discriminating checks (proposed): A3 of slot 3
with the activity phrase's nouns as elements (H-A3); A3 on the rows with a dynamic verb and with an extended rule (H-A1 / H-A4); a pilot of an
action-only prompt ("what the primary thing is doing; no other object; 'still' when nothing happens") with the O gates.

---

## 2026-10-20 [analysis, no training] NUS retrieval against other baselines: on the same validation split the condition-axis model is in the baselines' band (below at the registered lengths, level at epoch 4); no comparable official-test number exists for our model

**Status:** 🟡 analysis (user request 2026-10-20). Sources: `docs/baseline_val_select/{cibhash,cimon,mls3rduh}_nuswide.json` (validation-protocol
records: split ratio .1, seed 42, multi-label random, 1,050 queries / 9,450 database = our split; 36-bit raw codes, one seed, 60 epochs, the earlier
CLIP cache) and `docs/baseline_p0_matrix_seeds42-43-44_author_fixed_30b.md` (paper protocol: official test, 30 bits = 15 bases with the common DNA
projection, three seeds, author horizon). Our numbers: last-epoch validation mAP@R from `log.csv`.

| model (NUS-WIDE, validation split) | bits | seeds | val mAP@R |
|---|---|---|---|
| CIBHash (best epoch 4; .701 at epoch 59) | 36 raw | 1 | .713 |
| CIMON (best epoch 59) | 36 raw | 1 | .721 |
| MLS³RDUH (best epoch 59) | 36 raw | 1 | .724 |
| approved anchor recipe B0 (N4, 2026-10-07) | 30 DNA | 3 | .7255 ± .0034 |
| K64apG0 + secondary axis (N9 / N14) | 30 DNA | 3 | .712 / .708 |
| **K64apG0 + condition axis** (N9 / N14) | 30 DNA | 3 | **.706 / .701** (e004 of the same runs .720 / .716) |
| matched text-OFF (N9 / N14) | 30 DNA | 3 | .660 / .635 |

Official test, paper table (30 bits DNA, 3 seeds): OH .805, CroVCA .800, CIMON .798, SDC .769, MLS³RDUH .759, CIBHash .745, GreedyHash .650, HHCH
.384 (Bi-half missing). Our text-path models have no official-test evaluation (the protocol reserves the official test for final runs).

**Reading.** On the same split the condition-axis model sits .007–.023 below the three baselines' best validation values at the registered lengths
and level with them at epoch 4, with fewer bits and the DNA constraint (both in the baselines' favour; their validation numbers are single-seed).
The anchor recipe B0 is the highest. The strongest official-test baselines (OH, CroVCA) have no validation-protocol record, so the comparison that
matters for the paper needs either an official-test evaluation of our final checkpoints with the DNA projection (a protocol decision for the user)
or 30-bit validation-protocol runs of OH / CroVCA. No test was run.

---

## 2026-10-20 [analysis, no training] COCO axes proposal {primary object identity / object colour-texture / relation to surrounding objects / place-background}: two of the four are the strongest axes we have; the colour-texture and relation axes have the weakest evidence on COCO

**Status:** 🟡 analysis (user question 2026-10-20). No new computation; sources are earlier entries (S0 D9 probe ceilings 2026-10-09, axis
candidates 2026-10-19, relation-axis check 2026-10-19, the activity diagnosis above, addendum P COCO).

- **Primary object / place-background:** COCO primary R +.46, scene +.30 (addendum P), permutation FOLLOWS — keep.
- **Colour / texture of the object:** COCO had this axis in the V5b captions: probe ceiling R .066 (lowest of every axis and dataset; T .18) and
  trained codon R .067 (S0 D9); the caption colour of the primary object is the least image-predictable detail measured (balanced accuracy .08 /
  .12, 2026-10-19); COCO labels contain no colour or material word (no retrieval relevance; the 2026-10-09 decision dropped a colour axis for this
  reason); colour phrases cluster by colour in CLIP text space (desired for a colour axis, but most COCO objects have no distinctive colour and the
  words are generic — white, black). In cross-modal terms it is distinct but carries little image-predictable content in frozen CLIP for COCO.
  NUS (.45) / Flickr (.27) colour probes were high because their colour captions described sky and surfaces — now the condition / scene axes.
- **Relation to surrounding objects:** this is the current activity / relation axis; relation words are near chance inside frozen CLIP; relation
  phrases are dominated by the named other object (the activity analysis above, cosine with the secondary phrase .76); its predictability was the
  lowest of the 2026-10-19 candidates (.14–.25) — a relation axis would re-create the "which other object" problem.
- **Reading.** The proposal keeps COCO's two working axes and adds the two weakest. If tried, colour / texture should first pass the addendum-O gates
  in a 500-image pilot (self-consistency, probe AUC vs the list axis, distinctness from primary / scene); the relation axis needs a form without
  the other object (e.g. action-only) to test H-A3 above.

---

## 2026-10-20 [reference] Summary of the survey's cross-modal transfer section (Fan et al., "Inter-modal Interactions in Multimodal Learning: A Comprehensive Survey", ACM Computing Surveys 37(4), Article 111, 2025; `papers/ACM_Computing_Surveys.pdf`, §5, with §4.3, §6.2, §7)

**Status:** 📚 reference (user request 2026-10-20). Read in full; the methods below are summarised as the survey describes them (original papers not
re-read). Our mapping onto it is the 2026-10-20 "[analysis, literature]" entry.

- **Definition (§5.1).** Cross-modal transfer is a training protocol that moves knowledge from one modality to another so that the model infers
  with a single modality at test time; useful when compute is limited or a sensor is missing. Knowledge is passed through soft labels (logits)
  or feature maps of the other modality during training. The survey frames every multimodal paradigm by two interaction types: **cooperation**
  (inheriting useful complementary information) and **competition** (one modality's information interferes with or blocks the other's).
- **Protocols (Fig. 8).** (a) *Multimodal input transfer* — paired inputs in training: (a1) *unidirectional* (the teacher network is fixed;
  classic KD; "capable modality inheriting": Gupta et al. CVPR 2016 "Cross Modal Distillation for Supervision Transfer", MKE ICCV 2021, Zhao et
  al. CVPR 2020; "large model assisted transfer": TSFT ICCV 2023 regularises a vision model with a fixed text encoder, GPT4Image WWW 2025 feeds
  MLLM-generated descriptive texts to a frozen text encoder); (a2) *bidirectional* (the teacher is also updated — "teacher refinement":
  SUMMIT ICCV 2023, X-Trans2Cap CVPR 2022, C2KD CVPR 2024, Ahmed et al. ECCV 2022). (b) *Unimodal input transfer* — only one modality has data:
  (b1) *aligned transfer* through pre-trained aligned embeddings such as CLIP (text-only captioning: MAGIC, CapDec, DeCap ICLR 2023, MacCap AAAI
  2024; PromptStyler / DPStyler; ImageBind CVPR 2023 and LLM extensions); (b2) *unaligned transfer* without aligned pre-training (alternating
  unimodal adaptation MLA CVPR 2024; Multimodal Pathway CVPR 2024). Table 4 groups cooperation methods as capable modality / large-model assist /
  teacher refinement / aligned embeddings / alternative interaction.
- **Competition (§5.3).** Transfer can fail because of modality heterogeneity — *modality competition* or *modality-specific decisive features*.
  The Modality Focusing Hypothesis (Xue et al. ICLR 2023) uses a modality Venn diagram: *modality-general* decisive features determine whether
  transfer works; *modality-specific* decisive features cause competition. C2KD (Huo et al. CVPR 2024) traces it at the logit level to modality
  imbalance and soft-label misalignment; Liu et al. 2024 (frequency-decoupled KD) find that low-frequency components carry more modality-general
  information. Remedies = *selective inherit*: MMANet CVPR 2023 (margin-aware distillation + modality-aware regularisation for weak modalities),
  inherit low frequencies (Liu et al.), refine the teacher signal with an information bottleneck to keep the modality-general part (Jo et al. 2025).
- **Applications (§5.4).** Medical "incomplete multimodal learning" (missing modalities at inference; mmFormer, MMANet) and autonomous driving
  (LiDAR → camera BEV distillation: DistillBEV ICCV 2023, BEV-LGKD, UniDistill CVPR 2023, SimDistill AAAI 2024, U2MKD) — the general rule: transfer
  the modality-general information and suppress the modality-specific part.
- **Related sections.** §4.3 cross-modal matching competition: *modality preference* (text–text similarity exceeds text–image, captions dominate)
  and *semantic imbalance* (one modality much richer than the other); remedies decorrelation and disentanglement. §6.2 *modality gap narrowing*
  in CLIP space (Liang et al. NeurIPS 2022; CapDec noise injection, DeCap memory projection, C3 mean subtraction). §7 lessons: inter-modal
  interactions are poorly understood (no causal account of cooperation vs competition); **no task-agnostic metric quantifies cooperation /
  competition or links it to performance, notably for cross-modal transfer** (§7.2); unpaired data; MLLM language dominance and hallucination (§7.4).

**Recorded only (user 2026-10-20 "우선 기록만 해둬").** The levers listed in the "[analysis, literature]" entry are deferred, not scheduled:
consensus captions (keep caption elements stable across VLM samplings), selective inherit of the image-predictable part of the teacher plan /
anchors, gradient modulation between the visual contrastive and the text terms, teacher refinement, and reporting the transfer ratio (deployed /
teacher specificity) with the probe ceiling. The NUS retrieval-cost decision (−.006 / −.008 vs the secondary-axis model) waits for the baseline
comparison requested the same day.

---

## 2026-10-20 [9 cells, MS-COCO] Stage PD addendum P: with the **list of the other things** in slot 2, COCO P-TXT passes at both lengths for the first time, but the list axis itself is not slot-specific (P3 fails, its sharing splits between slot 2 and the scene slot; the label gain is spread over all slots)

**Status:** ✅ result (MS-COCO). Same procedure as the NUS entry: addendum P (before any cell); cache `mscoco_clip_tokens_s1_s2list` (slot 2 = v5p
C_other_things, slots 0 / 1 / 3 / 4 = v3; PC1–PC5 pass); `cmds_p_coco/` = the addenda K / L / N COCO K64apG0 commands with cache paths and tag
changed (N44, N39, K64apG0P N44; seeds 42–44); matched OFF = addendum L OFF N44 (text-OFF on s2list bit-identical to `td1_coco_S2cK64G0OFF_N44_s42`,
epochs 0–1; N39 against its e039 as in L). List-mode scorers checked on the 5-epoch smoke (1,000 / 1,000 rows with list elements, matrix diagonal
= A3 R). `post_pd_p.sh coco`: gstrat 129 / 129, permuted matrices 27 / 27, decoding 12 / 12, pin amend8 unchanged. `SUMMARY_P_COCO.md`. n = 3, no test.

| reading (codon, deployed student codes; T .18) | N44 (seeds 42 / 43 / 44) | N39 |
|---|---|---|
| P1 P-A3 (S4 [CI]; axes R > 0) | +.17 [.11, .21] 2; +.21 4; +.24 4 → **fail** (s42) | +.24 3; +.21 3; +.25 4 → **pass** |
| P2 P-TXT Δ S_obj (mean R of primary + list) | +.191 / +.286 / +.315 → **pass** (codeword +.22 / +.27 / +.37) | +.211 / +.190 / +.420 → **pass** |
| P3 list R text / OFF | −.10 / +.24 / +.10 vs −.02 / −.06 / −.03 → **fail** | −.11 / +.16 / +.28 vs −.06 / −.05 / −.07 → **fail** |
| P4 slot-2 nMI, mean over 80 categories, text / OFF | .261 / .267 / .263 vs .178 / .187 / .174 → **pass** | .253 / .266 / .259 vs .185 / .172 / .175 → **pass** |
| P5 permutation (N44) | primary **FOLLOWS** (R[slot 4, primary] +.57 / +.35 / +.82 vs R[slot 1, primary] −.29 / −.39 / −.30); list does **not** move (R[slot 1, list] −.02 / +.15 / +.05 vs R[slot 2, list] +.05 / +.02 / −.19) | — |
| val mAP@R text / OFF / old S2c | .621 / .515 / .625; .602 / .520 / .606; .622 / .517 / .608 | .628 / .523 / .616; .601 / .515 / .622; .616 / .518 / .622 |
| unique code ratio text / OFF | .41–.42 / .21–.22 | .41–.43 / .20–.21 |

Per-axis R (means N44 / N39): primary +.46 / +.46, list +.08 / +.11, activity −.03 / +.06, scene +.32 / +.30. Matrix (codon, N44 mean): slot 1
+.46 −.20 +.08 −.30; slot 2 −.13 **+.08** −.00 +.02; slot 3 ≈ 0 on every axis; slot 4 −.33 **+.17** −.05 **+.32** — the list sharing lands in the scene
slot as much as in slot 2 (as the 2026-10-19 GT-second-object analysis showed). Label nMI per local slot (mean over 80 categories): text .29 / .26 /
.26 / .25 vs OFF .19 / .18 / .18 / .19 (slots 1–4) — the gain is spread over all slots, unlike NUS where sky / clouds / sunset rise only in slot 2
(sunset slot 2 .35–.37 vs .17–.23 elsewhere). Decoding (own slot text / OFF, 3/3 text > OFF on every axis): primary .63 / .54, list .49 / .45 (own-slot
advantage +.010 / +.016 vs −.005), activity .47 / .41, scene .58 / .46. Epoch curves (N44): mAP@R peaks at e019 (.629), S4 plateaus from e019
(+.21), list R peaks at e024–e029 (+.13) and is unstable after (−.005 at e034, +.08 at e044); slot cosine .94 → .70 (OFF ≥ .94). Retrieval vs the
secondary-axis model: N44 mean +.002, N39 mean −.005 (both inside ±.02 per seed); +.08..+.11 over OFF.

**Reading.** The list rule removed the "which object" choice and its content is visible (pilot GT recall .46, precision .91), so text now raises
object information in the deployed codes (P4 as registered) and COCO P-TXT meets the stability rule (both lengths, 3/3; before 2/3 at N44 and 1/3
at N39) — mostly through the primary-object R. But slot specificity needs content the other axes do not carry: on COCO the other objects are also
scene evidence ("kitchen with table") and object information is what every slot already holds, so the list sharing splits between slot 2 and the
scene slot and the label gain is spread over all slots. In cross-modal-transfer terms the list content is modality-general but not distinct
(pilot: shared elements with the scene .21–.29, with the primary .18), whereas the NUS condition axis is both. COCO claim scope stays primary
object + scene (P-A3 at N39, P-TXT at both lengths, permutation FOLLOWS); slot 2 is reported only. Activity remains weakest on both datasets.

---

## 2026-10-20 [analysis, literature] The text-path problems read as cross-modal transfer (Fan et al., "Inter-modal Interactions in Multimodal Learning: A Comprehensive Survey", ACM CSUR 37(4) 111, 2025)

**Status:** 🟡 analysis (user request 2026-10-20; source `papers/ACM_Computing_Surveys.pdf`, §5 cross-modal transfer, §4.3, §6.2, §7). No run.

**Placement.** Our model is the survey's *multimodal-input cross-modal transfer* (Fig. 8a): image + caption in training, image only at test. The
teacher side is *large-model assisted* (§5.2: a multimodal LLM writes descriptive text that a frozen text encoder embeds — the GPT4Image pattern:
Qwen3-VL captions → frozen CLIP text tower → per-slot adapters → caption-routed codes); the transfer is unidirectional KD into the image-only
path (the PD student imitates the caption-routed plan and anchors; text_code_kl / text_hash_ntxent at the code level), inside CLIP's aligned
space (the *aligned transfer* family, Fig. 9).

| survey mechanism | our evidence | status |
|---|---|---|
| Modality-general vs modality-specific decisive features (MFH, Xue et al. ICLR 2023; C2KD, Huo et al. CVPR 2024): only the general part transfers; the specific part competes | secondary object = the VLM's choice: teacher has it (codeword R +.20..+.36, slot-2 router mass 1.72), caption-free student ≈ 0; image-predictable axes keep 56–64 % (probe .74 / .54 vs .30); condition axis (self-consistency .82–.86, AUC .84–.87) transfers on NUS (R +.31..+.60, P1–P5 pass) | explains the secondary failure and the condition success; the general / specific split was measured before training (probe, self-consistency) |
| No transfer mechanism to the inference-time network | D4: caption-routed codes S .14–.24, deployed ≈ 0 (the deployed routing token saw no loss) | fixed by the student router (supervision transfer at an intermediate representation, Gupta et al. CVPR 2016) |
| Modality gap (Liang et al. NeurIPS 2022; gap narrowing CapDec / DeCap / C3, §6.2) | caption mean as deployment query: mAP −.021, unique −.154 (v184); raw image–caption cosine .25–.33 | handled by partial whitening + axis centring (C3-like mean removal) and by a student that learns image-side anchors instead of consuming text vectors |
| Modality competition (Huang et al. ICML 2022; OGM-GE, PMR, G-Blend, §3.3) | per-slot visual instance contrast = 54 % of the gradient, slots ≈ the whole image (slot cos .96 OFF); global-gate shortcut (logit 4.60 → 6.76); retrieval cost of text specificity −.006 / −.008 (NUS) | gate removed (G0); visual-vs-text balance never modulated |
| Semantic imbalance / language prior of the MLLM teacher (§4.3, §7.4) | short axis phrases vs rich images; default phrases ("bright daylight" with the sky visible, sky named in .46–.47 of sky-labelled images before the revision); banned tone word kept (16 / 500); axis captions mutually similar (cos .58–.62) | prompt revision fixed the first; the rest is open |
| Shared space lacks the information (aligned transfer assumes it) | relation words at chance inside frozen CLIP; activity axis weakest (R +.14..+.20, one seed < 0) | open; encoder-level |

**Open levers suggested by the survey (none run).** (1) *Selective inherit* (MMANet; frequency-decoupled KD, Liu et al. 2024; IB refinement of the
teacher signal, Jo et al. 2025): distill only the image-predictable part of the teacher plan / anchors (e.g. weight the plan-KL per image by
teacher–student agreement, or regress the anchors on image features first). (2) Data-level selection of modality-general content: keep only
caption elements stable across VLM samplings (consensus captions; the pilot's self-consistency is the measure). (3) Gradient modulation between
the visual contrastive and the text terms (OGM-GE / PMR style) for the retrieval cost. (4) Teacher refinement (bidirectional KD, C2KD / SUMMIT): let
the caption-routed plan move toward student-reachable plans — risks diluting the text effect. (5) Report the transfer ratio (deployed / teacher
specificity) next to the probe ceiling as the cross-modal transfer quantification the survey (§7.2) says is missing.

---

## 2026-10-20 [9 cells, NUS-WIDE] Stage PD addendum P: with the sky / weather / time / light **condition** axis in slot 2, K64apG0 passes every pre-registered reading at both lengths — the condition slot carries sky / clouds / sunset above text-OFF for the first time, and moves with the caption under the axis permutation

**Status:** ✅ result (NUS-WIDE; COCO list axis pending). Pre-registration `stagePD/PREREGISTRATION.md` addendum P (before any cell). Cache
`nuswide_clip_tokens_s1_s2cond` (slot 2 = v5d condition, slot 4 = v5d scene, slots 0 / 1 / 3 = v3). Cells `cmds_p/` = the addenda L / M / N NUS
K64apG0 commands with only the cache paths and tag changed: K64apG0 N9 and N14, K64apG0P N9 (`--text_slot_permutation 1,2,3,0`), seeds 42–44;
matched text-OFF = the addenda L / M OFF cells (text-OFF on s2cond bit-identical to `td1_nus_S2cK64G0OFF_N9_s42`, epochs 0–1), re-scored with the
new axis. Scoring `post_pd_p.sh nus` (counts: gstrat 45 / 45, permuted matrices 6 / 6, decoding 12 / 12; source pin amend8 unchanged); scorer
changes checked first (`pc_p.sh`: default modes reproduce the stored L / N gstrat, matrix and decoding outputs exactly, label nMI within 1e-4 of
diag5; the condition modes read C_condition). Reducer `summarize_pd_p.py` → `SUMMARY_P_NUS.md`. n = 3, no test.

| reading (codon level, deployed student codes) | N9 (seeds 42 / 43 / 44) | N14 |
|---|---|---|
| P1 P-A3: S4 [CI], axes with R > 0 | +.49 [.43, .57] 4; +.47 [.42, .55] 4; +.43 [.37, .50] 3 → **pass** | +.40 3; +.42 4; +.41 4 → **pass** |
| P2 P-TXT: Δ S_obj (primary R) text − OFF, T .15 | +.84 / +.82 / +.56 → **pass** (codeword +.47 / +.83 / +.69) | +.57 / +.40 / +.56 → **pass** |
| P3 condition R text / OFF | +.39 / +.31 / +.60 vs +.02 / −.01 / −.00 → **pass** | +.51 / +.51 / +.46 vs −.09 / −.01 / −.08 → **pass** |
| P4 label nMI of the slot-2 codon text / OFF (3/3 each) | sky .305 / .222, clouds .290 / .215, sunset .366 / .201 → **pass** | sky .303 / .202, clouds .274 / .194, sunset .348 / .219 → **pass** |
| P5 permutation (N9) | R[slot 4, primary] +.64 / +.90 / +.80 vs R[slot 1, primary] −.84 / −.83 / −.88 → **FOLLOWS**; R[slot 1, condition] +.47 / +.67 / +.64 vs R[slot 2, condition] −.14 / −.26 / −.21 → **moves** | — |
| val mAP@R text / OFF / old S2c (secondary axis) | .706 / .662 / .709; .709 / .665 / .714; .703 / .652 / .714 | .701 / .632 / .708; .706 / .638 / .709; .696 / .635 / .708 |
| unique code ratio text / OFF | .525 / .357; .539 / .356; .539 / .351 | .555 / .328; .546 / .319; .543 / .315 |

Per-axis R (N9 / N14 means): primary +.72 / +.59, condition +.43 / +.49, activity +.20 / +.14 (s44 N9 −.10, s42 N14 −.01), scene +.52 / +.41. Slot × axis
matrix (codon, mean; rows slots 1–4, columns primary / condition / activity / scene): N9 slot 1 +.72 −.24 +.36 −.16, slot 2 −.64 **+.43** −.72 −.45,
slot 3 −.08 −.20 +.20 −.03, slot 4 −.25 −.07 −.04 **+.52**; OFF all within ±.16. Codon → word decoding (concept mAP, own slot text / OFF, 3/3 text >
OFF on every axis at both lengths): condition .712 / .641 (N9), .723 / .638 (N14), own-slot advantage +.066 / +.072 vs −.006; primary .467 / .410,
scene .484 / .417, activity .427 / .417. Epoch curves (N14 means): mAP@R .716 → .712 → .701 (e004 → e009 → e014), codon S4 +.38 → +.41 → +.41,
R(condition) +.41 → +.51 → +.49; slot-token cosine .66 → .59 (OFF .97 → .96). Codebook-mean sibling (no student) stays near zero (S4 −.18 to +.07).

**Reading.** On NUS-WIDE the replacement does what the 2026-10-19 analysis predicted: a slot-2 axis that the image determines is learned by the
caption-free student — the condition R (+.31 to +.60) is at the scene axis's level, whereas the old secondary-object axis was ≈ 0 in deployment —
and slot 2 now carries the label concepts sky / clouds / sunset above text-OFF on 3 / 3 seeds at both lengths (before: at the OFF level in every
slot). The axis permutation moves both the primary-object role and the condition role with the caption, so the slot roles come from the text. The
primary-object P-TXT margin is larger than with the secondary axis (N9 +.56..+.84 vs +.38..+.53 before); part of this is that slot 2 no longer
holds object information (R[slot 2, primary] −.64), which lowers the other-slot lift in the primary-axis ratio. Costs: val mAP@R −.003 to −.013 per
seed vs the secondary-axis model (N9 mean −.006, N14 −.008, at the plan's −.008 user-judgement boundary); still +.04 / +.07 over OFF. The activity
axis stays the weakest (its sharing sits in slot 1 as much as in slot 3).

---

## 2026-10-20 [captions, no training] Slot-2 axis pilots (addendum O + amendment O-1): the sky / weather / time / light **condition** axis passes all five gates on NUS-WIDE after one prompt revision; Flickr25K passes four, and G3 fails only through the pre-registered scene rule; for COCO a **list of the other things** beats the single secondary object

**Status:** 🟡 captions only (user decision 2026-10-20: Flickr25K / NUS-WIDE slot 2 = condition axis; per-dataset axes; COCO axis open). Pre-registration
`stagePD/PREREGISTRATION.md` addendum O (before generation) and amendment O-1 (before the revision). Tool `tools/qwen3_s2_axes.py` (+ v5c / v5o / v5d /
v5p, `--sample_seed`), prompts `stageS2/prompt_s2_v5{c,o,d,p}.txt`, evaluation `stagePD/diag6/pilot_slot2_eval.py` (outputs `eval_*.json` round 0,
`eval1_*.json` round 1). 500 pilot training images per dataset (seed 20261009), Qwen3-VL-8B greedy + one sampled rerun; baselines = the S2 v3 captions of the
same images (greedy file + a sampled rerun). Labels evaluation-only. n = 500, no test.

**Round 0 (v5c: condition replaces the secondary object; scene without sky / weather / time / light).** Flickr G2 fail (top phrase "indoor artificial
light" .306), G3 fail; NUS G2 fail ("bright daylight" .356), G3 fail; G1 / G4 / G5 pass. G3 failed because the scene rule chose option A (v5c scene
condition-regex hits .062 / .052 > .05, mostly the tone word "dark"), and against the v3 scene the condition shares an element on .134 / .140 > .10.
The condition said "bright daylight" while the sky was visible: sky-labelled images named the sky in .46 / .47.

**Round 1 (v5d: describe the sky whenever any is visible; light source only without sky; no mist / brightness words in the scene).**

| field (n = 500) | top phrase | distinct elements | eff. rank | self-consistency (Jaccard) | image AUC |
|---|---|---|---|---|---|
| Flickr v3 secondary / v3 scene | .014 / .010 | 409 / 294 | 284 / 243 | .710 / .686 | .767 / .816 |
| Flickr condition r0 → r1 | .306 → .112 | 38 → 102 | 34 → 83 | .917 → .815 | .866 → .842 |
| Flickr v5d scene | .014 | 302 | 248 | .668 | .800 |
| NUS v3 secondary / v3 scene | .022 / .010 | 305 / 221 | 257 / 218 | .688 / .690 | .769 / .889 |
| NUS condition r0 → r1 | .356 → .170 | 68 → 85 | 53 → 66 | .854 → .864 | .866 → .873 |
| NUS v5d scene | .022 | 233 | 227 | .648 | .868 |

Gates round 1: **NUS all pass** (G1 0 failures, 4 words; G2 .170 / 85; scene option **B** — head kept .552, Jaccard .648 ≥ .640, regex hits .038; G3
cosine .667 ≤ .740, shared .050 ≤ .10; G4 .864 vs .688; G5 .873 vs .769). **Flickr** G1 / G2 (.112 / 102) / G4 (.815 vs .710) / G5 (.842 vs .767) pass, **G3
fails**: option A by regex hits .052 > .05 (26 of 500 scene phrases: "dark" 16 — the VLM kept the banned tone word —, "sky" 8 of which "skyline" 2,
"lights" 1); against the v3 scene the shared-element share is .192. Under option B the condition would pass G3 (cosine .684, shared .082).
Label coverage / precision of the round-1 condition field (any v3 local field): Flickr sky .88 / .87 (.28 / .94), clouds .79 / .64 (.23 / .78), sunset
.63 / .97 (.18 / 1.00), night .73 / .58 (.50 / .47); NUS sky .94 / .67 (.27 / .82), clouds .60 / .60 (.17 / .83), sunset .91 / .53 (.25 / .55). Top
round-1 phrases: Flickr "indoor lamp light" 56, "daylight in shade" 34, "overcast sky" 32; NUS "clear sky in daytime" 85, "overcast sky" 68, "partly
cloudy sky" 33. The v5d scene keeps the v3 scene's head noun on .50 / .55 (same-image cosine .86) and is slightly less self-consistent (−.02 / −.04).

**COCO (no gate).** v5c condition: top .362, 31 elements, eff. rank 20 (few states, as predicted; COCO labels carry none of it). v5o people: "no people"
.518, eff. rank 17. List of the other things (v5o → v5p without surfaces): recall of the non-primary GT categories .391 → **.456** (v3 secondary .168),
precision .938 → .914 (.956), Jaccard .796 → .790 (.746), AUC .859 → .838 (.795), elements shared with the scene .466 → .206 (v5p scene) / .290 (v3
scene), with the primary .168 → .182.

**Reading.** The condition axis is what the 2026-10-19 analysis predicted: determined by the image (self-consistency .82–.86 vs .69–.71 for the secondary
object; AUC .84–.87 vs .77), and it names the label concepts sky / clouds / sunset / night 2–5× more often than any current caption. Its weak points are
the expected ones — few states (eff. rank 66–83 vs 220–280) and precision .53–.67 on NUS sky / clouds / sunset (NUS tags are incomplete). The
remaining Flickr failure is the pre-registered scene rule, decided by tone words the VLM kept despite the ban; whether Flickr uses the v5d scene
(option B) is a user decision. For COCO the list rule removes the "which object" choice: 2.7× the GT recall of the single secondary object at
similar precision, with modestly higher self-consistency and AUC.

**Follow-up (same day, preparation only).** Full v5d generation done (NUS 10,500 / Flickr 6,500 rows; 14 / 2 rows left with a parse problem →
has_text false). NUS caption file = v3 global / primary / activity + v5d condition + v5d scene (option B) (`diag6/merge_slot2_captions.py`); cache
`nuswide_clip_tokens_s1_s2cond` built with `build_s2cap_cache.py --fields …C_condition…` (positive controls PC1–PC5 pass; has_text 10,485; slots
0 / 1 / 3 equal the s2cap cache up to float16 encoder noise, min cosine 1.000000). Smokes (seed 42): text-OFF on the new cache is bit-identical
to `td1_nus_S2cK64G0OFF_N9_s42` (epochs 0–1, 17 / 17 train columns), so the matched-OFF cells of addenda L / M are reused; text-ON 5-epoch smoke
fills the eval columns and writes `epoch_ckpt/e004` (one seed, epoch 4: val mAP@R .7207 vs .7121 for the old K64apG0, unique .512 vs .479 —
a smoke, not a result). Cell commands `stagePD/cmds_p/` (K64apG0 N9 / N14, axis-permutation N9; 3 seeds) wait for the user's go and addendum P.

---

## 2026-10-19 [analysis, no training] Is a "sky / weather / time / lighting" axis the background axis we removed before? History check

**Status:** 🟡 analysis (user question 2026-10-19). Sources: PROJECT_LOG 2026-08-10 (6 → 5 slots) and its slot-health / caption-dimensionality
entries; MODI 2026-10-09 (Stage S2-0) and 2026-10-10 (Stage S2); new: effective rank of the S2 caption axes (training rows, centred CLIP text
features).

- **What was removed.** 2026-08-10 dropped the sixth slot, `scene_type` (V4 captions), to reach 30 bits: deleting it improved held-out label
  decoding on 4/4 datasets and retrieval on COCO (+.0081) and CIFAR (+.0058) but cost Flickr −.0139 and NUS −.0025 (the datasets whose labels
  are scene/stuff). Recorded weaknesses of that slot: the lowest caption dimensionality (eff. rank 58.5 of 512), starvation on CIFAR (45 % of
  images with zero routed patches; codon then copied from the global codeword at gate .99), and a label-decoding metric later shown invalid on
  single-label data.
- **What came back.** S2-0 (2026-10-09) put the old scene captions — lighting/time words in 52–66 % of rows — into slot 4: scene specificity
  passed on Flickr only, NUS retrieval −.012. S2 (2026-10-10) redefined slot 4 as the place type (time/weather allowed only as a modifier) and
  that axis now works (deployed R +.30, permutation FOLLOWS, decoding above OFF). The current S2 scene axis is still the lowest-dimensional
  (eff. rank 77 / 71 / 91 vs 107–167 for the other axes on COCO / NUS / Flickr), so low dimensionality alone is not fatal.
- **Reading.** The proposed axis is not the removed one, but it is the condition half of what the old scene captions mixed in, and three recorded
  failure causes apply to it: very few distinct states (lower dimensionality than the scene axis), many "not applicable" images (indoor, COCO) —
  the starved-slot pattern — and competition with the restored scene slot for the same background patches (the S2-0 pattern of an axis
  overlapping its neighbour). In its favour: the background slot's removal cost retrieval exactly on Flickr and NUS, whose labels carry these
  concepts. A pilot would need explicit gates for state count / dimensionality, not-applicable share, caption overlap with the scene axis, and
  (after training) slot-2 vs slot-4 routing overlap. The safest alternative is the 2026-10-09 decision: conditions as modifiers in the scene
  phrase, slot 2 kept and excluded from the claim.

---

## 2026-10-19 [analysis, no training] A "relation of the main object to its surroundings" axis instead of the secondary object: it would duplicate the existing activity/relation axis and is the least image-predictable content measured

**Status:** 🟡 analysis (user question 2026-10-19). From the existing S2 activity/relation captions (no new captions): 82 % (COCO) / 85 % (NUS)
already contain a relation word (next to / beside 2,194 / 3,103, on 1,923 / 1,352, with, in, at, holding, above, riding …); the related
surrounding object equals the secondary-object head noun in 40 % / 41 % of them and the scene head in 10 % / 16 %. Image predictability (logistic
probe from frozen-CLIP global features, chance-normalised): relation type .23 / .17, related object .25 / .19, relation + object .18 / .14 — below
the secondary object (.30 / .18) and far below the primary object (.74 / .59) and scene (.54 / .45). Earlier evidence agrees: relation foils are at
chance in frozen CLIP (2026-09-15), and the activity/relation axis is the weakest transferred axis (deployed decoding diagonal barely above the
other slots; permutation R +.13 / +.25). Reading: the proposed axis is mostly what slot 3 already encodes, and the part it would add (which
surrounding object) carries the same choice ambiguity that sank the secondary axis. A constrained variant ("what the main object stands on or is
in" — support surface) is determinate but overlaps the scene/material content of slot 4. Descriptive, no test.

---

## 2026-10-19 [analysis, no training] Dataset label taxonomy and a replacement concept for the secondary-object axis: "sky / weather / time of day / lighting" is frequent in the NUS-WIDE and Flickr25K labels, highly image-predictable, almost never mentioned by the current captions and not carried by any code slot beyond the text-free level; COCO's labels are objects only

**Status:** 🟡 analysis (user request 2026-10-19). Script `stagePD/diag5/label_concepts.py` (labels from `setting1/train.txt`, used for analysis
only, never as a training input). Taxonomy (assigned by hand): OBJECT, PERSON_ATTR, STUFF, PLACE, TIME_LIGHT, PHOTO.

| dataset | label types (share of training images with ≥ 1 label of the type) |
|---|---|
| MS-COCO (80) | OBJECT 1.00 (person .55, chair .11, car .10, dining table .10, cup .08 …) |
| NUS-WIDE (21) | STUFF .80 (sky .54, clouds .41, water .34, grass .15, plants .13, rocks .10, snow .08, tree .08), PLACE .51 (lake, ocean, buildings, beach, mountain, road), OBJECT .32 (animal, window, flowers, vehicle), PERSON .12, PHOTO .11 (reflection), TIME_LIGHT .11 (sunset) |
| Flickr25K (24) | PLACE .74 (structures, indoor, sea, lake, river), STUFF .52 (plant_life, sky, tree, clouds, water), PERSON_ATTR .41 (people, female, male, baby), OBJECT .34, TIME_LIGHT .18 (night, sunset), PHOTO .15 (portrait) |

**Caption coverage** (images carrying the label whose S2 caption of each axis names the concept; P / S / A / Sc; none = no axis): NUS sky .00 /
.01 / .03 / .24, none .74; clouds none .85; sunset none .63; Flickr sky none .72, clouds .74, sunset .83, night .47, portrait .91, female / male
.55 / .57; water, snow, grass are named mostly by the scene caption (.53–.70). Across all five caption fields, sky / time / weather / light words
appear in 2–6 % of COCO, 9–24 % of NUS and 4–17 % of Flickr images. Image predictability (logistic probe AUC from frozen-CLIP global features):
sky .91 / .96, clouds .89 / .96, sunset .96 / .92, night .93 (NUS / Flickr).

**Code carriage** (K64apG0 vs matched OFF, held-out rows; normalised mutual information of label and slot codon minus its shuffled-label value;
slots global / 1 primary / 2 secondary / 3 activity / 4 scene): NUS OBJECT .53 / .50 / .37 / .39 / .35 (OFF .54 / .37 / .36 / .36 / .39); STUFF
.29 / .28 / .27 / .29 / .32 (OFF .29 / .28 / .27 / .27 / .27) — the scene slot carries water (.50 vs OFF ≤ .41), snow (.40 vs .30), beach
(.46 vs .31); sky .23–.27, clouds .20–.25, sunset .16–.24 stay at the OFF level in every slot; the secondary slot adds nothing over OFF. COCO
OBJECT .34 / .31 / .28 / .30 / .26 (OFF .35 / .20 / .20 / .20 / .21); person is carried by the primary slot (.46).

**Reading.** A concept that is (i) visible and fixed by the image rather than chosen, (ii) frequent in the retrieval labels, (iii) predictable
from the image, (iv) absent from the current captions and (v) not carried by any slot exists for NUS and Flickr: the sky / weather / time-of-day /
lighting state of the image. Second tier: person attributes (Flickr female / male uncovered .55 / .57; overlaps the primary axis), photographic
framing (portrait, reflection; narrow). Ground materials (water, snow, grass) are already the scene slot's content. COCO's labels contain no such
concept, so the axis would not serve COCO retrieval. Using the label taxonomy to choose an axis is a design input; the caption prompt must stay
generic (no label words) for the unsupervised claim.

---

## 2026-10-19 [analysis, no training] Replacement candidates for the secondary-object axis and a prediction for an "image-determined second object" caption rule: no candidate is as image-predictable as the primary object or the scene; the GT second-largest object is only slightly more predictable than the VLM's secondary choice and is currently absorbed by the scene slot

**Status:** 🟡 analysis (user request 2026-10-19). Scripts `stagePD/diag4/` (`axis_candidates.py`, `gt_second_targets.py`, `gt_pair_lift.py`,
`run_diag4.sh`); COCO labels used for evaluation only. Premise (2026-10-17): the caption-free student keeps what the image predicts.

**Image-predictability** (multinomial logistic probe from frozen-CLIP features; 9,000 / 9,450 training rows → 1,000 / 1,050 held-out rows;
chance-normalised balanced accuracy, 0 = chance, 1 = perfect; top-30 classes + other):

| axis | COCO global / patch-mean | NUS global / patch-mean | NMI with primary / scene caption (COCO) |
|---|---|---|---|
| caption primary object (reference; student keeps 56–64 %) | .735 / .632 | .594 / .502 | — |
| caption scene (reference; 57 %) | .541 / .589 | .448 / .413 | — |
| caption activity | .338 / .240 | .261 / .210 | .25 / .23 |
| caption secondary object (student keeps ≈ 0 %) | .298 / .223 | .182 / .175 | .20 / .22 |
| object named inside the activity phrase | .295 | .148 | — |
| caption colour of the primary object | .079 / .122 | .233 / .174 | .12 / .10 |
| GT second-largest object category (none 22 %) | .319 / .352 | — | .25 / .30 |
| GT person count (0 / 1 / 2 / 3+) | .631 / .585 | — | .22 / .10 |
| GT number of categories (1 / 2 / 3 / 4+) | .464 / .409 | — | .11 / .09 |
| GT primary-object count (1 / 2 / 3–5 / 6+) | .380 / .322 | — | .07 / .05 |
| GT primary-object size (<5 / 5–20 / 20–50 / >50 %) | .355 / .335 | — | .05 / .07 |

**The current K64apG0 model and the GT second object** (COCO N44 finals): router mass on its mask (chance 1; slots 1–4) teacher 0.96 /
1.25 / 1.09 / 0.85, student 1.09 / 1.14 / 1.03 / 0.83 (for the VLM-named secondary object: teacher slot 2 1.72, student 1.22). Pairs sharing
the GT second object but not the GT primary (22,213 pairs): codon R per slot 1–4 −.44 / −.10 / +.14 / +.31; −.04 / +.03 / +.02 / −.01;
−.55 / +.21 / +.03 / +.20 (OFF: all within ±.14) — the sharing lands mostly in the scene slot.

**Reading.** (1) Of the explicit, image-determined details, only person count (.63) approaches the primary object's predictability; it is
COCO-specific and partly redundant with the primary axis (NMI .22). Counts, sizes and scene complexity are moderately predictable (.36–.46) and
non-redundant (NMI ≤ .11) but quantitative rather than semantic; colour and the activity's object are near the secondary axis's level. (2) A
"second-largest object" rule makes the referent determinate but its category is only slightly more predictable from frozen CLIP (.32–.35 vs
.22–.30); 22 % of COCO images have no second category (NUS more, scenery) so a fallback reintroduces choice; and the current codes already put
that object with the scene slot, so the new axis risks redundancy with the scene axis. Predicted effect of the rule change: teacher–student
agreement on slot 2 and the pair count rise, deployed secondary R rises from ≈ 0 to a modest level, still below the primary and scene axes.
Not verified; a 500-image VLM pilot (self-consistency, probe, caption cosine) would test the prerequisites before any training.

---

## 2026-10-17 [analysis, no training] Three diagnoses of the K64apG0 candidate: (1) the secondary-object axis is learned by the caption-routed teacher but is NOT carried to the deployed (caption-free) codes — the student cannot tell from the image which of the non-primary objects the caption named; (2) COCO's codon-level P-TXT misses because of that axis plus measurement noise of 1,000 validation rows (the primary-object axis alone passes 2/3 codon, 3/3 codeword); (3) the image-similarity → code-similarity relation is stable across seeds in aggregate and for the most similar pairs, moderately variable at the level of individual neighbours

**Status:** 🟡 analysis (user request 2026-10-17). Scripts: `stagePD/secondary_axis_diag.py`, `stagePD/diag2/build_s2_axis_targets.py` +
`stageS0/d7c_router_mass.py` (COCO labels evaluation-only), `stagePD/diag2/run_diag2.sh` (secondary axis re-scored on restricted pair sets),
`stagePD/seed_stability.py` (`diag3/`). Checkpoints: K64apG0 / K64G0OFF / K64ap finals, COCO N44 and NUS N9, seeds 42–44. Descriptive, n = 3, no test.

**(1) Secondary-object axis.**

| reading | COCO | NUS |
|---|---|---|
| caption kinds (training rows): DIFF / SAME head noun as primary / head inside the primary phrase | .87 / .09 / .04 | .86 / .10 / .03 |
| top secondary head nouns (validation) | fence, sign, woman, man, pole, person, child, car, chair, dog | tree, rock, boat, fence, pole, building, sign, flower, cloud, mountain |
| secondary heads that are frequent primary heads (top 30) | .26 | .42 |
| caption cosine: primary–secondary / secondary–activity / primary–scene | .70 / .76 / .63 | .73 / .78 / .66 |
| COCO: named category present in the ground truth, primary / secondary | .59 / .54 | — |
| secondary pairs that also share a primary element | .18 | .08 |
| **codeword R, caption-routed teacher vs deployed student (secondary)** | **+.36 / +.28 / +.20 → −.05 / −.17 / +.14** | **+.31 / +.36 / +.29 → −.03 / −.08 / +.16** |
| same, primary (transfer) | .93 → .52 (56 %) | .67 → .42 (64 %) |
| COCO router mass on the secondary object's mask (chance 1; slots 1–4), teacher vs student | 0.72 / **1.72** / 1.04 / 0.72 → 1.14 / **1.22** / 1.00 / 0.77 | — |
| COCO router mass on the primary object's mask, teacher vs student | **2.08** / 0.84 / 0.78 / 0.53 → **1.79** / 0.94 / 0.86 / 0.57 | — |
| secondary codon R, plain / axis-exclusive pairs / DIFF-only images (text; OFF in brackets) | −.02 −.07 +.27 / +.07 +.13 +.41 (OFF +.07 −.03 −.08) / +.03 −.09 +.26 | −.00 +.05 +.17 / +.13 +.27 +.33 (OFF −.04 +.08 +.03) / +.05 +.05 +.09 |

Reading: the captions name a secondary object that is visible about as often as the primary one, and the caption-routed teacher puts slot 2 on
it (mass 1.72, codeword R +.20…+.36 on every seed). The caption-free student keeps 56–64 % of the primary-object and scene specificity but
none of the secondary one, and its slot 2 barely prefers the secondary object (1.22 vs slot 1 1.14). The secondary object is the VLM's choice
among many background objects (fence, sign, pole, tree, rock); the image alone does not say which one was chosen, so the student cannot copy
that part of the teacher's routing. Removing pairs that also share other-axis elements uncovers a small text-dependent secondary signal (COCO
+.07…+.41 vs OFF ≈ 0; NUS +.13…+.33); removing SAME-category images does not help, so duplicates of the primary object are not the cause.

**(2) Why COCO's codon-level P-TXT misses (N44: +.156 / +.290 / +.261, T .18; N39: +.053 / +.014 / +.253).**

| COCO, text − matched OFF | primary | secondary | S_obj (mean) |
|---|---|---|---|
| N44 codon | +.371 / +.597 / +.153 | −.060 / −.018 / +.369 | +.156 / +.290 / +.261 |
| N44 codeword | +.501 / +.658 / +.276 | −.116 / −.109 / +.241 | +.192 / +.274 / +.259 |
| N39 codon | +.314 / +.086 / +.521 | −.208 / −.057 / −.015 | +.053 / +.014 / +.253 |

(a) The pre-registered COCO endpoint averages the primary and secondary axes; the secondary axis is near zero or negative on 2/3 seeds at N44 and
3/3 at N39 (finding 1), which alone takes seed 42 under T. NUS's endpoint is the primary axis only. (b) Measurement noise: the image-bootstrap 95 %
half-width of a per-axis codon R on 1,000 COCO validation rows is ±.14–.19 (text) and ±.09–.14 (OFF), so a single seed's ΔS_obj carries roughly
±.13; the seed spread (.156–.290) is within it. Illustration (not a test): with the observed mean .236 and seed SD .071, about half of all
3-seed sets would clear .18 on every seed; NUS's .45 (3× T) clears it essentially always. (c) The codon stage loses part of the codeword-level
effect (primary s42 +.50 → +.37; codewords per codon 1.21). (d) N39's last checkpoint dips on the secondary axis (e34 S_obj .18 / .22 / .31 →
e39 .10 / .07 / .24). The primary-object axis alone would pass 2/3 (codon) and 3/3 (codeword) at N44 — a post-hoc observation, not a verdict.

**(3) Seed stability of image-similarity → code-similarity** (deployed codes; 1,000 / 1,050 validation rows; H = share of equal bases of
the 15-base code; image similarity = frozen-CLIP global cosine, identical for all seeds).

| arm | H in CLIP top 0.5 % / 2–5 % / bottom 50 % (seed SD) | Spearman(H, CLIP) per seed | seed-to-seed Spearman of H, all pairs / top-2 % pairs | top-2 % pairs: P(same slot-1 codon in seed t ∣ same in s), base rate, κ | neighbours (≤ 3 bases) Jaccard |
|---|---|---|---|---|---|
| COCO K64apG0 | .74 (.016) / .40 (.009) / .23 (.004) | .23 / .24 / .22 | .36–.37 / .78–.79 | .76–.80, .33–.35, .63–.66 | .35–.37 |
| COCO K64ap (gate on) | .77 (.010) / .42 (.001) / .22 (.002) | .26 / .26 / .24 | .39–.41 / .80–.81 | .71–.77, .30–.35, .57–.64 | .40–.41 |
| COCO matched OFF | .62 (.013) / .40 (.005) / .31 (.003) | .06 / .08 / .11 | .39–.43 / .61–.67 | .65–.71, .27, .50–.56 | .40–.44 |
| NUS K64apG0 | .60 (.001) / .39 (.005) / .23 (.003) | .23 / .23 / .22 | .44–.45 / .70–.74 | .51–.56, .22–.23, .37–.41 | .24–.27 |
| NUS matched OFF | .55 (.014) / .35 (.006) / .24 (.003) | .15 / .14 / .12 | .29–.34 / .59–.66 | .56–.62, .17, .47–.50 | .32–.33 |

Reading: the relation "more similar images → more shared bases" is reproduced by every seed with an across-seed SD ≤ .016 at every similarity
level. For the most similar pairs the seeds agree well (rank correlation of code similarity .78–.79 COCO, .70–.74 NUS; a similar pair that
shares its slot-1 codon in one seed shares it in another with probability .76–.80 vs a base rate of .33 on COCO). Over all pairs the agreement is
moderate (.36–.45), because most pairs are dissimilar and their few shared bases are chance; individual neighbour sets overlap by a third
(Jaccard .25–.37). The text model's codes follow image similarity three times more closely than the OFF codes (.22–.24 vs .06–.11 on COCO) and
are more seed-consistent for similar pairs. The seed variation of the per-axis R (finding 2) is therefore not a seed-unstable similarity
structure; it comes from which element-sharing pairs of moderate similarity land on the same slot code.

---

## 2026-10-16 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum N: plan step 2 and the axis-permutation control both pass. (A) Codon → caption-word decoding of the deployed codes beats the matched text-OFF on the object axes on 3/3 seeds and puts each axis in its own slot (COCO N44, NUS N9 pre-registered; NUS N14, COCO N39 reported). (C) With the captions cyclically shifted over the slots, the slot-specific code MOVES with the caption on COCO and NUS (primary object to slot 4, scene to slot 3) — the slot's role is set by the text

**Status:** 🟢 A: pre-registered reading (a) on COCO N44 and NUS N9 (and on both reported lengths). 🟢 C: pre-registered reading FOLLOWS on COCO N44
and NUS N9 (scene secondary reading follows too). Pre-registration: addendum N (written before any endpoint decoding and before the permutation
cells; the decoder was tool-checked on a non-endpoint checkpoint, K64ap COCO N44 s42). New source (C only): `--text_slot_permutation`
(model + config), `tests/test_text_slot_permutation.py` (13), mutants M46–M51; full suite 1698 passed, 38 known failures, 0 new; mutants 51/51;
pin `stagePD/SOURCE_DIGESTS_amend8.txt`. Smoke PDNsmoke passed. 6 cells rc 0; post 39/39 matrix directories, 30/30 decodings, pin unchanged.

**A. Codon → word decoding** (`codon_word_decoding.py`: frequency dictionary P(word | slot-m codon) on 9,000 training rows, per-image AP of the
word ranking on 1,000 held-out rows; distinctive S2-axis vocabularies of 62 / 39 / 77 / 100 words on COCO). Object axes = COCO primary +
secondary, NUS primary.

| dataset, length | own-slot object decoding text / OFF / Δ (s42; s43; s44) | A1 (Δ ≥ .010) | own-slot advantage, text − OFF | A2 | reading |
|---|---|---|---|---|---|
| COCO N44 | .593/.504/+.089; .571/.499/+.073; .572/.492/+.081 | 3/3 | +.072 / +.062 / +.080 | pass | (a) |
| NUS N9 | .470/.447/+.022; .498/.446/+.052; .484/.454/+.031 | 3/3 | +.045 / +.071 / +.057 | pass | (a) |
| NUS N14 (reported) | Δ +.062 / +.048 / +.080 | 3/3 | +.063 / +.063 / +.092 | pass | (a) |
| COCO N39 (reported) | Δ +.069 / +.058 / +.088 | 3/3 | +.044 / +.044 / +.064 | pass | (a) |

COCO N44 decoding matrix (codon, seed means; rows slots 1–4; columns primary / secondary / activity / scene): text .673 .473 .475 .501 |
.567 .485 .445 .525 | .581 .473 .473 .535 | .526 .457 .424 .587; OFF ≈ .556 .45 .42 .467 in every row (no slot role); shuffled floor .14–.24. The text
model's slot 1 reads primary-object words better than any OFF slot (.673 vs .555); slot 4 reads scene words best (.587 vs OFF .468). The
secondary-object and activity diagonals barely rise (NUS secondary: text .519 vs OFF .525). Contrast with 2026-09-21 (Flickr, older recipe):
text .354 vs no-text .357.

**C. Axis-permutation control** (K64apG0P = K64apG0 + `--text_slot_permutation 1,2,3,0`: slot 1 ← secondary object, slot 2 ← activity,
slot 3 ← scene, slot 4 ← primary object; codon-level slot × axis R from `slot_axis_matrix.py`, diagonal = A3 R, checked).

| dataset | R[slot 4, primary] permuted | R[slot 1, primary] permuted | R[slot 1, primary] unpermuted | reading | scene R[slot 3] vs R[slot 4], permuted | mAP@R permuted / unpermuted |
|---|---|---|---|---|---|---|
| COCO N44 | +.480 / +.499 / +.546 | −.204 / −.331 / −.378 | +.420 / +.679 / +.176 | FOLLOWS | +.24 > −.15; +.47 > −.48; +.44 > −.22 | .6206 / .6129 |
| NUS N9 | +.480 / +.417 / +.451 | −.277 / −.093 / −.245 | +.515 / +.316 / +.459 | FOLLOWS | +.33 > −.18; +.21 > −.15; +.38 > −.25 | .7095 / .7121 |

Slot × axis matrices (codon R, seed means; rows slots 1–4; columns primary / secondary / activity / scene):
COCO permuted −.30 −.06 −.19 −.14 | −.03 +.03 **+.13** −.03 | −.28 −.01 −.01 **+.38** | **+.51** +.03 +.06 −.28;
COCO unpermuted **+.43** +.08 +.11 −.19 | −.16 +.06 −.14 −.08 | −.02 −.01 **+.13** −.07 | −.34 −.16 −.12 **+.30**;
NUS permuted −.21 +.01 −.14 −.12 | −.02 −.01 **+.25** −.03 | −.31 −.01 −.35 **+.30** | **+.45** +.01 +.17 −.19;
NUS unpermuted **+.43** +.05 +.16 −.13 | −.12 +.07 −.17 −.12 | −.15 −.13 **+.13** −.11 | −.23 −.00 −.16 **+.31**.
The activity axis follows too (slot 3 → slot 2: COCO +.13 → +.13, NUS +.13 → +.25); the secondary-object axis stays weak in every slot. Decoding of
the permuted finals: the best slot for primary-object words is slot 4 and for scene words slot 3 on 6/6 seeds; primary words read from slot 4 at
.668–.683 (COCO) vs slot 1 .558–.569. Epoch curve (COCO permuted, seed means): R[slot 4, primary] +.17 (e4) → +.42 (e19) → +.51 (e44), R[slot 1,
primary] −.06 → −.30; NUS +.39 (e4) → +.45 (e9).

**Reading.** Together with addenda L/M this completes the plan's claim ladder on NUS and most of it on COCO: (1) the deployed codes are
slot-specific (P-A3); (2) the object-axis specificity is absent without text (P-TXT: NUS 3/3 at two lengths; COCO 2/3 codon / 3/3 codeword at
N44); (3) WHICH slot carries an axis is decided by which caption the slot receives (permutation: FOLLOWS on both datasets, effect sizes as large as
the unpermuted ones, retrieval unchanged); (4) a person can read the axis element off the slot's codon better than off a text-free model's code
(step 2). The effect is carried by the primary-object and scene axes (and activity under permutation); the secondary-object axis carries little
in any slot. Methodology grounding: `stagePD/REFERENCES_validation_protocol.md` (lift/PMI, MIG/SAP/DCI, control tasks, label-randomisation,
probing, Codebook Features, privileged information); no precedent was found for retraining with the supervision-to-slot assignment permuted.
Descriptive, n = 3, no test; one cyclic permutation of 23.

---

## 2026-10-16 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum M: NUS N14 — K64apG0 passes P-TXT against its matched text-OFF on 3/3 seeds again (codon +.350 / +.367 / +.519, T .15); with N9 (addendum L) the NUS stability rule holds at both lengths

**Status:** 🟢 pre-registered (addendum M): P-TXT(NUS N14) 3/3 at codon and codeword level; NUS stability (N9 and N14) met. 6 cells rc 0 (pdm_q0-5,
19:51–20:1x); no smoke (both paths ran at N9 in addendum L; only the length changed); post rc 0, pin amend7 unchanged.

**Cells.** NUS N14 = the addendum-L N9 commands with `--stop_after_epoch 14 --sinkhorn_schedule_horizon 15`: K64apG0 (S2c + K64 + PD1m + anchor
term + G0) and K64G0OFF (S2c + K64 + G0 + `--disable_text_supervision`), seeds 42–44, checkpoints e4/e9/e14.

| NUS | level | K64apG0 S_obj | OFF S_obj | Δ per seed | ≥ T (.15) | ΔS4 per seed |
|---|---|---|---|---|---|---|
| N14 | codon | .489 | .077 | +.350 / +.367 / +.519 | 3/3 | +.324 / +.311 / +.174 |
| N14 | codeword | .479 | .047 | +.386 / +.286 / +.625 | 3/3 | +.321 / +.199 / +.194 |
| N9 (addendum L) | codon | .430 | −.020 | +.444 / +.526 / +.381 | 3/3 | +.208 / +.287 / +.152 |

P-A3 (N14, codon): S4 .331 / .321 / .197, CI excludes 0 on 3/3, axes with R > 0: 4, 4, 2. OFF N14: S4 ≤ .023, CI excludes 0 on 0/3.
Student − codebook-mean on the same network: +.55 / +.70 / +1.13. Per-axis codon R (N14): primary .489, secondary .104, activity .148,
scene .391 (OFF .077 / −.049 / .012 / .014). Retrieval: K64apG0 .709 (.7082 / .7090 / .7084) vs OFF .635 (+.074); unique .521 vs .321; slot
cosine .597 vs .957. Epoch curve (K64apG0 student): e4 mAP .716 / S_obj +.36, e9 .716 / +.48, e14 .709 / +.49; codebook-mean routing on the same
network falls to S_obj −.30 at e14; OFF S_obj ≤ +.08 at every checkpoint.

**Reading.** On NUS-WIDE the interpretability-centred candidate meets the plan's step-1 text-attribution rule at both pre-registered lengths:
the deployed codes are slot-specific (P-A3), the object-axis specificity exceeds a matched model trained without text by ≥ T on every seed
at both lengths, and the text-free model has no slot structure (slot cosine .96). COCO remains the open dataset (N44 codon 2/3, N39 1/3;
addendum L). Still not run: codon → word decoding against the OFF (plan step 2) and the axis-permutation control. Descriptive, n = 3, no test.

---

## 2026-10-16 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum L: K64apG0 against its MATCHED text-OFF. NUS N9: P-TXT passes on 3/3 seeds at codon and codeword level (Δ object R +.38 … +.53, T .15). COCO N44: the effect is present on every seed but the codon-level rule misses on one seed (+.156 / +.290 / +.261, T .18; codeword 3/3). COCO N39: 1/3 — the stability length fails, driven by the secondary-object axis at the last checkpoint. Without text the deployed codes carry no slot-specific structure (S4 ≈ 0, slot cosine .94–.96)

**Status:** 🟢 NUS P-TXT (pre-registered, 3/3). 🟡 COCO N44 P-TXT (codon 2/3 — fails the 3/3 rule by .024 on seed 42; codeword 3/3). 🔴 COCO N39 stability
(P-TXT 1/3; student − codebook-mean 1/3 ≥ .18). Pre-registration: addendum L (written before the cells). Smoke: Flickr N4 K64G0OFF (text_hash term 0 on
every epoch, gate off, K = 64). 12 cells, all rc 0; post 93/93 directories (count check), pin amend7 unchanged.

**Cells.** COCO N44 K64G0OFF = S2c + K64 + `--disable_global_gate --disable_text_supervision` (matched OFF of K64apG0 N44); NUS N9 K64apG0
(S2c + K64 + PD1m + anchor term + G0) and NUS N9 K64G0OFF; COCO N39 K64apG0. All with 5-epoch checkpoints, seeds 42–44.

**P-TXT (deployed codes; S_obj = COCO primary + secondary object R, NUS primary object R):**

| dataset, length | level | K64apG0 S_obj | OFF S_obj | Δ per seed | ≥ T | ΔS4 per seed |
|---|---|---|---|---|---|---|
| COCO N44 | codon | .243 | .008 | +.156 / +.290 / +.261 | 2/3 (T .18) | +.248 / +.240 / +.188 |
| COCO N44 | codeword | .248 | .006 | +.192 / +.274 / +.259 | 3/3 | +.266 / +.245 / +.210 |
| NUS N9 | codon | .430 | −.020 | +.444 / +.526 / +.381 | 3/3 (T .15) | +.208 / +.287 / +.152 |
| NUS N9 | codeword | .424 | −.088 | +.331 / +.671 / +.533 | 3/3 | +.183 / +.196 / +.153 |
| COCO N39 (OFF = N44 run at e39) | codon | .138 | .031 | +.053 / +.014 / +.253 | 1/3 | +.166 / +.171 / +.236 |
| COCO N39 | codeword | .130 | .030 | +.064 / −.064 / +.300 | 1/3 | +.177 / +.157 / +.248 |

Per-axis codon R, text − OFF per seed (not the pre-registered endpoint, reported to locate the effect): COCO N44 primary +.37 / +.60 / +.15,
secondary −.06 / −.02 / +.37, activity +.29 / +.11 / +.03, scene +.39 / +.28 / +.21; COCO N39 primary +.31 / +.09 / +.52, secondary −.21 / −.06 / −.02,
scene +.16 / +.39 / +.24; NUS N9 primary +.44 / +.53 / +.38, scene +.46 / +.07 / +.30. Inside the N44 run at e19 (the run's own schedule): S_obj Δ
+.36 / +.23 / +.26 and secondary +.22 / +.16 / +.07; the N39 run's S_obj falls from e34 (.18 / .22 / .31) to its last checkpoint e39 (.10 / .07 / .24),
with the secondary axis turning negative (−.18 / −.09 / −.07).

**P-A3 and within-network.** K64apG0: S4 > 0 with CI excluding 0 on 3/3 at every length and dataset; axes with R > 0: COCO N44 3, 3, 4; COCO N39 3, 3, 3;
NUS N9 2, 4, 4 (codon). OFF: CI excludes 0 on 0/3 (COCO) and 1/3 (NUS). Student − codebook-mean on the same network: COCO N44 +.41 / +.26 / +.28,
COCO N39 −.08 / +.12 / +.20, NUS N9 +.95 / +.87 / +.74.

**Retrieval, diversity, slot structure (epoch N):**

| dataset | arm | mAP@R | unique | slot cos | label lift slot 1 | unique codeword tuples | codewords per codon |
|---|---|---|---|---|---|---|---|
| COCO | K64ap N44 (reference) | .636 | .398 | .715 | 2.47 | .704 | 1.62 |
| COCO | K64apG0 N44 | .613 | .414 | .697 | 1.89 | .713 | 1.21 |
| COCO | K64G0OFF N44 | .517 | .218 | .944 | 1.26 | .450 | 1.12 |
| COCO | K64apG0 N39 | .620 | .413 | .708 | 1.96 | .699 | 1.22 |
| NUS | K64apG0 N9 | .712 | .515 | .633 | 1.61 | .784 | 1.46 |
| NUS | K64G0OFF N9 | .660 | .355 | .956 | 1.37 | .655 | 1.23 |

Text − OFF retrieval: COCO N44 +.109 / +.086 / +.092, COCO N39 +.094 / +.107 / +.104, NUS N9 +.046 / +.049 / +.062. The matched OFF falls below the
Stage-1 OFF of the old recipe (COCO .517 vs .582): without the text path, removing the global codeword also removes most retrieval.

**Epoch curves (seed means).** COCO K64apG0 N44 (student): mAP@R peaks at e19 (.629) and ends at .613; codon S_obj +.25 at e19, +.24 at e44; slot
cosine .93 → .70. COCO OFF: S_obj ≈ 0 at every checkpoint, slot cosine ≥ .94 throughout, mAP@R falls from .575 (e4) to .517. NUS K64apG0 N9: e4 mAP .722 /
S_obj +.47, e9 .712 / +.43. Within-run epochs carry each run's epsilon schedule; an earlier best epoch is a candidate only after a run at that N.

**Reading.** (1) Against a matched model trained without any text, the interpretability-centred candidate's deployed codes are slot-specific
and the text-OFF model's are not: S4 ≈ 0 and slots nearly identical (cosine .94–.96) without text, S4 .21–.26 and cosine .63–.71 with text.
(2) The pre-registered object-axis P-TXT passes on NUS (3/3, ≈ 3× T) and narrowly misses on COCO N44 at the codon level (one seed .024 below
T; codeword 3/3). (3) The COCO weakness sits in the secondary-object axis, whose R swings sign across seeds and checkpoints, and in the last
checkpoint of the N39 run; the primary-object and scene axes carry the effect on every COCO seed and length except one primary value (+.09).
(4) Retrieval is also text-dependent here (+.05 to +.11 over OFF). Descriptive, n = 3, no test. The claim "text supervision creates the
slot-specific codes" is supported on NUS by the pre-registered rule; on COCO it is supported in direction and mean but not by the 3/3 rule
at either length.

---

## 2026-10-16 [decision + analysis, no training] K64apG0 adopted as the interpretability-centred candidate; check against the plan's claim ladder ("text supervision creates interpretability")

**Status:** 🟢 decision (user, 2026-10-16: "G0를 채택해서 '해석성'을 중심으로 한 모델로 밀고 가야하는 것이 맞는 것 같아"). Candidate = K64apG0 =
S2c + `--codebook_size 64` + PD1m student (`--free_router anchors --lambda_plan_distill 1.0 --plan_distill_target postmask`) +
`--lambda_anchor_distill 1.0` + `--disable_global_gate`. Retrieval cost accepted (−.023 vs K64ap, inside the plan's user zone −.008…−.03).

**The goal being checked** (plan `hidden-tinkering-pine.md`, Context + §4): with axis-wise text supervision (a) slot m's code carries axis m's
element, (b) images sharing an axis-m element get the same slot-m codeword/codon (slot-specific), (c) BECAUSE of the text. Claim ladder: step 1 —
the DEPLOYED codes pass P-A3, P-DELTA, P-TXT (vs text-OFF, T COCO .18 / NUS .15, 3/3 seeds) and the visual-neighbour / axis-permutation
controls; step 2 — codon → word decoding where the text model beats the OFF model (past record .354 vs .357). Scope: object and scene axes,
COCO and NUS primary; stability at N and N+5.

**Measured (COCO N44, epoch 44, deployed codes, S2-axis stratified scorer; per seed 42/43/44).** New in this entry: the Stage-1 COCO
text-OFF runs (N39, K128, gate on, `--disable_text_supervision`) scored with the same scorer (`stagePD/offref/`, 95 s each, CPU).

| check | K64apG0 | reading |
|---|---|---|
| P-A3, codon level | S4 .233 / .242 / .208, CI excludes 0 on 3/3; axes with R > 0: 3, 3, 4 of 4 | pass |
| P-A3, codeword level | S4 .260 / .247 / .231; axes R > 0: 3, 3, 4 | pass |
| per axis (codon R, mean) | primary .425, secondary .061 (> 0 on 1/3), activity .127, scene .299 | secondary-object axis weak |
| deployed, caption-free (F6) | student routing at deployment | yes |
| student − codebook-mean routing, same checkpoint (S_obj) | codon +.41 / +.26 / +.28; codeword +.43 / +.21 / +.31 | ≥ .18 on 3/3 (K64ap: +.22 / +.14 / +.36) |
| vs K64 (no student, gate on), S_obj | codon +.04 / +.16 / +.31; codeword +.28 / +.27 / +.66 | codon 1/3 ≥ .18; codeword 3/3 |
| vs text-OFF (Stage-1 recipe, NOT matched), S_obj | codon +.20 / +.34 / +.22 (OFF .005 / −.040 / .001); codeword +.24 / +.26 / +.23 | ≥ .18 on 3/3 — provisional, recipe differs |
| text attribution of the student (addendum D, K128 gate-on base) | caption-taught − text-free student +.22 … +.32, 3/3 (COCO N44, NUS N9) | not re-measured on G0 |
| codon = function of codeword | H(codon ∣ codeword) = 0; codon and codeword S agree (.243 vs .248) | codon-level claim = codeword-level claim |
| retrieval | .613 (K64ap .636, K64 .621, OFF .582) | accepted cost |
| health | dead 0, unique .414 | pass |

**Not yet measured (needed by the plan before the claim):** (1) a MATCHED text-OFF (K64 + G0 + N44 + `--disable_text_supervision`) for P-TXT;
(2) the axis-permutation control (slot m supervised by axis π(m)); (3) NUS (primary dataset) and the N39 stability length on COCO;
(4) step 2, codon → word decoding against the matched OFF; optionally (5) a text-free student on the G0 network (addendum-D control).

**Reading.** The direction is right on everything measured: the deployed codes are slot-specific on the object and scene axes, the
caption-taught routing adds ≥ .18 object specificity on 3/3 seeds over text-free routing of the same network, the gap to the available
text-OFF model is ≥ .18 on 3/3, and G0 makes the codon a direct name for the codeword. The claim is not yet established by the plan's
own rules: the OFF comparison is recipe-mismatched, the permutation control and NUS are missing, and step 2 has not been run. The
secondary-object axis and the slot-1 label lift (2.47 → 1.89 vs K64ap) are the weak points. Descriptive, n = 3, no test.

---

## 2026-10-16 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum K (COCO N44, on K64ap): removing the global codeword from the local codons (G0) makes each codon a function of its codeword and cuts per-sample collisions (1.62 → 1.21 codewords per codon) but costs .023 retrieval; per-position classifiers (PS) do nothing; the tree codon head makes collisions worse with the gate on (2.16) and does not coordinate the codewords even with the gate off (TRG0 ≈ G0 on collisions, larger object-axis loss)

**Status:** 🟡 G0 and TRG0: pre-registered reading (b) (collision falls, retrieval < K64ap − .008: trade-off, user decision). 🔴 PS and TR: reading (c) (TR worse than the comparator). No arm is adopted; K64ap stays the best configuration.

**Changes (each K64ap + delta; COCO N44, seeds 42–44, 5-epoch checkpoints; PREREGISTRATION addendum K).** G0 = `--disable_global_gate`; PS =
`--codon_head_structure per_position`; TR = `--codon_head_structure tree`; TRG0 = TR + G0. New source (pin `stagePD/SOURCE_DIGESTS_amend7.txt`):
`CodonHead` structures per_position / tree (positions 1–2 own classifiers, or 4 / 16 classifiers selected by the earlier bases with a
straight-through term; all copies of the shared classifier, so step 0 = the legacy head; exact 64-codon joint used by `codon_joint`),
refusals for incompatible heads and codeword-level codon losses. Tests `tests/test_codon_head_structure.py` (24); full suite 1685 passed,
38 known failures, 0 new; mutants 45/45 (first battery 44/45: M37 survived because the test did not isolate the position-1
straight-through path; the test was strengthened and the suite + battery re-run, suite7b). Gate (S1v Flickr s42) byte-identical; smoke
passed (prefix classifiers diverged from the shared copy, gate disabled). Post defect: raising the scoring split from 6 to 12 parts left the
loop glob `dpart_0*`, so parts 10–11 (36 of 216 directories) never ran and the reducer failed on missing values; fixed (`dpart_*` + a
count check "scored gstrat N of N"), re-run fills only the missing outputs (216/216).

Evidence fixed before the cells (no training): the learnable gate rises in every K64ap seed (logit 4.60 → 6.76), pushed by
`text_hash_ntxent` and `dna`, against `codon_joint`; `cibhash_ntxent` gives exactly 0 gradient (it acts before the codon stage). The
codeword-only codon map has balanced (1.98–2.00 bits) and nearly independent (MI .02–.05 bits) positions.

**Retrieval and code diversity (epoch 44, student routing, the run's own mid-eval; mean, paired Δ vs K64ap per seed):**

| arm | mAP@R | ΔmAP@R | unique | Δunique | dead | best mAP epoch |
|---|---|---|---|---|---|---|
| K64 (no student) | .6208 | — | .365 | — | .014 | e29 |
| K64ap | .6361 | — | .398 | — | 0 | e29 (.641) |
| G0 | .6129 | −.023 (−.009/−.033/−.027) | .414 | +.016 (3/3) | 0 | e19 (.629) |
| PS | .6354 | −.001 (+.006/−.004/−.004) | .374 | −.024 (0/3) | .001 | e19 (.636) |
| TR | .6403 | +.004 (+.009/−.002/+.006) | .320 | −.078 (0/3) | 0 | e34 (.640) |
| TRG0 | .6135 | −.023 (−.022/−.030/−.016) | .424 | +.026 (3/3) | 0 | e29 (.618) |

**Codon collision** (`codon_map_readout.py`, 1,000 mid-eval validation rows, local slots, seed means):

| arm | codeword-only distinct codons (per codebook) | codons used per sample | codons per used codeword | codewords per used codon | H(codon ∣ codeword) | share = codeword-only decode | unique codeword tuples | unique codon codes |
|---|---|---|---|---|---|---|---|---|
| S2c (K 128) | 64 / 63 / 63.7 / 63.7 / 62 | 60.9 | — | 2.29 | .427 | .862 | .827 | .741 |
| K64ap | 59 / 56 / 52.3 / 51.3 / 50 | 57.1 | 1.46 | 1.62 | .500 | .833 | .704 | .663 |
| G0 | 57.3 / 55.3 / 51.7 / 53.7 / 51.3 | 52.9 | 1.00 | 1.21 | .000 | 1.000 | .713 | .688 |
| PS | 58.7 / 55 / 52.3 / 54 / 52 | 59.4 | 1.60 | 1.72 | .585 | .808 | .706 | .649 |
| TR | 52.3 / 53.3 / 49.3 / 51.3 / 47.3 | 58.2 | 1.97 | 2.16 | .863 | .754 | .698 | .583 |
| TRG0 | 54.3 / 55 / 49 / 52.3 / 48 | 51.0 | 1.00 | 1.26 | .000 | 1.000 | .710 | .688 |

Codon stability (codeword-only, local; distinct codons at e4 → e44; share of codewords whose codon changed in the last 5 epochs):
K64ap 36.9 → 52.4 (.23); G0 39.6 → 53.0 (.19); PS 37.9 → 53.3 (.20); TR 36.7 → 50.3 (.24); TRG0 36.7 → 51.1 (.19). Late training still
re-assigns about a fifth of the codewords' codons every 5 epochs in every arm (the EMA codewords drift).

**Interpretability and slot structure (epoch 44, student routing; mean [per seed]; Δ vs K64ap):**

| arm | codon S_obj | Δ | codeword S_obj | Δ | codon R primary / secondary / scene | label lift slot 1 | D7c slot 1 | slot cos | overlap | slots per patch |
|---|---|---|---|---|---|---|---|---|---|---|
| K64ap | .313 [.38/.29/.27] | — | .135 | — | .589 / .036 / .266 | 2.47 | 1.80 | .715 | .346 | 2.41 |
| G0 | .243 [.20/.31/.22] | −.070 (1/3 up) | .248 | +.113 (3/3 up) | .425 / .061 / .299 | 1.89 | 1.80 | .697 | .339 | 2.36 |
| PS | .224 | −.088 (0/3) | .172 | +.037 | .415 / .034 / .255 | 2.35 | 1.62 | .734 | .351 | 2.43 |
| TR | .258 | −.055 (1/3) | .157 | +.022 | .415 / .100 / .152 | 2.45 | 1.59 | .761 | .389 | 2.56 |
| TRG0 | .092 [.07/.14/.06] | −.221 (0/3) | .099 | −.036 | .466 / −.282 / .358 | 1.98 | 1.79 | .697 | .345 | 2.40 |

Codon S_obj restricted to pairs whose GLOBAL codewords differ: K64ap .53/.40/.43, G0 .19/.41/.30, TRG0 .10/.24/.16 — K64ap's codon-level
specificity is not a copy of a shared global codeword (it is higher on global-different pairs), and removing the global addition lowers
it on those pairs too. Under G0 the codon is a function of the codeword, and the codeword-level specificity rises (+.113, 3/3).

**Reading.**
1. G0 does what it was built to do at the code level: H(codon ∣ codeword) = 0, per-sample collisions 1.62 → 1.21 (the codeword-only
   value), unique +.016 (3/3), codeword-level object specificity +.113 (3/3), slots slightly more distinct (cos −.018). It costs retrieval
   (−.023, 3/3; the curve peaks at e19 and falls afterwards, K64ap peaks at e29 and holds), codon-level S_obj (−.07, mostly one seed) and
   the slot-1 label lift (2.47 → 1.89). The global content added to every local codon carries retrieval information that the 3 bases of
   the global slot alone do not replace; codon collisions are not what limits retrieval here.
2. PS: positions were already balanced and independent; separate classifiers change nothing in the collision (1.72) and lower codon
   specificity and unique codes slightly.
3. TR with the gate on is worse: base 0 now selects the classifiers of bases 1–2, so a shift of base 0 by the per-sample global codeword
   changes the whole codon — codons per codeword 1.46 → 1.97, codewords per codon 1.62 → 2.16, H(codeword ∣ codon) .56 → .86, unique −.078.
   The codes copy more image-level content, and retrieval rises slightly (+.004, 2/3).
4. TRG0 equals G0 on collisions (1.26 vs 1.21) and on retrieval, has +.010 more unique codes than G0 (3/3), and loses the secondary-object
   axis (R −.28 on 3/3). The tree did NOT learn the coordinated one-to-one split: codeword-only distinct codons stay at 48–55 (G0 51–57)
   and `codon_joint` barely moves (.334 vs .348). Likely reasons (not tested): the exact-joint uniformity can be met by spread-out
   per-sample joints, its weight (.03) is small next to `text_hash_ntxent` (.10), and the codewords keep drifting (≈ 20 % of codons
   re-assigned per 5 epochs late), so a fixed split goes stale.

**Consequence.** Keep K64ap. If clean codon semantics (codon = function of the codeword) matter more than .023 retrieval, G0 is the
option; a fixed partial gate (non-learnable, e.g. .3–.5) and a stronger coordination weight on TRG0 are the untested middle grounds.
Descriptive, n = 3 seeds, no test. Bundle `result/analysis/textdiag_stagePD_plan_distill_20261013/` (SUMMARY_K.md, RESULT_K.md, k/, cmds_k/,
REFERENCES_tree_head.md). References for the tree head: `stagePD/REFERENCES_tree_head.md` (no exact precedent found; hierarchical
softmax, NCI PAWA, GenRet / LMIndexer, QINCo, LOPQ, IMSAT are the closest pieces).

---

## 2026-10-15 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addenda I/J (COCO N44). I: the online anchor + plan student on K64 (K64ap) keeps K64m's retrieval and object specificity and makes the deployed slots more distinct (slot cosine −.038, overlap −.079, 2.41 instead of 2.68 slots per patch). J: re-enabling the codeword→codon Sinkhorn bijection (λ .1) does NOT make the map one-to-one (the codeword-only decode merges more), raises unique codon codes by about .03 and costs .026–.032 retrieval

**Status:** 🟢 I (pre-registered reading (a): slot distinctness up at no cost; K64ap is the best student so far). 🔴 J (readings (c) retrieval falls > .008 and (d) codeword-only distinct codons < 62; dropped).

**Changes (base + one delta each; COCO N44, seeds 42–44, 5-epoch checkpoints; PREREGISTRATION addenda I/J, amendment IJ-1).**

| arm | = | delta |
|---|---|---|
| K64ap | K64m (S2c + `--codebook_size 64` + PD1m student) | `--lambda_anchor_distill 1.0`: mean(1 − cos(student anchor, caption anchor the router used, detached)) over caption rows; reaches only the student |
| K64b | K64 | `--lambda_codeword_codon_sinkhorn 0.1` (v106 term, eps .1, 30 iterations; 0 in every recipe since v106b) |
| K64mb | K64m | the same bijection term |

Source (I only): the model exposes `free_teacher_anchors`; new loss term, validator rule, log columns `loss_anchor_distill`, `free_anchor_cos`.
Tests `tests/test_free_router.py` (21)–(26) and new `tests/test_codeword_codon_bijection_k64.py` (pins the existing bijection in
this recipe); full suite 1661 passed, 38 failed = the known list, 0 new; mutants 34/34 killed in a sandbox copy; pin
`stagePD/SOURCE_DIGESTS_amend6.txt`, unchanged through the post. Gate (S1v Flickr s42) byte-identical. Smoke passed after one check
fix (amendment IJ-1: every log.csv column carries the factor Σ counted rows / dataset size = .995556; the per-batch identity
loss = 1 − cos held). Consistency checks: K64ap's network equals K64's per seed and K64mb's equals K64b's (the student receives no
other gradient; identical codeword-only codon counts and identical bijection loss per seed).

**Final checkpoint (epoch 44) vs the single-delta comparator** (mean of seeds; seeds up; the run's own routing):

| arm | vs | ΔmAP@R | Δunique | Δdead | ΔS_obj | ΔR_primary | Δslot cos | Δoverlap | Δslots per patch |
|---|---|---|---|---|---|---|---|---|---|
| K64ap | K64m | +.001 (1/3) | +.015 (3/3) | .000 | +.008 (1/3) | −.003 (1/3) | −.038 (0/3 up) | −.079 (0/3 up) | −.268 (0/3 up) |
| K64b | K64 | −.032 (1/3) | +.033 (3/3) | +.015 (3/3) | −.074 (2/3) | −.199 (0/3) | −.113 (0/3) | −.053 (0/3) | −.205 (0/3) |
| K64mb | K64m | −.026 (0/3) | +.027 (3/3) | .000 | −.004 (1/3) | −.092 (1/3) | −.013 (1/3) | +.037 (3/3) | +.138 (3/3) |

Absolute (mean): K64m mAP@R .6355 / unique .383 / S_obj .304 / slot cos .753; K64ap .6361 / .398 / .313 / .715; K64 .6208 / .365 /
.072 / .707; K64b .5892 / .398 / −.002 / .595; K64mb .6099 / .410 / .300 / .740. P-HEALTH vs K64 passes 3/3 for all three arms.
K64ap anchor fidelity at the end of training: train cos .45 (log column, logger factor applies).

**Codon map** (`codon_map_readout.py`, final checkpoints, 1,000 mid-eval validation rows; local = slots 1–4; means of seeds):

| arm | K | distinct codons, codeword-only decode (per codebook) | codons used per sample | codons per used codeword | codewords per used codon | H(codon ∣ codeword) bits | share = codeword-only decode | unique codeword tuples | unique codon codes |
|---|---|---|---|---|---|---|---|---|---|
| S2c (K 128) | 128 | 64 / 63 / 63.7 / 63.7 / 62 | 60.9 | — | 2.29 | .427 | .862 | .827 | .741 |
| K64 | 64 | 59 / 56 / 52.3 / 51.3 / 50 | 54.8 | 1.45 | 1.61 | .818 | .755 | .702 | .650 |
| K64m | 64 | (same network) | 56.6 | 1.43 | 1.61 | .499 | .834 | .699 | .656 |
| K64ap | 64 | (same network) | 57.1 | — | 1.62 | .500 | .833 | .704 | .663 |
| K64b | 64 | 57 / 49.7 / 51.7 / 49.7 / 46 | 51.7 | 1.25 | 1.43 | .331 | .860 | .733 | .699 |
| K64mb | 64 | (same network as K64b) | 55.4 | 1.26 | 1.45 | .251 | .872 | .730 | .694 |

Reading of J: per sample the codon became more determined by the codeword (H .82 → .33, codons per codeword 1.45 → 1.25) and
slightly less merged (1.61 → 1.43 codewords per codon), which is where the +.03 unique comes from; but the codeword-only map, the
quantity the term optimises, merged MORE (minimum 46 of 64), fewer codons are used per sample (54.8 → 51.7), retrieval fell and
the base routing lost the primary-object signal (R_primary −.199). The bijection loss fell from ≈ 4.0 to .67 without producing a
one-to-one argmax map. Not tested, possible reasons: the codon head is one Linear(256 → 4) shared by the three positions on fixed
EMA codewords (low capacity for a 64-way permutation), and the term acts on the bare codeword while every sample's local codon
input carries + .999 × the global codeword.

**Epoch sensitivity** (seed means; checkpoints 4 … 44):
- K64ap student: retrieval best at e29 (.641; e44 .636), the same epoch as K64m; S_obj rises to e44 (.313) through a plateau
  e24–e39 (.22–.26); slot cosine falls monotonically .969 → .715 and slots per patch 3.98 → 2.41; unique rises to e44 (.398).
  Codebook-mean routing on the same network: retrieval best e29 (.629), S_obj near 0 at every epoch.
- K64b / K64mb (one network): retrieval best e34 (.602; base K64 best .629 at e29) — the bijection lowers retrieval at every
  checkpoint from e4 (.600 vs .617); K64mb's student S_obj is highest at e34 (.363), R_primary at e39 (.649).

**Consequence.** Keep the anchor term (K64ap = current best student: K64m's retrieval with more distinct slots). Drop the
bijection; codon collision at K = 64 is not fixed by a decoder-side permutation loss in this recipe. Open: K64ap on NUS (offline AP
was best there) and its stability (N39/N44); whether to attack the collision through the global gate or the codon head.
Descriptive, n = 3 seeds, no test. Bundle: `result/analysis/textdiag_stagePD_plan_distill_20261013/` (SUMMARY_IJ.md,
RESULT_IJ.md, ij/, cmds_ij/).

---

## 2026-10-15 [housekeeping, no results] Checkpoints of discarded settings deleted (203.6 GB freed; disk 99 % → 76 %)

**Status:** 🟡 record only. User order of 2026-10-15 ("더이상 사용하지 않고 폐기된 세팅의 체크포인트를 정리하여 디스크 확보").

- Script `result/analysis/textdiag_2026-10/disk/prune_discarded_20261015.py`; manifest of every deleted file
  `disk/prune_discarded_20261015_manifest.tsv` (936 files, 108 arms). Only `*.pth` and `epoch_ckpt/` weights were removed;
  `args.txt`, `log.csv`, sidecars and every analysis output stay, so all logged results remain citable.
- Deleted (settings that are dropped): S1d, S1v*, S20, S2n*, the K1d/K1t sharing arms and their G0 variants, K1dDV, K1dT1b,
  T1a/T1b/T2a/T2b, PD2, PD2s35/40, PDK, the Stage 3/3-C arms (TD, TDXM, TDXM5, S, SN2, BN2, XM0, MIX, PmemSS, Phead,
  PheadNoSS, A0/A1/G0/G1/TH0/L9/L19 and their `p`/N19 variants), B0_N19, OFF_N19, all gates and smokes.
- Kept (still used as bases or comparison arms): S2c, S2cPD1, S2cPD1m, S2cPD1mE, S2cK1d0, S2cK64, S2cK64m, the offline
  students S2cOS*, B0, OFF, the H2/B1 baselines (td3 COCO/NUS), S1b — 37 arms. The script refuses to delete if any run
  directory is unclassified (none were).
- Also removed the weights of the partial runs quarantined after the 2026-10-15 disk-full event
  (`gdna_textdiag/result/_failed_enospc_20261015/`, 2.6 MB of logs left).
- Free space after: 197 GB of 862 GB.

---

## 2026-10-15 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addenda F/G/H (COCO N44; H also NUS N9). F: a short stage 2 collapses code diversity within 5 epochs. G: codebook size 64 raises retrieval by .020 (base) and .034 (with the student, the best so far) but LOWERS code diversity; the codeword→codon map still merges codewords (48–60 distinct codons of 64 per codebook). H: imitating the caption anchors restores slot distinctness (COCO slot cosine .65, below the base) at a small object-axis cost; anchors + plan (AP) balances both

**Status:** 🔴 F (pre-registered reading (b): unique falls ≥ .08 already after 5 stage-2 epochs; stage 2 dropped). 🟡 G (neither pre-registered reading fits: retrieval rises instead of falling, the codon collision does not go away). 🟢/🟡 H (reading (a) met by A on COCO and by AP on NUS; A loses .11 S_obj on NUS, reading (b) there).
- User decisions 2026-10-15 ("1. 시작"; "codeword를 64개로 변경해보는 실험"; "student가 각 이미지에 맞는 text embedding을 모방"). Rules: `stagePD/PREREGISTRATION.md` addenda F, G, H, written before their cells, and amendment G-1.
- No source change: pin `SOURCE_DIGESTS_amend5.txt`, unchanged after every post.
- Disk-full incident 11:50–11:55 KST (amendment G-1). K64 s42 was restored from its intact e044 slim checkpoint. Four G cells and three H students hung; they were killed by PID, their partial dirs quarantined, and they were re-run. The F post was re-run. A reducer defect that merged the two F arms (and the two G arms) under one key was fixed before reading.
- Identity check: all 45 pre-freeze F checkpoints equal the PD1m (addendum E) checkpoints of the same seed.
- Records: bundle `RESULT_FGH.md`, `SUMMARY_F.md`, `SUMMARY_G.md`, `SUMMARY_H.md`, `verdicts_fg_e044.json`, `codon_collision_g.json`, `f/ g/ h/`. Descriptive, n = 3, no test.

**Final checkpoint (epoch 44) vs the S2c N44 base (K = 128, codebook-mean routing):**

| arm | ΔS_obj per seed (mean) | ΔR primary | ΔmAP@R per seed (mean) | Δunique per seed | health |
|---|---|---|---|---|---|
| PD1m (addendum C, reference) | +.25/+.19/+.14 (+.195) | +.48 | +.020/+.021/+.023 (+.021) | +.002/+.004/+.037 | pass |
| F PD2s35 (freeze 35) | +.28/+.19/+.17 (+.213) | +.36 | +.027/+.030/+.029 (+.028) | −.084/−.084/−.068 | **fail** |
| F PD2s40 (freeze 40) | +.21/+.22/+.14 (+.189) | +.37 | +.032/+.031/+.029 (+.030) | −.074/−.082/−.064 | **fail** |
| F PD2s35 network, codebook-mean routing | +.05/+.00/+.01 (+.021) | −.04 | +.010/+.026/+.025 (+.020) | −.084/−.086/−.079 | fail |
| G K64 (codebook-mean routing) | +.13/+.04/−.24 (−.025) | +.05 | +.018/+.016/+.026 (+.020) | −.087/−.063/−.074 | fail (s42) |
| G K64m (K64 + PD1m) | +.35/+.20/+.07 (+.208) | +.46 | +.023/+.039/+.041 (+.034) | −.074/−.048/−.046 | pass |

**F: what stage 2 does after the freeze (means of 3 seeds).**
- PD2s35: unique .432 → .365 within 5 epochs (epoch 34 → 39) and .360 at 44. Slot cosine .75 → .86 → .87. R primary .58 → .48 → .49.
- PD2s40: unique .449 → .366 within 5 epochs; slot cosine .75 → .85.
- Retrieval gains .007–.009 over PD1m. The collapse is immediate, not cumulative. The network adapted under student routing scores +.020 even with codebook-mean routing, but loses the same diversity.

**G: codon collision and epochs.**

| per codebook (5 codebooks), final checkpoint | K = 128 (S2c) | K = 64 |
|---|---|---|
| distinct 3-base codons among the K codewords | 61–64 | 48–60 |
| unique DNA codes (validation) | .42–.45 | .35–.38 (K64m .38–.40) |

- With K = 64 the forced 2:1 merge is gone, but the learned codeword→codon map still merges 4–16 codewords per codebook. No loss forces a bijection (`lambda_codeword_codon_sinkhorn` is 0 in this recipe), so fewer codewords means fewer distinct codes.
- Retrieval improves anyway: the codes are coarser but better aligned with relevance.
- Epochs: retrieval peaks at epoch 29 in both K64 arms (K64 .629, K64m .641) and is .621/.635 at 44. K64m's S_obj peaks at 44 (.304).

**H: anchor imitation (offline on frozen S2c networks; A = anchors only, AP = anchors + plan; means of 3 seeds).**

| | COCO S_obj / R primary | COCO mAP@R / unique | COCO slot cos / overlap / kept slots | NUS S_obj | NUS slot cos / overlap / kept |
|---|---|---|---|---|---|
| S2c base | +.10 / +.14 | .601 / .439 | .70 / .34 / — | −.03 | .64 / .20 / — |
| caption teacher (caption-routed) | — | — | .59 / .22 / 1.85 | — | .59 / .15 / 1.55 |
| Poff (plan only) | +.30 / +.60 | .622 / .457 | .75 / .44 / 2.72 | +.45 | .71 / .32 / 2.13 |
| A (anchors only) | +.27 / +.58 | .626 / .472 | **.65 / .27 / 2.12** | +.34 | **.62 / .18 / 1.66** |
| AP (anchors + plan) | +.29 / +.58 | .623 / .464 | .72 / .35 / 2.44 | **+.47** | .68 / .26 / 1.94 |

- Student–teacher anchor 1 − cos fell from .996 to about .48–.53.
- Top-1 plan agreement is unchanged (.47 COCO, .52–.53 NUS).
- D7c slot-1 grounding: A 1.92, AP 1.88, Poff 1.90.

**Readings.**
1. F: stage 2 is dropped. Training under the student collapses the slots whatever its length (5 or 10 epochs), and the extra retrieval (+.007–.009) does not pay for −.08 unique.
2. G: the codon bottleneck is real, but it is the learned codeword→codon MAP that merges codewords, not the K/64 ratio. Shrinking K raises retrieval and lowers diversity.
   - K64m has the best retrieval of the line (+.034 over the base, +.013 over PD1m) with PD1m-level object specificity and passing health.
   - A codon-level fix (a bijection loss, or the user's 6-base idea) would target diversity, not retrieval.
3. H: the user's hypothesis holds for slot distinctness. Plan imitation leaves the student's slots MORE alike than the base's; anchor imitation makes them LESS alike (COCO .65 vs base .70; overlap and kept slots near the teacher's).
   - The cost is object specificity on NUS when the plan is dropped (A −.11).
   - AP keeps both: NUS +.47, the best of the line, and COCO within .01 of Poff, with slots less alike than Poff and more unique codes.

---

## 2026-10-15 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum D: student router WITHOUT teaching (offline on the frozen S2c networks). The offline control reproduces the online PD1 (ΔS_obj +.007 COCO, +.002 NUS). An untrained student (U0) and a text-free trained student (U1) give no gain. The caption-taught student beats both by +.22 to +.32 on 3/3 seeds on both datasets. The gain needs the captions, not just a per-image anchor module. A caption LOSS through student routing (U2, no plan teaching) gets the same primary-object gain, with more unique codes and less retrieval

**Status:** 🟢 for text attribution of the PD effect (pre-registered reading "Poff − U0 ≥ T and Poff − U1 ≥ T → the caption teacher is needed" met on COCO N44 and NUS N9, after the validity check passed).
- User decision 2026-10-14 (plan accepted). Rules: `stagePD/PREREGISTRATION.md` addendum D, written before the runs.
- Script: `stagePD/offline_student.py` with the network frozen and the student only. Checks: every network tensor equals the base; the Poff loss equals the trainer's loss_plan_distill on the first batch; a slim base replay reproduces the logged eval row exactly.
- 24 students, all rc 0 by 00:29 KST; post rc 0 at 01:16. Pin `SOURCE_DIGESTS_amend5.txt`, unchanged.
- Records: bundle `SUMMARY_D.md`, `summary_pd_d.json`, `d/`, `offline_runs.txt`. Descriptive, n = 3, no test.

| COCO N44 (T .18), means of 3 seeds | ΔS_obj vs S2c (per seed) | ΔR primary | ΔmAP@R | Δunique | top-1 agreement with teacher | student slots kept | slot cos |
|---|---|---|---|---|---|---|---|
| PD1 online | +.199 (+.25/+.21/+.13) | +.48 | +.020 | +.002 | .46 | 2.87 | .78 |
| Poff (offline plan distillation) | +.206 (+.25/+.24/+.13) | +.47 | +.021 | +.018 | .47 | 2.72 | .75 |
| U0 untrained | −.017 (+.03/−.09/+.01) | −.07 | +.002 | +.028 | .25 | 2.87 | .74 |
| U1 text-free contrastive | −.039 (−.08/−.06/+.02) | −.04 | −.001 | −.049 | .24 | 3.64 | .92 |
| U2 caption loss via student routing | +.131 (+.17/+.13/+.09) | +.48 | +.013 | +.082 | .36 | 2.46 | .72 |

| NUS N9 (T .15) | ΔS_obj vs S2c (per seed) | ΔmAP@R | Δunique | top-1 | kept | slot cos |
|---|---|---|---|---|---|---|
| PD1 online | +.484 (+1.19/+.17/+.09) | −.001 | −.017 | .50 | 2.22 | .73 |
| Poff | +.485 (+1.12/+.26/+.08) | −.001 | −.008 | .53 | 2.13 | .71 |
| U0 | +.167 (+.71/+.03/−.24) | −.006 | +.027 | .25 | 2.10 | .66 |
| U1 | +.162 (+.85/−.21/−.16) | −.013 | −.011 | .25 | 2.48 | .80 |
| U2 | +.508 (+1.30/+.20/+.02) | −.011 | +.065 | .35 | 1.85 | .69 |

(The NUS base seed 42 is the known outlier, S_obj −.67; the U0/U1 means are carried by that seed. Their other seeds are near 0.)

| pre-registered comparison | COCO N44 | NUS N9 |
|---|---|---|
| Poff − PD1 (validity, \|Δ\| ≤ .10) | +.007 ✓ | +.002 ✓ |
| Poff − U0 | +.224 (+.22/+.33/+.12) | +.319 (+.40/+.23/+.33) |
| Poff − U1 | +.246 (+.33/+.30/+.10) | +.324 (+.26/+.47/+.24) |
| Poff − U2 | +.075 | −.023 |

**Readings.**
1. A per-image anchor module alone does nothing for deployed object specificity. Untrained or trained without captions, the student routes no better than the codebook mean. Its top-1 agreement with the caption plan is at chance (.24–.25), and the text-free contrastive student even collapses the slots (COCO cosine .92, 3.6 slots per patch).
2. The captions carry the effect. Teaching the student the caption-routed plan (Poff/PD1) and training it through a caption loss (U2) both give the primary-object gain (COCO ΔR primary +.47/+.48).
3. Plan teaching and a caption loss are not the same:
   - U2 learns a routing of its own (top-1 with the caption plan .35–.36).
   - It gives more distinct codes (unique +.07–.08 over the base) and sharper routing (1.9–2.5 slots).
   - It loses some secondary-axis specificity on COCO (S_obj +.13 vs +.21) and retrieval on NUS (−.011 vs −.001).
   - Plan teaching keeps retrieval highest.
4. For the paper's text-path claim this is the first controlled evidence that the text, not the extra module, makes the deployed codes element-specific. It holds on the COCO primary-object axis and the NUS primary axis; the NUS means lean on one seed.

**Seed variability (2026-10-15, user question; read-only, the same 500 validation images per dataset, post-mask plans; `seed_variability/`):**

| setting, routing | cross-seed top-1 slot agreement per patch (chance from slot shares ≈ .25) | kept-set Jaccard | slot-1 patch set Jaccard per image |
|---|---|---|---|
| COCO N44 (PD1m): caption / student / codebook mean | .39 / .38 / .27 | .48 / .60 / .47 | .31 / .31 / .18 |
| NUS N9 (PD1): caption / student / codebook mean | .35 / .31 / .25 | .39 / .45 / .33 | .24 / .21 / .16 |
| Flickr N4 (PD1): caption / student / codebook mean | .37 / .36 / .29 | .63 / .86 / .51 | .24 / .24 / .30 |

- Within a seed, caption vs student top-1 agreement is .46 on COCO, .49–.51 on NUS and .39–.40 on Flickr; caption vs codebook mean is .25–.28.
- Confident patches (one kept slot in both seeds) are 13 % of COCO caption-routed patches; they agree .62 across seeds.

Seed spread of the endpoints (SD over 3 seeds):

| setting, arm | S_obj | R primary | mAP@R |
|---|---|---|---|
| COCO N44 S2c | ±.06 | ±.22 | ±.007 |
| COCO N44 PD1 | ±.02 | ±.08 | ±.005 |
| NUS N9 S2c | ±.55 | ±.55 | ±.008 |
| NUS N9 PD1 | ±.08 | ±.08 | ±.004 |
| COCO N39 S2c | ±.17 | ±.40 | ±.003 |

- Per-run bootstrap intervals of R are about ±.10–.15.

Reading:
1. Which slot a given patch goes to is NOT reproducible across seeds even with identical captions and images: .35–.39 agreement against chance .25. Only the 13 % of confident patches agree well.
2. The deployed codebook-mean routing is near chance across seeds.
3. What is reproducible is the aggregate: the student's slot 1 lands on the named object in every seed (D7c 1.7–2.0), and the endpoint spread shrinks under the student (COCO S_obj SD .06 → .02, NUS .55 → .08). The base's large seed swings (NUS N9 s42) come from a slot assignment that differs per seed, not from measurement noise.

---

## 2026-10-15 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum E: epoch sensitivity with 5-epoch checkpoints (PD1m at COCO N44, NUS N19, Flickr N19). Base retrieval is best at the FIRST checkpoint (epoch 4) on all three datasets and falls with training. The student raises retrieval at almost every checkpoint. On COCO its object specificity grows until about epoch 24 and then holds; on NUS it peaks at epoch 9; on Flickr it stays below the base until the last checkpoint. Slots are nearly identical in the first epochs under both routings and separate as the Sinkhorn epsilon anneals

**Status:** 🟡 descriptive (user order 2026-10-14: 5-epoch checkpoints and an epoch-sensitivity report for every experiment).
- Rules: `stagePD/PREREGISTRATION.md` addendum E, written before the cells. New flag `--epoch_checkpoint_every 5` writes slim checkpoints (56–61 MB, no frozen-CLIP storage) with a sidecar and args.txt. Tests in `tests/test_epoch_checkpoint.py`; mutants M21–M25 (25/25 killed); pin `SOURCE_DIGESTS_amend5.txt`, unchanged after post.
- Gate byte-identical. In the real smoke, the epoch-4 slim checkpoint equals the final checkpoint on every tensor.
- Cells 22:49–00:1x KST: 9, rc 0.
- Each checkpoint was scored with the student and with codebook-mean routing (the S2c network at that epoch, bit-identical). A codebook-mean replay reproduces S2c Flickr N4 s42's logged mAP@R exactly.
- The first post run failed on two analysis-script defects: the slot_structure name parse, and the offline_mideval guard on *_cb directories. Both were fixed, pre-tested on the smoke's epoch directory, and the missing scores refilled. No training was affected.
- Records: bundle `SUMMARY_E.md`, `summary_pd_e.json`, `e/`. Means of 3 seeds, descriptive, no test.

| COCO N44, epoch | 4 | 9 | 14 | 19 | 24 | 29 | 34 | 39 | 44 |
|---|---|---|---|---|---|---|---|---|---|
| mAP@R base / student | .620/.622 | .616/.629 | .617/.629 | .615/.629 | .620/.632 | .613/.631 | .612/.627 | .602/.624 | .601/.622 |
| S_obj base / student | +.09/+.12 | +.09/+.20 | +.14/+.26 | +.14/+.28 | +.11/+.31 | +.04/+.30 | +.08/+.31 | +.03/+.29 | +.10/+.29 |
| R primary base / student | +.13/+.18 | +.16/+.30 | +.16/+.44 | +.21/+.48 | +.10/+.52 | +.18/+.56 | +.11/+.58 | +.18/+.59 | +.14/+.62 |
| D7c slot 1 base / student | 1.04/1.08 | 1.11/1.17 | 1.09/1.31 | 1.10/1.50 | 1.11/1.64 | 1.11/1.80 | 1.11/1.90 | 1.16/1.97 | 1.16/1.95 |
| slot cosine base / student | .96/.99 | .90/.94 | .92/.91 | .91/.86 | .89/.81 | .81/.77 | .79/.75 | .72/.75 | .70/.75 |
| student slots kept per patch | 3.99 | 3.96 | 3.88 | 3.73 | 3.54 | 3.30 | 3.02 | 2.76 | 2.64 |
| unique base / student | .27/.26 | .29/.28 | .30/.30 | .33/.34 | .36/.37 | .39/.41 | .41/.43 | .43/.45 | .44/.45 |

| NUS N19, epoch | 4 | 9 | 14 | 19 |
|---|---|---|---|---|
| mAP@R base / student | .727/.723 | .709/.715 | .710/.716 | .700/.710 |
| S_obj base / student | +.26/+.40 | +.22/+.53 | +.10/+.44 | +.11/+.45 |
| R scene base / student | +.20/+.29 | +.12/+.30 | +.15/+.28 | +.20/+.29 |
| slot cosine base / student | .73/.67 | .70/.61 | .67/.61 | .64/.61 |
| student slots kept | 2.59 | 2.24 | 1.92 | 1.74 |

| Flickr N19, epoch | 4 | 9 | 14 | 19 |
|---|---|---|---|---|
| mAP@R base / student | .749/.759 | .742/.749 | .730/.739 | .722/.732 |
| S_obj base / student | +.36/+.29 | +.37/+.25 | +.35/+.29 | +.14/+.30 |
| slot cosine base / student | .85/.95 | .86/.92 | .79/.87 | .75/.83 |
| unique base / student | .45/.41 | .56/.52 | .64/.61 | .68/.65 |
| student slots kept | 3.99 | 3.94 | 3.48 | 2.90 |

**Readings.**
1. **Retrieval.**
   - Under the base routing the best checkpoint is epoch 4 on all three datasets (COCO .620 is matched again only at epoch 24; NUS .727 → .700; Flickr .749 → .722). The pre-decided N values sit after the base's retrieval peak.
   - The student is higher at every COCO checkpoint from epoch 9 (3/3 seeds) and every Flickr checkpoint, and at NUS from epoch 9. Its best is epoch 24 on COCO, epoch 4 on NUS and Flickr.
   - The retrieval decline is partly a property of the epsilon schedule: early checkpoints have high epsilon, nearly identical slots and globally similar codes.
2. **Interpretability.** Opposite to retrieval on the base, the student's object specificity needs training.
   - COCO: rises until about epoch 24 (S_obj .31) and holds to 44, while R primary and slot-1 grounding keep rising (.62, 1.95).
   - NUS: peaks at epoch 9 (.53) and holds at .44–.45. The base peaks at epoch 4 (.26) and falls to .10.
   - Flickr: the student is below the base until epoch 19, where the base collapses (.37 → .14). Flickr remains the weak case: the student still keeps 2.9 slots per patch at the end, and the slot cosine is .83.
3. **Slot similarity.**
   - Both routings start with nearly identical slots: COCO cosine .96–.99 at epoch 4, with the student keeping all 4 slots. They separate as epsilon anneals.
   - The student's slots are more alike than the base's early on COCO (to epoch 9) and throughout Flickr. They are less alike than the base's on NUS at every checkpoint, and on COCO epochs 14–34.
   - Student kept slots fall steadily with training on every dataset.
4. **Best epoch vs the pre-decided N.**
   - COCO: the student's retrieval–interpretability optimum is the plateau at epochs 24–44, so N44 is inside it.
   - NUS: the student's specificity peak is epoch 9 of an N19 schedule, and retrieval prefers shorter. N9 is the candidate, but an N9 schedule is not the same as epoch 9 of N19.
   - Flickr: no epoch gives the student both.
   - Per the addendum, a different N is adopted only after a run at that N.

---

## 2026-10-14 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addendum C: post-mask teacher target (PD1m). Same verdicts as PD1 (pooled and object-axis readings pass, primary 3/3 fails, retrieval up, health ok). The softness side effect shrinks only partly: student slots per patch fall from 2.87 to 2.64–2.67 (teacher 1.95; the declared target was ≤ 2.3), slot overlap from .48 to .42–.43, slot cosine from .78 to .75. Object specificity, top-1 agreement and retrieval are unchanged versus PD1

**Status:** 🟡 partial fix. The pre-registered reading "kept slots fall toward the teacher's (≤ 2.3) with S_obj and retrieval within the PD1 range" is met on overlap, cosine, S_obj and retrieval, but not on the kept-slot threshold.
- User decision 2026-10-14. Rules: `stagePD/PREREGISTRATION.md` addendum C, written before its cells.
- Change: PD1m = PD1 + `--plan_distill_target postmask`. The teacher target is the plan after the confidence-adaptive top-p mask; the student side stays pre-mask; the deployment mask is unchanged.
- Code checks: tests 18–20; mutants M18–M20 (20/20 killed); suite showed only the known failures; pin `SOURCE_DIGESTS_amend4.txt`, unchanged after post.
- Gate byte-identical. Real Flickr smoke: eval columns present, distillation > 0 in every epoch, student loads.
- Cells 21:30–22:1x KST: 6 (COCO N39 / N44 × seeds 42–44), rc 0.
- The PD1m networks are bit-identical to S2c at both lengths: all training columns are equal. At N44, S2c, PD1 and PD1m share one network, so PD1m − PD1 isolates the target. At N39, PD1's network differs by the random stream.
- All 18 runs were re-scored in `stagePD/c/`. Records: bundle `RESULT_C.md`, `SUMMARY_C.md`, `summary_pd_c.json`, `c/`. Descriptive, n = 3, no test.

| comparison | ΔS_obj per seed | mean | ΔR primary (mean) | ΔmAP@R per seed | Δunique |
|---|---|---|---|---|---|
| PD1m vs S2c, N39 (verdict) | +.386 / +.122 / +.302 | +.270 (primary fail; pooled, object-axis, robust, P-RET, health pass) | +1.04 / +.33 / +.42 (+.59) | +.018 / +.013 / +.019 | .000 / +.017 / +.004 |
| PD1m vs S2c, N44 (verdict) | +.253 / +.191 / +.142 | +.195 (same pattern) | +.66 / +.51 / +.28 (+.48) | +.020 / +.021 / +.023 | +.002 / +.004 / +.037 |
| PD1m − PD1, N44 (same network) | −.002 / −.019 / +.008 | −.004 | +.007 | +.001 / +.002 / +.000 | +.007 / +.007 / +.023 |
| PD1m − PD1, N39 (networks differ) | −.057 / −.051 / +.067 | −.014 | +.003 | +.002 / −.000 / +.013 | +.012 / +.014 / −.003 |

| mechanism, mean of 3 seeds | S2c | PD1 N39 / N44 | PD1m N39 / N44 |
|---|---|---|---|
| student slots kept per patch (teacher 1.94–1.95) | — | 2.87 / 2.87 | 2.67 / 2.64 |
| student top pre-mask value (teacher .62) | — | .44 / .44 | .47 / .48 |
| teacher–student kept-set Jaccard / top-1 | — | .55 / .46 | .55 / .46 |
| slot overlap | .34 | .49 / .48 | .43 / .42 |
| slot cosine | .70 | .79 / .78 | .75 / .75 |
| slot-code NMI | .67–.69 | .73 / .72 | .72 / .71 |
| D7c slot-1 mass on the object | 1.12–1.16 | 1.83 / 1.87 | 1.94 / 1.95 |
| COCO-category lift, slot 1 | 1.99–2.05 | 2.36 / 2.46 | 2.47 / 2.48 |

**Readings.**
1. The post-mask target moves the student the intended way, but only a quarter of the way: the extra-slot gap goes from .93 to .70. The student's choice of top slot does not improve (top-1 .46 both). It only concentrates a little more mass on its own choice.
2. The side effects shrink (overlap −.06, cosine −.04, NMI −.01) at no cost to object specificity or retrieval. Slot-1 grounding and the category lift rise slightly.
3. The remaining gap points at the student's limits rather than its target: one cross-attention read over image keys cannot reproduce the caption anchors' assignment for more than about half of the patches.
4. As a default, PD1m is no worse than PD1 on every endpoint, and better on the slot side effects.

---

## 2026-10-14 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD addenda A/B: PD1 holds its N39 readings at COCO N44 and at both NUS lengths. The pre-declared secondary stability reading (pooled AND object-axis, with P-RET and P-HEALTH) passes at COCO N44, NUS N4 and NUS N9; at NUS N9 the mean leans on a base outlier seed. COCO retrieval rises again (+.020, 3/3). The primary 3/3 rule fails everywhere, as it did for K1d0. Flickr N4 (reported only) shows little change and fails health. PD1 + K1d0 (PDK) equals PD1 on the object axis (Δ −.010) with slightly better retrieval (+.006): the two levers act on the same deficit and do not add

**Status:** 🟡 PD1 passes the declared secondary stability reading at every required setting (COCO N39 from the screen, plus COCO N44, NUS N4 and NUS N9). It cannot reach the claim level, because the primary 3/3 fails at every setting; a primary claim needs a new pre-registration with more seeds. 🔴 for additivity of PD1 and K1d0.
- User decisions 2026-10-14: "PD1 안정성을 확인하자" and "PD1 + K1d0 를 결합하자".
- Rules: `stagePD/PREREGISTRATION.md` addenda A and B, written before their cells, and amendment 3 (before any arm cell). The first smoke stopped on a second closed list of routing modes in the trainer's caption-free-forward check. It was fixed with `_DEPLOYMENT_ROUTING_MODES`, test 17 and mutants 16–17 (17/17 killed), under pin `SOURCE_DIGESTS_amend3.txt`.
- Checks before the cells: the full suite showed only the 38 known failures (1,633 passed); the gate was byte-identical. The real 5-epoch Flickr smoke ran its epoch-4 mid-eval (mAP@R .760), had distillation and text_code_kl > 0 in every epoch, and its student loaded.
- Cells 13:54–14:5x KST: 15 (PD1 at COCO N44 / NUS N4 / NUS N9 / Flickr N4 × 3; PDK at COCO N39 × 3), all rc 0. Every arm has the 5 student tensors and its eval_* values.
- All 36 runs used were re-scored on this tree: 15 arms, 12 S2c bases, and the COCO N39 S2c / PD1 / K1d0 references.
- Best copies pruned (36 files, 11.9 GB; final checkpoints all present). The pin was unchanged after post.
- Records: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/` (`SUMMARY_B.md`, `summary_pd_b.json`, `RESULT_B.md`, `b/`). Descriptive, n = 3, no test.

**Addendum A — PD1 vs the S2c base at the same length (object axes: COCO/Flickr primary + secondary, NUS primary):**

| setting (T) | ΔS_obj per seed | mean | primary 3/3 | pooled | ΔR primary per seed (mean) | object-axis | global-differs 3/3 > 0 | ΔmAP@R per seed | health (Δunique) | secondary stability |
|---|---|---|---|---|---|---|---|---|---|---|
| COCO N39 (.18), screen | +.443 / +.173 / +.235 | +.284 | fail | pass | +1.00 / +.38 / +.39 (+.59) | pass | yes | +.016 / +.013 / +.006 | pass (−.01..+.01) | pass |
| COCO N44 (.18) | +.255 / +.209 / +.134 | +.199 | fail | pass | +.64 / +.50 / +.29 (+.48) | pass | yes | +.019 / +.019 / +.023 | pass (−.005..+.014) | **pass** |
| NUS N4 (.15) | +.152 / +.445 / +.050 | +.215 | fail | pass | same (primary only) | pass | yes | −.003 / +.002 / +.002 | pass (−.04..−.05) | **pass** |
| NUS N9 (.15) | +1.188 / +.168 / +.095 | +.484 | fail | pass | same | pass | yes | −.002 / +.007 / −.006 | pass (−.01..−.03) | **pass** (see note) |
| Flickr N4 (.10, reported) | +.025 / +.046 / +.072 | +.048 | fail | fail | −.15 / +.23 / +.25 (+.11) | fail | yes | −.002 / +.005 / +.008 | **fail** (−.07 / −.08 / −.11) | fail |

Note on NUS N9: base seed 42 is the outlier already seen in the K1d0 stability (S_obj −.67). Without that seed the Δ is +.17 / +.09 (mean .13 < .15). The PD1 values themselves are steady (.52 / .47 / .36) and sit above every base seed (−.67 / .31 / .26).

**Mechanism, means of 3 seeds (base → PD1):**

| setting | mAP@R | dead | train/deploy agreement | deployed codeword S | R scene (description) | D7c slot 1 | slot cos | slot-code NMI | student–teacher agreement (end) |
|---|---|---|---|---|---|---|---|---|---|
| COCO N44 | .601 → .622 | .033 → .000 | .44 → .60 | −.02 → +.16 | −.12 → +.22 | 1.16 → 1.87 | .70 → .78 | .69 → .72 | .52 |
| NUS N4 | .720 → .721 | .058 → .014 | .45 → .59 | −.07 → +.08 | +.13 → +.19 (per seed −.12/.17/.35 → .17/.22/.18) | — | .68 → .79 | .66 → .72 | .47 |
| NUS N9 | .713 → .712 | .079 → .009 | .43 → .60 | −.00 → +.15 | +.15 → +.29 | — | .64 → .73 | .64 → .71 | .53 |
| Flickr N4 | .759 → .762 | .235 → .214 | .57 → .70 | +.04 → +.13 | +.05 → +.14 | — | .74 → **.94** | .69 → .78 | .41 |

**Addendum B — PDK (PD1 + K1d0 flags), COCO N39:**

| comparison | ΔS_obj per seed | mean | ΔR primary per seed | ΔmAP@R per seed | Δunique |
|---|---|---|---|---|---|
| PDK vs S2c (verdict) | +.400 / +.096 / +.326 | +.274 (primary fail; pooled, object-axis, robust, P-RET and health pass) | +1.00 / +.34 / +.47 | +.019 / +.020 / +.014 | −.008 / −.009 / .000 |
| PDK − PD1 | −.043 / −.077 / +.091 | −.010 | −.005 / −.038 / +.075 | +.003 / +.007 / +.008 | +.003 / −.013 / −.006 |
| PDK − K1d0 | −.007 / −.094 / −.082 | −.061 | −.22 / −.07 / −.16 | +.011 / +.017 / +.028 | −.029 / −.005 / +.004 |

PDK means: mAP@R .629, agreement .635, deployed codeword S +.19, scene R +.28, D7c 1.71, slot cos .81.

**Readings.**
1. The student router's effect on the deployed object slot repeats across lengths and datasets. On NUS it is the first deployment-side lever with a positive mean at both lengths; K1d0 had −.03 at N4. On COCO it comes with higher retrieval at both lengths (+.012, +.020; 6/6 seeds up) and dead codes going to zero.
2. The pre-declared reading "PDK ≈ PD1 and ≈ K1d0 → the same deficit" fits: adding K1d0's caption loss on the student-routed forward does not raise the object axis (−.010) and only nudges retrieval (+.006). Both levers fix the same thing, a deployed slot 1 that does not point at the object.
3. PD1 also raises the scene-axis R on every setting (descriptive). This matters for NUS, whose labels live in the scene field (2026-10-13 dataset analysis).
4. Flickr N4 is the weak case. The student is trained for only 5 epochs (agreement .41), and the deployed slots become nearly identical (cos .94, unique −.09). The same short-training regime is where the NUS gains are smallest per seed. Short schedules may not give the student enough time; this is not tested.
5. Slot-token cosine and slot-code NMI rise wherever the student routes (.04–.20 / .03–.09). The slots share more information at deployment, the same side effect seen in the PD screen.

**Not done / candidates (user decision):** the shorter stage-2 PD2 variant (plan reported 2026-10-14: freeze at 35 or 30, COCO N39); a primary-claim re-registration of PD1 with more seeds; a longer student schedule for Flickr.

**Analysis addendum (2026-10-14, same day, from the scored outputs; descriptive, no new runs):**

| | primary-object pairs: own-slot / other-slot codon lift | COCO-category label lift per local slot (1 object, 2 object 2, 3 action, 4 scene; evaluation only) |
|---|---|---|
| COCO S2c N39 / N44 | 4.62 / 4.55 · 4.77 / 4.16 | 1.99 2.02 2.02 1.67 · 2.05 1.76 1.81 1.68 |
| COCO PD1 N39 / N44 | 8.39 / 4.73 · 8.38 / 4.52 | 2.36 1.91 1.91 1.89 · 2.46 1.85 1.86 1.82 |
| COCO K1d0 / PDK N39 | 8.14 / 3.92 · 8.48 / 4.74 | 2.35 1.73 1.78 1.62 · 2.39 1.92 1.98 1.95 |
| NUS S2c N4 / N9 | 5.23 / 4.24 · 4.31 / 4.16 | (NUS tags) 1.67 1.64 1.66 1.57 · 1.58 1.64 1.65 1.60 |
| NUS PD1 N4 / N9 | 7.27 / 4.73 · 7.80 / 4.97 | 1.68 1.70 1.64 1.63 · 1.66 1.66 1.67 1.63 |
| Flickr S2c / PD1 N4 | 4.67 / 2.91 · 5.27 / 2.98 | 1.57 1.51 1.58 1.44 · 1.58 1.54 1.58 1.54 |

| setting | student optimizer steps | student–teacher agreement | ΔR primary mean | slot cos (PD1) | Δunique | ΔmAP@R |
|---|---|---|---|---|---|---|
| Flickr N4 | 350 | .40 | +.11 | .94 | −.088 | +.004 |
| NUS N4 | 735 | .47 | +.22 | .79 | −.045 | +.001 |
| NUS N9 | 1,470 | .53 | +.48 | .73 | −.017 | −.001 |
| COCO N39 / N44 | 5,600 / 6,300 | .52 / .52 | +.59 / +.48 | .79 / .78 | .000 / +.002 | +.012 / +.020 |

- In the base, slot 1 is not special: same-object pairs share the slot-1 codon as often as they share any other slot's (COCO 4.6 vs 4.6). PD1 nearly doubles slot 1 alone (8.4), while the other slots rise a little (4.2–4.6 → 4.5–4.7, part of the higher slot similarity). On COCO, slot 1 also becomes the slot most aligned with the COCO categories (2.36–2.46 vs 1.8–1.9). On NUS the tag lifts do not change in any slot, including the scene slot (1.57–1.60 → 1.63).
- Effect size, student–teacher agreement and the health cost all follow the student's number of optimizer steps: the fewer the steps, the smaller the gain and the larger the code loss. This is confounded with dataset and not tested. Across the 36 scored runs, Spearman(train/deploy agreement, R primary) = .66 (descriptive; runs are not independent).
- Retrieval rises only where relevance is object-driven. COCO: person carries 76 % of relevance and the object slot improves. NUS relevance is 78 % scene/stuff-only pairs, and its tags do not move.
- Missing control: no run separates "the caption teacher" from "any image-conditioned anchor module". A student with the same queries trained without distillation (anchors not detached, learning from the downstream losses) would decide whether the gain needs the captions.

**Mask diagnostic (2026-10-14, user question "should the student learn the teacher's plan after the top-p mask?"; read-only, 500 validation rows per checkpoint, `mask_diag/` in the bundle):**

| PD1 COCO N39, seeds 42 / 43 / 44 | teacher (caption-routed) | student |
|---|---|---|
| slots kept per patch after the confidence-adaptive top-p mask | 1.93 / 1.95 / 1.95 | 2.84 / 2.91 / 2.86 |
| largest pre-mask row value | .62 / .62 / .62 | .44 / .43 / .44 |
| normalised row entropy, pre-mask (1 = uniform) | .64 / .65 / .65 | .87 / .88 / .88 |

- Teacher pre-mask mass that the mask drops: 12.8 %.
- Kept-set Jaccard between teacher and student: .54–.55.
- Student post-mask mass on the teacher's kept slots: .62–.63.
- Top-1 agreement: .46.
- KL(teacher post || student pre) = .70 vs the trained loss KL(teacher pre || student pre) = .39.
- PD2 is the same picture: teacher 2.3 vs student 3.0–3.1 slots.

The pre-registered design assumed that matching the pre-mask rows makes the post-mask rows match, because the same mask is applied to both. That does not hold. The student's rows are much flatter, so its adaptive threshold is higher and its mask keeps about one extra slot per patch. This is the softer deployed routing behind PD's higher slot overlap and slot cosine. A post-mask teacher target (student still predicted pre-mask) is the indicated change; it has not been tested.

**Finding (2026-10-14): PD1's network is the base network.**
- In every addendum-A run (COCO N44, NUS N4/N9, Flickr N4; 12 runs), all 16 training columns of log.csv equal the S2c base at every epoch.
- All 1,250 shared checkpoint tensors are equal: checked for COCO N44 s42 and NUS N9 s42.
- PD1 therefore adds only the 5 student tensors, which route at deployment. The student never feeds back into training: its anchors are detached, and the caption-routed forward does not use it. Every PD1 effect is a deployment-routing effect on an identical network.
- The first PD batch (COCO N39) diverged from epoch 5, because its skipped mid-evals shifted the random stream (amendment 2).
- Consequence: student variants can be trained and evaluated on any existing checkpoint with the network frozen; the "student without teaching" control needs no new full runs.

**Training-length sensitivity (same network, base routing vs student routing; mid-eval means of 3 seeds):**

| COCO N44, epoch | 4 | 9 | 14 | 19 | 24 | 29 | 34 | 39 | 44 |
|---|---|---|---|---|---|---|---|---|---|
| mAP@R base | .620 | .616 | .617 | .615 | .620 | .613 | .612 | .602 | .601 |
| mAP@R student | .623 | .628 | .627 | .627 | .631 | .629 | .625 | .623 | .622 |
| Δ (seeds up) | +.002 (2/3) | +.012 (3/3) | +.010 (3/3) | +.013 (3/3) | +.011 (3/3) | +.017 (3/3) | +.013 (3/3) | +.021 (3/3) | +.020 (3/3) |
| unique base / student | .272/.260 | .294/.280 | .303/.295 | .327/.316 | .359/.346 | .391/.383 | .413/.411 | .430/.435 | .439/.441 |
| dead base / student | .002/.002 | .002/.001 | .007/.002 | .009/.004 | .017/.003 | .027/.003 | .033/.002 | .032/.001 | .033/.000 |
| student–teacher agreement | .55 | .58 | .58 | .57 | .55 | .54 | .53 | .52 | .52 |

- NUS N9: Δ mAP@R −.005 at epoch 4 and −.001 at epoch 9; unique −.025 / −.016; dead .060 → .010.
- Epoch 4: NUS N4 +.001 (unique −.045); Flickr N4 +.004 (unique −.089).
- Student slots kept per patch after the mask vs the teacher's: Flickr N4 3.64 vs 2.79; NUS N4 2.51 vs 1.78; NUS N9 2.22 vs 1.58; COCO N39 / N44 2.87 vs 1.94–1.95.
- Deployed slot cosine, base → PD1: Flickr N4 .74 → .94; NUS N4 .68 → .79; NUS N9 .64 → .73; COCO N39 / N44 .70 → .78.
- Slot-code NMI, base → PD1: Flickr N4 .69 → .78; NUS N4 .66 → .72; NUS N9 .64 → .71; COCO N44 .69 → .72.
- Primary-object ΔR: NUS N4 +.22 → N9 +.48; COCO N39 +.59 → N44 +.48.

Readings (descriptive):
1. The retrieval gain on COCO appears from epoch 9 and grows late. The base's late decline (.620 → .601) is mostly avoided under student routing (.631 → .622). At epoch 4 no dataset gains.
2. The code-diversity cost (unique) is largest early and gone by epoch 34 on COCO. Dead codes stay near zero under student routing at every epoch.
3. The extra-slot gap (student keeps 0.6–0.9 more slots than the teacher) barely shrinks with training. It is a property of the pre-mask target, not of length.

---

## 2026-10-13 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage PD: caption-free student router + transport-plan distillation (StableMoE two-stage / Learning by Cheating), COCO N39. Neither arm passes the primary 3/3 rule. Both pass the pooled and the pre-declared object-axis readings, and both are robust in the global-differs stratum. PD1, one stage with the student used only at deployment, does it with retrieval UP (+.012, 3/3) and healthy codes. PD2 freezes the student at epoch 20 and trains under it: retrieval is higher still (+.022), but unique codes fall .09 on 3/3 seeds, so P-HEALTH fails and the slot tokens grow alike (cos .91). The student imitates the caption plan on only about half the patches, yet the deployed main-object codes become object-specific at about the K1d0 level

**Status:** 🟡 screen. PD1 passes the pooled and object-axis readings with retrieval and health intact, and fails the primary 3/3 by .007 on one seed. 🔴 for stage 2 (PD2 fails P-HEALTH). User decision 2026-10-13: "두 단계 고정 라우터 + 수송 계획 증류 (StableMoE·LbC) 을 시도해보자" (survey shortlist B.1).
- Pre-registration `stagePD/PREREGISTRATION.md`, written before any cell. It has two amendments: one before the arm cells (the smoke-check import order and the row count), and one after the cells (where three retrieval numbers come from).
- Cells 21:25–22:29 KST: 6 (seeds 42–44), all rc 0. Two per GPU on GPUs 0–2 because of a slot-ordering bug in the chain; it is fixed for later runs.
- Code is uncommitted. Pins: `stagePD/SOURCE_DIGESTS.txt` (cells), and `SOURCE_DIGESTS_amend2.txt` after the extraction-guard fix.
- Tests: `tests/test_free_router.py`, 32 tests; sandboxed mutant battery 15/15 killed; full suite with no new failure (38 known failures).
- Gate: the S1v Flickr cell's log.csv is byte-identical to the original. Smoke passed after amendment 1.
- Every arm checkpoint holds the 5 student tensors. All 12 runs (6 arms, 3 S2c bases, 3 K1d0 references) were re-scored on this tree.
- Records: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/` (`SUMMARY.md`, `summary_pd.json`, `RESULT.md`). Descriptive, n = 3, no test.

**Change (base + one delta):**
- PD1 = S2c + `--free_router anchors --lambda_plan_distill 1.0`.
- PD2 = PD1 + `--free_router_freeze_epoch 20`.

The student has 4 learned queries. With one cross-attention read over the image's own routing keys (detached), they produce the 4 local anchors. The unchanged Sinkhorn router turns these anchors into a plan, with the same epsilon, the same unbalanced marginals and the same adaptive top-p.

While captions route, the loss is a per-patch KL from the caption-routed pre-mask plan (the teacher, detached) to the student's plan. Only the student receives this gradient.

The student replaces the codebook-mean anchors wherever captions do not route. That covers deployment in both arms, and in PD2 it also covers training from epoch 20 on (stage 1 = epochs 0–19, stage 2 = epochs 20–39).

**Pre-registered endpoints (vs the S2c base, T = .18):**

| arm | ΔS_obj per seed | mean | primary 3/3 | pooled | ΔR primary-object per seed | object-axis (mean ≥ .18, 3/3 > 0) | global-differs 3/3 > 0 | ΔmAP@R | health |
|---|---|---|---|---|---|---|---|---|---|
| PD1 | +.443 / +.173 / +.235 | +.284 | fail (s43 .173) | pass | +1.00 / +.38 / +.39 | pass | yes | +.012 pass (3/3 up) | pass (dead 0, Δunique −.01..+.01) |
| PD2 | +.421 / +.088 / +.193 | +.234 | fail | pass | +1.04 / +.19 / +.17 | pass | yes | +.022 pass | **fail** (Δunique −.096 / −.085 / −.092) |
| PD2 − PD1 (stage-2 effect) | −.022 / −.085 / −.042 | −.050 | — | — | +.04 / −.19 / −.23 | — | — | +.010 | Δunique −.09 |
| K1d0 (reference, addendum 2) | +.407 / +.190 / +.408 | +.335 | pass | pass | +1.22 / +.41 / +.62 | pass | yes | −.001 | pass |

**Per-seed values (deployed codes, validation rows):**

| arm | mAP@R | unique | R primary [95 % CI] | R primary, person words removed / only | train/deploy agreement | deployed codeword S | D7c slot-1 mass on the object | slot cos | slot overlap | slot-code NMI | 4-slot unique |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S2c base | .6116 / .6079 / .6135 | .446 / .437 / .443 | −.47 / +.26 / +.15 | −.95, −.01 / +.28, +.22 / +.32, −.17 | .44 | −.05 / +.01 / +.05 | 1.11 / 1.16 / 1.08 | .68–.72 | .33–.36 | .67–.68 | .72–.76 |
| K1d0 | .6196 / .6109 / .5990 | .467 / .433 / .440 | +.75 / +.67 / +.77 | +.77, +.69 / +.73, +.51 / +.77, +.74 | .55–.57 | +.14 / +.09 / +.10 | 1.78 / 1.84 / 1.89 | .74–.78 | .34–.37 | .70–.71 | .73–.76 |
| PD1 | .6277 / .6209 / .6197 | .435 / .440 / .450 | +.53 [.41, .64] / +.64 / +.54 | +.60, +.34 / +.71, +.44 / +.59, +.42 | .60–.61 | +.14 / +.15 / +.13 | 1.91 / 1.89 / 1.69 | .78–.79 | .48–.50 | .73 | .74–.78 |
| PD2 | .6315 / .6361 / .6316 | .350 / .352 / .351 | +.57 / +.46 / +.31 | +.55, +.57 / +.42, +.51 / +.20, +.49 | .78–.79 | +.12 / +.16 / +.12 | 1.76 / 1.73 / 1.66 | .90–.91 | .53–.55 | .77–.78 | .65–.69 |

Student–teacher argmax agreement on patch rows (training log; chance .25) goes from .34–.37 at epoch 0 to .52 at epoch 39 for PD1, and to .57 at epoch 19 for PD2. The distillation KL at the end of stage 1 is .33 for PD1 at epoch 39 (eps .1) and .02 for PD2 at epoch 19 (eps .53).

**Readings.**
1. The pre-registered branch closest to the result is "PD1 good, stage 2 hurts". A distilled caption-free router used only at deployment makes the deployed main-object codes object-specific: own-slot sharing rises for non-person objects too (person words removed: base −.95/+.28/+.32 vs PD1 +.60/+.71/+.59). It lifts the deployed codeword S and the slot-1 object grounding (D7c 1.1 → 1.7–1.9) to K1d0's level, and it also lifts retrieval on 3/3 seeds. With K1d0 retrieval was −.001; with PD1 it is +.012.
2. The primary 3/3 rule fails on PD1 seed 43 by .007. As with K1d0 at N44, the secondary object axis is what dilutes S_obj (seed 43 secondary R +.105 vs base +.138).
3. The student copies the caption plan's argmax on only about half the patches, and the student routing is softer (effective slots per patch 2.7 vs 2.3; overlap .48 vs .34). The gain therefore does not come from reproducing the caption plan exactly. A reading consistent with these numbers, not tested: plan distillation gives the deployed router image-conditioned anchors that point the object slot at the object (D7c), which the codebook-mean anchors never do.
4. Stage 2 (training under the frozen student) buys retrieval (+.010 over PD1) and train/deploy agreement (.79), but makes the slot tokens alike (cos .91, NMI .78) and costs .09 unique codes. This is the same direction as T2, where the contrastive term on deployment-routed forwards collapsed the slots. When every loss is computed on caption-free routing, the slots lose what keeps them apart.
5. The text path stays load-bearing in PD1: the deployed router is a distillation of caption grounding, and captions remain the loss targets.

**Not done / next candidates (user decision):**
- the stability protocol for PD1 (COCO N44, NUS N4/N9, Flickr N4);
- PD1 + K1d0 together (both deployment-side levers; one adds a caption loss on the caption-free forward, the other the routing);
- a shorter or later stage 2.

---

## 2026-10-13 [analysis, branch text-diag-2026-09 — no training] Dataset image and label characteristics (Flickr25k, NUS-WIDE, MS-COCO; CIFAR-10 for contrast): what each benchmark's retrieval relevance is made of, and what that means for the text path

**Status:** 🟡 analysis (user request 2026-10-13 "각 데이터셋 별로 이미지 특징과 레이블 특징을 분석해"). Two independent agents worked from the setting1 split files: one ran local statistics, one did a literature survey with its own recount, and their counts agree. I re-checked the deciding numbers myself: COCO column order, base rates, base rate without the top label, and the one-bit floor. Records are in `/home/yschoi/GroundedDNA/result/analysis/textdiag_dataset_characteristics_20261013/` (`local_stats/`, `web_stats/`, `pair_heads/`). Descriptive, no test.

**Facts about the files the code reads** (`dataset/<ds>/setting1/*.txt`, relevance = share ≥ 1 label):
- **COCO:** the 80 columns are the category names in alphabetical order, not category-id order (3,000 of 3,000 rows match alphabetical in my check, 0 match id order). Train 10,000 is disjoint from the DB of 107,218, which deviates from HashNet, where train is drawn from the DB.
- **Flickr:** the column order is non-alphabetical and known only empirically. The DB is 23,000 and includes 419 label-free images. There are 42 label-free queries, which always score AP 0, so the maximum mAP@R is .979.
- **NUS:** query and train are sampled per class. Sky is 56 % of the query set vs 38 % of the DB. Single-label images are 16 % of queries vs 46 % of the DB.

| | Flickr25k | NUS-WIDE-21 | MS-COCO | CIFAR-10 |
|---|---|---|---|---|
| source | 25k "most interesting" CC Flickr photos 2007–08, aesthetic bias (MIR 2008) | Flickr, keyword-folder crawl, 240-px thumbnails (92 % upscaled for CLIP) | Flickr, deliberately non-iconic multi-object scenes (ECCV 2014) | 32×32 tiny images |
| labels | 24 "potential" concepts, one annotator per topic (MIR 2010) | 21 most frequent of 81 | 80 thing categories (no stuff, no scene) | 10 classes |
| label occurrences: person / objects+animals / scene / stuff / time-light | 25 / 28 / 12 / 26 / 5 % | 13 / 21 / 11 / 52 / 2 % | 19 / 81 / 0 / 0 / 0 % | 0 / 100 % |
| labels per DB image | 3.71 | 2.09 (query 3.33) | 2.93 | 1 |
| chance relevance (random query–DB pair) | .54 | .36 | .35 | .10 |
| one-bit "dominant label" mAP@5000 (my check, 600 queries) | .68 (people) | .65 (sky) | .61 (person) | — |
| relevance left without the dominant label | .51 | .27 | .09 (person = 76 % of relevance) | — |
| relevant pairs that share only scene/stuff/time labels | 63 % | 78 % | 0 % | — |
| dark images (mean luminance < .25) | 12–15 % (night label tracks darkness) | 6–9 % | 3–5 % | 3 % |
| where label words sit in s2v3 captions | person → object fields; scene/stuff/time → scene and global | stuff/scene → scene field (33 % vs 8 % in objects) | object fields (32–46 %); scene field 3–7 % | — |

**Readings for this line.**
1. Retrieval relevance means different things in each dataset. On COCO it is mostly "both images contain a person". On NUS it is mostly "both show sky, clouds or water". Flickr is a mixture with a very high floor. Every mAP@R should be read next to these floors. Our cells' validation mAP@R is computed on a different split, so it is not directly comparable to the one-bit floors above.
2. The K1d0 dataset split fits this picture. COCO labels and caption object fields agree, and K1d0 moves the COCO object slot strongly, for non-person objects too (person-split check above). On NUS the main-object field names trees and rocks (tree 32 % and rock 6 % of object-axis pairs), and the labels live in the scene field. So the object-axis endpoint measures a weak axis there, and an object-slot effect could not raise NUS retrieval in any case. This is a hypothesis, not tested.
3. Lighting and time words are labels on Flickr (night, sunset) and NUS (sunset), and they are among the top Flickr user tags (MIR 2008). This matches the v7 pilot: banning light/time words lowered image specificity only on Flickr and NUS. It supports a Flickr/NUS prompt that allows visible light/time words as scene modifiers.
4. The new s2v3 captions name labels about half as often as the old v4/v5b captions. Literal hits: Flickr 18.8 vs 37.5 %, NUS 40 vs 61 %. The old captions over-generate "dark/light/sky": "dark" appears in 43 % of old Flickr captions vs 10.5 % of new ones. Seven Flickr labels are category words that no caption uses (plant_life, structures, transport, …).
5. NUS images are small thumbnails, labels are partly noisy (Izadinia et al. 2015), and CLIP zero-shot is weakest on NUS among VOC/COCO/NUS (TaI-DPT 2023). Of the three datasets, NUS has the lowest ceiling for any image-only axis signal.

---

## 2026-10-13 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage K1′ addendum 3, K1d0 stability (COCO N44, NUS N4 and N9, Flickr N4; S2c base): NOT stable by the pre-registered rule. The primary 3/3 reading fails in every setting. The declared pooled reading passes at COCO N44 (mean +.26, 3/3 > 0, robust, retrieval +.014) and at Flickr N4 (mean +.17, reported only), and fails at NUS N4 (mean −.03). At NUS N9 it passes only on a base seed outlier, and retrieval there is in the user zone (−.009). The claim level (pass at both COCO and both NUS lengths) is not met. Descriptive: on COCO the main-object axis moves strongly at both lengths, while on NUS nothing moves.

**Status:** 🔴 for "K1d0 is a stable result" (pre-registered claim level). 🟡 for the COCO-only mechanism observation (post hoc, see below). Pre-registration `stageK1/PREREGISTRATION.md` addendum 3, written 18:0x KST before the cells; user decision 2026-10-13 "후보 1의 안정성 확인을 진행". Cells 18:29–19:45 KST: 12 (K1d0 = S2c + `--text_code_kl_path notext --text_code_kl_share 0`, seeds 42–44), all rc 0. Tree = the stageT12 pin; post job verified the digests unchanged after the batch (`source_digest_recheck_d.txt`). Scoring is the same as addenda 1–2 and covers arm and base with the same tools at the same length: A3 v2 S2 axes with stratified readings and the v3 reference, d4d6, D7c, slot structure, and labels for evaluation only. Best copies pruned (24 files, 7.9 GB). Records are in `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012/` (`SUMMARY_D.md`, `summary_k1d.json`, `RESULT_D.md`). The title line of `SUMMARY_D.md` was inherited from the addendum-1 reducer and is wrong; its numbers are the addendum-3 cells. The pooled reading below was computed from `summary_k1d.json` because the reducer did not print it. Descriptive, n = 3, no test.

**Pre-registered endpoints (S_obj = mean codon R over the kept object axes; COCO/Flickr primary+secondary, NUS primary):**

| setting (T) | ΔS_obj per seed | mean | primary 3/3 ≥ T | pooled (mean ≥ T, ≥2/3 > 0) | global-differs sign 3/3 | ΔmAP@R (P-RET) | health |
|---|---|---|---|---|---|---|---|
| COCO N39 (.18), addendum 2 | +.41 / +.19 / +.41 | +.33 | pass | pass | yes | −.001 pass | pass |
| COCO N44 (.18) | +.054 / +.304 / +.429 | +.262 | fail | pass | yes | +.014 pass | pass |
| NUS N4 (.15) | −.207 / +.047 / +.075 | −.028 | fail | fail | no | −.006 pass | pass |
| NUS N9 (.15) | +.727 / +.022 / −.144 | +.202 | fail | pass (base s42 R −.67 outlier) | no | −.009 user zone | pass |
| Flickr N4 (.10, reported) | +.120 / +.310 / +.076 | +.169 | fail | pass | yes | −.003 pass | pass |

**Mechanism (arm − base, means of 3 seeds; per-seed signs in brackets):**

| setting | train/deploy agreement | deployed codeword S | codon S (4 axes) | dead codes | slot-token cos | unique | label lift slot 1 (eval only) |
|---|---|---|---|---|---|---|---|
| COCO N44 | +.115 (3/3) | +.083 (3/3) | +.134 (3/3) | −.027 (3/3) | +.047 (3/3) | +.001 | 2.05 → 2.54 (3/3) |
| NUS N4 | +.042 (3/3) | +.087 (2/3) | +.088 (2/3) | −.014 | +.047 (3/3) | +.008 | 1.67 → 1.68 |
| NUS N9 | +.065 (3/3) | −.051 (1/3) | +.026 | −.036 (3/3) | +.082 (3/3) | +.008 | 1.58 → 1.62 |
| Flickr N4 | +.044 (3/3) | +.091 (3/3) | +.051 (3/3) | −.001 | +.051 (3/3) | −.021 | 1.57 → 1.54 |

**Per-axis primary-object R with each run's own 95 % bootstrap interval (post hoc reading, not an endpoint):**

| setting | base R per seed | K1d0 R per seed | own-slot lift base → K1d0 | other-slot lift |
|---|---|---|---|---|
| COCO N39 | (addendum 2 base) | +.75 / +.67 / +.77 | → 8.0–8.3× | 3.7–4.1× |
| COCO N44 | −.01 / +.03 / +.39 | +.83 / +.77 / +.97 (all intervals > +.6) | 4.3–5.4× → 8.6–9.2× | 3.5–4.7× (unchanged) |
| NUS N4 | +.24 / +.18 / +.21 | +.03 / +.22 / +.29 | 4.9–5.6× → 4.6–5.9× | 4.1–4.4× |
| NUS N9 | −.67 / +.31 / +.26 | +.06 / +.33 / +.12 | 2.3–5.3× → 4.5–5.8× | 3.9–4.5× |
| Flickr N4 | +.66 / +.35 / +.39 | +.50 / +.61 / +.43 | 4.1–5.6× → 4.8–5.5× | 2.8–3.3× |

On Flickr the gain is in the secondary-object axis (R base −.06 / −.13 / +.12 → K1d0 +.33 / +.24 / +.23). On COCO the secondary axis stays noisy (N44 s42 −.65). It is what pulls COCO N44 seed 42 under T, even though that seed's primary axis moved from −.01 to +.83.

**Readings.**
1. The pre-registered stability rule fails. K1d0 is not called a result, and the secondary-axis noise on COCO is not argued away after the fact.
2. Every setting has higher train/deploy code agreement, 12/12 seeds. Applying the caption loss to the caption-free pass does pull the deployed codes toward the caption-routed ones. On COCO this turns into image-to-image object sharing in slot 1: own-slot lift roughly doubles at both lengths, other slots stay the same, and COCO category lift rises 3/3. On NUS the agreement rises without any slot-specific sharing.
3. Slot-token cosine rises by .05–.08 everywhere, so the deployed slots grow more alike. The S gain on COCO happens despite that, not because the slots separate.
4. Candidate reasons for the dataset split, not tested: (a) training length (COCO 39–44 epochs vs NUS 4–9); (b) NUS images and tags are scene- and stuff-heavy, so the main-object caption field has less to anchor (the dataset-characteristics analysis of 2026-10-13 addresses this); (c) NUS base seeds vary more than the per-run intervals (base N9 s42 −.67 with interval [−.83, −.50]), so three seeds cannot settle a .15 change there.

**Not done:** a NUS length that matches COCO's step count; any change of the endpoint to the primary axis alone (that would be a new pre-registration).

**Post hoc check, same day (CPU, not an endpoint): is the COCO gain only "people photos"?** Half of the COCO main-object evaluation pairs come from the word "man" (52 %; woman 12 %, person 6 %). NUS pairs are led by tree 32 %, person 17 %, rock 6 %; Flickr by person 32 %, man 21 %, woman 14 % (`person_split/pair_heads.json`). The unchanged A3 v2 S2 scorer was rerun with one change to the object-axis noun rule. In one mode person words never define a pair; in the other only person words do (`person_split/a3_person_split.py`). In identity mode the wrapper reproduces the recorded value exactly (N44 s43 R .7662, 21,496 pairs).

| COCO main-object R per seed (95 % interval) | base S2c | K1d0 | mean Δ |
|---|---|---|---|
| N39, person words removed (6,048 pairs) | −.95 / +.28 / +.32 | +.77 / +.73 / +.77 (all intervals > +.58) | +.87 |
| N39, person words only (15,950 pairs) | −.01 / +.22 / −.17 | +.69 / +.51 / +.74 | +.63 |
| N44, person words removed | −.11 / −.03 / +.47 | +.78 / +.84 / +.81 (all intervals > +.63) | +.70 |
| N44, person words only | +.13 / +.11 / +.27 | +.91 / +.61 / +1.13 | +.72 |

Without person words, own-slot lift is 18–22× under K1d0 against 8–10× for the other slots; the base gives 4–14× against 8–11×. The COCO gain therefore holds for non-person objects and within person pairs alike. It is not a people detector. Outputs are in `person_split/`.

---

## 2026-10-13 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage K1′ addendum 2 (COCO N39, S2c/S2n bases): the K1′d control WITHOUT sharing (K1d0 — the existing own-caption `text_code_kl` simply applied to the caption-free forward) passes P-DELTA_obj 3/3 (+.41 / +.19 / +.41, mean +.33; robust in the global-differs reading; retrieval −.001; health intact) and is at least as strong as K1d with sharing (mean +.28) — the lever is the PATH, not the cross-image soft target. Dense keys+values (K1dDV), the whitened strong temperature (K1dT1b) and colour-stripped captions (S2nK1d) add nothing on top (means +.12 / +.16 / +.10). One length, one dataset: the stability protocol decides

**Status:** 🟡 screen pass for K1d0 (one cell; the K1d screen also passed one cell and then failed the follow-up — same caution). 🔴 for the cross-image-sharing reading of K1′ at COCO N39: sharing adds nothing over the path alone (pre-registered reading of addendum 2). Pre-registration `stageK1/PREREGISTRATION.md` addendum 2 (written before the cells; user decision 2026-10-13 "1~4를 바로 시작"). Cells 2026-10-13 16:32–17:2x KST: 12 (seeds 42–44; K1d0 = S2c + `--text_code_kl_path notext --text_code_kl_share 0`; K1dDV = S2c on dense keys and values (`--routing_key_source packed_dense --patch_value_source dense`) + K1d; K1dT1b = S2c + K1d + `--cibhash_dynamic_tau_alpha 0.9 --cibhash_dynamic_tau_space transformed`; S2nK1d = S2n + K1d), all rc 0, flags verified in args.txt; no new code (tree = the stageT12 pin, unchanged after the batch); scoring as the K1′ stages (A3 v2 S2 axes with stratified readings, v3 reference for every arm; d4d6; D7c; slot structure; label-based secondary endpoint, evaluation only); best copies pruned (7.9 GB). Records `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012/` (`SUMMARY_C.md`, `summary_k1c.json`). Descriptive, n = 3, no test.

**Per-seed values (deployed codes, validation rows):**

| arm | mAP@R per seed | unique | S_obj codon per seed | S_obj, global differs | codon S (4 axes) | deployed codeword S | train/deploy agreement | slot-token cos | label lift slot 1 |
|---|---|---|---|---|---|---|---|---|---|
| S2c base | 0.6116 / 0.6079 / 0.6135 | 0.446 / 0.437 / 0.443 | -0.135 / +0.201 / +0.030 | -0.099 / +0.261 / +0.058 | +0.033 / +0.103 / +0.007 | -0.046 / +0.014 / +0.051 | 0.445 / 0.439 / 0.444 | 0.679 / 0.685 / 0.722 | 1.69 / 2.11 / 2.17 |
| S2n base | 0.6086 / 0.6088 / 0.6118 | 0.442 / 0.450 / 0.449 | +0.021 / +0.018 / +0.370 | +0.056 / +0.041 / +0.424 | +0.048 / +0.061 / +0.060 | -0.024 / -0.031 / +0.054 | 0.417 / 0.426 / 0.400 | 0.720 / 0.704 / 0.676 | 1.97 / 2.15 / 2.18 |
| S2cK1d (ref) | 0.6120 / 0.6063 / 0.6137 | 0.459 / 0.444 / 0.440 | +0.377 / +0.233 / +0.318 | +0.471 / +0.291 / +0.443 | +0.153 / +0.213 / +0.249 | +0.069 / +0.093 / +0.158 | 0.556 / 0.537 / 0.543 | 0.728 / 0.736 / 0.764 | 2.41 / 2.19 / 2.49 |
| S2cK1d0 | 0.6196 / 0.6109 / 0.5990 | 0.467 / 0.433 / 0.440 | +0.271 / +0.391 / +0.438 | +0.378 / +0.479 / +0.518 | +0.254 / +0.200 / +0.204 | +0.142 / +0.090 / +0.103 | 0.562 / 0.569 / 0.553 | 0.737 / 0.775 / 0.764 | 2.43 / 2.30 / 2.32 |
| S2cK1dDV | 0.6034 / 0.6138 / 0.6171 | 0.494 / 0.488 / 0.514 | +0.200 / +0.112 / +0.155 | +0.265 / +0.128 / +0.207 | +0.165 / +0.173 / +0.189 | +0.075 / +0.035 / +0.006 | 0.617 / 0.623 / 0.627 | 0.841 / 0.852 / 0.838 | 2.00 / 2.17 / 2.22 |
| S2cK1dT1b | 0.6118 / 0.6169 / 0.6052 | 0.462 / 0.466 / 0.476 | +0.158 / +0.286 / +0.123 | +0.228 / +0.325 / +0.126 | +0.180 / +0.143 / +0.046 | +0.092 / +0.058 / +0.009 | 0.552 / 0.534 / 0.564 | 0.760 / 0.742 / 0.771 | 2.04 / 2.15 / 2.19 |
| S2nK1d | 0.6150 / 0.6196 / 0.6048 | 0.456 / 0.460 / 0.467 | +0.121 / +0.253 / +0.325 | +0.203 / +0.307 / +0.388 | +0.198 / +0.228 / +0.167 | +0.075 / +0.076 / +0.118 | 0.543 / 0.542 / 0.511 | 0.732 / 0.760 / 0.730 | 2.32 / 2.31 / 2.10 |

**Verdicts (pre-registered; T = .18):**

| arm vs base | ΔS_obj codon per seed | mean | P-DELTA (3/3 ≥ .18) | pooled (mean ≥ .18 & 2/3 > 0) | Δ, global differs | ΔmAP@R (P-RET) | P-HEALTH | Δunique |
|---|---|---|---|---|---|---|---|---|
| S2cK1d0 vs S2c base | +0.407 / +0.190 / +0.408 | +0.335 | **pass** | pass | +0.478 / +0.218 / +0.461 | -0.0012 (pass) | pass | +0.021 / -0.004 / -0.003 |
| S2cK1dDV vs S2c base | +0.335 / -0.089 / +0.125 | +0.124 | fail | fail | +0.365 / -0.133 / +0.149 | +0.0004 (pass) | pass | +0.048 / +0.052 / +0.071 |
| S2cK1dT1b vs S2c base | +0.293 / +0.084 / +0.093 | +0.157 | fail | fail | +0.328 / +0.064 / +0.068 | +0.0003 (pass) | pass | +0.016 / +0.030 / +0.033 |
| S2nK1d vs S2n base | +0.100 / +0.235 / -0.045 | +0.097 | fail | fail | +0.147 / +0.266 / -0.035 | +0.0034 (pass) | pass | +0.014 / +0.010 / +0.018 |
| S2cK1d (ref) vs S2c base | +0.512 / +0.032 / +0.288 | +0.277 | fail | pass | +0.571 / +0.030 / +0.385 | -0.0003 (pass) | pass | +0.013 / +0.007 / -0.003 |

**Mechanism.** (1) D7c slot-1 mass ratio on the named object (deployed, chance 1): K1d0 1.78 / 1.84 / 1.89 (the highest and most consistent of the line; K1d 1.82 / 1.81 / 1.61; S2c base 1.11 / 1.16 / 1.08), K1dDV 1.31 / 1.25 / 1.19, K1dT1b 1.38 / 1.18 / 1.26, S2nK1d 1.43 / 1.42 / 1.59. (2) K1d0 lifts the train/deploy agreement (.44 → .55–.57) and the deployed codeword S (+.14 / +.09 / +.10) as much as K1d; its `text_code_kl` value on the caption-free path is .80 vs .54 on the caption path of the base (the deployment-routed tokens start further from the caption's codewords). (3) Dense keys+values with the v3 captions raise unique codes (+.05–.07, dead 0) and agreement (.62) but make the slots more alike (cos .84) and dilute the object-slot gain; the whitened strong temperature keeps the gain's sign on 3/3 (+.29 / +.08 / +.09) without adding to it; colour stripping does not help on COCO.

**Reading.** At COCO N39 the effective change is not the cross-image soft target but WHERE the existing own-caption text→code term acts: applied to the deployment-routed slot tokens, the term that already existed in B1 makes the deployed object-slot codes element-specific, ground slot 1 on the named object (1.8×) and costs no retrieval. This is simpler than K1′ (no new target, one path flag) and fits the line's diagnosis (the gap was the caption-routed → deployment transfer; Stage S2 mechanism 1, S1v reading 3). The K1d follow-up showed that a one-cell 3/3 pass can fail at N44/NUS, so K1d0 needs the same stability protocol (COCO N44, NUS N4/N9, Flickr N4) before anything is called a result.

## 2026-10-13 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage T1/T2: the text-similarity contrastive temperature (v42) strengthened (α .3 → .9; raw or whitened caption space) and the per-slot contrastive moved half onto the caption-free (deployment) forwards. No arm passes the primary rule or the declared pooled reading; the whitened-space strong temperature (T1b) gives a modest consistent lift (+.29 / −.06 / +.12, mean +.11); the deployment-path contrastive (T2) makes the four slot tokens nearly identical (cos .68–.72 → .90–.92) and removes dead codes without moving the object-slot codes. The soft-shared target on the deployment path (K1′d) stays the only lever that meets the pooled reading (mean +.28)

**Status:** 🔴 both routes fail the pre-registered rules on the S2c base at COCO N39 (`stageT12/PREREGISTRATION.md`, written before any cell; user decision 2026-10-13 "T1+T2 를 병행하고 결과를 보자"). 🟡 T1b as a weak, retrieval-free direction. The recipe already modulates the per-slot two-view contrastive temperature by raw caption cosine (τ_ij = .3·(1 + .3·cos); on the current captions τ spans .31–.39, max/min 1.1–1.25). Code (uncommitted; `stageT12/SOURCE_DIGESTS.txt` pins 174 files): `--cibhash_dynamic_tau_space {raw, transformed}`, `--cibhash_path {text, notext, both}` + `--cibhash_notext_weight` (the contrastive on two extra caption-free forwards of the two views, EMA write and revival skipped once each; the dynamic-τ caption features stay the caption path's; one term either way). `tests/test_cibhash_path.py` 16 pass; sandboxed mutants 7/7 killed; full suite 1,600 pass / 38 known failures / 0 new; gate `td1_flickr_Tgate_s42` (defaults) byte-identical to `td1_flickr_S1v_N4_s42`; smoke `td1_coco_Tsmoke_s42` flags and loss column verified. Cells 2026-10-13 14:50–15:40 KST: 12 (S2c base, COCO N39, seeds 42–44; T1a α .9 raw; T1b α .9 whitened; T2a `both .5` with the recipe τ; T2b `both .5` + α .9 whitened), all rc 0; scoring as the K1′ stages (A3 v2 S2 axes with the stratified readings, v3 reference; d4d6; D7c; slot structure; label-based secondary endpoint, evaluation only); best copies pruned (8.5 GB); digests unchanged. Records `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageT12_dynamic_tau_20261013/`. Descriptive, n = 3, no test.

**Per-seed values (deployed codes, validation rows; S_obj = mean codon R over primary + secondary; K1d = the K1′ screen's gate-ON K1′d cells as the comparison row):**

| arm | mAP@R per seed | unique | dead | S_obj codon per seed | S_obj, global differs | codon S (4 axes) | deployed codeword S | train/deploy agreement | slot-token cos | label lift slot 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 0.6116 / 0.6079 / 0.6135 | 0.446 / 0.437 / 0.443 | 0.041 / 0.042 / 0.031 | -0.135 / +0.201 / +0.030 | -0.099 / +0.261 / +0.058 | +0.033 / +0.103 / +0.007 | -0.046 / +0.014 / +0.051 | 0.445 / 0.439 / 0.444 | 0.679 / 0.685 / 0.722 | 1.69 / 2.11 / 2.17 |
| K1d (ref) | 0.6120 / 0.6063 / 0.6137 | 0.459 / 0.444 / 0.440 | 0.009 / 0.011 / 0.013 | +0.377 / +0.233 / +0.318 | +0.471 / +0.291 / +0.443 | +0.153 / +0.213 / +0.249 | +0.069 / +0.093 / +0.158 | 0.556 / 0.537 / 0.543 | 0.728 / 0.736 / 0.764 | 2.41 / 2.19 / 2.49 |
| T1a | 0.6160 / 0.6108 / 0.6031 | 0.426 / 0.452 / 0.454 | 0.066 / 0.067 / 0.067 | -0.002 / -0.111 / +0.104 | +0.016 / -0.107 / +0.148 | -0.018 / +0.005 / +0.049 | -0.032 / -0.028 / -0.028 | 0.318 / 0.317 / 0.324 | 0.675 / 0.660 / 0.656 | 1.98 / 1.91 / 2.10 |
| T1b | 0.6282 / 0.6108 / 0.6016 | 0.441 / 0.436 / 0.433 | 0.020 / 0.023 / 0.023 | +0.156 / +0.137 / +0.147 | +0.213 / +0.183 / +0.140 | +0.083 / +0.050 / +0.052 | +0.002 / +0.046 / -0.103 | 0.445 / 0.466 / 0.449 | 0.739 / 0.731 / 0.699 | 2.09 / 2.15 / 1.99 |
| T2a | 0.6131 / 0.6250 / 0.6036 | 0.422 / 0.402 / 0.423 | 0.006 / 0.005 / 0.011 | -0.053 / +0.182 / -0.039 | -0.027 / +0.164 / +0.003 | +0.092 / +0.074 / +0.047 | +0.079 / +0.022 / -0.072 | 0.519 / 0.532 / 0.484 | 0.908 / 0.902 / 0.895 | 1.86 / 2.18 / 1.52 |
| T2b | 0.6205 / 0.6252 / 0.6144 | 0.410 / 0.416 / 0.436 | 0.005 / 0.005 / 0.005 | +0.084 / +0.147 / +0.137 | +0.105 / +0.186 / +0.188 | +0.086 / +0.076 / +0.061 | -0.043 / -0.060 / +0.009 | 0.554 / 0.540 / 0.536 | 0.925 / 0.908 / 0.915 | 2.05 / 2.07 / 2.17 |

**Verdicts (pre-registered):**

| arm vs S2c base | ΔS_obj codon per seed | mean | P-DELTA (3/3 ≥ .18) | pooled secondary (mean ≥ .18 & 2/3 > 0) | Δ, global differs | ΔmAP@R (P-RET) | P-HEALTH |
|---|---|---|---|---|---|---|---|
| K1d (ref) | +0.512 / +0.032 / +0.288 | +0.277 | fail | pass | +0.571 / +0.030 / +0.385 | -0.0003 (pass) | pass |
| T1a | +0.133 / -0.312 / +0.074 | -0.035 | fail | fail | +0.115 / -0.368 / +0.091 | -0.0010 (pass) | pass |
| T1b | +0.291 / -0.065 / +0.117 | +0.115 | fail | fail | +0.312 / -0.079 / +0.083 | +0.0025 (pass) | pass |
| T2a | +0.082 / -0.019 / -0.070 | -0.002 | fail | fail | +0.072 / -0.097 / -0.055 | +0.0029 (pass) | pass |
| T2b | +0.219 / -0.054 / +0.107 | +0.091 | fail | fail | +0.205 / -0.075 / +0.130 | +0.0090 (pass) | pass |

**Mechanism.** (1) D7c slot-1 mass ratio on the named object (deployed, chance 1): T1a [1.07, 0.99, 1.04], T1b [0.95, 1.18, 1.22], T2a [1.08, 1.1, 0.86], T2b [1.14, 1.13, 1.03] vs the base 1.11 / 1.16 / 1.08 and K1d 1.82 / 1.81 / 1.61. (2) T1a (strong τ in RAW caption space) lowers the train/deploy codeword agreement from .44 to .32 and leaves S_obj at the base level: in raw space the modulation follows the common short-phrase component rather than the element. T1b (the same strength in the whitened space) keeps agreement at .45–.47, lifts S_obj on 2/3 seeds (+.29 / −.06 / +.12) and costs nothing in retrieval (+.0025); it is the one temperature setting with a positive mean, below the pooled bar. (3) T2 (half the contrastive on the deployment-routed forwards) raises the agreement to .48–.55 and removes dead codes (.03–.04 → .005) but collapses the local slot tokens towards each other (cos .68–.72 → .90–.92; unique −.02 to −.04): a two-view instance contrastive under the single codebook-mean anchor set pulls all four slots to the same image-level solution — the opposite of what the per-slot structure needs — so S_obj does not move (T2a mean −.00, T2b +.09 only through the T1b component). (4) K1′d on the same base and seeds: S_obj +.51 / +.03 / +.29 (mean +.28, pooled reading met, retrieval −.0003), slot cos .73–.76. The soft-shared TARGET on the deployment path moves the codes; softening the REPULSION (T1) or moving the instance contrastive to that path (T2) does not.

**Reading.** The temperature route as a device for the cross-image direction is answered on this base: strengthening it to the point where τ varies 2.5× within a batch changes little (and hurts if measured in raw space), and applying the instance contrastive to the deployment forwards destroys slot separation. The pre-registered table's third row applies ("the temperature route does not make deployed slot codes element-specific at this strength/path; K1′ remains the only positive lever"). T1b's whitened-space modulation is retrieval-free and could ride along with K1′d, but it is not a lever on its own. Not a paper result; nothing adopted.

## 2026-10-13 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage K1′ follow-up (COCO N44, NUS N4/N9, Flickr N4; S2c base): the pre-registered stability rule is NOT met — no arm passes P-DELTA_obj on 3/3 seeds at a second length or on NUS; the direction is consistent (K1dG0 − G0 ≥ T on 9 of 12 seed–cells, positive 10/12, mean +.21; K1d − base positive 11/12) but the per-seed spread is as large as T. Retrieval: K1d (gate ON) costs nothing (COCO N44 +.020, NUS ±.002, Flickr −.003); the gate-OFF arms cost −.003 to −.015. Not a result; a seed extension with a pooled rule is the honest next step

**Status:** 🔴 for the claim-level bar of addendum 1 (pass at N39 AND N44 on COCO and on NUS at both lengths): fails. 🟡 as a consistent direction worth a pre-registered seed extension. Pre-registration `stageK1/PREREGISTRATION.md` addendum 1 (written before these cells). Cells 2026-10-13 00:59–02:3x KST: 36 (S2c base; arms G0 = `--disable_global_gate`, K1d = `--text_code_kl_share 0.5 --text_code_kl_share_tau 0.025 --text_code_kl_path notext`, K1dG0 = both; COCO N44, NUS N4 and N9, Flickr N4; seeds 42–44; the Stage S2 S2c cells as the gate-ON base), all rc 0; scoring as the screen (A3 v2 S2 axes + stratified readings, v3 reference, `stageK1/gstrat_b`; d4d6; D7c; slot structure; the label-based secondary endpoint); 72 best-checkpoint copies pruned (23.6 GB); source digests unchanged. Records `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012/` (`SUMMARY_B.md`, `summary_k1b.json`). Descriptive, n = 3 per cell, no test.

**Per-seed values (deployed codes, validation rows; S_obj = mean codon R over the kept object axes — COCO/Flickr primary + secondary, NUS primary; label lift = slot-1 codon agreement lift on label-sharing pairs, evaluation only):**

| cell | arm | mAP@R per seed | S_obj codon per seed | S_obj, global differs | codon S (4 axes) | deployed codeword S | train/deploy agreement | label lift slot 1 |
|---|---|---|---|---|---|---|---|---|
| coco_N44 | base | 0.6080 / 0.6000 / 0.5953 | +0.034 / +0.106 / +0.149 | +0.108 / +0.113 / +0.145 | +0.063 / +0.116 / +0.034 | -0.018 / -0.008 / -0.037 | 0.438 / 0.436 / 0.452 | 2.14 / 1.93 / 2.07 |
| coco_N44 | G0 | 0.5885 / 0.5949 / 0.5991 | +0.113 / -0.151 / -0.014 | +0.063 / -0.090 / -0.000 | +0.023 / +0.012 / +0.029 | -0.012 / -0.005 / +0.003 | 0.398 / 0.406 / 0.397 | 1.37 / 1.60 / 1.73 |
| coco_N44 | K1d | 0.6243 / 0.6265 / 0.6111 | +0.070 / +0.243 / +0.152 | +0.098 / +0.344 / +0.203 | +0.104 / +0.227 / +0.168 | +0.102 / +0.147 / +0.068 | 0.542 / 0.536 / 0.524 | 2.25 / 2.55 / 2.13 |
| coco_N44 | K1dG0 | 0.6017 / 0.5968 / 0.5739 | +0.393 / +0.287 / +0.140 | +0.409 / +0.297 / +0.199 | +0.157 / +0.166 / +0.064 | +0.143 / +0.151 / +0.018 | 0.539 / 0.521 / 0.527 | 1.78 / 1.83 / 2.09 |
| nus_N4 | base | 0.7314 / 0.7205 / 0.7091 | +0.237 / +0.175 / +0.213 | +0.221 / +0.069 / +0.246 | -0.094 / +0.149 / +0.027 | -0.080 / -0.051 / -0.072 | 0.447 / 0.448 / 0.443 | 1.72 / 1.71 / 1.57 |
| nus_N4 | G0 | 0.7165 / 0.7108 / 0.7104 | +0.137 / +0.113 / +0.077 | +0.136 / +0.102 / +0.060 | +0.010 / +0.095 / -0.019 | +0.017 / -0.015 / -0.049 | 0.440 / 0.452 / 0.443 | 1.68 / 1.59 / 1.67 |
| nus_N4 | K1d | 0.7160 / 0.7282 / 0.7212 | +0.141 / +0.242 / +0.112 | +0.179 / +0.230 / +0.100 | +0.142 / +0.112 / -0.017 | -0.068 / -0.010 / -0.060 | 0.489 / 0.477 / 0.489 | 1.61 / 1.64 / 1.68 |
| nus_N4 | K1dG0 | 0.7082 / 0.7208 / 0.7180 | +0.569 / +0.082 / +0.232 | +0.634 / +0.116 / +0.204 | +0.183 / +0.278 / +0.076 | +0.071 / +0.085 / -0.055 | 0.474 / 0.471 / 0.455 | 1.63 / 1.59 / 1.64 |
| nus_N9 | base | 0.7192 / 0.7038 / 0.7153 | -0.671 / +0.305 / +0.263 | -0.637 / +0.351 / +0.336 | -0.126 / +0.286 / +0.022 | -0.177 / +0.155 / +0.012 | 0.420 / 0.447 / 0.430 | 1.51 / 1.62 / 1.61 |
| nus_N9 | G0 | 0.6966 / 0.7021 / 0.7060 | -0.099 / -0.021 / -0.094 | -0.127 / -0.070 / -0.073 | +0.108 / +0.075 / +0.057 | +0.046 / +0.032 / -0.030 | 0.410 / 0.433 / 0.417 | 1.43 / 1.57 / 1.48 |
| nus_N9 | K1d | 0.7167 / 0.7161 / 0.7068 | +0.315 / +0.448 / +0.391 | +0.402 / +0.529 / +0.459 | +0.212 / +0.173 / +0.085 | +0.030 / -0.018 / -0.051 | 0.473 / 0.491 / 0.483 | 1.65 / 1.65 / 1.59 |
| nus_N9 | K1dG0 | 0.7120 / 0.7126 / 0.6882 | +0.341 / +0.061 / -0.100 | +0.393 / +0.143 / -0.118 | +0.184 / +0.069 / -0.027 | -0.013 / +0.169 / -0.067 | 0.433 / 0.467 / 0.465 | 1.55 / 1.72 / 1.47 |
| flickr25k_N4 | base | 0.7670 / 0.7620 / 0.7479 | +0.298 / +0.111 / +0.253 | +0.376 / +0.120 / +0.256 | +0.218 / +0.101 / +0.198 | +0.082 / +0.023 / +0.008 | 0.576 / 0.564 / 0.557 | 1.67 / 1.46 / 1.58 |
| flickr25k_N4 | G0 | 0.7482 / 0.7491 / 0.7345 | -0.153 / +0.099 / +0.177 | -0.166 / +0.083 / +0.163 | -0.010 / -0.066 / +0.122 | -0.024 / -0.024 / +0.019 | 0.537 / 0.509 / 0.521 | 1.60 / 1.54 / 1.41 |
| flickr25k_N4 | K1d | 0.7601 / 0.7646 / 0.7440 | +0.440 / +0.518 / +0.249 | +0.526 / +0.630 / +0.254 | +0.290 / +0.271 / +0.138 | +0.034 / +0.069 / +0.008 | 0.599 / 0.619 / 0.581 | 1.58 / 1.57 / 1.48 |
| flickr25k_N4 | K1dG0 | 0.7598 / 0.7522 / 0.7488 | +0.000 / +0.400 / +0.349 | +0.010 / +0.432 / +0.393 | +0.043 / +0.257 / +0.209 | +0.083 / +0.191 / +0.106 | 0.600 / 0.599 / 0.586 | 1.54 / 1.57 / 1.52 |

**Verdicts (pre-registered; 3/3 seeds ≥ T; K1d against the gate-ON base, K1dG0 against G0):**

| cell (T) | arm vs base | ΔS_obj codon per seed | P-DELTA_obj | Δ, global differs | ΔmAP@R (P-RET) | P-HEALTH |
|---|---|---|---|---|---|---|
| coco_N44 (0.18) | G0 vs base | +0.079 / -0.258 / -0.164 | fail | -0.044 / -0.203 / -0.145 | -0.0069 (pass) | pass |
| coco_N44 (0.18) | K1d vs base | +0.036 / +0.137 / +0.003 | fail | -0.010 / +0.231 / +0.058 | +0.0195 (pass) | pass |
| coco_N44 (0.18) | K1dG0 vs G0 | +0.280 / +0.438 / +0.155 | fail | +0.345 / +0.387 / +0.200 | -0.0034 (pass) | pass |
| nus_N4 (0.15) | G0 vs base | -0.100 / -0.062 / -0.137 | fail | -0.085 / +0.033 / -0.186 | -0.0078 (pass) | pass |
| nus_N4 (0.15) | K1d vs base | -0.096 / +0.068 / -0.102 | fail | -0.042 / +0.161 / -0.147 | +0.0015 (pass) | pass |
| nus_N4 (0.15) | K1dG0 vs G0 | +0.432 / -0.031 / +0.155 | fail | +0.498 / +0.014 / +0.144 | +0.0031 (pass) | pass |
| nus_N9 (0.15) | G0 vs base | +0.572 / -0.327 / -0.357 | fail | +0.510 / -0.421 / -0.408 | -0.0112 (user zone) | pass |
| nus_N9 (0.15) | K1d vs base | +0.985 / +0.142 / +0.128 | fail | +1.039 / +0.178 / +0.123 | +0.0004 (pass) | pass |
| nus_N9 (0.15) | K1dG0 vs G0 | +0.440 / +0.082 / -0.006 | fail | +0.519 / +0.214 / -0.045 | +0.0027 (pass) | pass |
| flickr25k_N4 (0.1) | G0 vs base | -0.451 / -0.013 / -0.076 | fail | -0.542 / -0.037 / -0.094 | -0.0151 (user zone) | pass |
| flickr25k_N4 (0.1) | K1d vs base | +0.142 / +0.407 / -0.004 | fail | +0.150 / +0.510 / -0.002 | -0.0027 (pass) | pass |
| flickr25k_N4 (0.1) | K1dG0 vs G0 | +0.154 / +0.302 / +0.172 | pass | +0.176 / +0.349 / +0.230 | +0.0096 (pass) | pass |

**Reading.** (1) The screen's passing configuration (S2c + K1dG0) does not repeat at the pre-registered bar: COCO N44 +.28 / +.44 / +.15 (one seed under .18), NUS N4 +.43 / −.03 / +.16, NUS N9 +.44 / +.08 / −.01; Flickr N4 passes (+.15 / +.30 / +.17, reported only). Pooled over the four follow-up cells, K1dG0 − G0 is ≥ T on 9/12 and positive on 10/12 seed–cells (mean +0.214); K1d − base is positive on 11/12 (mean +0.154) with NUS N9 at +.99 / +.14 / +.13 and Flickr at +.14 / +.41 / −.00. The per-seed spread (SD ≈ .15–.25 within a cell) is of the order of T, as first noted at Stage S1, so a 3/3-per-cell rule cannot be met by an effect of this size with three seeds; no pooled rule was pre-registered, so none is applied. (2) The gate: the gate-OFF advantage seen on COCO N39 is not general — on NUS N9 and Flickr N4 the gate-ON K1d has the higher absolute S_obj (NUS N9 .32 / .45 / .39 vs .34 / .06 / −.10; Flickr .44 / .52 / .25 vs .00 / .40 / .35) and K1dG0 is the more seed-erratic arm there. (3) Retrieval: K1d (gate ON) is free — COCO N44 +.020 (.6010 → .6206; S1b at N44 .6336), NUS +.002 / +.000, Flickr −.003 — while G0 costs −.007 to −.015 and K1dG0 −.003 to −.015 against the gate-ON base. (4) Mechanism holds everywhere: train/deploy agreement .42–.45 → .47–.54 under K1d on every cell; deployed codeword S positive on COCO N44 K1d (+.10 / +.15 / +.07) and K1dG0; the 4-axis codon S rises in 11/12 K1d cells. (5) Honest standing: K1′ on the deployment path is the only intervention of this line that moves the deployed object-slot codes in the pre-registered direction on every dataset; its size (≈ +.2–.3 codon S_obj against ≈ +.0–.2 for the base) is at the noise level of a three-seed cell. Options for the user: a pre-registered seed extension (seeds 45–47 on S2c {base, G0, K1d, K1dG0} at COCO N39/N44 and NUS N4/N9 with a pooled rule declared first), K1d on richer axis captions (the v5/v6 line), or closing the arm.

## 2026-10-13 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage K1′ screen (COCO N39): the soft-shared text→code target applied to the caption-free (deployment) forward, with the global gate OFF, makes the deployed object-slot codes element-specific on the S2 caption base — P-DELTA_obj passes 3/3 (+.47 / +.58 / +.47 vs the gate-OFF base; +.55 / +.19 / +.38 vs the gate-ON base), retrieval within −.005, health intact, the gain survives the global-stratified reading; on the S1v base (old captions) no arm passes; the N44 / NUS follow-up decides whether this is a result

**Status:** 🟡 screen passed on one base at one length; the pre-registered stability rule (N44 and NUS) is running (addendum 1). Nothing adopted yet; the gate-OFF requirement is a structural change for the user. Pre-registration `stageK1/PREREGISTRATION.md` (written before any cell; addendum 1 before the follow-up). User decisions 2026-10-10/12: target = the full axis phrase with soft sharing; gate 2×2; COCO categories evaluation-only; bases S1v and S2c. Code (uncommitted; `stageK1/SOURCE_DIGESTS.txt` pins 173 files, the 4 edited sources differ from the S1v pin): `--text_code_kl_share` (target_i = .5 p_t(i) + .5 Σ_j w_ij p_t(j), w = softmax over the other caption-bearing batch rows of the whitened caption-feature cosine / τ₂ = .025 — the pre-check's ≈ 3 effective mates), `--text_code_kl_path notext` (the whole term on an extra caption-free forward of the same view, every cached step, train and val; the quantizer's EMA write and revival skipped once so the forward changes no codebook state; term count unchanged), `--disable_global_gate` (existing). `tests/test_text_code_kl_share.py` 30 pass; sandboxed mutants 11/11 killed; full suite 1,584 pass / 38 known failures / 0 new; gate `td1_flickr_K1gate_s42` (defaults) byte-identical to `td1_flickr_S1v_N4_s42`; smoke `td1_coco_K1smoke_s42` (1 epoch) flags and loss column verified. Cells 2026-10-12 21:48–00:4x KST: 30 (bases S1v = dense keys+values with the old V5b captions, S2c = the S1b model with the v3 axis captions; arms G0 = gate OFF, K1t = sharing on the caption path, K1tG0, K1d = sharing on the caption-free forward, K1dG0; seeds 42–44; COCO N39), all rc 0; scoring: A3 v2 with the stratified readings (`precheck/global_stratified.py`; V5b reference and plain axes for S1v, v3 reference and S2 axes for S2c), d4d6, D7c, slot structure, the label-based secondary endpoint (`stageK1/label_codon_agreement.py`, evaluation only); best-checkpoint copies pruned (20.3 GB); source digests unchanged. Records `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012/`. Descriptive, n = 3, no test.

**Per-seed values (deployed codes, validation rows; S_obj = mean codon R over primary + secondary; label lift = codon agreement lift of slot 1 on COCO-category pairs):**

| base | arm | mAP@R per seed | unique | S_obj codon | S_obj, global differs | codon S (4 axes) | deployed codeword S | train/deploy agreement | label lift slot 1 |
|---|---|---|---|---|---|---|---|---|---|
| S1v | base | 0.6280 / 0.6247 / 0.6358 | 0.425 / 0.428 / 0.429 | -0.008 / +0.039 / +0.024 | +0.028 / +0.065 / +0.029 | -0.010 / +0.030 / +0.046 | -0.024 / +0.080 / +0.022 | 0.585 / 0.593 / 0.596 | 1.99 / 2.09 / 2.32 |
| S1v | G0 | 0.6005 / 0.6068 / 0.6053 | 0.463 / 0.460 / 0.454 | -0.196 / -0.118 / -0.151 | -0.165 / -0.086 / -0.156 | -0.029 / -0.029 / +0.005 | -0.041 / -0.067 / -0.043 | 0.569 / 0.594 / 0.562 | 1.58 / 1.52 / 1.30 |
| S1v | K1t | 0.6271 / 0.6239 / 0.6320 | 0.434 / 0.454 / 0.446 | +0.071 / +0.079 / +0.047 | +0.095 / +0.116 / +0.053 | +0.018 / +0.076 / +0.025 | -0.036 / +0.013 / +0.044 | 0.623 / 0.616 / 0.601 | 2.23 / 2.12 / 2.19 |
| S1v | K1tG0 | 0.5989 / 0.5915 / 0.5953 | 0.476 / 0.482 / 0.475 | +0.061 / -0.008 / +0.070 | +0.077 / +0.008 / +0.063 | -0.005 / -0.016 / +0.032 | +0.011 / -0.032 / +0.069 | 0.594 / 0.599 / 0.595 | 1.62 / 1.61 / 1.70 |
| S1v | K1d | 0.6450 / 0.6316 / 0.6330 | 0.428 / 0.433 / 0.445 | +0.056 / +0.008 / +0.138 | +0.070 / -0.006 / +0.166 | +0.020 / +0.052 / +0.017 | +0.060 / -0.001 / -0.009 | 0.645 / 0.652 / 0.646 | 2.23 / 2.27 / 2.37 |
| S1v | K1dG0 | 0.5813 / 0.5879 / 0.5932 | 0.482 / 0.485 / 0.475 | +0.079 / +0.011 / -0.009 | +0.086 / +0.003 / +0.002 | +0.029 / -0.000 / +0.039 | +0.025 / -0.024 / +0.028 | 0.643 / 0.645 / 0.640 | 1.82 / 1.51 / 1.76 |
| S2c | base | 0.6116 / 0.6079 / 0.6135 | 0.446 / 0.437 / 0.443 | -0.135 / +0.201 / +0.030 | -0.099 / +0.261 / +0.058 | +0.033 / +0.103 / +0.007 | -0.046 / +0.014 / +0.051 | 0.445 / 0.439 / 0.444 | 1.69 / 2.11 / 2.17 |
| S2c | G0 | 0.6147 / 0.5948 / 0.6040 | 0.461 / 0.461 / 0.436 | -0.058 / -0.187 / -0.056 | -0.106 / -0.183 / -0.058 | -0.077 / -0.028 / +0.022 | -0.076 / -0.073 / -0.023 | 0.437 / 0.402 / 0.402 | 1.99 / 1.44 / 1.63 |
| S2c | K1t | 0.6184 / 0.6076 / 0.6032 | 0.445 / 0.434 / 0.429 | +0.162 / +0.174 / +0.292 | +0.161 / +0.209 / +0.353 | +0.114 / +0.124 / +0.109 | -0.037 / +0.021 / -0.056 | 0.497 / 0.492 / 0.460 | 1.94 / 2.08 / 2.25 |
| S2c | K1tG0 | 0.5950 / 0.5928 / 0.5802 | 0.441 / 0.429 / 0.453 | +0.004 / +0.229 / +0.052 | -0.002 / +0.194 / +0.111 | +0.066 / +0.013 / +0.051 | -0.001 / -0.017 / -0.009 | 0.440 / 0.465 / 0.457 | 1.42 / 1.71 / 1.59 |
| S2c | K1d | 0.6120 / 0.6063 / 0.6137 | 0.459 / 0.444 / 0.440 | +0.377 / +0.233 / +0.318 | +0.471 / +0.291 / +0.443 | +0.153 / +0.213 / +0.249 | +0.069 / +0.093 / +0.158 | 0.556 / 0.537 / 0.543 | 2.41 / 2.19 / 2.49 |
| S2c | K1dG0 | 0.5975 / 0.5994 / 0.6025 | 0.459 / 0.462 / 0.468 | +0.412 / +0.393 / +0.412 | +0.439 / +0.432 / +0.495 | +0.154 / +0.145 / +0.140 | +0.100 / +0.067 / +0.107 | 0.509 / 0.520 / 0.517 | 2.14 / 2.08 / 2.38 |

**Verdicts (pre-registered; T = .18, 3/3 seeds; K1t/K1d against the gate-ON base, K1tG0/K1dG0 against G0):**

| base | arm | ΔS_obj codon per seed | P-DELTA_obj | ΔS_obj, global differs | P-ROBUST (gate ON) | ΔmAP@R mean (P-RET) | P-HEALTH | Δlabel lift slot 1 |
|---|---|---|---|---|---|---|---|---|
| S1v | G0 vs base (gate ON) | -0.188 / -0.157 / -0.176 | fail | -0.193 / -0.151 / -0.185 | n/a | -0.0253 (user zone) | pass | -0.42 / -0.57 / -1.02 |
| S1v | K1t vs base (gate ON) | +0.079 / +0.040 / +0.023 | fail | +0.067 / +0.051 / +0.024 | True | -0.0018 (pass) | pass | +0.23 / +0.03 / -0.13 |
| S1v | K1tG0 vs G0 | +0.257 / +0.110 / +0.222 | fail | +0.242 / +0.094 / +0.219 | n/a | -0.0090 (user zone) | pass | +0.04 / +0.09 / +0.40 |
| S1v | K1d vs base (gate ON) | +0.064 / -0.031 / +0.113 | fail | +0.042 / -0.071 / +0.137 | False | +0.0070 (pass) | pass | +0.24 / +0.18 / +0.05 |
| S1v | K1dG0 vs G0 | +0.275 / +0.129 / +0.143 | fail | +0.251 / +0.089 / +0.158 | n/a | -0.0167 (user zone) | pass | +0.25 / -0.01 / +0.47 |
| S2c | G0 vs base (gate ON) | +0.077 / -0.388 / -0.086 | fail | -0.007 / -0.445 / -0.116 | n/a | -0.0065 (pass) | pass | +0.30 / -0.67 / -0.54 |
| S2c | K1t vs base (gate ON) | +0.297 / -0.028 / +0.262 | fail | +0.260 / -0.052 / +0.295 | False | -0.0012 (pass) | pass | +0.26 / -0.03 / +0.09 |
| S2c | K1tG0 vs G0 | +0.062 / +0.415 / +0.108 | fail | +0.105 / +0.377 / +0.169 | n/a | -0.0152 (user zone) | pass | -0.57 / +0.27 / -0.04 |
| S2c | K1d vs base (gate ON) | +0.512 / +0.032 / +0.288 | fail | +0.571 / +0.030 / +0.385 | True | -0.0003 (pass) | pass | +0.73 / +0.08 / +0.33 |
| S2c | K1dG0 vs G0 | +0.470 / +0.580 / +0.468 | pass | +0.545 / +0.616 / +0.553 | n/a | -0.0047 (pass) | pass | +0.15 / +0.65 / +0.75 |

**Mechanism.** (1) D7c slot-1 mass ratio on the named object (deployed, chance 1): S2c base 1.11 / 1.16 / 1.08 → K1d 1.82 / 1.81 / 1.61, K1dG0 1.55 / 1.59 / 1.84; S1v base .88 / 1.12 / 1.05 → K1d 1.37 / 1.45 / 1.58, K1dG0 1.39 / 1.65 / 1.43; G0 and K1t ≈ 1.0–1.3. The caption-free-path term is the first intervention in this line that makes the deployed router put more of slot 1 on the named object. (2) Train/deploy codeword agreement rises under K1d on both bases (S1v .59 → .65; S2c .44 → .54) and the deployed codeword S becomes positive on S2c (+.07 / +.09 / +.16 for K1d; +.10 / +.07 / +.11 for K1dG0, vs −.05 / +.01 / +.05 for the base) — the first positive deployed codeword S of this line. (3) The gate: on S2c, removing the gate alone lowers S_obj (G0 +.08 / −.39 / −.09 vs base −.14 / +.20 / +.03) and K1dG0 then lifts it to +.41 / +.39 / +.41 with the smallest seed spread of any cell; with the gate ON the K1d values are larger but seed-erratic (+.38 / +.23 / +.32 absolute; +.51 / +.03 / +.29 vs base). The gate-ON gains are not copies of a shared global code (the global-differs reading keeps them). (4) K1t (sharing on the caption path) moves S_obj by +.02–.08 only on either base: the cross-image pull transfers to deployment only when it is applied to the deployment-routed tokens. (5) On S1v the deployed S_obj stays ≈ 0 for every arm (K1d +.06 / −.03 / +.11): the dense slot values do not give the term something to pull on, the old long captions give a weaker element signal (pre-check 1: lower head-noun agreement), or both. (6) Costs: on S2c the gate-OFF cells lose −.005 to −.015 mAP@R against their gate-ON counterparts, and the S2c base itself sits .014 below S1b on COCO (Stage S2), so K1dG0-S2c is ≈ −.025 below the current model's COCO retrieval; unique codes +.01–.03, dead ≈ .01.

**Reading.** The pre-registered table's second row applies on the S2c base: the caption-routed codes were already axis-specific (Stage S2) and the deployed codes follow only when the text→code pull is applied to the deployment-routed slot tokens themselves (K1d); the gate OFF makes the effect stable across seeds. This is the first configuration in the line whose DEPLOYED object-slot codes meet the pre-registered specificity bar; it is not yet a result: the stability rule (COCO N44, NUS N4/N9) runs next (addendum 1), the gate-OFF structural change and the ≈ −.025 COCO retrieval cost are user decisions, and the label-based lift (slot 1: 1.7–2.2 → 2.1–2.5, evaluation only) is reported, not used. Correction to the S1v entry's outlook: dense slot values were expected to make K1′ bite; on COCO they did not, while the distinct axis captions did.

## 2026-10-10 [analysis, no training] K1′ pre-checks: (1) similar axis phrases do point to images sharing the axis element — 2–6× more often than visually similar images — but only if the soft sharing concentrates on a few nearest batch-mates; (2) the codon-level S of the current models is NOT a copy of a shared global code: it stays when pairs with the same or similar global codeword are removed (gate-OFF control unchanged), so the gate shapes codon S through training, not by copying at evaluation

**Status:** 🟢 analysis (both checks done; nothing trained). Approval: user 2026-10-10 ("내 질문에 대답하면서 '사전 확인'을 진행해줘"), after the user's K1′ decisions (target = the full axis phrase with soft sharing; global gate 2×2; COCO categories and NUS tags for evaluation only). Scripts and outputs: `result/analysis/textdiag_2026-10/precheck/`; bundle `/home/yschoi/GroundedDNA/result/analysis/textdiag_K1_prechecks_20261010/`. CPU only. Descriptive, no test.

**Pre-check 1 — phrase-neighbour agreement** (`phrase_neighbours.py`, `phrase_neighbours_sharp.py`). Held-out validation rows only (COCO 1,000 / NUS 1,050 / Flickr 500); phrase space = CLIP text after each caption set's own partial whitening (the space K1′ would use); caption sets old (V5b/V4, used by S1b/S1v), S2c, S2n. k = 10 nearest phrases per row and axis:

| COCO, primary object | same head noun | label Jaccard (evaluation only) |
|---|---|---|
| phrase neighbours, old / S2c / S2n | .35 / .50 / .54 | .347 / .389 / .405 |
| image neighbours (CLIP image feature) | .19 / .30 / .30 | .379 |
| random pairs | .02–.04 | .075 |

Across datasets, phrase neighbours share the axis head noun 2–6× more often than image neighbours (COCO secondary .16–.39 vs .05–.08, scene .25–.59 vs .12–.28; NUS primary .20–.52 vs .08–.18) and their label overlap is far above random and close to image neighbours (labels describe the whole image). S2 phrases give higher head-noun agreement (short phrases built around the noun); old phrases give equal or higher label overlap on NUS and Flickr.
Soft-sharing rule (label-free, set on training rows): one softmax over the batch with the own phrase keeping half the weight spreads the other half over 48–60 of 63 batch-mates (label Jaccard of the shared part .07–.10 vs .06–.09 uniform) — useless. Revised rule: weight .5 on the own phrase, .5 by a softmax over the 63 batch-mates with tau2 set to ~3 effective batch-mates (tau2 .018–.033). Shared part on validation rows: same head noun .25 (old) / .42 (S2n) vs .02–.04 uniform on the COCO primary axis (scene .19–.46 vs .02–.03); label Jaccard .27–.31 vs .07–.08 (COCO), .23–.32 vs .15 (NUS), .27–.35 vs .16 (Flickr). The revised rule is the one K1′ will use (to be fixed in its pre-registration).

**Pre-check 2 — global-stratified codon S** (`global_stratified.py`, a wrapper of the unchanged A3 v2 scorer; `run_global_stratified.sh`; `summarize_gstrat.py`). Deployed codes on the validation rows of 42 existing runs (COCO N39, NUS N4, Flickr N4: S1b, S1v, S2c, S2n × 3 seeds; Flickr B1 = `td1_flickr_H2` gate ON and G0 = `td3_G0` gate OFF as controls), the scoring arguments of each family's earlier scoring. Checks: the unstratified readings reproduce the recorded scores bit-identically (smoke on COCO S1b N39 s42, codeword and codon); positive control — slot 1's code replaced by (global codeword mod 64): its own-slot lift on the primary axis 2.5–6.5 with all pairs, .97–1.16 when pairs with the same global codeword are removed, .48–1.16 in the dissimilar half (the stratification removes copied coincidences).

| dataset | model | codon S: all pairs / global codeword differs / least-alike half of global codewords | object-axis S: same three | object pairs sharing the global codeword (all pairs) |
|---|---|---|---|---|
| COCO | S1b | +.023 / +.025 / +.033 | −.005 / +.004 / +.123 | .044 (.009) |
| COCO | S1v | +.022 / +.030 / +.044 | +.018 / +.041 / +.031 | .043 (.009) |
| COCO | S2c | +.048 / +.077 / +.092 | +.032 / +.073 / +.090 | .096 (.009) |
| COCO | S2n | +.056 / +.090 / +.221 | +.137 / +.174 / +.262 | .093 (.009) |
| NUS | S1b | +.058 / +.061 / +.155 | +.028 / +.037 / +.027 | .051 (.010) |
| NUS | S1v | +.040 / +.064 / +.161 | +.039 / +.061 / +.148 | .052 (.010) |
| NUS | S2c | +.027 / +.040 / +.217 | +.208 / +.179 / +.259 | .105 (.010) |
| NUS | S2n | +.074 / +.092 / +.040 | +.234 / +.253 / +.448 | .104 (.010) |
| Flickr | S1b | +.094 / +.108 / +.089 | +.210 / +.239 / +.266 | .054 (.017) |
| Flickr | S1v | −.008 / −.006 / −.019 | +.019 / +.019 / +.074 | .056 (.017) |
| Flickr | S2c | +.172 / +.208 / +.260 | +.221 / +.251 / +.309 | .088 (.017) |
| Flickr | S2n | +.127 / +.153 / +.227 | +.227 / +.273 / +.407 | .088 (.017) |
| Flickr | B1 (gate ON) | +.155 / +.172 / +.213 | +.293 / +.342 / +.374 | .053 (.016) |
| Flickr | G0 (gate OFF) | +.003 / +.005 / +.006 | +.020 / +.021 / +.070 | .053 (.016) |

Seed level: S with the same-global pairs removed ≥ S with all pairs in 33/42 runs, in the least-alike half in 31/42 (the drops are small).

**Reading.** (1) K1′'s premise holds: phrase similarity groups images by the axis element better than image similarity does, and the sharing must concentrate on ~3 nearest batch-mates to carry that signal. Old captions are usable for K1′ (label overlap equal or higher than S2 on NUS/Flickr). (2) The codon-level S is not produced at evaluation by the two images sharing the same or a similar global codeword (only 4–10 % of element pairs share it; S stays or rises without them, and the control shows such copies would be removed). The Stage 4-G reading "global information replicated into the local codons" is therefore not supported as a copy mechanism; but training without the gate still removes the codon S (Flickr B1 +.155 vs G0 +.003), so the gate acts through training (how codewords and codon heads are learned). Correction to the 2026-10-10 S2 discussion: the COCO S2n primary-axis split (codeword R −.24 vs codon R +.22) is not explained by global copying (its object S rises under stratification); its mechanism is unknown. (3) For K1′: the gate 2×2 stays informative (training effect); a gate-ON codon gain would not be a copy artefact, and the stratified reading is added as a robustness reading. (4) Under S2 captions, element pairs share the global codeword twice as often (.09–.11 vs .04–.06): the global slot became more element-aligned (S2 also rewrote the global caption).

## 2026-10-10 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage S2: one prompt for four distinct axis captions (primary object / secondary object / action-relation / scene; countable things vs spread-out stuff; colour only as a modifier), trained as two arms (colour words kept / stripped). The deployed slots separate and the caption-routed codes become strongly axis-specific, but the deployed codes do not; the short phrases identify their own image less well (CLIP image→own-caption retrieval falls on most fields) and MS-COCO retrieval falls .014–.033; P-DELTA_obj fails everywhere and the pre-registered dataset-specific-prompt trigger fires

**Status:** 🔴 for the codon claim (P-DELTA_obj fails in both arms on every dataset and length) and for adoption on MS-COCO (P-RET user zone at N39, S2c past the stop line at N44) and NUS-WIDE N4 (user zone). 🟡 Flickr25K (retrieval +.004 to +.011; scene-slot specificity up at N4 in both arms). Per the pre-registration, a dataset failing P-RET or P-SCENE triggers a dataset-specific prompt (user decision 2026-10-09): MS-COCO and NUS-WIDE (and Flickr25K through P-SCENE at N9) → user decision; colour comparison split → user decision. Pre-registration `stageS2/PREREGISTRATION.md` (written before the first pilot; amendments 1–5 recorded before the cells they affect). User decisions (2026-10-09): one prompt for all three datasets first; axes primary object / secondary object / action-relation / place-scene; countable things on the object axes, spread-out stuff on the scene axis; secondary-object fallback = another object → a small or background object → another instance or part of the primary object, "none" forbidden; colour and material only as modifiers inside phrases; time and weather allowed inside the scene phrase; decision C = train both colour arms. Base S1b (Stage S1 cells). Model code unchanged (cache variants only). **Not committed** (permission check refused commit/push on 2026-10-09).

**Pilots** (Qwen3-VL-8B-Instruct, greedy, 500 train rows per dataset, `tools/qwen3_s2_axes.py`; gates in the pre-registration): v1 failed the head-noun, banned-word, distinctness and modifier gates. Amendment 1 fixed an instrument defect (the A3 noun rule drops ≤ 3-letter and -ing nouns); v2 failed only the amended head-noun gate (an instrument artefact; passes with the amendment-2 head rule), banned words on Flickr and the modifier gate. v3 (the second and last allowed revision): head nouns pass; Flickr banned words 1.35 %; image-specificity/axis identification below the old captions on Flickr (narrowly) and MS-COCO (.733 vs .797); the colour-modifier neighbour gate fails on all three (.76 / .80 / .93; definition-corrected .79 / .79 / 1.02) → referred to the user → decision C (amendment 3). The v4 prompt (no colour words) left colour/material modifiers on 14.1 / 8.5 / 8.8 % of phrases → amendment 4: the no-colour arm S2n = v3 with colour and material words removed by a deterministic rule (`stageS2/strip_colour.py`; pilot: heads unchanged 100 %, 0 colour words left).

**Full captions and caches.** v3 generation 2026-10-09 20:20–22:29 KST (Flickr 6,500 / NUS 10,500 / COCO 10,000 rows; tmux `s2_full_<ds>`). Caches `<S1 cache>_s2cap` (v3) and `<S1 cache>_s2capn` (stripped), each with a new leakage-free partial whitening fitted on its own opt-train local fields; text features re-encoded with the cache encoder (re-encode check cos > .9999); all positive controls pass. Amendment 5: the first full strip stopped at its own control (the single word "orange" — the fruit — flagged as a colour word left); a read-only check showed the head rule deleted colour-homograph nouns ("orange with textured peel" → "with peel", "grassy plain with water" → "with water", "worn on head" → "on head"); fix in the strip rule only (the last word of the head chunk is protected when it is a colour/texture word; the scoring rule unchanged); the fixed output differs from the first rule in 22 of 135,000 phrases, each a restoration; chain restarted (`s2_chain2`).

| full-file caption statistic (reported gates) | Flickr | NUS | COCO |
|---|---|---|---|
| median words per field (primary / secondary / action / scene) | 3 / 3 / 4 / 4 | 3 / 3 / 4 / 4 | 3 / 3 / 4 / 4 |
| within-image local↔local CLIP text cosine, new vs old (raw) | .700 vs .600 | .711 vs .617 | .690 vs .583 |
| same, after each run's own partial whitening (the space the model uses), S2c / S2n vs old | .124 / .124 vs .200 | .103 / .105 vs .178 | .117 / .121 vs .138 |
| axis identification, new vs old | .706 vs .703 | .733 vs .710 | .756 vs .782 |
| image excess = within-image minus cross-image axis-caption cosine (raw; LOWER = the four axis captions share less of their image, the design goal), new vs old | .064 vs .145 | .059 vs .140 | .069 vs .108 |
| CLIP image → own-caption R@1 among 1,000 images, old → S2c (global / primary / secondary / action / scene) | .93→.85 / .71→.51 / .33→.20 / .56→.21 / .23→.16 | .83→.75 / .56→.38 / .31→.13 / .51→.17 / .21→.17 | .76→.69 / .30→.35 / .32→.14 / .33→.21 / .16→.16 |
| head noun found (amendment-2 rule) | 99.3 % | 99.5 % | 99.9 % |
| banned words | 1.14 % | 0.40 % | 0.13 % |

**Cells.** Smokes (S2c / S2n, Flickr seed 42, N4) 2026-10-10 00:24–00:28 KST; 34 cells 00:28–01:50 KST in 12 queues (two per GPU, COCO first); all 36 rc 0; args verified (each arm's own cache, caption file and whitening; `siglip_cos`, Gumbel off, 5 slots). Scoring (post job rc 0 at 01:58): `stageS2/a3_v2_s2.py` (v3 captions as the reference for every arm incl. S1b; slot 4 = scene; head-noun rule) on all validation rows (Flickr 2,000 rows); d4d6; D7c on COCO; slot structure; colour-risk test; best-checkpoint copies of the 36 runs pruned (23.6 GB); source digests unchanged. The pre-registered secondary reading with the OLD captions as the reference was not part of the post job and was run afterwards (`stageS2/secondary_oldref.sh`, `summarize_oldref.py`). Records: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009/`. Descriptive, n = 3, no test.

**Pre-registered endpoints (each arm against S1b; T COCO .18 / NUS .15 / Flickr .10 reported):**

| dataset, length | arm | mAP@R mean (Δ) | unique mean (S1b) | ΔS_obj codon per seed | Δscene R codon per seed | P-DELTA_obj | P-SCENE | P-RET | P-HEALTH |
|---|---|---|---|---|---|---|---|---|---|
| COCO, 39 | S2c | .6110 (−.014) | .442 (.379) | −.185 / +.113 / +.138 | +.105 / +.148 / −.155 | fail | fail | user zone | pass |
| COCO, 39 | S2n | .6097 (−.015) | .447 | −.029 / −.070 / +.478 | +.296 / +.110 / −.790 | fail | fail | user zone | pass |
| COCO, 44 | S2c | .6011 (−.033) | .439 (.374) | −.058 / −.019 / +.152 | +.125 / +.005 / −.425 | fail | fail | **stop** | pass |
| COCO, 44 | S2n | .6058 (−.028) | .454 | +.203 / −.006 / +.100 | −.518 / −.206 / −.110 | fail | fail | user zone | pass |
| NUS, 4 | S2c | .7203 (−.013) | .559 (.550) | +.262 / +.283 / +.067 | −.246 / +.008 / +.371 | fail | fail | user zone | pass |
| NUS, 4 | S2n | .7227 (−.010) | .548 | +.102 / +.480 / +.105 | +.094 / −.286 / +.128 | fail | fail | user zone | pass |
| NUS, 9 | S2c | .7128 (−.003) | .559 (.544) | −.705 / +.137 / +.882 | +.280 / −.101 / −.117 | fail | fail | pass | pass |
| NUS, 9 | S2n | .7169 (+.001) | .562 | +.145 / +.196 / +.637 | +.141 / −.338 / +.015 | fail | fail | pass | pass |
| Flickr, 4 | S2c | .7590 (+.008) | .562 (.533) | +.253 / −.166 / −.175 | +.287 / +.189 / +.134 | (reported) | **pass** | pass | pass |
| Flickr, 4 | S2n | .7593 (+.009) | .550 | +.093 / −.082 / −.080 | +.344 / +.072 / +.354 | (reported) | **pass** | pass | pass |
| Flickr, 9 | S2c | .7499 (+.011) | .651 (.634) | +.326 / +.533 / +.056 | +.218 / −.142 / −.059 | (reported) | fail | pass | pass |
| Flickr, 9 | S2n | .7427 (+.004) | .658 | +.472 / −.349 / −.058 | +.264 / +.221 / −.105 | (reported) | fail | pass | pass |

Closest misses: NUS N9 S2n (+.145 / +.196 / +.637, one seed .005 under T) and NUS N4 S2c (+.262 / +.283 / +.067). The per-seed values swing by up to ±.9 (NUS N9 S2c), the endpoint's noise exceeds T, as noted at S1.

**Colour comparison (S2c − S2n) and colour-risk test** (slot-1 codeword lift of "colour-only" pairs: same colour/material modifier, different head noun; "noun-only" pairs: same head noun, no shared modifier; pairs per dataset COCO 408 / 18,544, NUS 1,397 / 10,143, Flickr 3,368 / 45,794 on the validation rows):

| dataset, length | mean ΔmAP | colour-only lift S2c / S2n per seed | colour grouping called (3/3) | pre-registered reading |
|---|---|---|---|---|
| COCO, 39 | +.0013 | 1.02 / 1.18, .65 / 2.05, .87 / .93 | no | keep colour words |
| COCO, 44 | −.0048 | 1.26 / .75, 1.63 / 1.16, 1.12 / .66 | **yes** | S2n preferred |
| NUS, 4 | −.0023 | 2.86 / 2.09, 2.58 / 2.40, 2.13 / 1.68 | **yes** | S2n preferred |
| NUS, 9 | −.0041 | .95 / 1.21, 1.40 / 1.19, 1.49 / 1.57 | no | keep colour words |
| Flickr, 4 | −.0004 | 2.30 / 3.44, 2.94 / 2.69, 2.70 / 2.72 | no | keep colour words |
| Flickr, 9 | +.0071 | 2.89 / 2.30, 3.06 / 3.03, 2.44 / 2.56 | no | keep colour words |

Noun-only lifts are 1.7–8.7 in both arms; colour words change retrieval by at most ±.007 on average.

**Secondary reading — the OLD captions (V4 Flickr/NUS, V5b COCO; slot 4 = scene) as the A3 reference** (pre-registered; `stageS2/summary_oldref.json`):

| dataset, length | ΔS_obj codon S2c per seed | ΔS_obj codon S2n per seed | Δscene R S2c per seed | Δscene R S2n per seed | P-DELTA_obj S2c / S2n |
|---|---|---|---|---|---|
| COCO, 39 | −.341 / +.112 / +.230 | −.058 / −.027 / +.580 | −.042 / +.079 / −.102 | +.142 / +.043 / −.745 | fail / fail |
| COCO, 44 | −.068 / +.077 / +.215 | +.210 / +.115 / +.155 | +.185 / +.019 / −.515 | −.464 / −.191 / −.217 | fail / fail |
| NUS, 4 | +.311 / +.014 / +.088 | +.153 / +.257 / +.163 | −.187 / +.046 / +.252 | +.151 / −.264 / +.006 | fail / **pass** |
| NUS, 9 | −.652 / +.388 / +.627 | +.133 / +.438 / +.302 | +.339 / −.126 / −.078 | +.197 / −.358 / +.057 | fail / fail |
| Flickr, 4 | +.204 / −.199 / −.187 | +.028 / −.144 / −.078 | +.149 / +.262 / +.118 | +.005 / +.003 / +.345 | (reported) |
| Flickr, 9 | +.245 / +.288 / −.018 | +.346 / −.391 / −.072 | +.148 / −.374 / −.088 | +.144 / −.071 / +.064 | (reported) |

NUS-WIDE S2n is the one consistent object-axis signal of this stage: ΔS_obj is positive in all 12 seed × length × reading values and ≥ T in 8 of 12, but it clears T on 3/3 seeds only at N4 in the secondary reading, so by the pre-registered rule (both lengths) it fails. No test was run.

**Mechanism 1 — slot structure (deployed forward, validation rows; S1b = Stage S1 runs):**

| dataset, length | arm | n | slot-token cos | routing overlap | slot NMI | unique 4-slot tuples |
|---|---|---|---|---|---|---|
| coco N39 | S1b | 3 | 0.804±0.017 | 0.411±0.023 | 0.723±0.005 | 0.708±0.007 |
| coco N39 | S2c | 3 | 0.695±0.023 | 0.343±0.015 | 0.674±0.006 | 0.737±0.019 |
| coco N39 | S2n | 3 | 0.700±0.023 | 0.339±0.011 | 0.675±0.016 | 0.735±0.010 |
| coco N44 | S1b | 3 | 0.811±0.013 | 0.419±0.015 | 0.720±0.004 | 0.705±0.012 |
| coco N44 | S2c | 3 | 0.704±0.009 | 0.336±0.010 | 0.685±0.009 | 0.732±0.031 |
| coco N44 | S2n | 3 | 0.703±0.019 | 0.344±0.006 | 0.672±0.003 | 0.743±0.015 |
| nus N4 | S1b | 3 | 0.727±0.031 | 0.242±0.022 | 0.675±0.005 | 0.817±0.006 |
| nus N4 | S2c | 3 | 0.677±0.012 | 0.212±0.011 | 0.655±0.009 | 0.817±0.004 |
| nus N4 | S2n | 3 | 0.678±0.043 | 0.210±0.031 | 0.655±0.016 | 0.814±0.014 |
| nus N9 | S1b | 3 | 0.706±0.017 | 0.242±0.007 | 0.653±0.016 | 0.791±0.013 |
| nus N9 | S2c | 3 | 0.644±0.019 | 0.199±0.008 | 0.644±0.008 | 0.817±0.004 |
| nus N9 | S2n | 3 | 0.647±0.009 | 0.214±0.011 | 0.641±0.007 | 0.809±0.011 |
| flickr N4 | S1b | 3 | 0.799±0.027 | 0.393±0.018 | 0.717±0.015 | 0.800±0.014 |
| flickr N4 | S2c | 3 | 0.741±0.035 | 0.354±0.024 | 0.685±0.007 | 0.813±0.016 |
| flickr N4 | S2n | 3 | 0.753±0.051 | 0.373±0.024 | 0.702±0.021 | 0.796±0.029 |
| flickr N9 | S1b | 3 | 0.758±0.022 | 0.330±0.020 | 0.738±0.013 | 0.876±0.029 |
| flickr N9 | S2c | 3 | 0.763±0.015 | 0.330±0.024 | 0.728±0.015 | 0.893±0.010 |
| flickr N9 | S2n | 3 | 0.740±0.012 | 0.323±0.033 | 0.723±0.011 | 0.889±0.013 |

**Mechanism 2 — caption-routed vs deployed codes (d4d6, means over 3 seeds; codeword S over the four local axes; S1b scored with its own old captions, S2 with v3):**

| dataset, length | agreement S1b / S2c / S2n | caption-routed codeword S S1b / S2c / S2n | deployed codeword S S1b / S2c / S2n |
|---|---|---|---|
| coco N39 | 0.568 / 0.443 / 0.415 | +0.127 / +0.464 / +0.472 | -0.045 / +0.006 / -0.000 |
| coco N44 | 0.578 / 0.442 / 0.418 | +0.099 / +0.435 / +0.464 | -0.005 / -0.021 / -0.023 |
| nus N4 | 0.516 / 0.446 / 0.440 | +0.185 / +0.367 / +0.363 | +0.007 / -0.068 / -0.045 |
| nus N9 | 0.486 / 0.432 / 0.434 | +0.117 / +0.456 / +0.364 | -0.026 / -0.003 / -0.011 |
| flickr N4 | 0.604 / 0.566 / 0.565 | +0.108 / +0.332 / +0.302 | -0.010 / +0.038 / -0.045 |
| flickr N9 | 0.568 / 0.526 / 0.508 | +0.110 / +0.371 / +0.445 | +0.029 / +0.188 / +0.065 |

**Mechanism 3 — D7c (COCO, slot-1 mass ratio on the named object, deployed, chance 1):** N39 S1b 1.07 / 1.28 / 1.23, S2c 1.11 / 1.16 / 1.08, S2n 1.01 / .98 / 1.15; N44 S1b 1.21 / .99 / 1.11, S2c 1.01 / 1.22 / 1.25, S2n .87 / 1.05 / .92. No consistent change.

**Reading.** (1) Distinct axis captions do separate the slots of the deployed model (COCO slot-token cos .80 → .70, routing overlap .41 → .34, slot NMI .72 → .67–.69; NUS and Flickr N4 likewise) and make the caption-routed codes strongly axis-specific (codeword S COCO .13 → .46, NUS .12–.19 → .36–.46, Flickr .11 → .30–.45). The deployed codes stay at ≈ 0 and the train/deploy codeword agreement FALLS (COCO .57 → .42–.44, NUS .49–.52 → .43–.45): the more distinct the caption anchors, the larger the gap to the one codebook-mean anchor set used at deployment. Part of the caption-routed S is the caption input reflected through the routing (the same captions route and define the pairs; D4 showed swapped captions remove it), so only the deployed codes test the claim. (2) The compact phrases (median 3–4 words) identify their own image less well: CLIP image→own-caption retrieval among 1,000 images falls on the global caption (.76–.93 → .69–.85) and most local fields (secondary .31–.33 → .13–.20, action .33–.56 → .17–.21; NUS/Flickr primary .56/.71 → .38/.51; COCO primary .30 → .35 is the exception), and removing colour words lowers it a little further. The text-codon contrast that matches each image to its own caption among the batch becomes harder in every cell (`text_hash_ntxent` COCO 1.13 → 1.33, NUS 1.94–2.29 → 2.33–2.59, Flickr 2.24–2.84 → 2.48–3.05). The four axis phrases of one image are more alike in raw CLIP space (.69–.71 vs .58–.62, a common short-phrase component) but MORE distinct in the whitened space the model uses (.10–.12 vs .14–.20), so the distinctness goal was met where it matters for routing. With captions that carry less image-identifying detail, COCO retrieval falls .014–.033 — already −.018 at the first evaluation (epoch 4) and widening to −.03 by epoch 44 while S1b stays flat — and NUS N4 .010–.013, while Flickr gains .004–.011 (consistent with Flickr's scene-type labels and its scene-slot gain at N4). (3) Colour words: small effects (mean ΔmAP within ±.007); colour-driven grouping in slot 1 at COCO N44 and NUS N4 only; colour-only lifts (≈ .7–3.4) stay far below noun-only lifts (1.7–8.7). (4) By the pre-registered rule the P-RET / P-SCENE failures trigger dataset-specific prompts (COCO, NUS; Flickr through P-SCENE at N9); result (2) argues that any revision should restore image-identifying detail (longer phrases) rather than shorten further. [corrected 2026-10-10 02:5x KST: the first version of this entry read the 'image excess' gate as own-image specificity and wrote that the phrases carry half the image-specific content; the gate measures within- minus cross-image axis-caption similarity (lower = more axis-distinct). The image-specificity statement now rests on the CLIP image→own-caption retrieval measured afterwards (`stageS2/caption_specificity.json`).] (5) Together with S1v: text can separate the slots and steer the caption-routed codes; what fails is the transfer to the caption-free deployment routing, and the absence of a cross-image element term (R1). Nothing adopted; the base stays S1b.

## 2026-10-09 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage S1v: dense slot VALUES as well as dense routing keys. The S1 side effects disappear (unique codes +.05–.11 over the base, the four slot codes less redundant than in the base, retrieval within −.008 on 5 of 6 dataset–lengths) and the caption-routed training codes become more caption-specific on NUS and Flickr, but the deployed object-slot codes are not more object-specific on any dataset — the pre-registered "slot tokens separate, P-DELTA fails" branch

**Status:** 🔴 for the codon claim: P-DELTA_obj fails at every dataset and length; pre-registered branch "mechanism holds, P-DELTA fails → the remaining cause is R1; K1 is not opened by this result alone" (user decision 2026-10-09: K1 = last resort). 🟡 Code-diversity side effect noted (unique codes and unique 4-slot tuples above the base everywhere), not adopted. Pre-registration `stageS1v/PREREGISTRATION.md` (written before any cell; approval: user 2026-10-09 "진행해보자" after the S1 result). Change: S1b (B1 on the S1 cache, `--routing_key_source packed_residual`) + `--routing_key_source packed_dense --patch_value_source dense` (keys = values = the ClearCLIP-style dense half of the packed cache; the global slot keeps the CLS-based global feature). Reference S1d (dense keys, residual values; Stage S1). Code: `--patch_value_source {residual, dense}` in `config.py`, `model_siglip2.py`, `train_siglip2.py` (default residual = the S1 model bit for bit); `tests/test_patch_value_source.py` 8 pass with the 23 S1 tests; sandboxed mutants 7/7 killed by the expected tests; full suite no new failure (1,554 pass, the 38 known pre-existing failures). Gates: G1 exact B1 command → `log.csv` byte-identical to `td1_flickr_H2_s42`; G2 S1b command → byte-identical to `td1_flickr_S1b_N4_s42`; G3 S1d command → byte-identical to `td1_flickr_S1d_N4_s42`. Source digests (172 files) unchanged after the batch and after the re-run. **Not committed** (the permission check refused commit/push on 2026-10-09; left for the user). Cells 2026-10-09 KST (per-cell logs): gates and smoke 19:48–19:55; NUS/Flickr 19:56–20:28; COCO N39 19:56–20:43; all rc 0. The three COCO N44 cells first ran 19:56–21:56 on GPUs 3–5 next to the S2 caption generation and were stopped by the 7,200 s cell limit (rc 124 in `cells.txt`; epochs reached 28/32/44; queue logs `s1v_qA3–5`). Their best-checkpoint copies were deleted (`killed_timeout_manifest.tsv`) and their `log.csv`/`args.txt` kept in the bundle's `killed_timeout/`; their per-cell stdout logs were overwritten by the re-run, which used the same file names. Re-run with the same command files, one cell per idle GPU, 10,800 s limit: 22:10–22:50 KST, rc 0. Scoring as S1: A3 v2 (Flickr 2,000 rows; NUS/COCO all validation rows), d4d6, D7c on COCO, slot-structure probe. Records: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1v_dense_values_20261009/`. Descriptive, n = 3, no test.

**Pre-registered endpoints** (as S1: S_obj = mean deployed codon R over COCO primary + secondary, NUS primary, Flickr primary + secondary reported only; pass = S_obj(S1v) − S_obj(S1b) ≥ T on 3/3 seeds at N and N+5, T COCO .18 / NUS .15):

| dataset, length | ΔS_obj codon per seed | ΔS_obj codeword per seed | mAP@R S1b → S1v (mean) | unique S1b → S1v (mean) | P-DELTA_obj | P-RET | P-HEALTH |
|---|---|---|---|---|---|---|---|
| COCO, 39 | −.059 / −.027 / +.157 | +.106 / +.188 / +.023 | .6249 → .6295 (+.005) | .379 → .427 | fail | pass | pass |
| COCO, 44 | −.100 / −.030 / +.021 | −.111 / +.068 / −.054 | .6336 → .6274 (−.006) | .374 → .436 | fail | pass | pass |
| NUS, 4 | +.180 / −.021 / −.126 | −.261 / −.255 / −.268 | .7329 → .7190 (−.014) | .550 → .659 | fail | user zone | pass |
| NUS, 9 | −.087 / −.090 / +.287 | −.302 / +.127 / +.083 | .7159 → .7122 (−.004) | .544 → .630 | fail | pass | pass |
| Flickr, 4 | −.071 / −.174 / −.327 | +.066 / −.029 / −.302 | .7508 → .7553 (+.005) | .533 → .610 | (reported) | pass | pass |
| Flickr, 9 | +.027 / −.240 / −.265 | +.090 / −.154 / −.232 | .7391 → .7393 (+.000) | .634 → .690 | (reported) | pass | pass |

As in S1, the COCO codeword-level gain at N39 (+.106 / +.188 / +.023) does not hold at N44.

**Mechanism 1 — slot structure (deployed forward, validation rows; S1b and S1d rows are the Stage S1 runs):**

| dataset, length | arm | n | slot-token cos | routing overlap | eff. slots per patch | eff. patches per slot | slot NMI | unique 4-slot tuples |
|---|---|---|---|---|---|---|---|---|
| coco N39 | S1b | 3 | 0.804±0.017 | 0.411±0.023 | 2.512±0.081 | 117.948±4.645 | 0.723±0.005 | 0.708±0.007 |
| coco N39 | S1d | 3 | 0.914±0.012 | 0.591±0.030 | 3.070±0.103 | 149.235±4.832 | 0.787±0.005 | 0.613±0.014 |
| coco N39 | S1v | 3 | 0.841±0.005 | 0.482±0.008 | 2.734±0.026 | 130.852±1.403 | 0.688±0.006 | 0.777±0.003 |
| coco N44 | S1b | 3 | 0.811±0.013 | 0.419±0.015 | 2.538±0.049 | 119.070±3.294 | 0.720±0.004 | 0.705±0.012 |
| coco N44 | S1d | 3 | 0.911±0.024 | 0.594±0.058 | 3.097±0.151 | 150.099±7.399 | 0.787±0.008 | 0.619±0.016 |
| coco N44 | S1v | 3 | 0.839±0.002 | 0.487±0.011 | 2.754±0.036 | 131.939±1.891 | 0.687±0.007 | 0.772±0.011 |
| nus N4 | S1b | 3 | 0.727±0.031 | 0.242±0.022 | 1.859±0.072 | 86.449±3.693 | 0.675±0.005 | 0.817±0.006 |
| nus N4 | S1d | 3 | 0.834±0.052 | 0.321±0.111 | 2.155±0.380 | 103.607±18.944 | 0.729±0.010 | 0.758±0.017 |
| nus N4 | S1v | 3 | 0.786±0.002 | 0.301±0.005 | 2.081±0.021 | 99.122±0.909 | 0.651±0.006 | 0.911±0.012 |
| nus N9 | S1b | 3 | 0.706±0.017 | 0.242±0.007 | 1.869±0.026 | 86.570±1.140 | 0.653±0.016 | 0.791±0.013 |
| nus N9 | S1d | 3 | 0.840±0.018 | 0.202±0.024 | 1.801±0.096 | 86.101±4.475 | 0.742±0.006 | 0.733±0.012 |
| nus N9 | S1v | 3 | 0.792±0.011 | 0.322±0.009 | 2.153±0.032 | 102.859±1.591 | 0.651±0.007 | 0.886±0.008 |
| flickr N4 | S1b | 3 | 0.799±0.027 | 0.393±0.018 | 2.442±0.061 | 114.471±3.521 | 0.717±0.015 | 0.800±0.014 |
| flickr N4 | S1d | 3 | 0.985±0.002 | 0.870±0.010 | 3.835±0.019 | 187.612±1.087 | 0.806±0.009 | 0.649±0.035 |
| flickr N4 | S1v | 3 | 0.849±0.004 | 0.478±0.008 | 2.713±0.023 | 130.005±1.209 | 0.720±0.002 | 0.867±0.003 |
| flickr N9 | S1b | 3 | 0.758±0.022 | 0.330±0.020 | 2.234±0.070 | 102.968±4.082 | 0.738±0.013 | 0.876±0.029 |
| flickr N9 | S1d | 3 | 0.963±0.025 | 0.757±0.097 | 3.533±0.283 | 172.680±13.619 | 0.820±0.010 | 0.779±0.019 |
| flickr N9 | S1v | 3 | 0.833±0.006 | 0.455±0.014 | 2.636±0.047 | 126.026±2.329 | 0.739±0.001 | 0.917±0.011 |

- Slot-token cosine: S1v lies between the base and S1d (COCO .84 vs .80 / .91; Flickr N4 .85 vs .80 / .985). The pre-registered mechanism (S1v below S1d on 3/3 seeds) holds in 5 of 6 dataset–lengths; NUS N4 misses on seed 44 (.789 vs .783). The slot tokens stay somewhat MORE alike than in the base.
- Slot NMI (how much one slot's code predicts another's): the lowest of the three arms on COCO and NUS (COCO .69 vs .72 / .79; NUS N4 .65 vs .68 / .73), level with the base on Flickr. Unique 4-slot tuples: the highest of the three everywhere (COCO .78 vs .71 / .61; NUS N4 .91 vs .82 / .76; Flickr N4 .87 vs .80 / .65). With dense values the four local codes are less redundant and more varied than in the base.

**Mechanism 2 — caption-routed vs deployed codes (d4d6, means over 3 seeds; codeword-level S over the four local axes):**

| dataset, length | train/deploy codeword agreement S1b / S1d / S1v | caption-routed codeword S S1b / S1d / S1v | deployed codeword S S1b / S1d / S1v |
|---|---|---|---|
| COCO, 39 | .568 / .798 / .592 | +.127 / +.005 / +.113 | −.045 / −.007 / +.026 |
| COCO, 44 | .578 / .798 / .600 | +.099 / +.068 / +.130 | −.005 / +.017 / +.024 |
| NUS, 4 | .516 / .664 / .520 | +.185 / +.066 / +.301 | +.007 / +.014 / −.021 |
| NUS, 9 | .486 / .718 / .534 | +.117 / +.040 / +.251 | −.026 / −.009 / −.039 |
| Flickr, 4 | .604 / .886 / .617 | +.108 / +.030 / +.183 | −.010 / −.022 / −.014 |
| Flickr, 9 | .568 / .812 / .583 | +.110 / +.014 / +.170 | +.029 / −.021 / +.043 |

Dense values leave the train/deploy agreement at the base level (.52–.62; dense keys alone gave .66–.89). The caption-routed training codes become MORE caption-specific than the base on NUS (+.12 / +.13) and Flickr (+.08 / +.06) and on COCO N44 (+.03), not on COCO N39 (−.01), while the deployed codes stay near zero (−.04 to +.04).

**Mechanism 3 — grounding of the trained router (D7c, COCO, slot-1 mass ratio on the named object, deployed, chance 1):** N39 S1b 1.07 / 1.28 / 1.23, S1d 1.45 / 1.16 / 1.29, S1v .88 / 1.12 / 1.05; N44 S1b 1.21 / .99 / 1.11, S1d 1.67 / .64 / .99, S1v 1.03 / 1.10 / .99. S1v's slot 1 is below the base on 5 of 6 seed–length pairs.

**Reading.** (1) Putting the slot values in the dense space removes the S1 side effects: the four local slot tokens no longer converge (cos .84 vs S1d .91), and the codes become more varied and less redundant than in the base (unique +.05–.11, unique 4-slot tuples +.04–.10, slot NMI down on COCO/NUS). Retrieval stays in the pass band except NUS N4 (−.014, user zone). (2) The object axes still do not become slot-specific in the deployed codes: codon P-DELTA fails everywhere, and the COCO codeword-level gain at N39 disappears at N44. Slot 1 is not more grounded on the named object. (3) New: with dense values the caption-ROUTED codes carry more of the caption's axis content (NUS, Flickr), while the deployed codes do not. The axis information is present in the dense slot values when the caption anchors steer the routing; the deployment routing (one codebook-mean anchor set for every image) does not recover it. The gap therefore sits at two points: the missing cross-image element term (R1; pre-registered branch → K1, the user's last resort) and the transfer from caption routing to deployment routing (image-conditioned anchors, Stage 3-C, were tested only with residual values; candidate, not run, needs approval). (4) S1v is not adopted; the base for later stages stays S1b.

## 2026-10-09 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage S2-0: the EXISTING scene captions in slot 4 instead of the colour captions. The pre-registered swap verdict is NOT supported (scene specificity and retrieval pass on Flickr only); removing the colour slot does make the object slots more distinct on NUS and COCO; the NUS colour captions turn out to carry scene-element label words; the existing COCO scene captions give an anti-specific scene slot

**Status:** 🔴 for the pre-registered verdict "axis swap supported" (needs P-RET pass on Flickr AND NUS and P-SCENE on ≥ 2/3 datasets; got Flickr only). 🟡 as evidence for the full S2 prompt. Context: S2 re-review 2026-10-09 (user: no separate colour/material axis, colour/material only as modifiers inside other axes; time/weather allowed inside the scene phrase; run this pre-test in parallel with S1, ≤ 2 experiments per GPU). Pre-registration `stageS2r/PREREGISTRATION.md` (written before any cell). Change: S1b (B1 on the S1 cache, `packed_residual`) + slot-4 caption field C_color_texture → the existing C_scene_type (V4 Flickr/NUS, V5b COCO), via cache variants `<S1 cache>_scene4` (text_part columns 4/5 swapped, visual files hard-linked; positive controls pass). Whitening unchanged (it was already fitted on all five local fields including scene); model code unchanged. Cells 2026-10-09 06:27–07:2x KST: Flickr/NUS N4, COCO N39, seeds 42–44 (one-cell smoke first); base = the S1b cells at the same length. Scoring `stageS2r/a3_v2_scene.py` (the unchanged a3_v2 with slot 4 read as the scene axis, noun rule; positive control: slots 1–3 identical to a3_v2 on an S1b run). Records: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2r0_scene_slot_20261009/`. Descriptive, n = 3, no test.

| dataset | mAP@R S1b → S20 (mean; per seed) | scene R codon S1b / S20 per seed | ΔS_obj codon per seed | P-RET | P-SCENE | P-HEALTH |
|---|---|---|---|---|---|---|
| Flickr25K | .7508 → .7546 (+.004; −.006 / +.000 / +.017) | −.042/+.004, −.149/+.063, −.268/+.073 | −.080 / −.159 / −.063 | pass | pass | pass |
| NUS-WIDE | .7329 → .7208 (−.012; −.007 / −.017 / −.013) | +.068/−.026, +.128/+.045, +.104/−.042 | +.149 / +.030 / +.034 | user zone | fail | pass |
| MS-COCO | .6249 → .6207 (−.004; +.004 / −.015 / −.002) | −.044/−.388, −.031/−.209, +.077/−.388 | +.123 / +.025 / +.263 | pass | fail | pass |

Scene-axis codon lifts (own slot 4 vs mean of the other slots): COCO S1b 1.92/1.90/2.12 vs 2.01/1.96/1.96 → S20 1.29/1.60/1.37 vs 1.90/1.98/2.02 (the scene-trained slot 4 groups same-scene images LESS than the colour-trained one did); Flickr S1b 1.76/1.56/1.36 → S20 1.82/1.90/1.87 (others ≈ 1.8); NUS S1b 2.32/2.40/2.40 → S20 2.15/2.28/2.29 (others ≈ 2.2). On the object axes the OTHER-slot lifts fall on COCO (secondary 3.57/3.56/3.96 → 3.15/3.03/3.01), so the object slots stand out more once slot 4 stops carrying object colours.

Label words per caption field (training rows; label terms incl. simple synonyms): NUS colour 77 % of rows / 1.52 per caption vs scene 71 % / 1.23; Flickr colour 33 % / 0.47 vs scene 67 % / 0.80; COCO colour 39 % / 0.47 vs scene 15 % / 0.16. The existing scene fields carry lighting/time words in 52–66 % of rows (V5b additionally forbids object nouns in the scene field).

**Reading.** (1) The colour slot overlaps the object slots (its captions name the objects' colours); removing it makes the object axes more slot-specific on NUS and COCO (ΔS_obj positive 6/6) but not on Flickr. (2) On NUS the colour captions are in effect scene-element lists with colours ("soft blue sky with white cloud textures, lush green grass") and carry more label words than the scene captions, so swapping them out costs retrieval (−.012). Correction to the S2 re-review: colour WORDS are not labels, but the NUS colour CAPTIONS carry label nouns. (3) The existing scene captions describe lighting and atmosphere more than place and scene elements; on COCO they make an anti-specific slot. (4) For the full S2: drop the colour axis; the scene phrase must name the place and its concrete scene elements (sky, water, grass, snow, sand, rock, building) with colour as a modifier, and no lighting quality or mood; judge NUS retrieval separately.

## 2026-10-09 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage S1: ClearCLIP-style dense routing keys (router cost only) do not make the slot codes object-specific on any dataset; the trained router's object grounding rises on only 3 of 6 COCO seed–length pairs, the four local slot tokens become more alike, unique codes fall .04–.14, retrieval holds

**Status:** 🔴 for the codon claim: pre-registered branch F-A′ (the trained router's deployed slot-1 grounding is not above the base on 3/3 seeds) → S1 closed. 🟡 Retrieval side effect noted (COCO +.016 at N39 over its re-run base), not adopted. Pre-registration `stageS1/PREREGISTRATION.md` (written before any cell). Code: `--routing_key_source {residual, packed_residual, packed_dense}` in `config.py`, `model_siglip2.py`, `train_siglip2.py`; default bit-identical (gate `td1_flickr_S1gateB1_s42`, the exact B1 command on the original cache: `log.csv` byte-identical to `td1_flickr_H2_s42`; `td1_flickr_S1gate_s42`, the Stage-3 B1 command: all 1,250 parameter tensors identical, `train_loss` differs by exactly 0.05 × the zero-gradient anchor term); `tests/test_routing_key_source.py` 23 pass; sandboxed mutants 15/15 killed by the expected tests; full suite no new failure (1,546 pass, the 38 known pre-existing failures); source digests of 172 files unchanged after the batch. **Not committed** (the session's permission check refused commit/push on 2026-10-09; left for the user). Caches `/home/yschoi/gdna_cache_dense/<ds>_clip_tokens_s1`: packed [residual | dense] patch tokens (2 × 768), freshly drawn augmented views, all positive controls pass. Cells 2026-10-09 05:17–07:19 KST (2026-10-08 20:17–22:19Z, tmux status files): 36 cells (3 datasets × base `S1b` = B1 on the new cache with `packed_residual` / arm `S1d` = `packed_dense` × lengths N and N+5 × seeds 42–44) plus the two gates; scoring A3 v2 (Flickr 2,000 rows; NUS/COCO all validation rows), d4d6, D7c on COCO, and the new slot-structure probe `stageS1/slot_structure.py`. Records: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1_dense_routing_keys_20261009/`. Descriptive, n = 3, no test.

**Pre-registered endpoints** (S_obj = mean deployed codon R over the kept object axes: COCO primary + secondary, NUS primary, Flickr primary + secondary reported only; pass = S_obj(S1d) − S_obj(S1b) ≥ T on 3/3 seeds at N and N+5, T COCO .18 / NUS .15):

| dataset, length | ΔS_obj codon per seed | mAP@R S1b → S1d (mean) | Δunique per seed | P-DELTA_obj | P-RET | P-HEALTH |
|---|---|---|---|---|---|---|
| COCO, 39 | +.005 / −.072 / +.221 | .6249 → .6408 (+.016) | −.069 / −.088 / −.067 | fail | pass | fail (s43) |
| COCO, 44 | −.025 / .000 / +.063 | .6336 → .6376 (+.004) | −.091 / −.054 / −.084 | fail | pass | fail (s42, s44) |
| NUS, 4 | +.078 / −.027 / −.019 | .7329 → .7300 (−.003) | −.086 / −.062 / −.039 | fail | pass | fail (s42) |
| NUS, 9 | +.012 / +.122 / +.522 | .7159 → .7219 (+.006) | −.091 / −.084 / −.074 | fail | pass | fail (s42, s43) |
| Flickr, 4 | +.152 / −.150 / −.346 | .7508 → .7517 (+.001) | −.102 / −.112 / −.143 | (reported) | pass | fail |
| Flickr, 9 | +.062 / −.092 / −.196 | .7391 → .7337 (−.005) | −.127 / −.123 / −.101 | (reported) | pass | fail |

COCO codeword-level ΔS_obj: +.132 / +.154 / +.147 at N39 but −.133 / −.171 / +.047 at N44 (not stable). Dead codewords fall to ≈ 0 in every S1d cell.

**Mechanism 1 — grounding of the trained router (D7c, COCO, 306 images; slot-1 mass ratio on the named object, chance 1, deployed):** N39 S1b 1.07 / 1.28 / 1.23 vs S1d 1.45 / 1.16 / 1.29; N44 1.21 / .99 / 1.11 vs 1.67 / .64 / .99. Up on 3 of 6 seed–length pairs; in N44 s43 slot 1 moves off the object (.64; slot 1 − others −.61). The dense features alone pointed at the object at 8.3× chance (S0); after the trained visual adapter and the Sinkhorn router the slot-1 ratio stays at 1–1.7 and which slot covers the object varies with the seed.

**Mechanism 2 — the slots become more alike (deployed forward, validation rows):**

| dataset, length | arm | n | slot-token cos | routing overlap | eff. slots per patch | eff. patches per slot | slot NMI | unique 4-slot tuples |
|---|---|---|---|---|---|---|---|---|
| coco N39 | S1b | 3 | 0.804±0.017 | 0.411±0.023 | 2.512±0.081 | 117.948±4.645 | 0.723±0.005 | 0.708±0.007 |
| coco N39 | S1d | 3 | 0.914±0.012 | 0.591±0.030 | 3.070±0.103 | 149.235±4.832 | 0.787±0.005 | 0.613±0.014 |
| coco N44 | S1b | 3 | 0.810±0.013 | 0.419±0.015 | 2.538±0.049 | 119.070±3.294 | 0.720±0.004 | 0.705±0.012 |
| coco N44 | S1d | 3 | 0.911±0.024 | 0.594±0.058 | 3.097±0.151 | 150.099±7.399 | 0.787±0.008 | 0.619±0.016 |
| nus N4 | S1b | 3 | 0.727±0.031 | 0.242±0.022 | 1.859±0.072 | 86.449±3.693 | 0.675±0.005 | 0.817±0.006 |
| nus N4 | S1d | 3 | 0.834±0.052 | 0.321±0.111 | 2.155±0.380 | 103.607±18.944 | 0.729±0.010 | 0.758±0.017 |
| nus N9 | S1b | 3 | 0.706±0.017 | 0.242±0.007 | 1.869±0.026 | 86.570±1.140 | 0.653±0.016 | 0.791±0.013 |
| nus N9 | S1d | 3 | 0.840±0.018 | 0.202±0.024 | 1.801±0.096 | 86.101±4.475 | 0.742±0.006 | 0.733±0.012 |
| flickr N4 | S1b | 3 | 0.799±0.027 | 0.393±0.018 | 2.442±0.061 | 114.471±3.521 | 0.717±0.015 | 0.800±0.014 |
| flickr N4 | S1d | 3 | 0.985±0.002 | 0.870±0.010 | 3.835±0.019 | 187.612±1.087 | 0.806±0.009 | 0.649±0.035 |
| flickr N9 | S1b | 3 | 0.758±0.022 | 0.330±0.020 | 2.234±0.070 | 102.968±4.082 | 0.738±0.013 | 0.876±0.029 |
| flickr N9 | S1d | 3 | 0.963±0.025 | 0.757±0.097 | 3.533±0.283 | 172.680±13.619 | 0.820±0.010 | 0.779±0.019 |

On NUS N9 the slots share FEWER patches (overlap .24 → .20) yet their tokens are MORE alike (cos .71 → .84). Most likely reading: the slot VALUES are still the residual-stream patch tokens, which S0 showed carry image-wide rather than local content; with keys = values the router groups patches whose values differ, so slot tokens differ; with dense keys the grouping no longer follows value differences, each slot averages similar residual tokens, slot tokens converge to the image mean, slot codes overlap (NMI up) and unique codes fall. On Flickr the routing additionally collapses towards uniform (3.8 of 4 slots per patch; slot-token cos .985); cause unknown.

**Mechanism 3 — captions steer routing less:**

| dataset, length | arm | train/deploy codeword agreement | caption-routed codeword S | deployed codeword S |
|---|---|---|---|---|
| COCO, 39 | S1b / S1d | .568 / .798 | +.127 / +.005 | −.045 / −.007 |
| COCO, 44 | S1b / S1d | .578 / .798 | +.099 / +.068 | −.005 / +.017 |
| NUS, 4 | S1b / S1d | .516 / .664 | +.185 / +.066 | +.007 / +.014 |
| NUS, 9 | S1b / S1d | .486 / .718 | +.117 / +.040 | −.026 / −.009 |
| Flickr, 4 | S1b / S1d | .604 / .886 | +.108 / +.030 | −.010 / −.022 |
| Flickr, 9 | S1b / S1d | .568 / .812 | +.110 / +.014 | +.029 / −.021 |

Agreement rises because the caption anchors lose influence on the routing, not because the deployed path learned the caption's slot signal (the caption-routed S falls towards the deployed S).

**Retrieval.** On COCO every slot shares object-related codewords more (N39, primary-object pairs: own-slot lift 2.05 → 2.36, other-slot lift 1.94 → 2.02), which helps retrieval but is not slot-specific. The re-run base itself sits below the historical B1 on COCO (mean .6382 → .6249 with the new augmented views; Flickr +.002, NUS +.007), so against the historical B1 the dense-key arm is level (+.003). The base re-run also moves the per-seed S_obj a lot (Flickr s42 +.217 → +.013, NUS s42 +.087 → −.094): the endpoint's noise is of the order of T.

**Reading.** The defect S0 found (anti-grounded residual keys) is real, but replacing the keys alone cannot make slot-specific content: the pooled values are still image-wide residual tokens (cause R3 at the value level) and the objective still has no cross-image element term (R1). Candidate next levers (not run, need approval): dense VALUES as well as keys (targets mechanism 2; risk: retrieval, since only the global slot would then carry image-wide information) and K1.

## 2026-10-09 [analysis, no training] Stage S0 input-side diagnostics: the router's current patch keys point AWAY from the named object, ClearCLIP-style dense keys point at it (mass ratio .37 vs 8.33) — S1 passes its pre-registered gate; the four axis captions of one image are closer to each other than to the same axis of other images; probe headroom exists on the MS-COCO and NUS-WIDE object axes

**Status:** 🟢 S1 gate passed (4/4 conditions). Pre-registration `stageS0/PREREGISTRATION.md` (commit `92bb3d8`, 2026-10-08 19:12Z = 2026-10-09 04:12 KST, before any S0 computation); code `8814bd4`. Runs 2026-10-08 19:15–19:23Z, all rc 0 (tmux status files: `s0_d7` 74 s, `s0_d7c` 35 s, `s0_pooled` 339 s, `s0_d3_coco` 38 s, `s0_rest` 96 s; GPU 0 for the CLIP forwards, CPU for probes). Records: worktree `result/analysis/textdiag_2026-10/stageS0/` and main-tree bundle `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS0_input_diagnostics_20261009/` (`SUMMARY.md`, `s0_summary.json`, per-test JSON, run logs). Bootstrap 95 % CI over images (1,000 resamples, seed 1234); descriptive, no test.

**Features (frozen CLIP ViT-B/16, the cache transform).** `current` = the residual-stream last-layer patch tokens the cache stores and the router uses today; `clear` = ClearCLIP-style last layer (out_proj(softmax(q qᵀ·d^-½) v) on ln_1(h_{L−1}), no residual, no FFN); `value` = MaskCLIP-style value path. All projected to the 512-d joint space.

**Positive controls.** PC1 recomputed patch tokens = cache (interactive check on 16 held-out MS-COCO images: mean cos 1.00000, max |Δ| .031; not saved as a file). PC2 recomputed global = cached `visual_global` on every train row (5,000 / 10,500 / 10,000 rows, mean and min cos 1.0, `gdna_cache_dense/*_pooled/meta.json`). PC3 oracle pointing hit .982. PC4 masks shuffled across images: current ratio .89, clear 1.27 (a mild centre bias of the dense features). PC5 the modified `d3_ceilings.py` reproduces the existing probe R exactly on all three datasets.

**D7 MS-COCO pointing game** (1,000 held-out rows; D7a = every annotated category, query "a photo of a {category}.", 1,979 pairs on 958 images; D7b = the image's own `C_primary_object` caption embedding as the query, target = categories named in it without a synonym table, 306 eligible images):

| test | feature | hit − chance | mass ratio (chance 1) | AUC (chance .5) |
|---|---|---|---|---|
| D7a | current | −.063 [−.073, −.052] | **.37** [.35, .39] | **.239** |
| D7a | clear | +.458 [.438, .478] | **8.33** [7.90, 8.72] | **.890** |
| D7a | value | +.348 [.328, .369] | 8.05 [7.62, 8.51] | .824 |
| D7a | oracle (PC3) | +.843 | 18.76 | 1.000 |
| D7b | current | −.047 [−.080, −.013] | .46 [.38, .53] | .213 |
| D7b | clear | +.509 [.459, .557] | 7.79 [6.85, 8.84] | .924 |

Pass rule (all four TRUE): clear − current D7a ratio +7.96 [7.52, 8.36], D7a hit excess +.521 [.498, .544], D7b ratio +7.34 [6.38, 8.39]; clear D7a ratio CI above 1. Post-hoc control (not pre-registered; added after PC4 showed the centre bias): within the same image, the query of category c against the mask of another category c′ — clear right 8.84 vs wrong .91, value 8.71 vs .69, current .37 vs .63. The dense features are category-specific, not just salient-object detectors; the current tokens score the named object's patches LOWER than the rest of the image.

**D7c the trained B1 MS-COCO router** (slot mass ratio on the D7b target; chance 1):

| seed | routing | slot 1 primary | slot 2 | slot 3 | slot 4 | slot 1 − mean(2–4) |
|---|---|---|---|---|---|---|
| 42 | caption-routed | 1.71 | .77 | .90 | .77 | +.90 [.72, 1.09] |
| 42 | deployed | 1.20 | .81 | 1.25 | .80 | +.25 [.12, .38] |
| 43 | caption-routed | 1.53 | .68 | .97 | .96 | +.66 [.50, .83] |
| 43 | deployed | 1.39 | .94 | .75 | .97 | +.50 [.41, .62] |
| 44 | caption-routed | 1.59 | .72 | 1.00 | .82 | +.74 [.58, .93] |
| 44 | deployed | 1.17 | .54 | .78 | 1.58 | +.20 [.11, .29] |

**D8 axis-caption distinctness** (cache `text_part[:, 1:5]`; whitening = each dataset's `text_whiten_optTrain_localOnly.npz`, the model's formula):

| dataset | space | within-image cross-axis cos | cross-image same-axis cos | axis identification (chance .25) |
|---|---|---|---|---|
| Flickr25K V4 | raw / whitened | .600 / .200 | .491 / .021 | .701 / .758 |
| NUS-WIDE V4 | raw / whitened | .617 / .178 | .512 / .023 | .717 / .781 |
| MS-COCO V5b | raw / whitened | .583 / .138 | .531 / .031 | .787 / .870 |

D2 (existing `d2/*.json`, k = 10) passes for the primary and secondary object axes only.

**D8e / D9 probe ceiling per axis and headroom over B1** (best probe R over the global, clear-mean and current-mean features; B1 = mean deployed codon R over 3 seeds):

| dataset (T) | axis | best probe R (feature) | B1 codon R | headroom | kept (probe R ≥ T) |
|---|---|---|---|---|---|
| MS-COCO (.18) | primary object | .212 (global) | .102 | +.110 | yes |
| MS-COCO (.18) | secondary object | .241 (global) | −.008 | +.249 | yes |
| MS-COCO (.18) | activity/relation | .268 (global) | .035 | +.233 | yes |
| MS-COCO (.18) | colour/texture | .066 (global) | .067 | −.001 | no |
| NUS-WIDE (.15) | primary object | .382 (global) | .115 | +.267 | yes |
| NUS-WIDE (.15) | secondary object | .024 (global) | .034 | −.010 | no |
| NUS-WIDE (.15) | activity/relation | .310 (global) | −.059 | +.369 | yes |
| NUS-WIDE (.15) | colour/texture | .450 (global) | .076 | +.373 | yes |
| Flickr25K (.10) | primary object | .307 (global) | .449 | −.142 | yes |
| Flickr25K (.10) | secondary object | .120 (clear-mean) | .137 | −.017 | yes |
| Flickr25K (.10) | activity/relation | −.035 (global) | .101 | −.136 | no |
| Flickr25K (.10) | colour/texture | .270 (current-mean) | −.066 | +.336 | yes |

(Flickr B1 scores use 2,000 rows = 500 validation + 1,500 eval-DB; the probe uses the 500 validation rows.)

**Reading.** (1) The router's current keys are anti-grounded: on CLIP's last layer the residual-stream patch tokens of the named object score lower than background (AUC .24), the known global-token behaviour of the last layer, so the router starts from keys that do not say where the object is (cause R3b confirmed at its root). Training-free dense keys from the same forward are strongly and category-specifically grounded (ratio 8.3, AUC .89). (2) The trained B1 router still learns some grounding through its adapter — slot 1 gets more mass on the named object than slots 2–4 (caption-routed +.66 to +.90, deployed +.20 to +.50) — but far below what the dense keys give for free. (3) The four axis captions of one image share more with each other (image identity) than with the same axis of other images, in raw and whitened space; the axis type is still identifiable (70–87 %), so the axis signal exists but is small next to the image signal (cause R3a confirmed). (4) Mean-pooled dense features do not raise the image-level probe ceiling; dense features help localisation, not image-level axis prediction, so S1 can only act through routing. (5) Headroom exists on MS-COCO (primary +.11, secondary +.25, activity +.23) and NUS-WIDE (primary +.27, activity +.37, colour +.37); on Flickr the B1 codon R already exceeds the probe on the object axes. Under the user's scope (object/scene axes; the 5-slot design has no scene axis, so this means the primary and secondary object slots), the claim axes are MS-COCO primary + secondary and NUS-WIDE primary; NUS-WIDE secondary falls out (probe R .024 < .15). (6) The planned GPU budget (~3 h) was not needed: S0 took about 8 minutes of wall time.

**Next.** S1 (dense keys for the router cost only) per plan v2.1. Implementation deviation from the plan's `--routing_key_cache_dir`: a compact cache of packed tokens [current | dense] per patch with freshly drawn augmented views (the existing augmented views cannot be reproduced exactly: batch size and worker count were not recorded), so keys and values come from the same augmented image; the base is re-run on the same cache (`packed_residual`), recorded in `stageS1/PREREGISTRATION.md`.

**Correction.** The Stage L entry below says the cells ran until "2026-10-09 17:00Z"; the last per-cell log (`td3_TDXM_N19_s44.log`) was written 2026-10-08 16:50:30Z, so the window is 2026-10-08 14:30Z – ≈16:50Z (the KST date was written next to a UTC clock).

## 2026-10-09 [design record, no results] Plan v2.1 after the critical re-review of plan v2: root causes R1–R5, candidate remedies K1–K7 with feasibility verdicts, user decisions (K1 deferred; claim scope = object/scene axes on MS-COCO/NUS-WIDE; S0 diagnostics approved)

Full text: `~/.claude/plans/hidden-tinkering-pine.md` §0 (v2.1) — copied into `docs/TEXT_PATH_PLAN_v2_2026-10-09.md` §8 below. Summary: v2's two causes (slots see the same patches; axis captions barely differ) are necessary but not the root; the root is **R1 — no cross-image term in the objective** (every text loss aligns a slot with the SAME image's caption; the EMA codebook clusters by visual similarity), confirmed by D4 (caption-routed S vanishes on caption swap). R2 instance NT-Xent makes every slot carry the whole image and cannot be deleted (4-A). R4 B1's codon S is global information copied through the gate and fades with length (4-G, L). R5 frozen-CLIP ceiling (S_probe .13/.29/.20).
Candidates: K1 element-level cross-image contrast (GroupViT-style noun targets; the only natural-form fix of R1; N2 failed because whole captions are unique per image) — **deferred by the user** (needs K3 first; words are OOD for CLIP without templates; relation words out of reach; target vocabulary equals the evaluation vocabulary → must be declared as the hypothesis itself). K2 dense routing keys (ClearCLIP/MaskCLIP/SCLIP; fixes R3b only; test grounding first). K3 distinct axis captions (Stage 2 option C; prerequisite for K1). K4 image-conditioned anchors (done; transport only). K5 feature-reconstruction substitute for the instance term (DINOSAUR; enabler only). K6 (CSN/ASEN) and K7 (NSVQ) excluded.
Decisions 2026-10-09: claim scope narrowed to object/scene axes with MS-COCO (T .18) then NUS-WIDE (.15) as primary; Flickr and the relation/colour axes reported only; S0 approved: D7 MS-COCO pointing game (instance masks vs the object-axis caption's category noun; model-free patch–text grounding with current vs ClearCLIP-style dense features, plus the B1 COCO model's routing mass on the mask), D8 axis-caption distinctness (local-local cosine, D2, S_probe with global and dense-mean features), D9 headroom. Pass rule for S1 fixed before running: dense grounding > current on 3/3 seeds and > chance.

## 2026-10-09 [design record, no results] Text-path modification plan v2: the input side (patch-to-slot grounding, axis-caption distinctness) is the only part no campaign has touched; primary dataset moves to MS-COCO (masks + headroom)

Full text: `docs/TEXT_PATH_PLAN_v2_2026-10-09.md` (user instruction 2026-10-08 #2: find an effective remedy, then rewrite the plan). Basis: Stages 3, 3-C, 4-G, 4-A, 4-D, L (loss side, routing-query side and training length all tested; none produced slot-specific deployed codes; B1's codon signal is largely global information copied through the gate and fades with training). Untested causes kept from the records: (A) slots see nearly the same patches (router cost on CLIP last-layer patch tokens, known to be poorly localized — ClearCLIP ECCV'24, MaskCLIP ECCV'22, SCLIP'24; strongest patch 2.3–4.1× the uniform share; each patch to ~3 of 5 slots); (B) the four axis captions of one image barely differ (local-local cosine .58–.62). Ceiling: S_probe .13/.29/.20, so Flickr has little headroom.
Stages: S0 diagnostics (D7 MS-COCO pointing game with instance masks, current vs dense CLIP features; D8 axis-caption distinctness of V4/V5b vs Stage 2 option-C pilot; D9 headroom), S1 dense-grounded routing keys (training-free ClearCLIP-style last layer, routing cost only), S2 distinct axis captions (option C), S3 image-conditioned anchors on the passing base (code from Stage 3-C), S4 conditional (decoder as the instance-term substitute; gate-off readout as a diagnostic). New endpoint: axis-exclusive S; new stability rule: pass at N and N+5. Kept: N, the gate, text_hash_ntxent / xmodal_commit, H2 recipe; excluded: offline graph X and constructed T. User decisions pending: COCO as primary, dense cache re-extraction on /home, resuming Stage 2 option C (axis names), the stability rule.

## 2026-10-09 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage L: training length. Every Stage 1–3 Flickr variation re-run to N = 19 (and B1 at N = 9): retrieval falls on every arm, the codebooks mature (dead → 0, unique +.05–.14), but slot specificity does not appear — no arm's deployed codon S at N = 19 reaches B1's at N = 4, and B1's own codon text effect shrinks from +.15–.19 to −.01/+.17/−.00

**Status:** 🔴 for the "too short to learn" hypothesis (user question 2026-10-08); 🟢 as a control (it closes a confound that applied to every earlier campaign). Pre-registration `stage3/PREREGISTRATION.md` (Stage L and Stage L extension). Cells 2026-10-08 14:30Z – 2026-10-09 17:00Z: B1 at N = 9 (L9) and 19 (L19), P-mem+SS at 19 (L19p), P-mem+SS with p_start 1 at 4 (PmemSSp1), and 12 arms × 3 seeds at N = 19 (tags `<original>_N19_s<seed>`), all with `--sinkhorn_schedule_horizon N+1` (length and Sinkhorn schedule change together, for every arm alike). 2,000-row A3 v2 on the final checkpoint; validation metrics at epochs 4/9/14/19 from `log.csv`. Records: `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageL_train_length_20261008/` (`length_table.txt`, `cells.txt`, `eval_runs.txt`, per-cell logs). d4d6 does not apply to OFF/S/SN2/MIX (no caption-routed training forward) and returned rc 1 for those 12 runs, as at N = 4.

Mean ± SD over seeds 42/43/44 (validation, Flickr25K):

| arm | mAP@R N4 | N19 @e9 | N19 @e19 | unique N4 → N19 | dead N4 → N19 | deployed codon S N4 → N19 | deployed codeword S N4 → N19 |
|---|---|---|---|---|---|---|---|
| B0 | .748 | .727 | .719 | .540 → .649 | .182 → .005 | +.011 → −.021 | +.012 → −.048 |
| **B1 (H2)** | .748 | .727 | .709 | .558 → .646 | .157 → .013 | **+.155 → +.072** | +.019 → +.040 |
| OFF | .735 | .700 | .687 | .459 → .539 | .151 → .000 | −.011 → +.021 | +.002 → +.009 |
| TD | .739 | .731 | .728 | .515 → .591 | .083 → .019 | −.002 → +.037 | +.061 → +.027 |
| XM0 | .744 | .727 | .718 | .507 → .597 | .192 → .013 | +.041 → −.004 | −.025 → +.015 |
| TDXM | .754 | .725 | .714 | .542 → .589 | .084 → .009 | +.108 → +.033 | +.051 → +.042 |
| TDXM5 | .753 | .722 | .714 | .457 → .555 | .177 → .001 | −.068 → −.003 | −.018 → +.045 |
| S | .758 | .735 | .721 | .449 → .523 | .166 → .000 | +.071 → +.060 | +.029 → +.019 |
| SN2 | .756 | .736 | .722 | .463 → .523 | .154 → .000 | +.022 → +.071 | +.012 → +.030 |
| BN2 | .751 | .731 | .718 | .581 → .630 | .140 → .011 | +.055 → +.019 | +.021 → +.028 |
| P-mem+SS | .756 | .735 | .721 | .449 → .569 | .191 → .000 | +.078 → +.059 | +.070 → +.032 |
| P-head | .756 | .737 | .726 | .465 → .589 | .226 → .000 | +.100 → +.064 | +.079 → +.037 |
| P-head noSS | .753 | .736 | .716 | .528 → .670 | .208 → .001 | +.023 → +.036 | +.040 → +.076 |
| MIX | .755 | .736 | .720 | .455 → .545 | .179 → .000 | +.060 → +.035 | +.029 → +.033 |

B1 at N = 9 (L9): mAP@R .730/.739/.734, unique .63–.65, dead .02–.03, codon S +.004/+.124/+.181. P-mem+SS with full deployment-regime exposure at N = 4 (PmemSSp1): codon S +.015/+.061/+.098, codeword S +.043/+.025/+.026 (below P-mem+SS). P-mem deploy-only on the B1 N = 19 checkpoints: codon S +.007/+.148/+.061 → +.026/+.064/+.066. **B1 − OFF codon S per seed: N4 +.145/+.187/+.166 → N19 −.012/+.169/−.004.**

**Reading.** (1) Training length is not why the designs fail: with 4.75× the steps every codebook is healthy (dead ≈ 0) and unique codes rise on every arm, yet the slot-specific sharing that A3 measures does not grow on any arm; the largest N19 codeword S is +.076 (P-head noSS) and the largest codon S +.072 (B1), both below T = .10. (2) Longer training ERODES B1's codon effect (2 of 3 seeds lose it entirely) and costs .02–.05 mAP@R on every arm; only TD keeps retrieval (−.011). (3) Every arm's N = 19 codon S is close to OFF's (+.021), so whatever text adds at N = 4 is a transient of early training, consistent with the Stage 4-G finding that B1's codon S is largely global information copied into the local codons. (4) The two levers left untested by any campaign are on the input side: how distinct the four axis captions of one image are (local-local text cosine .58–.62; D2/D3 ceilings S_probe .13/.29/.20) and how separately the router hands patches to the slots. These go into the plan rewrite (user instruction 2026-10-08 #2). Descriptive, n = 3, no test.

## 2026-10-08 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 4-D (plan 4d): `text_hash_ntxent` is not removable on either base (codon S and retrieval fall); `xmodal_commit` is removable on the P-mem+SS base by the pre-registered rule (codon S within T, retrieval −.005)

**Status:** 🟡 one removable term (on the P-mem+SS base only). Pre-registration `stage3/PREREGISTRATION.md` (Stage 4-D); cells 2026-10-08 13:27Z onward (Flickr25K, seeds 42/43/44); `td3_TH0_s42` hung in its DataLoader for 2.2 h with no error and was killed by PID at 15:35Z and re-run in a per-GPU queue (record: `textdiag_stage4d_text_term_reduction_20261008/td3_TH0_s42.failed1.log`); 2,000-row scoring; `summarize_3c.py TH0 TH0p XM0p`. Removable = codon S within T = .10 of the base on 3/3 seeds AND P-RET (mean ≥ base − .008) AND P-HEALTH.

| arm | base | delta | val mAP@R Δ (42/43/44) | unique Δ | dead | deployed codon S (base) | deployed codeword S (base) |
|---|---|---|---|---|---|---|---|
| TH0 | B1 | `--lambda_text_hash_ntxent 0` | −.010 / −.023 / −.021 | −.03 / −.04 / −.00 | .209/.219/.145 | −.068 / +.035 / +.159 (+.161/+.196/+.109) | −.018 / −.004 / +.070 |
| TH0p | P-mem+SS | same | −.013 / −.018 / −.029 | +.07 / +.04 / +.07 | .148/.167/.105 | −.043 / −.091 / +.044 (+.051/+.061/+.121) | −.022 / −.032 / +.022 |
| XM0p | P-mem+SS | `--lambda_xmodal_commit 0` | −.004 / −.007 / −.003 | +.01 / −.03 / −.03 | .152/.117/.200 | +.064 / +.011 / +.044 | +.058 / −.003 / +.050 |

**Verdicts.** TH0: not removable (codon S −.229/−.161/+.051; P-RET fails, mean −.018). TH0p: not removable (codon S −.095/−.152/−.077; P-RET fails, mean −.020). XM0p: removable by the rule (codon S +.013/−.050/−.077, all within T; mAP mean −.005; unique −.014; dead within bound), though its codeword S falls (−.042/−.049/−.014). On B1, `xmodal_commit` removal was already measured as XM0 (codon S −.08/−.08/−.19, Stage 3) and stays. So `text_hash_ntxent` (the codon heads' only text signal) is load-bearing for retrieval and codon S on both bases; `xmodal_commit` matters when the training router sees captions (B1) and not when it mostly sees memory anchors (P-mem+SS), consistent with its role of pulling caption-routed slot tokens toward the caption's codeword. Descriptive, n = 3, no test.

**Recording change (user order 2026-10-09).** From this stage on, every run directory of this line lives in `/home/yschoi/GroundedDNA/result/` and every stage has a bundle in `/home/yschoi/GroundedDNA/result/analysis/textdiag_stage*/` (cells.txt, eval_runs.txt, per-cell logs, PREREGISTRATION.md, summary, RESULT.md), built by `result/analysis/textdiag_2026-10/make_main_bundles.py`; 107 earlier run directories were moved there on 2026-10-09 (old → new paths in `result/analysis/textdiag_2026-10/RUN_DIR_MOVES.tsv`). New cells run through `stageL/run_queue_main.sh` (per-cell timeout, records written as the cell finishes).

## 2026-10-08 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 4-A (plan 4a): removing the local slots' instance-contrastive term collapses the local codebooks (dead .47–.61, unique .13–.35) on both bases; the codon S becomes seed-erratic; 4a fails P-HEALTH on 9/9 cells

**Status:** 🔴 negative. Pre-registration `stage3/PREREGISTRATION.md` (Stage 4-A); code `92bed6e` (`--cibhash_ntxent_slot_norm {computed,all}`: sum / M so the global NT-Xent term keeps its 1/M share when the four local terms are dropped; test `tests/test_cibhash_slot_norm.py`, mutant caught; default bit-identical); cells 2026-10-08 13:05–13:13Z (Flickr25K, seeds 42/43/44); 2,000-row scoring; `summarize_3c.py A0 A0p A1`.

| arm | base | delta | val mAP@R Δ (42/43/44) | unique (base) | dead (base) | deployed codon S (base) | deployed codeword S (base) |
|---|---|---|---|---|---|---|---|
| A0 | B1 | `--cibhash_local_target none --cibhash_ntxent_slot_norm all` | **−.031 / −.011 / −.011** | .209/.207/.202 (.557/.554/.563) | **.508/.544/.606** (.155/.117/.200) | +.009 / +.179 / −.122 (+.161/+.196/+.109) | −.046 / +.021 / −.070 (+.083/−.005/−.021) |
| A0p | P-mem+SS | same | +.004 / +.014 / +.007 | .300/.181/.349 (.429/.454/.463) | .520/.472/.575 (.186/.159/.228) | +.171 / −.045 / −.105 (+.051/+.061/+.121) | +.090 / +.007 / −.048 (+.100/+.046/+.064) |
| A1 (control, legacy norm = global term ×5) | B1 | `--cibhash_local_target none` | −.002 / +.003 / +.020 | .212/.127/.269 | .477/.494/.588 | −.021 / +.140 / −.090 | −.005 / +.018 / −.066 |

**Verdicts.** P-HEALTH fails on every cell (dead 2.4–5× the base, unique −.11 to −.43). P-DELTA fails (no arm ≥ T on 3/3; the per-seed codon S swings from −.12 to +.18 because the lexical statistic becomes unstable when a codebook keeps 50–70 dead codewords). P-RET: A0 fails (s42 −.031 = terminal bound), A0p and A1 pass. The train-routed codeword S of A0 s42 (+.275) shows the slot tokens still separate axes before quantisation; the collapse is in the codebooks, which the local instance pressure was keeping alive.

**Reading.** The plan's cause 1 ("each slot asked to identify the image alone makes every slot carry the whole image") cannot be fixed by deleting the term: without instance pressure the local tokens of different images fall onto a few codewords. Stage 5 (a patch-feature reconstruction decoder as the replacement information-preserving term) is the pre-registered remedy and a user decision. Per the user's order the remaining structural lever is 4d (text-term reduction); `xmodal_commit` removal on B1 was already measured as XM0 (codon S −.08/−.08/−.19, Stage 3 entry), so 4d runs `--lambda_text_hash_ntxent 0` on both bases and `--lambda_xmodal_commit 0` on P-mem+SS. Descriptive, n = 3, no test.

## 2026-10-08 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 4-G: removing (G0) or weakening (G1) the codon-stage global gate on B1 and on P-mem+SS. The deployed codon S FALLS on both bases: the global codeword mixed into every local codon is load-bearing for B1's codon S, not what washes a codeword-level signal out. Unique codes +.02–.09, dead codes down, retrieval within −.009

**Status:** 🔴 both arms fail P-DELTA on both bases; the "washing" reading of Stage 3-C is refuted. Pre-registration `stage3/PREREGISTRATION.md` (Stage 4-G); cells 2026-10-08 12:31–12:55Z (Flickr25K, seeds 42/43/44, GPUs 0–5; the first wave-2 launch failed before python with an empty command — my launcher-path error, relaunched as `td3_G1r_*`/`td3_G1pr_*`, result dirs `td3_G1_*`/`td3_G1p_*`); scored on 2,000 rows (`stage3/a3v2_2000`, `d4d6`); `summarize_3c.py G0 G0p G1 G1p`. Flags are the existing `--disable_global_gate` (v23b) and `--global_gate_init_logit -3.0` (Stage 9); no code change; B1 trains with the gate at sigmoid(4.595) ≈ .99.

| arm | base | val mAP@R Δ (42/43/44) | unique Δ | dead (base) | **deployed codon S** (base) | deployed codeword S (base) | train/deploy agreement |
|---|---|---|---|---|---|---|---|
| G0 `--disable_global_gate` | B1 | −.005 / −.008 / +.007 | +.03 / +.03 / +.04 | .148/.067/.177 (.155/.117/.200) | **−.015 / +.047 / −.022** (+.161/+.196/+.109) | −.054 / +.058 / +.021 (+.083/−.005/−.021) | .54–.61 |
| G0p | P-mem+SS | −.007 / −.004 / −.009 | +.09 / +.05 / +.05 | .106/.147/.192 (.186/.159/.228) | +.049 / +.004 / +.092 (+.051/+.061/+.121) | −.007 / +.084 / +.049 (+.100/+.046/+.064) | .81–.86 |
| G1 gate init −3.0 | B1 | −.006 / −.005 / +.014 | +.03 / +.04 / +.02 | .089/.177/.203 | +.065 / +.020 / +.075 | +.034 / −.006 / −.010 | .49–.62 |
| G1p | P-mem+SS | −.007 / −.001 / −.007 | +.08 / +.04 / +.05 | .150/.148/.181 | +.077 / −.027 / +.089 | +.056 / +.040 / +.022 | .81–.85 |

**Verdicts.** P-DELTA (codon, T .10, 3/3): all four fail; codon S − base = G0 −.176/−.149/−.131, G0p −.003/−.056/−.030, G1 −.096/−.176/−.033, G1p +.026/−.088/−.033. P-RET: passes (means −.002 / −.007 / +.001 / −.005; G0 s43 −.0083 is at the bound). P-HEALTH: passes everywhere (unique up on 12/12 cells, dead down on 10/12).

**Reading.** The global codeword added to each local codon (gate ≈ .99) is where a large part of B1's codon-level S comes from: pairs that share an axis-m word also share scene-level content, and a shared global codeword inside every local codon makes their slot-m codons coincide more often. Removing it does not release a hidden slot-specific signal; the codeword-level gain of P-mem+SS (+.10/+.05/+.06) stays at the codeword level with or without the gate. So the codon-level S that the paper's claim rests on is, in part, global information replicated into the local codons, and the codeword→codon stage is not the bottleneck that Stage 3-C suggested. Side effect confirmed from earlier records: the gate trades code diversity for retrieval (unique +.02–.09, dead −.01–.08, mAP −.002…−.007 mean). Next per the user's order (2026-10-08): 4a (remove the local slots' instance-contrastive term, with a new normalisation option so the global term keeps weight 1/M), then 4d. Descriptive, n = 3, no test.

## 2026-10-08 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 3-C: image-conditioned routing anchors (caption-memory projection / predictor head, scheduled sampling, MIX control). Train/deploy codeword agreement rises to .83–.89 and the deployed CODEWORD-level S becomes consistently positive, but the CODON-level S does not exceed B1 on any arm and unique codes fall by ~.10; the image-conditioned family does not pass P-DELTA

**Status:** 🔴 negative on the claim endpoint (codon S), 🟡 informative on the mechanism endpoint (codeword S, agreement). Plan §Stage 3-C (approved 2026-10-08); pre-registration `stage3/PREREGISTRATION.md` (Stage 3-C section); code `dd8b5f9` (tests 37, mutants 5/5 caught, defaults bit-identical); cells 2026-10-08 10:54–11:03Z (Flickr25K, seeds 42/43/44, GPUs 0–5); scored on 2,000 rows (`stage3/a3v2_2000`, `d4d6`); `stage3/summarize_3c.py` prints the table. Base B1 = Stage-1 H2.

**Design (prior work → arm).** DeCap (ICLR 2023) projection-based decoding → **memory anchor**: Σ_j softmax(cos(v_img, t_j,m)/τ)·t_j,m over the 4,500 opt-train rows' raw per-axis caption features (τ .01; vector-match self-exclusion in training), passed through the SAME whitening + per-slot text adapter as real captions. Modality hallucination (Hoffman et al. 2016) / CoCoOp meta-net → **predictor head** (LN–Linear–GELU–Linear, residual on the image feature, zero-init; loss 1 − cos to the stop-grad cached caption feature, λ 1.0; detached before the router). Scheduled sampling (Bengio et al. 2015) → per-image swap of the caption routing query for the image-conditioned one with p 0 → 1 over epochs 0–4 (dedicated RNG); text losses always see the caption. MIX control: query = norm(α·norm(caption) + (1−α)·codebook mean), α 1 → 0; deployment = codebook mean. Offline feasibility (raw CLIP space, held-out 1,000 rows): centred cos(memory anchor, true anchor) .48/.32/.49/.44 per axis vs axis-mean .01.

| arm | training | val mAP@R Δ vs B1 (42/43/44) | unique (B1 .557/.554/.563) | dead (B1 .155/.117/.200) | **deployed codon S** (B1 +.161/+.196/+.109) | deployed codeword S (B1 +.083/−.005/−.021) | train/deploy codeword agreement (B1 .52–.69) | anchor fidelity (adapter cos) |
|---|---|---|---|---|---|---|---|---|
| **P-mem** (deploy-only, B1 weights, τ .01) | none | −.0007 / +.0011 / +.0033 | .555 / .545 / .582 | — | +.044 / +.123 / +.099 | +.015 / +.024 / +.048 | .68–.75 | .67 (τ .02 .65, τ .05 .43) |
| **P-mem+SS** | yes | **+.0064 / +.0054 / +.0117** | .429 / .454 / .463 (−.13/−.10/−.10) | .186 / .159 / .228 | +.051 / +.061 / +.121 | **+.100 / +.046 / +.064** (CI > 0 on 3/3) | **.83–.89** | .70 |
| **P-head** (+SS) | yes | +.0004 / +.0044 / +.0172 | .475 / .466 / .454 (−.08/−.09/−.11) | .209 / .241 / .227 | +.133 / +.009 / +.157 | +.111 / +.035 / +.090 | .82–.86 | .79 (pred loss .19) |
| P-head, no SS (control) | yes | −.0033 / +.0033 / +.0135 | .519 / .533 / .533 (−.04/−.02/−.03) | .184 / .223 / .217 | −.001 / −.044 / +.115 | +.040 / −.006 / +.087 | .67–.76 | .78 |
| MIX (control) | yes | +.0039 / +.0036 / +.0118 | .461 / .436 / .468 (−.10/−.12/−.10) | .170 / .209 / .156 | +.030 / +.074 / +.076 | +.038 / +.011 / +.038 | n/a (`d4d6` refuses routing_mode "mix") | — |

P-mem τ grid on the B1 weights (val mAP@R Δ): τ .02 −.0008/+.0015/+.0057, τ .05 −.0007/−.0037/+.0095; unique falls with τ (s42 .555/.551/.543). Memory softmax max-weight median .23 at τ .01 (not 1-NN), .03 at τ .02.

**Verdicts (pre-registered rules).**
- **P-DELTA (codon, T = .10, 3/3 seeds): fails on every arm.** Codon S − B1: P-mem −.117/−.073/−.009; P-mem+SS −.110/−.135/+.013; P-head −.028/−.187/+.048; P-head-noSS −.162/−.240/+.006; MIX −.131/−.122/−.032.
- **P-RET: passes on every trained arm** (means +.008 P-mem+SS, +.007 P-head, +.005 P-head-noSS, +.006 MIX); P-mem deploy-only is neutral.
- **P-HEALTH: fails on P-mem+SS, P-head and MIX** (unique −.10 to −.13 vs the −.08 bound; dead > B1 + .05 on 5/9 of their cells); P-head-noSS passes.
- Mechanism endpoint: the deployed **codeword** S is positive with CI > 0 on 3/3 seeds for P-mem+SS (first arm to do so) and on 2/3 for P-head; the caption-routed and deployed codes now agree on 83–89 % of codewords (B1 52–69 %, TDXM5 73–75 %).
- F7 (fidelity ≥ .30 but S unchanged): adapter-space fidelity .67–.79 on every arm while the codon S does not rise → **the image-conditioned family is closed for the codon-level claim.**

**Reading.** (1) Giving the deployment path a per-image query in the caption space does what it was built for — the deployed codewords now follow the caption-routed ones — and it costs nothing in retrieval (P-mem+SS even gains +.008). (2) But the slot-specific sharing that the lexical rule measures survives only at the codeword level (+.02 to +.11) and not at the codon level, which is the paper's endpoint. The codon of a local slot is formed from its own codeword plus the global codeword (plan cause 5), so a codeword-level gain can be washed out in the codon stage; this is now the most direct lever left (Stage 4 structural changes: codon-stage global mixing, local instance-contrastive 4a, global gate 4c). (3) Every arm that trains on image-conditioned queries loses ~.10 unique codes, as arm S did: the per-image query variation that the caption supplied was holding codes apart. (4) The B1 codon S of .11–.20 (Flickr only) remains the best deployed codon signal, and it depends on caption-anchor routing during training. Descriptive, n = 3, no test. Nothing under the anchor trees was touched; GPUs 0–5 idle again.

## 2026-10-08 [design record + pilot of the attribute step, no training] Stage 2 step 2 cannot be done by the 8B VLM as "concept abstraction": it copies phrases; replaced by a non-VLM exact dedupe + direct attribute grouping on phrase samples. Attribute sets per dataset below (NOT yet confirmed by the user; chains not relaunched)

**Branch** `text-diag-2026-09`, worktree `/home/yschoi/gdna_textdiag`. Tools: `tools/stage2_attributes_from_phrases.py` (46a9c5d, 5e01a76), runner `cache_eval/stage2_alt_run.sh`; outputs `cache_eval/stage2_alt/<ds>/` (`phrases_dedup.json`, `attributes_shuffle{0,1,2}.json`, `attributes.json`); tmux `stage2_alt2` (Flickr, NUS; 2026-10-08 00:54–01:00Z, GPU 1) and `stage2_alt3` (COCO; 01:02–01:05Z, GPU 1). Qwen3-VL-8B-Instruct, greedy decoding, text-only input.

### 1. Why step 2 (VLM concept list) was dropped
Step 1 (survey: free phrases per image, 1,000 + 500 images per dataset) is complete and unchanged. Step 2 as designed ("read the phrases and write the collection's concepts") was tried in four forms (cumulative list; two-level per-batch extraction + consolidation, batches of 80 then 25 images; v3 names-only lists with regex fallback, commit abb290e). In every form the text-only model **copied the input phrases** instead of abstracting them: 70–100 % of returned "concepts" were verbatim survey phrases, consolidation passed 444 → 403 strings through, long replies overflowed 4,096–6,144 tokens (NUS produced one 26 k-character line, COCO malformed JSON). The step added nothing a sort-and-dedupe does not, so step 2 is now **exact-match dedupe of the survey phrases (lower-cased, whitespace-normalised), no VLM**. This changes the approved 4-step flow at step 2 only; steps 1, 3 (attributes) and 4 (captions) and their prompt wordings are unchanged.

### 2. Step 3 as run: PROMPT_ATTRIBUTES on random phrase samples
Input = 300 phrases sampled uniformly from the deduplicated pool (seeds 0, 1, 2); the three groupings are then merged by PROMPT_ATTRIBUTES_MERGE when they differ (they always did). Two execution fixes, both to the OUTPUT-SIZE clause only, selection criteria unchanged: (i) "the concepts that belong to it" → "up to 8 of the listed concepts that belong to it" (with 300 phrases the model enumerated every phrase and looped past 3,072 tokens on all three datasets); (ii) a shuffle whose reply still overflows is retried with the first 150, then 100 phrases of the same permutation (needed once: COCO shuffle 1). Prompt sha256s and full texts are stored in `attributes.json`.

| dataset | survey images | phrase tokens | unique phrases | shuffle 0 | shuffle 1 | shuffle 2 | merged (final candidate) |
|---|---|---|---|---|---|---|---|
| flickr25k | 1477 | 17557 | 11992 | Lighting and Atmosphere / Composition and Framing / Subject and Focus / Color and Pattern | Lighting and Atmosphere / Composition and Framing / Subject and Action / Texture and Detail | Color Palette and Tone / Surface Texture and Material / Lighting and Shadow Direction / Composition and Framing | **Lighting and Atmosphere / Composition and Framing / Subject and Action / Texture and Detail** |
| nuswide | 1499 | 17789 | 9461 | Lighting Conditions / Color Palette / Surface Texture / Composition and Framing | Lighting Condition / Composition and Framing / Surface and Texture / Subject and Focus | Lighting and Atmosphere / Composition and Framing / Color and Texture / Subject and Activity | **Lighting and Atmosphere / Color Palette / Surface and Texture / Subject and Activity** |
| mscoco | 1479 | 17631 | 11188 | Lighting and Atmosphere / Color Palette and Dominant Hues / Surface Texture and Material / Object and Scene Composition | Color Dominance / Surface Texture and Material / Subject Type and Action / Environmental Context and Setting (150 phrases, retry) | Subject Focus / Color Palette / Surface Texture / Environmental Context | **Lighting and Mood / Color Dominance / Surface Texture and Material / Subject and Action** |

**Merged definitions**

- flickr25k:
  - *Lighting and Atmosphere* — Describes the quality, source, and mood of illumination, including natural or artificial light, ambient glow, and atmospheric effects.
  - *Composition and Framing* — Describes the spatial arrangement, perspective, and structural elements that define how the image is framed or oriented.
  - *Subject and Action* — Describes the primary subject or activity depicted, including human or animal figures and their behaviors.
  - *Texture and Detail* — Describes surface qualities, patterns, and fine visual elements that add tactile or intricate visual interest.
- nuswide:
  - *Lighting and Atmosphere* — Describes the overall illumination, time of day, weather, or atmospheric conditions present in the image.
  - *Color Palette* — Describes the dominant or notable color tones present in the image, including saturated hues or monochromatic schemes.
  - *Surface and Texture* — Describes the physical properties and visual feel of surfaces, such as wetness, roughness, or material type.
  - *Subject and Activity* — Describes the primary living or inanimate subjects and their actions or states within the image.
- mscoco:
  - *Lighting and Mood* — Describes the quality, source, and emotional tone of illumination in the scene.
  - *Color Dominance* — The primary color scheme or hue that defines the visual tone and contrast of the image.
  - *Surface Texture and Material* — Describes the tactile or visual quality of surfaces, including material composition and physical state.
  - *Subject and Action* — The primary living subject or object and its state of motion, behavior, or compositional role.

### 3. Observations (facts, not a verdict)
1. **The model groups by descriptive modality, not by content.** On all three datasets the attributes are lighting, colour, surface/texture and (in some shuffles) subject or composition. This happens although the sampled inputs are mostly object phrases (e.g. Flickr shuffle 0 saw "squirrel", "white dress", "biplane flying in sky", "yellow umbrella", …). The prompt's requirement "a kind of visual information that can be described for most images and whose description differs from image to image" is satisfied trivially by lighting/colour/texture (every photo has them), which plausibly drives this choice. Relation words appear nowhere; "Composition and Framing" (Flickr merged, NUS/COCO shuffles) is a camera-side attribute.
2. **The attribute set is sample-dependent.** A subject/object attribute appears in 2/3 Flickr shuffles, 2/3 NUS shuffles, 3/3 COCO shuffles; colour appears in 1/3 Flickr, 3/3 NUS, 3/3 COCO; composition in 3/3 Flickr, 3/3 NUS, 1/3 COCO. The merge call then decides which four survive. The merged sets of NUS and COCO agree (lighting / colour / surface / subject+action); Flickr differs (composition instead of colour).
3. The `agreement` field (membership Jaccard) in `attributes.json` is uninformative under the 8-example clause (different samples, 8 examples each) and is labelled so; `n_assigned` likewise.
4. Survey pools are dominated by background/sky/lighting phrases (top phrases: "dark background", "black and white", "blue sky", "cloudy sky"; NUS "blue sky" 174, "horizon line" 150; COCO "trees in background" 64). Reported for information only; no frequency was used to choose anything (user rule 2026-10-07).

### 4. Status
No caption was generated under these attributes; the dataset chains (`tools/stage2_run_dataset.sh`) remain stopped at the concepts step and were not rewired. Pending user decisions: (a) accept the structural change at step 2 (non-VLM dedupe), (b) accept the merged attribute sets as the VLM's decision, or spend one of the two allowed wording revisions of PROMPT_ATTRIBUTES, or something else. Rule ③ (attributes are never edited after generation) is respected: nothing above was hand-edited.

## 2026-10-07 [design record, no results] Stage 2 caption redesign: four VLM prompts fixed after a history review (PROJECT_LOG prompt issues V1–V9) and a literature review; user decisions (a) no relation-avoidance wording, (b) field length "about 5 to 10 words", no length A/B

**Status:** 🟢 approved design (user, 2026-10-07). Principle: the VLM decides concepts and axes; the
designer supplies only images, output format, the count (4 local attributes = slot count) and a rough
length. No labels, no tags, no caption statistics, no designer taxonomy. Image-based survey only
(label vocabulary rejected: it would narrow the unsupervised claim).

**History review (what the plan must not repeat; PROJECT_LOG lines in the 2026-10-07 review):** V5
NO-GO — universal/abstract axes collapse to image-independent phrases (L20068) and `scene_type` was the
redundant slot (L6246); V8 critique — relations/colours are arguments of objects (vlm file L1181);
frequency-selected concepts are the ones every image shares (A0 overlap 34–51); V7 hedging migrates
when "none" is banned (34–83 %) and the extractor catches only literal ""/"none"; the .83 cosine stop
rule was a SigLIP2 number (CLIP never reaches it); slot-name prefixes survive axis centring; V6b-style
duplicate captions are false negatives for `text_hash_ntxent`; tools import the prompt from the main
repo; whitening uses slots 1–5 (empty 5th slot = constant vector); positional key mapping fails
silently; A3's lexical rule assumes noun/noun/verb/colour kinds by slot position.

**Literature review (web, 2026-10-07; judge over three threads):** the four-step structure matches
ALBM (summarise freely generated concepts rather than asking for attributes), X-Cluster / IC|TC /
TnT-LLM (caption → propose → consolidate). Contradictions fixed: mini-batch concept updates instead
of one 12k-line pass (VisDiff, GoalEx, TnT-LLM, Order Effect); C_global 10–15 words (Long-CLIP
effective length ≈ 20 tokens); separate visual-check pass (ALBM q_vis; VLG-CBM/DN-CBM); phrase length
1–4 words and "fewer is fine" (LeHaCE: hallucination ∝ output length; POPE). Supported: image input,
"do not guess", generic/rare concept removal, 5–10-word fields (Long-CLIP; CLIP single words are OOD),
"never state absence" (NegBench), no attribute-name prefix, greedy without few-shot. Open (to be
measured): stability of a fixed K = 4 grouping, effect of "do not repeat", guessing induced by "nearest
visible thing", survey saturation at 1,000 images, whether frozen CLIP separates the found axes
(S_probe per attribute, after full generation).

**Prompts (final; the exact text lives in `tools/stage2_prompts.py` with sha256 recorded in every
output row):** ① SURVEY (image; 1,000 `opt_train_rows` per dataset; 1–4-word phrases, ≤ 12, fewer is
fine; JSON; do not guess). ②-a CONCEPTS (text; 50–100-image mini-batches updating a cumulative list;
drop non-visual / same-meaning / nearly-every-or-almost-none concepts). ②-b VISUAL CHECK (text; keep
only concepts visible without outside knowledge; CLIP-cosine > .9 pairs merged and reported).
③ ATTRIBUTES (text; exactly 4; "most images … differs from image to image"; minimal overlap;
"describable without naming what another attribute describes"; `note` if fewer than 4; three
concept-order shuffles, agreement reported, merge pass if they differ; no relation-avoidance sentence —
user decision (a)). ④ CAPTIONS (image; attribute fields first, C_global last; each field "about 5 to
10 words … keep it to what is actually in the image"; C_global 10–15 words; visible things only, never
state absence; no repetition; no attribute-name prefix; greedy) — user decision (b): no length A/B.

**Pilot (500 opt-train images per dataset, disjoint from evaluation rows) and gates:** parse or
unmatched-key ≤ 1 %; none-like/negation/hedge patterns ≤ 1 %; field starts with attribute name ≤ 1 %;
cross-attribute top-100 word overlap ≤ the V4 (COCO: V5b) value on the same rows; stop for a user
decision if the within-image mean cosine of the four fields (raw CLIP EOS space, slots 1–4) exceeds the
matched V4 value + .03 or any attribute's cross-image same-slot cosine ≥ .75. Reported only: length,
per-field-position none/hedge/duplicate rates, per-attribute duplicate rate (user decision if > 5 %),
type/token, unseen-noun rate (④ nouns not in ① phrases), survey saturation (new-phrase rate on 500
extra images), shuffle agreement (Jaccard). At most two wording revisions of ④; ③ is never edited.
S_probe per attribute after full generation, beside V4. Full generation starts automatically when the
gates pass (user instruction 2026-10-07); the four attributes are reported at that point and the user
may halt.

**Pipeline:** new tools in this worktree (prompt imported locally, outputs to `cache_eval/stage2/`
on /home, explicit attribute→legacy-key map with unmatched keys counted as failures and retried,
original fields kept under `codebook_texts_v10`, resume-safe, 2 shards per GPU) → pooled text
features → token features (donor = new pooled dir) → whitening fitted on slots 1–4 only (new option)
with `GDNA_NUM_SEMANTIC_PARTS=5` → cell C = B1 + new captions, Flickr first. A3 v2's per-slot lexical
kind is set from each attribute's definition before any caption is scored and validated with the
oracle-mix control; V4/V5b re-scored under the same rule.

---

## 2026-10-07 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 3 arm N1 (TD, text-dropout path consistency): fails P-DELTA at the codon level; the codon-level text effect of B1 depends on `xmodal_commit`; the consistency term at λ .05 halves dead codewords but does not transfer the caption-routed signal to the deployed codes

**Status:** 🔴 negative for N1 as configured; 🟡 diagnostics informative. Pre-registered in
`result/analysis/textdiag_2026-10/stage3/PREREGISTRATION.md`. Code `498cc4a` + `f0dd43e` (flags
`--lambda_path_consistency`, `--path_consistency_tau` (.5, on per-row standardised codebook
distances), `--text_dropout_p`; 28 tests; gate `td3_gate_H2_s42` bit-identical to `td1_flickr_H2_s42`).
Cells (Flickr25K, seeds 42/43/44, GPUs 1-5, 2026-10-07 05:28–05:58Z), scored on 2,000 rows (500 val +
1,500 eval-DB) with A3 v2 and `d4d6`; records `stage3/{a3v2_2000,d4d6,A3V2_2000_SUMMARY.md}`.
First smoke with τ .1 on raw squared distances collapsed the codebook (term 589, dead .76); fixed before any cell.

| arm | delta vs B1 (= Stage-1 H2, 10 terms) | mAP@R Δ (42/43/44) | dead | **codon S** (B1: +.161/+.196/+.109) | codeword S (B1: +.083/−.005/−.021) | caption-routed S |
|---|---|---|---|---|---|---|
| **TD** (N1) | `xmodal_commit` → `path_consistency` .05, p = 1 | −.015 / −.012 / +.000 | .07–.09 | **+.131 / −.091 / −.046** | +.065 / −.021 / +.139 | +.08 / +.09 / +.11 |
| XM0 | `xmodal_commit` 0 only | −.010 / −.010 / +.006 | .17–.21 | +.086 / +.115 / −.079 | −.054 / +.032 / −.051 | +.02 / +.04 / +.06 |
| TDXM | + `path_consistency` .05, `xmodal_commit` kept (11 terms, diagnostic) | −.009 / +.006 / +.021 | **.07–.09** | +.070 / +.141 / +.111 | +.128 / +.078 / −.053 | +.17 / +.16 / +.17 |

- **N1 verdict:** fails P-DELTA at the codon level (Δ vs B1 −.03 / −.29 / −.16) and is in the user-decision
  zone on P-RET (mean −.009). Codeword level mean +.06 vs B1 +.02, not ≥ T = .10 on 3/3 seeds.
- **Why:** removing `xmodal_commit` alone (XM0) lowers the codon S on 3/3 seeds (−.08 / −.08 / −.19) and
  the caption-routed S (.02–.06 vs B1 .12–.20): the codon-level text effect of B1 is carried by
  `xmodal_commit` (image slot token → caption's codeword). That term stays.
- **The consistency term itself** (TDXM): keeps retrieval (mean +.006), halves dead codewords (EMA sees
  deployment-routed tokens), raises the caption-routed S to .16–.17, but the deployed codon S is still
  ≤ B1 on 2/3 seeds and train/deploy codeword agreement is unchanged (.52–.69). At λ .05 the term is
  ≈ .5 % of the objective; it does not move the deployed path toward the teacher. F6 in its weak form.
- Descriptive, n = 3, no test. Nothing under the anchor trees or GPU 0 was touched (reservation agreement).

**λ escalation (TDXM form, λ .5; the single allowed escalation) — negative.** Cells `td3_TDXM5_s42-44`
(2026-10-07 06:13Z, code `4a2b240` at default flags for everything but the TD flags):

| arm | mAP@R Δ | dead | unique | train/deploy codeword agreement | deployed codon S | deployed codeword S | caption-routed S (500 rows) |
|---|---|---|---|---|---|---|---|
| TDXM5 | +.007 / +.005 / +.003 | .14–.21 | .42–.49 | **.73–.75** (B1 .56–.65; s44 primary slot .09) | **−.053 / −.028 / −.125** | +.027 / −.000 / −.081 | +.19 / +.08 / +.14 |

At λ .5 the consistency term does what it was built for — the deployed codewords now agree with the
caption-routed ones on ~74 % of images — yet the deployed codon S turns negative on 3/3 seeds and the
codeword S is ~0, while unique codes fall (.56 → .45). Matching the caption-routed assignment
distribution does not carry the slot-specific sharing across; it narrows the codebook instead. This is
F6 in its strong form. **The N1 family (TD / TDXM / TDXM5) is closed.**

**Arm N1′ S (`--train_routing_mode codebook_mean`; code `4a2b240`, gate `td3_gate2_H2_s42` bit-identical
to Stage-1 H2; cells `td3_S_s42-44`, 2026-10-07 06:19Z):** routing uses the codebook-mean anchors in
training too; the text path and every text loss stay on.

| arm | mAP@R Δ vs B1 | dead | unique | deployed codon S (B1: +.161/+.196/+.109) | deployed codeword S (B1: +.083/−.005/−.021) |
|---|---|---|---|---|---|
| S | **+.007 / +.003 / +.020** | .11–.22 | **.45** (B1 .56) | **+.050 / +.060 / +.103** (CI > 0 on 3/3) | +.063 / −.015 / +.040 |

- Retrieval improves on 3/3 seeds (mean +.010): caption-anchor routing during training was costing
  retrieval, not helping it. Unique codes fall by .11 (fails P-HEALTH's −.08 bound).
- The text losses alone, applied to deployment-routed tokens, leave a consistent codon-level S
  (+.05–.10, every CI > 0, S − OFF ≈ +.05–.10) — smaller than B1's (+.11–.20). So part of B1's
  codon effect needs the caption-anchor routing (the caption-routed tokens that `xmodal_commit` and
  the codon heads see), and part survives without it. Neither arm reaches T = .10 over the other.
- `d4d6` is not applicable to S (its "caption-routed" forward is codebook-mean by construction).
- **Verdict:** S fails P-DELTA (codon S below B1) and P-HEALTH (unique); it passes P-RET and P-TXT.
  Next: N2 (cross-modal contrastive on the deployment-routed slot token) on top of S and of B1.

**Arm N2 (`--lambda_text_preq_contrastive 0.05` replacing `text_code_kl`; the v174-α term, text_m ↔
pre-VQ slot token InfoNCE, in-batch; cells `td3_SN2_s42-44` on S and `td3_BN2_s42-44` on B1,
2026-10-07 06:27Z):**

| arm | mAP@R Δ vs B1 | dead | unique | deployed codon S | deployed codeword S |
|---|---|---|---|---|---|
| BN2 (B1 + N2) | +.000 / +.007 / −.000 | .12–.15 | **.58–.59** | +.041 / +.011 / +.112 (B1 +.161/+.196/+.109) | +.001 / −.028 / +.091 |
| SN2 (S + N2) | +.003 / +.009 / +.010 | .11–.19 | .44–.48 | +.020 / +.054 / −.007 (S +.050/+.060/+.103) | +.007 / +.030 / −.000 |

- No collapse this time (the v174-α CUB failure does not recur at λ .05 on Flickr); retrieval and
  codebook health are fine (BN2 even raises unique codes to .58).
- But the codon-level S **falls** relative to each base on 2/3 seeds (BN2 − B1: −.12 / −.19 / +.00;
  SN2 − S: −.03 / −.01 / −.11). Replacing `text_code_kl` with an in-batch cross-modal contrastive term
  removes part of the codon effect — `text_code_kl` (judged "removable" for mAP on 2026-09-20) is not
  removable for A3. Both arms fail P-DELTA.

**Stage-3 standing (2026-10-07 07:00Z).** Five arms (TD, TDXM, TDXM5, S, N2×2) all leave the deployed
codon S at or below B1's +.11–.20; the two that teach the deployment path most directly (S, TDXM5)
improve retrieval or agreement but not the slot signal. B1's codon effect depends on the caption-anchor
routing during training, on `xmodal_commit` and on `text_code_kl` together. The pre-registered
replication of "B1 vs OFF codon S" on NUS-WIDE and MS-COCO (own H2 cells) is the next step; Stage 2
(captions) waits for the user's caption-length decision.

**Pre-registered replication on NUS-WIDE and MS-COCO (cells `td3_{nus,coco}_H2_s42-44`, 2026-10-07
06:40Z; scored on all validation rows, 1,050 / 1,000; OFF and B0 from Stage 1; T = .15 / .18):**

| dataset | seed | mAP@R H2 / B0 / OFF | unique H2 (B0) | codon S H2 [CI] / B0 / OFF | H2 − OFF |
|---|---|---|---|---|---|
| NUS | 42 | .7256 / .7225 / .6950 | .548 (.533) | +.086 [+.02,+.15] / +.098 / −.013 | +.10 |
| NUS | 43 | .7217 / .7292 / .6985 | .548 (.512) | +.071 [−.00,+.14] / +.046 / −.018 | +.09 |
| NUS | 44 | .7302 / .7247 / .6874 | .554 (.521) | −.032 [−.10,+.03] / +.078 / +.018 | −.05 |
| COCO | 42 | .6375 / .6341 / .5825 | .385 (.403) | +.055 [+.00,+.11] / +.029 / −.008 | +.06 |
| COCO | 43 | .6439 / .6426 / .5765 | .383 (.392) | +.081 [+.03,+.13] / +.040 / −.025 | +.11 |
| COCO | 44 | .6331 / .6302 / .5855 | .392 (.385) | +.011 [−.05,+.06] / +.078 / +.030 | −.02 |

- **H2 as a recipe holds on all three datasets:** retrieval equal to B0 (NUS mean +.000, COCO +.003),
  dead codewords lower, unique codes equal or higher. **B1 = H2 is confirmed for NUS-WIDE and MS-COCO.**
- **The codon-level text effect does NOT replicate at T:** H2 − OFF is positive on 4/6 seed–dataset
  cells (+.06 to +.11) but negative on seed 44 of both datasets, and no cell reaches T (.15 / .18).
  The Flickr finding (+.145 to +.187 on 3/3 seeds at 2,000 rows) stays a Flickr-only observation; on
  NUS/COCO the deployed codes carry at most a small, seed-dependent text signal.
- Descriptive, n = 3 per dataset, no test. This closes Stage 3 on the V4/V5b captions: no arm beats
  B1, and B1's own effect is confirmed only on Flickr25K. Stage 2 (captions) is the next lever.


---

## 2026-10-07 [OFF-PROTOCOL exploration, branch text-diag-2026-09 — not a paper result] Stage 1: baseline, text-OFF and two clean-ups at the approved recipe. Text keeps retrieval (OFF −.013 / −.032 / −.054) and gives a small codon-level slot signal (B0 − OFF > 0 on 9/9 seed–dataset cells) but nothing at the codeword level; the caption-input dependence of D4 is confirmed at the approved recipe; H1 bit-identical; H2 passes

**Status:** 🟡 exploratory, pre-registered (`result/analysis/textdiag_2026-10/stage1/PREREGISTRATION.md`).
Commands rebuilt from the approved ancS7 seed-42 `args.txt` by `build_cmd.py` (seal/authority keys
dropped, `--no_gumbel_softmax` explicit), launched directly on idle GPUs 0/1/3/4/5 (tmux `td1_q*`);
22 cells, all rc 0, 2026-10-06 21:20–22:16. Results `result/261006+*_td1_*`; scoring
`stage1/{a3v2,d4d6,d4_control_*.json,h1_bit_identity.json,A3V2_SUMMARY.md}`. Gate: the seed-42 Flickr
B0 cell reproduces the campaign run's last-epoch val mAP@R (.76419 vs .764194). Seeds 42/43/44,
`hash_target_mode siglip_cos`, 5 slots, N = 4/4/39. Descriptive, no test.

**Retrieval and codebook health** (last-epoch validation mAP@R; paired Δ = arm − B0, same seed):

| dataset | arm | mAP@R per seed | mean ± SD | paired Δ | dead | unique |
|---|---|---|---:|---|---:|---:|
| Flickr25K | B0 | .7642 / .7436 / .7360 | .7479 ± .0146 | — | .182 | .540 |
| Flickr25K | OFF | .7395 / .7323 / .7336 | .7351 ± .0038 | −.025 / −.011 / −.002 | .151 | .459 |
| Flickr25K | H1 (4 inert λ → 0, s42) | .7642 | — | +.0000 (bit-identical) | .158 | .529 |
| Flickr25K | H2 (no token pruning) | .7569 / .7474 / .7405 | .7483 ± .0083 | −.007 / +.004 / +.005 | .157 | .558 |
| NUS-WIDE | B0 | .7225 / .7292 / .7247 | .7255 ± .0034 | — | .020 | .522 |
| NUS-WIDE | OFF | .6950 / .6985 / .6874 | .6936 ± .0057 | −.028 / −.031 / −.037 | .000 | .486 |
| MS-COCO | B0 | .6341 / .6426 / .6302 | .6356 ± .0063 | — | .020 | .393 |
| MS-COCO | OFF | .5825 / .5765 / .5855 | .5815 ± .0046 | −.052 / −.066 / −.045 | .000 | .300 |

- **H1 passes** (`h1_bit_identity.json`): 1,250 parameter tensors `torch.equal` to B0 s42; every shared
  `log.csv` column identical; `train_loss` lower by exactly .05 × `train_loss_anchor` (.04918 = .04918).
  The 10-term recipe (`--lambda_anchor 0 --lambda_cibhash_kl 0 --lambda_codon_text_anchor 0 --lambda_recon 0`)
  is the base of every later cell.
- **H2 passes P-RET and P-HEALTH** (mean +.0003, no seed below −.008; dead .182 → .157; unique
  .540 → .558). **B1 = H2.**
- Text-OFF costs retrieval on every seed of every dataset (−.013 / −.032 / −.054) and lowers unique
  codes (.540 → .459, .522 → .486, .393 → .300): the text path is a retrieval contribution even before
  any interpretability claim.

**A3 v2 on the deployed codes** (lexical rule, all validation rows, S with per-seed CIs in
`A3V2_SUMMARY.md`; B0 − OFF paired by seed):

| dataset | level | S(B0) per seed | S(OFF) per seed | B0 − OFF |
|---|---|---|---|---|
| Flickr25K | codeword | +.06 / +.01 / −.02 | −.00 / −.02 / −.05 | +.06 / +.03 / +.03 |
| Flickr25K | codeword, H2 | +.09 / +.01 / −.06 | — | — |
| Flickr25K | **codon** | **+.13 / +.08 / +.01** | +.09 / +.07 / −.11 | +.04 / +.01 / +.12 |
| Flickr25K | codon, H2 | **+.14 / +.13 / +.12** (CI > 0 on 2/3) | — | vs OFF +.05 / +.06 / +.23 |
| NUS-WIDE | codeword | +.04 / −.01 / +.04 | +.03 / −.01 / −.01 | +.01 / −.00 / +.06 |
| NUS-WIDE | **codon** | **+.10 / +.05 / +.08** (CI > 0 on 2/3) | −.01 / −.02 / +.02 | +.11 / +.06 / +.06 |
| MS-COCO | codeword | −.06 / +.01 / +.02 | −.02 / −.01 / −.06 | −.03 / +.02 / +.08 |
| MS-COCO | **codon** | +.03 / +.04 / +.08 | −.01 / −.03 / +.03 | +.04 / +.07 / +.05 |

- Codeword level: every cell within its CI of 0; no slot-specific sharing in the deployed codewords,
  with or without text (as on the exploratory checkpoints).
- **Codon level: B0 − OFF is positive on 9 of 9 seed–dataset cells** (+.01 to +.12; Flickr H2 − OFF
  +.05 to +.23), the only consistent text-vs-no-text difference on A3 so far. It is small (≤ S_probe)
  and single cells are inside their CIs; n = 3 seeds per dataset, no test. Working hypothesis (not
  tested): the text supervision that reaches the deployed code sits in the **codon heads**
  (`text_hash_ntxent`, 28 % of the gradient, is the only text term on the codon path), not in the
  codeword assignment.
- Calibration at these row counts: the first mixing fraction whose CI excludes 0 is f = .5 on Flickr
  (S ≈ .47; f = .4 gives +.21 [−.03, +.39]), f = .3 on NUS (+.15 [+.02, +.25]), f = .4 on MS-COCO
  (+.18 [+.07, +.26]). **With 500 Flickr rows the smallest detectable S (≈ .2–.5) exceeds S_probe
  (.13)**: no realistic Flickr effect can pass P-DELTA until the evaluation sample is enlarged
  (plan: caption a fixed 1,500-image DB sample as evaluation labels). Thresholds T are therefore
  fixed per dataset as max(2 × SD_seed[S(OFF)], detectable S) = Flickr ≈ .21 (provisional until the
  larger sample), NUS .15, COCO .18.

**D4 at the approved recipe** (`stage1/d4d6`, `stage1/d4_control_*.json`; Flickr/NUS/COCO B0, Flickr
H2 and OFF, 3 seeds):

| cell | S caption-routed (own captions) | S caption-routed (ANOTHER image's captions) | S deployed | P(same codeword, train vs deploy) |
|---|---|---|---|---|
| Flickr B0 | +.15 / +.17 / +.08 (CI > 0 on 2/3) | −.01 / −.06 / −.04 | +.06 / +.01 / −.02 | .57–.70 |
| Flickr H2 | +.19 / +.20 / +.12 | — | +.09 / +.01 / −.06 | .56–.65 |
| NUS B0 | +.13 / +.16 / +.13 (3/3) | — | +.04 / −.01 / +.04 | .57–.61 |
| COCO B0 | +.18 / +.21 / +.16 (3/3) | — | −.06 / +.01 / +.02 | .54–.56 |
| Flickr OFF, routed with captions through its untrained adapter | +.02 / −.06 / −.00 | +.01 / −.03 / −.02 | −.00 / −.02 / −.05 | .91–.94 |

- Confirmed at the approved recipe: the caption-routed codes carry S ≈ S_probe; the deployed codes do
  not; **swapping in another image's captions removes the signal, and a model that never learned
  from text shows none when given captions.** The signal is carried by *this image's caption as an
  input* through the learned text adapter. Nothing in training ever applies a loss to the
  deployment-routed token (codebook-mean anchors), and 30–46 % of codewords differ between the two
  routings. Corrects the 2026-10-06 reading "the deployment lookup discards it" (see the correction
  note on that entry).
- D6 at the approved recipe: legacy pruning keeps .62–.66 of caption tokens, the adapted anchor has
  cosine .49–.70 to the EOS-pooled anchor, 15–25 % of codewords change; without pruning the
  caption-routed S rises on Flickr (+.22/+.19/+.11 vs +.15/+.17/+.08) and falls on NUS/COCO. H2 is
  adopted on P-RET/P-HEALTH, not on this.

**Addendum 2026-10-07 — Flickr re-scored on 2,000 rows** (500 validation + 1,500 evaluation-only
database images captioned with V4 on 2026-10-07, `cache_eval/`; 0 training overlap; reference text
cache `cache_eval/ref_text_flickr_v4_plus_evaldb`; `stage1/a3v2_2000/`, `A3V2_2000_SUMMARY.md`).
CI half-width falls from ±.13 to ±.04; the calibration now separates f = .3 from f = 0 (+.09), so
**T(Flickr) = .10** (max of 2 × SD_seed[S(OFF)] = .02 and the detectable step ≈ .09).

| arm | codeword S per seed | codon S per seed | codon, axis-exclusive | codon S − OFF (paired) |
|---|---|---|---|---|
| OFF | +.005 / +.010 / −.010 | +.016 / +.009 / −.057 | −.005 / +.028 / −.090 | — |
| B0 | **+.109** / −.022 / −.051 | +.096 / +.005 / −.067 | +.122 / −.004 / −.113 | +.08 / −.00 / −.01 |
| **H2 (= B1)** | +.083 / −.005 / −.021 | **+.161 / +.196 / +.109** (CI > 0 on 3/3) | **+.220 / +.250 / +.161** | **+.145 / +.187 / +.166** |

- OFF is a clean zero at 2,000 rows (every CI within ±.05 of 0).
- B0's codeword reading is seed-unstable and lives in the primary-object axis: R(primary) = +.41 /
  −.17 / −.82 by seed. The legacy token pruning (noise-keyed anchors) is the suspected cause; not tested.
- **H2 (EOS-pooled anchors) shows a consistent codon-level effect:** S .11–.20 on 3/3 seeds with CIs
  excluding 0, H2 − OFF ≥ .145 on every seed, driven by the primary-object axis (codon R +.40 / +.41
  / +.53) with secondary/activity positive and colour mixed. This is the first text-vs-no-text
  difference on A3 that clears T. It was **not pre-registered as a test** (Stage 1 listed B0 − OFF as
  "reported, not judged" and did not list H2 on A3), so it is recorded as a descriptive finding; B1
  = H2 is the base that every Stage 3 arm must now beat (P-DELTA), and the Stage 3 pre-registration
  will include "deployed codon S of B1 vs OFF" as a formal replication on NUS/COCO with their own
  H2 cells.
- Codeword-level S of H2 is small (+.02 mean): the slot-specific signal sits in the codon mapping,
  consistent with the codon-head hypothesis above.

**Consequences.** (1) B1 = H2 with the 10-term recipe. (2) Stage 3 as revised on 2026-10-07: teach
the deployment path inside the shared embedding space (TD / S, then cross-modal contrastive N2),
no offline structure; judge on the deployed codes' S and report the caption-routed S beside it.
(3) Evaluation-sample expansion is a precondition for Flickr (user decision: caption 1,500 DB images
as evaluation-only labels, ≈ 40 GPU-min). (4) The codon-level B0 > OFF pattern is the first candidate
for a text-caused effect and is re-measured on every later arm.

---

## 2026-10-06 [analysis, no training, CPU only] Stage 0 complete (D0/D2/D3/D4/D5/D6): the deployed codes carry no detectable slot-specific signal at 500–1,050 rows; the training-time text-routed codes do (S .14–.24 on 12/12 seed–dataset cells), and the deployment lookup discards it

**Status:** 🟡 diagnostic, exploratory checkpoints (Gumbel ON, own N; 2026-09-20/22 arms); V4/V5b
captions. Records: `result/analysis/textdiag_2026-10/` — `a3_v2.py` (instrument), `d0/a3v2/*.json` +
`d0/A3V2_SUMMARY.md` (60 runs), `d2/*.json` (5 caption sets), `d3/*.json` (3 datasets), `d4d6/*.json`
(12 runs), `d5/*.json` (9 runs); tmux `textdiag_d0/d3/d4d6/d5`, all rc 0. CPU only; nothing under the
anchor worktrees or any campaign touched. Descriptive, n = 3 seeds, no test run.

**D0 — the instrument (A3 v2).** Same reference captions and text cache for every arm; all validation
rows (Flickr 500, NUS 1,050, COCO 1,000); primary pair rule = lexical "shared element" (object axes:
noun-like word; colour axis: ≥ 2 colour/material words; relation axis: verb-like word; a word used by
> 20 % of rows does not define a pair); statistic R(m) = log(lift_own / lift_other), S = mean over the
four axes; image bootstrap (1,000) for CIs; codeword and codon level. **Calibration:** the slot-m code
of a fraction f of rows replaced by an oracle (k-means id of the row's axis-m caption):

| rows | f = .1 | .2 | .3 | .4 | .5 | 1.0 |
|---|---:|---:|---:|---:|---:|---:|
| Flickr 500 | +.05 [−.11,+.17] | +.09 [−.06,+.25] | +.17 [−.05,+.31] | **+.33 [+.13,+.57]** | +.41 | +.94 |
| COCO 1,000 | +.05 | +.10 | +.10 [−.02,+.15] | **+.21 [+.10,+.28]** | +.38 | +.81 |
| NUS 1,050 | +.02 | +.04 | +.12 [+.00,+.22] | **+.23 [+.12,+.35]** | +.47 | +.89 |

A role carried by fewer than ≈ 40 % of images (Flickr) / ≈ 30 % (NUS, COCO) is invisible at these row
counts; f = 0 reproduces the plain reading; f = 1 is the positive control. The 09-29 Jaccard rule
(66–136 pairs on object axes) is retired: its D1 "+.5 lift" readings do not survive the new rule.

**D0 — readings, S (3-seed mean; seeds with CI excluding 0 / 3):**

| dataset | arm | codeword, lexical | codeword, caption-cosine (training relation) | **codon, lexical** |
|---|---|---:|---:|---:|
| Flickr | notext | +.00 (0) | −.02 (0) | **−.06** (2 negative) |
| Flickr | base | +.02 (1) | −.06 (0) | +.08 (1) |
| Flickr | anchors (p2anc) | +.05 (0) | +.02 (0) | **+.12 (2)** |
| Flickr | ac2 (A′) | +.06 (0) | +.13 (2) | +.06 (0) |
| Flickr | bc / bq / codsoft / k64 / p1b / p5prequ | +.06 / +.04 / +.02 / −.02 / +.01 / +.00 | +.02 / +.05 / −.03 / −.07 / +.03 / +.09 | +.12 / +.11 / +.09 / +.07 / +.12 / +.08 |
| NUS | notext | −.02 (0) | −.03 (0) | −.01 (0) |
| NUS | anchors | +.02 (0) | −.01 (0) | **+.11 (2)** |
| NUS | ac2 | **+.10 (2)** | +.14 (2) | +.10 (2) |
| COCO | notext | +.01 (0) | +.02 (0) | −.02 (0) |
| COCO | anchors | +.04 (1) | +.02 (0) | +.04 (1) |
| COCO | ac2 | −.00 (0) | −.01 (0) | −.00 (0) |

Reading: at the codeword level no arm is separable from zero on 3/3 seeds; the constructed form (ac2)
reaches +.10 only on NUS. At the **codon** level the anchors arm is +.11/+.12 on Flickr and NUS (2/3
seeds each) while the text-OFF arm is ≤ 0 — the first text-vs-no-text difference seen on A3, small and
to be re-measured at the approved recipe (Stage 1).

**D2 — decision-1 assumption on the approved captions** (opt rows; P(text k-NN pair shares an
axis element), k = 10; comparison sets random / other-axis neighbours / CLIP image neighbours):

| dataset (captions) | primary | secondary | relation | colour | verdict |
|---|---|---|---|---|---|
| Flickr (V4) | .66 (×2.5 other, ×1.6 image) | .62 (×3.2, ×2.6) | .25 (×3.0, ×2.1) | .92 (random .48) | object axes pass; relation low; colour uninformative |
| NUS (V4) | .83 (×2.2, ×1.5) | .79 (×2.6, ×2.1) | .32 | .96 (random .55) | same |
| COCO (V5b) | .93 (×1.9, ×1.4) | .80 (×2.6, ×1.9) | .43 | .99 (random .83) | same; V5b adjectives dominate ("upright", "matte") |
| COCO (V4) | .69 (×1.6, **×1.1**) | .40 (×1.6, ×1.1) | .17 | .86 | fails the image-neighbour margin |

Text neighbours do share object nouns; 35–38 % of rows have no verb-like word (extractor limit + captions);
colour words are shared by half of all random pairs. Text and image neighbourhoods overlap only
.05–.15, and axis neighbourhoods overlap .03–.08.

**D3 — ceilings (no model):** S_oracle (code = own text cluster) .97 / .94 / .83 (Flickr / NUS / COCO);
**S_probe (linear probe CLIP global → text cluster) .13 [−.03,.28] / .29 [.21,.37] / .20 [.14,.26]**;
probe top-1 to 128 clusters .14–.45. One visual k-means for all slots gives S = 0 by construction.
Any text-free deployed code is bounded by S_probe; the plan's T = max(2·SD, detectable S) will sit near it.

**D4 — training routing vs deployment routing** (same validation images; training-mode forward with the
captions, EMA and revival off, vs the deployment forward):

| dataset | arm | P(same codeword) 4 axes | plan column cos | S train-routed (3 seeds) | S deployed |
|---|---|---|---|---|---|
| Flickr | base | .60/.52/.61/.64 | .60–.68 | **+.23 +.22 +.19** (3/3 CI > 0) | −.08 +.03 +.12 |
| Flickr | anchors | .60/.65/.66/.67 | .52–.57 | +.14 +.20 +.14 (2/3) | +.06 +.06 +.03 (0/3) |
| NUS | anchors | .56–.59 | .41–.44 | +.18 +.16 +.15 (3/3) | +.03 +.08 −.06 |
| COCO | anchors | .53–.56 | .47–.49 | +.14 +.17 +.24 (3/3) | −.01 +.04 +.11 |

The caption-routed codes DO carry slot-specific sharing (11/12 cells with CI > 0, S ≈ S_probe); the
deployed codes do not. Only 52–67 % of codewords survive the switch to codebook-mean anchors; pre-quant
slot tokens of different slots have cosine .70–.84 in both modes.

**D5 — the X target on existing anchors checkpoints** (opt rows, caption-routed tokens, k = 10):
top-vote share .30–.53 (visual-graph control .66–.79); vote mode ≠ own codeword 47–77 % of rows; the
modes cover 84–128 of the used codewords (no narrowing: H_mode ≥ .94·H_usage); axis neighbourhoods
overlap .04–.05, text vs visual neighbours .08–.09; cosine argmax = Euclidean argmin on .84–.89.

**D6 — legacy pruning:** keep ratio .64 (COCO 1.0, i.e. mean over all tokens); adapted anchor cosine
pruned vs EOS-pooled .64–.72 (COCO .45; per-slot minima negative); codewords change on 21–32 % of rows;
S of the caption-routed codes without pruning ≥ with pruning on Flickr (+.25/+.20/+.19 vs +.23/+.22/+.19
base; anchors +.18/+.21/+.12 vs +.14/+.20/+.14), ≈ equal on NUS, lower on COCO (ratio 1.0 there).

> **Correction (2026-10-07).** The D4 reading "the deployment lookup discards it" is replaced by the
> caption-swap control (fork session 2026-10-06 on the exploratory checkpoints; recorded re-run on the
> Stage 1 cells, `stage1/d4_control_*.json`): the caption-routed S vanishes when another image's
> captions are routed (−.01/−.06/−.04) and is absent for a text-OFF model given captions
> (+.02/−.06/−.00). The caption-routed S comes from *this image's caption being present as an input*;
> the deployment-routed token is never trained. Stage 3 was revised accordingly (plan 2026-10-07).

**Consequences for the plan.**
1. Stage 1 must add **evaluation rows**: at 500 rows only a ≥ 40 % role is visible. Score on all
   validation rows and, for Flickr, caption a fixed 1,500-image database sample as evaluation labels
   (Stage 2 generation budget); otherwise P-A3 cannot distinguish S_probe-sized effects from 0.
2. The S arm (codebook-mean routing in training, text as supervision only) moves from "attribution
   control" to **co-primary with X**: D4 shows the loss of signal happens at the train/deploy routing
   switch, not in the losses.
3. H2 (EOS anchor instead of noise-keyed token mean) stays as a cheap Stage-1 delta (D6: it changes a
   quarter of the codewords for no stated reason).
4. The 2026-10-05 D1 reading (own − other +.5 on ac2) is superseded: under the fixed lexical rule it is
   +.06 [CI incl. 0] on Flickr, +.10 (2/3) on NUS, 0 on COCO.
5. Decision 1 holds for object axes on V4/V5b; the relation axis is weak (user decision point in
   Stage 2); the colour axis needs a different pair definition or a different axis.

---

## 2026-10-05 [analysis, no training, CPU only] D1: 45 never-scored exploratory checkpoints on the A1/A2/A3 instrument — the constructed-membership form (ac2) moves own−other lift by only ≈ +.5 (Flickr) / +1 to +1.7 (NUS) and not at all on MS-COCO

**Status:** 🟡 diagnostic, exploratory (Gumbel ON checkpoints of 2026-09-22; own N; not the approved
recipe). Records: `result/analysis/textdiag_2026-10/d1/` (`runs.txt`, `run_batch.sh`, `a2a3/*.json`
and logs for 45 runs), tmux `textdiag_d1b` (rc 0, 1,629 s, end 2026-10-05 20:35). Instrument =
the unchanged 09-29 script (500 validation rows, own cache captions); CIFAR-10 excluded.

**own − other lift** (own-slot lift minus the mean lift of the other three slots on the same pairs,
averaged over the four axes; Jaccard ≥ .25 rule / caption-cosine top-2 % rule; 3-seed mean, per-seed
signs in brackets). The 09-29 arms are repeated for comparison.

| dataset | arm | A2 codeword→own-axis | own − other (Jaccard) | own − other (cosine) |
|---|---|---:|---:|---:|
| Flickr25K | base (09-29) | .307 | −.42 (−/−/−) | −.10 (−/+/−) |
| Flickr25K | anchors (09-29) | .370 | +.34 (−/+/+) | +.15 (+/+/+) |
| Flickr25K | notext (09-29) | .252 | +.68 (+/+/−) | −.03 (−/+/+) |
| Flickr25K | **ac2** (A′) | .32 | +.62 (+/+/+) | **+.56 (+/+/+)** |
| Flickr25K | ancsoft | .38 | +.65 | +.13 |
| Flickr25K | bc / bq / codsoft | .33 / .28 / .27 | +.35 / +.54 / −.04 | +.16 / +.12 / −.01 |
| Flickr25K | k64 / p1b / p5prequ | .29 / .30 / .45 | −.04 / −.03 / +.63 | +.01 / +.19 / +.17 |
| NUS-WIDE | anchors (09-29) | .444 | +.00 (+/−/−) | +.04 (−/+/+) |
| NUS-WIDE | notext | .24 | +.10 (+/−/+) | −.21 (−/−/−) |
| NUS-WIDE | **ac2** | .36 | **+1.74 (+/+/+)** | **+.77 (+/+/+)** |
| NUS-WIDE | k64 | .37 | +.33 | +.16 |
| MS-COCO | anchors (09-29) | .418 | +.85 (−/+/+) | +.19 (−/+/+) |
| MS-COCO | notext | .24 | −.06 | +.02 |
| MS-COCO | **ac2** | .26 | −.32 (+/−/−) | **−.26 (−/−/−)** |
| MS-COCO | k64 | .38 | +.29 | −.03 |

**Reading.**
1. The constructed form (text clusters assign EMA membership) is the only arm with own − other
   positive on 3/3 seeds under both rules on Flickr25K and NUS-WIDE. The size is small: ≈ +.5 on
   lifts of 7–10 (Flickr), +.8 to +1.7 on NUS. On MS-COCO it is negative on 3/3 seeds, matching the
   stage-8 verdict that A′ fails there.
2. `bq` lowers every lift (own 3.3–4.8): the queue target crowded the codebook (dead .49) rather
   than organising it. `codsoft` and `k64` are at zero. `p5prequ` raises A2 (.45) but halves the
   lifts.
3. This is the ceiling the plan's Stage 0 asked for: with text assigning membership directly, the
   architecture can hold a slot-specific signal, but a weak one. Whether +.5 is above the noise of
   the instrument is exactly what A3 v2 (D0: bootstrap intervals, lexical pair rule, all validation
   rows) must decide; the plan's stop condition ("ac2 does not move A3 AND S_probe is at noise") is
   not triggered on Flickr/NUS and is open on MS-COCO pending D3.

Descriptive, n = 3 seeds, no test run. Nothing under `arch-exp-2026-09`, the anchor worktrees or any
running campaign was touched; no GPU.

---

## 2026-10-05 [design record, no results] Approved modification plan: weakest intervention first; codebooks read as prototype banks; loss-term review (14 nominal weights, 10 real terms)

**Status:** 🟢 active plan, approved by the user on 2026-10-05. No measurement in this entry. Sources
read: `model_siglip2.py`, `loss_siglip2.py`, `config.py`, the three approved ancS7 seed-42
`args.txt`/`log.csv` (read only; no checkpoint loaded), `docs/PROJECT_LOG.md`, CTRL-O (arXiv
2503.21747) and ALBM (arXiv 2503.20301) as fetched. Ten read-only agents (explore → design → refute);
deciding lines re-read directly.

**Hypothesis under test.** Axis-wise text supervision makes (a) slot *m*'s code carry axis *m*'s
element, (b) images sharing an axis-*m* element share the slot-*m* codeword/codon **in slot *m***,
and (c) this is caused by the text.

**Causes confirmed in code.**

| # | fact | where |
|---|---|---|
| 1 | per-slot instance NT-Xent (λ 1.0–1.5, all 5 slots) asks every slot to identify the image alone | `loss_siglip2.py:1555-1596` |
| 2 | the three text terms compare slot *m* only with the SAME image's caption *m*; caption similarity enters only as a per-pair temperature | `loss_siglip2.py:1578-1584`, `:3254-3267` |
| 3 | codebooks are EMA buffers updated by nearest-codeword assignment of visual tokens; text never updates them | `model_siglip2.py:1180-1192` |
| 4 | routing uses per-image caption anchors in training and one constant codebook-mean anchor at deployment | `model_siglip2.py:3807-3813` |
| 5 | a local codon reads `q_local + σ(4.595)·sg(q_global)` (gate ≈ .99) | `model_siglip2.py:5262-5266` |
| 6 | legacy token pruning has a constant importance (code comment), so the training anchor is the mean of an arbitrary ≈ 77 % subset of caption tokens, not the EOS-pooled vector | `model_siglip2.py:3906-3926`; approved `log.csv` keep ratio .769 |

**Codebook view (user question).** Prototype bank, not VQ-VAE latent and not Slot-Attention slot:
the contrastive loss acts on the pre-quantisation token, the code receives only commitment and EMA,
each codebook is an online k-means of its slot's tokens, and `--router_type slot` collapsed
(commit `ced8546`: dead .688). Consequence: meaning = membership, so text must influence membership.

**Verdicts on the user's ideas.**

| idea | verdict | reason |
|---|---|---|
| ALBM dataset-specific axes + Description → Summary → Supplement | adopt, adapted to unlabeled data | fixes the missing repeatable per-axis phrase; one field per axis |
| CTRL-O decoder conditioning | conditional (Stage 5) | CTRL-O's own ablation: binding hits 8.1 (init) → 10.1 (+decoder) → 56.3 (+contrastive) → 61.3; literal `[slot ; caption]` input lets the decoder read the element from a caption absent at deployment |
| ALBM visual attribute prompt learning | rejected as a first phase | published loss needs class labels; needs online CLIP or a 12-layer cache; learned text-free attention queries failed four times here (v7, v79d, v107a_attn, v146) |

**Stage 3 mechanism (X).** Replace the target of `text_code_kl` (term count unchanged): the
codeword distribution currently held by the image's axis-*m* text neighbours (top-10 by per-axis-
centred EOS caption cosine, opt-train rows), neighbours' stored slot tokens re-assigned against the
current codebook, usage-corrected, Euclidean-distance logits, view 1, local slots, λ .05. Controls:
X-perm (axes permuted), X-vis (per-slot visual neighbours), S (codebook-mean routing in training).
Earlier soft text targets failed at other levels (`bc` inert, `bq` dead .492, `codsoft` −.022 mAP).

**Pre-registered rules (to be frozen per stage in `PREREGISTRATION.md`).** R(m) = log(own-slot lift /
other-slot lift), S = mean over axes; P-A3 (S > 0 on 3/3 seeds, ≥ 3/4 axes), P-DELTA (vs own base),
P-TXT (vs `--disable_text_supervision`), P-RET (mean val mAP@R ≥ base − .008; −.008 to −.03 is the
user's call), P-HEALTH. Primary pair rule is lexical (held-out rows), not the training relation.

**Loss-term review.** `train_loss` equals Σ λ·term within 4e-8 on all three runs.

| class | terms | handling |
|---|---|---|
| unnecessary (zero gradient) | `anchor` .05, `cibhash_kl` .001, `codon_text_anchor` .1, `recon` 1.0; the codebook half of `vq` (description only) | set to 0 without training; confirm by `scripts/audit_loss_gradients.py` and a bit-identity pair in Stage 1 |
| overlapping, removal candidates | `quant` ↔ entropy half of `dna`; base-balance half of `dna` ↔ `codon_joint`; visual half of `xmodal_commit` ↔ `text_code_kl` | one single-delta cell each after Stage 1 (`--lambda_quant 0`, then `--eta_base_balance 0`); text pair in Stage 3/4 |
| keep | `cibhash_ntxent`, `text_hash_ntxent`, `xmodal_commit`, `codon_joint`, `wasserstein`, `vq` commitment (.0625), `dna` entropy, `bu`, `text_code_kl` (target replaced) | `bu` removal was already rejected at Gumbel OFF (09-15, 1 seed: .7636 → .7540, dead +.069) |

**Corrections to earlier records.**
- The 09-29 entry's "two generations of the same image agree on 12–24 % of content words" compares
  V4 with V5b (two different prompts, greedy decoding), not two generations of one prompt.
- "Per-slot NT-Xent is 82 % of the objective" (PL 09-22) is 54.4 % contrastive + 28.1 %
  `text_hash_ntxent` from the 2026-08-12 gradient audit (`docs/loss_function_summary.md`).
- The 10-01 next step "two-level captions (label + detail)" is `[reverted 2026-10-04]` (user: no
  label/detail split).
- Tool traps found: every caption tool imports the prompt from `/home/yschoi/GroundedDNA`;
  `tools/qwen3_v5b_flickr25k_trainset.py` now emits `_PROMPT_V8`, which has a 500-image sample and no
  training record.

**Next:** Stage 0 (CPU): D1 scoring of 45 never-scored exploratory checkpoints started 2026-10-05.

---

## 2026-10-01 [design record, no results] Literature survey for the two levers: repeatable per-axis caption tokens and structural blocks on slot redundancy; encoder replacement declined

**Status:** 🟡 design + literature record. No measurement in this entry.

**Encoder replacement — declined.** Binding failure (attribute↔object) is common to all dual
encoders: *The Limits of Binding in Dual Encoders* (arXiv 2608.15971) finds 18 text encoders at
25–35 % of their theoretical ceiling and locates the cause in the contrastive incentive and code
structure; *Auto-Comp* (arXiv 2602.02043) reports the same failure class across 25+ CLIP/SigLIP/
hard-negative/generative models. Our own records agree: SigLIP2 text ≈ CLIP text after whitening
(47.1 vs 47.3 %, 2026-07-20), SigLIP2 vision −0.114 mAP on the same recipe, FG-CLIP text worse
(40.3 %), FG-CLIP vision collapsed (2026-06-21), a text-only swap is impossible because routing
needs one shared image–text space, and a full swap re-runs the experiments section (4 caches,
4 seals, ours ×4, baselines ×12). A CPU pre-check (SigLIP2 vs CLIP on our own axis captions: same-
element pair cosine gap and axis separability) is the only step kept open.

**Lever 1 — repeatable per-axis tokens in the captions.** Related work: label-free concept
bottlenecks that build a *fixed concept vocabulary* and score images against it (LaBo, CVPR 2023;
Label-free CBM; *Explain via Any Concept*, ECCV 2024; attribute-formed concept spaces, CVPR 2025);
structured JSON captions with predefined semantic fields that improve consistency over free prose
(OS-W2S; VLM-Run caption&tag); caption filtering/soft targets for noisy text (BLIP CapFilt; ALBEF);
multi-sample self-consistency as a hallucination filter (arXiv 2509.23236; MRFD). Design implied:
per axis `label` (1–3 words from a controlled, lemmatised vocabulary; repeats across images) +
`detail` (10–15-word grounding sentence, V4 style); confidence from label agreement across two
generations, replacing the entropy-only confidence in `text_code_kl`.

**Lever 2 — structural block on slot redundancy.** Related work: Slot Attention's softmax over
slots makes slots *compete* for each input element (NeurIPS 2020); grounded slot dictionaries bind
object types to canonical slots (ICLR 2024); CTRL-O conditions slots on language queries (CVPR
2025); expert-choice routing removes the MoE balancing loss by letting each expert pick its tokens
(arXiv 2202.09368); Semantic VQ / factor-quantised VAEs give each factor its own codebook block and
report that disentangled factors need c + s codes instead of c × s (PMLR v243; NeurIPS 2023
"Disentanglement via Latent Quantization"; arXiv 2409.14851); Concept Whitening aligns latent axes
with concepts through a whitening + rotation module (2020); additive/block-diagonal decoders give
identifiability of latent blocks (arXiv 2307.02598). Design implied, in the order fixed on
2026-09-20 (fewest added losses first): slot-choice routing (each slot selects its patches),
block-diagonal caption decoder (slot *m* reconstructs only axis *m*; replaces three text terms),
factor-wise codebooks with an independence penalty only if the structural options fail.

**Next step proposed (not started):** (1) CPU pre-check of the encoder question; (2) V9 two-level
caption pilot on 500 Flickr25K images with the A0 acceptance table (label repeat ≥ 60 %, two-
generation label agreement ≥ 80 %, leak ≤ 25 shared words, local↔local cosine .50–.60); (3) the A3
metric with a text-OFF control at the final anchor recipe (needs admission); (4) one pre-registered
Flickr25K 3-seed arm per lever, judged on A3 own−other lift and text-OFF gap before mAP@R.

---

## 2026-09-29 [analysis, no training, CPU only] Text-path diagnostics A0/A1/A2/A3: caption-similar images share codes 4–14× more often than random pairs, but equally in every slot and equally without any text supervision

**Status:** 🟡 diagnostic, exploratory. Records: `result/analysis/textdiag_2026-09-29/`
(`a0_caption_stats.{py,json}`, `a2a3_slot_consistency.py`, `a2a3/*.json` for 18 runs,
`A2A3_SUMMARY.md`), commit `56ba19b`. All forwards on CPU (`nice`), no GPU; nothing under
`arch-exp-2026-09`, the anchor worktree, the seals or the then-running stage-D campaign was touched.

> **Recipe label:** A1–A3 use the September exploratory anchor checkpoints (`use_gumbel_softmax=True`,
> own N: CIFAR-10/Flickr25K/NUS-WIDE N=4, MS-COCO N=39; `/data/yschoi/gdna_wt_mscoco/result`,
> `/data/yschoi/gdna_archexp_result`) and the Flickr25K `base` / `notext` runs. The audited ancS7
> checkpoints were not loaded. Same-recipe numbers for the approved model need a separate admission.

**A0 — the four approved caption files** (V4: CIFAR-10, Flickr25K, NUS-WIDE; V5b: MS-COCO).

| dataset | rows | local↔local CLIP text cosine | top-100 words shared, primary/secondary | color axis top-50 word coverage | object axes top-50 coverage | v4↔v5b word Jaccard (same images) |
|---|---:|---:|---:|---:|---:|---|
| CIFAR-10 | 6000 | .689 | 34 | .66 | .43–.45 | — |
| Flickr25K | 5000 | .600 | 51 | .56 | .26–.27 | primary .19, secondary .17, activity .12, color .23 |
| NUS-WIDE | 10500 | .617 | 50 | .61 | .27–.33 | — |
| MS-COCO | 10000 | .583 | 42 | .59 | .29–.39 | primary .23, secondary .20, activity .14, color .24 |

- 'none' 0 % everywhere; exact duplicate sentences ≤ 1.5 % (CIFAR) and ≤ 0.1 % elsewhere. The
  'none' problem is historical (V3, May 2026).
- Object and activity captions are image-specific (top-50 content words cover 24–39 % of tokens);
  two generations of the same image agree on 12–24 % of content words. No repeatable concept token
  per axis exists on the text side.

**A1 — the `text_code_kl` target on the validation rows** (τ_t .07, threshold .2; mean over the 4
local slots, 3 seeds). `text_code_kl` is the confidence-weighted KL of the visual codeword
distribution onto the same image's caption distribution designed on 2026-06-11 (v144a) and present
in the approved recipe at λ = 0.05.

| dataset / arm | mean confidence | share excluded (≤ .2) | text argmax = visual codeword | text top-1 mass |
|---|---:|---:|---:|---:|
| CIFAR-10 anchors | .526 | .006 | .093 | .351 |
| Flickr25K anchors | .314 | .139 | .098 | .181 |
| Flickr25K base | .414 | .014 | .152 | .260 |
| Flickr25K notext | .026 | 1.000 | .011 | .024 |
| MS-COCO anchors | .359 | .079 | .116 | .233 |
| NUS-WIDE anchors | .377 | .026 | .106 | .211 |

The target is active (6–14 % excluded, except CIFAR) but nearly flat (top-1 mass .18–.35 over
K = 64/128) and picks the image's actual codeword in 9–15 % of samples. `notext` is the sanity
control (100 % excluded).

**A2 — code→own-axis (chance .25) and geometry**, 500 rows, 3 seeds:

| dataset / arm | pre-quant slot token | codeword | eff-rank of z | cos(z, q) | codewords used / K |
|---|---:|---:|---:|---:|---|
| CIFAR-10 anchors | .273 ± .030 | .332 ± .051 | 16.1 | .694 | 42 / 64 |
| Flickr25K anchors | .273 ± .017 | .370 ± .014 | 46.7 | .661 | 81 / 128 |
| Flickr25K base | .267 ± .003 | .307 ± .007 | 32.8 | .708 | 77 / 128 |
| Flickr25K notext | .249 ± .004 | .252 ± .004 | 45.5 | .684 | 85 / 128 |
| MS-COCO anchors | .260 ± .010 | .418 ± .023 | 71.1 | .657 | 109 / 128 |
| NUS-WIDE anchors | .293 ± .011 | .444 ± .018 | 43.4 | .708 | 110 / 128 |

The pre-quantisation slot token is at chance on every arm; the within-image axis alignment the
text path produces lives in the codeword (.31–.44 with text, .25 without).

**A3 — cross-image slot consistency.** Pairs of the 500 rows whose axis-*m* captions share content
(word Jaccard ≥ .25; or top 2 % caption CLIP cosine); lift = P(same codeword | pair) / P(same
codeword | any pair), in the OWN slot and in the OTHER three slots on the same pairs (3-seed
mean; axes primary / secondary / activity / color; full tables with SDs in `A2A3_SUMMARY.md`).

| dataset / arm | rule | own-slot lift | other-slots lift (same pairs) | own − other |
|---|---|---|---|---|
| Flickr25K anchors | Jaccard ≥ .25 | 9.0 / 6.5 / 9.7 / 4.9 | 8.9 / 7.6 / 7.5 / 4.8 | +.1 / −1.1 / +2.2 / +.1 |
| Flickr25K base | Jaccard ≥ .25 | 7.8 / 5.7 / 8.2 / 4.7 | 7.3 / 7.4 / 8.8 / 4.5 | +.5 / −1.7 / −.6 / +.2 |
| Flickr25K **notext** | Jaccard ≥ .25 | 10.5 / 9.0 / 9.7 / 4.9 | 9.6 / 7.8 / 9.1 / 4.9 | +.9 / +1.2 / +.6 / −.0 |
| CIFAR-10 anchors | Jaccard ≥ .25 | 8.1 / 3.7 / 4.4 / 4.2 | 8.3 / 4.2 / 3.9 / 4.1 | −.2 / −.5 / +.5 / +.0 |
| NUS-WIDE anchors | Jaccard ≥ .25 | 14.6 / 5.6 / 9.9 / 4.8 | 11.6 / 6.4 / 12.4 / 4.6 | +3.0 / −.7 / −2.5 / +.2 |
| MS-COCO anchors | Jaccard ≥ .25 | 8.6 / 13.7 / 6.5 / 3.8 | 7.9 / 11.4 / 6.3 / 3.5 | +.7 / +2.3 / +.1 / +.3 |

The caption-cosine rule gives the same picture at lifts 2.5–7.9. Base-Hamming of the own-slot
codon drops by .4–1.2 of 3 bases for paired images on every arm, including `notext`.

**Reading.**
1. 🟢 "Similar caption → same code" holds: 4–14× on every dataset.
2. 🔴 It is **not slot-specific**: the other three slots move by the same factor (own − other
   within the seed SD, signs mixed). This is the image-level redundancy measured on 2026-09-20
   (2.97 of 4 slots per patch), seen now on the codes themselves.
3. 🔴 It is **not caption-dependent**: the model trained with no text has the same lifts. The
   consistency comes from the frozen CLIP features.
4. A1 shows why the designed lever is weak (flat target, ~10 % agreement); A0 shows the captions
   carry no repeatable per-axis token such a target could lock onto.

**Consequence.** With the current model, "the text path makes images with the same element share
the slot's code" cannot be stated. Any repair must first produce slot-specific, text-caused sharing
on this metric with a text-OFF control at the final recipe. Descriptive, n = 3 seeds, no test run.

---

## 2026-09-29 [design record, no results] What the text path can and cannot be credited with, from the existing evidence

**Status:** 🟡 record of the evidence review that opened this line (sources: PROJECT_LOG entries of
2026-09-20/21/22, the approved recipe `args.txt`, `loss_siglip2.py`).

| property asked for | evidence | credited to the text path? |
|---|---|---|
| a slot's codon reads out the axis's caption words (same codon ≈ similar element) | .354 vs chance .227 | no — identical with text OFF (.357); inherited from frozen CLIP (2026-09-21 necessity ablation) |
| §4.7 codon decoding beats the flat hash | +.10 to +.15 | mostly no — the text-OFF model still beats it by ≈ +.11; text adds decodability only on MS-COCO (F09 A2) |
| slots carry their own element (meaning accumulates across positions) | five codons ≈ flat hash; cross-slot decoding ≈ .36 everywhere | no — every slot carries image-level meaning (2026-09-21) |
| codewords are nameable by nearest captions | axis specificity .25 = chance | no (stage 10, negative) |
| within-image codeword → own-axis alignment | .3075 with text vs .2515 without; .370 with anchors | **yes**, modest; the one caption-dependent effect |
| reading the code through the model's own caption path | +.022 over the best caption-free reader (Flickr, 3 seeds) | **yes**, one dataset |

Structural reason (2026-09-20 design record): none of the twelve loss terms compares axis *m* with
axis *m′* of the same image or across images; a solution in which every slot carries the whole image
satisfies all alignment terms, and the model finds it. Ten mechanisms measured against the role
metric (routing windows, gates, anchors, readout centring, in-image cross-axis loss on pre-quant and
quantised tokens, concept codebook, codon-level axis target) moved their proximal target and not the
role; the only loss-free gain was the anchors. `text_code_kl` is removable (P4drop: −.004 mAP within
the seed SD, role unchanged).

---
