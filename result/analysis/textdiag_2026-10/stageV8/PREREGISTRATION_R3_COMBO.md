# Stage V8 round 3, section 3 — two combinations on RLA (written 2026-11-18 15:24 KST, before any cell of these arms)

User decision of 2026-11-18 (verbatim): "1순위와 2순위 둘 다 동시에 진행해보자." Priority 1 = RLA + BH-C, priority 2 = RLA + removal of
the push on the pairs RLA pulls. Both run at the same time (GPUs 0-2 and 3-5). BH-C alone (PREREGISTRATION_R3_BHC.md) runs right after,
so that each combination can be read against both of its parts. Separate file; PREREGISTRATION_R3.md (section 1) is pinned by the running
RLA seed-43 / 44 chain, and PREREGISTRATION_R3_BHC.md was already announced with its digest.

## 3.1 Why these two (evidence available before this file; seed 42, opt_train DB)
- RBH: RLA multiplies the distinct codeword tuples (K stage: COCO 4,594 -> 5,804, NUS 5,871 -> 8,212, Flickr 2,850 -> 3,609), but more of that
  is merged at the codon stage. Share of the lost unique codes that is lost between K and RAW: CURRENT 7 / 12 / 16 %, RLA 22 / 44 / 42 %.
  On Flickr the distinct RAW codons per slot also fell (44 -> 33, 31 -> 25, 41 -> 33). BH-C acts exactly on the codeword -> base map.
- RLX: RLA's term is additive (PREREGISTRATION.md section 12): the augmented instance NT-Xent still pushes apart the pairs the relation
  term pulls together. Removing those pairs from the instance denominator removes this conflict. Precedent: false-negative elimination
  outperformed attraction alone in IFND / FNC; internally FNE-LEO (exclusion by word overlap only) is in the history.

## 3.2 Arms (seed 42 x COCO / NUS / Flickr; each = CURRENT + all listed flags; nothing else changes)
- RBH = RLA flags (lambda_caption_relation 1.2 / 1.2 / 0.8, the dataset's PCM table, stage prevq) + --codon_bihalf codeword.
- RLX = RLA flags + --caption_relation_exclude positive.
- BHC = --codon_bihalf codeword (section 2), right after RBH and RLX.

## 3.3 RLX: exact change
- Flag --caption_relation_exclude {none, positive}; default none = unchanged.
- In the per-slot instance NT-Xent of the two augmented views (pre-VQ tokens, CURRENT dynamic temperature), for local slot m = 1..4: the
  pairs (i, j), i != j, that the bound relation table marks POSITIVE on axis m get logit -1e9 in both views (the [B, B] mask repeated 2 x 2).
  These are exactly the pairs the caption-relation term uses as positives: element-word overlap AND caption cosine >= t_pos.
- The augmentation partner (i, i +- B) is never removed (False diagonal, checked).
- Unchanged: the global slot, the unknown and negative pairs (still negatives), the dynamic temperature of the kept logits, and the
  normalisation (mean over the 2B anchors per slot, then the slot mean). An anchor with every negative removed contributes 0.
- Training batches only (rows given); validation criterion calls are unchanged.
- This is narrower than FNE-LEO, which removed every word-overlap pair. In the RLA first batches the positive pair fraction per local axis
  was .6-9 %, so only a small part of each denominator is removed.
- Logged: train_caption_relation_excluded = positive pair share of the batch, mean over the four axes.
- Implementation, checked before this file in the same sandbox as BH-C (scratchpad/patch_rlx.py, applied after patch_bhc.py):
  - tests/test_caption_relation_exclude.py, 8 tests: hand computation; zero gradient through the removed pair in the anchor row; global
    slot untouched; an empty mask is bit-identical; every negative removed gives 0; a true diagonal is refused; parser, constructor,
    validator, log key; forward wiring with rows (exact masks, share) and without rows (unchanged).
  - Mutation battery 13 / 13 detected.
  - Related existing tests with both patches: 177 passed.

## 3.4 Execution (one tree for every cell of this round after the RLA chain)
- Apply patch_bhc.py then patch_rlx.py to the tree with nothing running. Then the full suite (suite28) against the suite27 failed set.
- G1V10 = CURRENT unchanged under this source. Flickr epochs 0-1 must equal the stored CURRENT log. Its args = G1V9 + codon_bihalf off +
  caption_relation_exclude none. It is the parser reference of BHC / RBH / RLX.
- Smokes after G1V10 passes (Flickr, epochs 0-1, run_step.sh):
  - RBH: relation loss and coverage > 0 on both epochs, train_bihalf_maxshare > 0, the four relation log lines.
  - RLX: relation loss, coverage and train_caption_relation_excluded > 0 on both epochs, the four relation log lines.
  - BHC: as in section 2.
- Cells: RBH (GPUs 0-2) and RLX (GPUs 3-5) at once, then BHC (GPUs 0-2). Each comparison is read only after check_step.py ARM exits 0.

## 3.5 Readings and verdict
- Verdict for each arm: the unchanged PREREGISTRATION_U2 reference screen against CURRENT seed 42, as for every V8 arm.
- Added effect, reported (one seed; not a test): each combination is also compared with RLA. Same readings: mAP@R, U/N, pair collision,
  P(collision | no shared label), and per axis E1, N1, U1, decoding AP / coverage; K -> RAW -> final unique codes; RAW codons per slot. The
  RLA seed 42-44 range is shown beside it once section 1 has finished. A difference inside that range is not called an effect.
- Mechanism readings named now:
  - RBH vs RLA: the codon-stage share of lost unique codes (RLA 22 / 44 / 42 %) and the RAW codons per slot; train_bihalf_maxshare_argmax
    at epoch 0 and at the last epoch; U1 per axis (RLA's Flickr harm: x1.93 / x1.86 on the primary / slot-2 axes).
  - RLX vs RLA: E1 / N1 per axis (expected up: the relation positives are no longer pushed apart); U1 per axis and P(collision | no shared
    label) (risk: weaker separation may also merge unrelated images); train_caption_relation_excluded.
  - Interaction, reported only: RBH - RLA against BHC - CURRENT. If the two differences differ beyond the seed spread, BH-C acts
    differently on top of RLA. With one seed this is a description, not a test.
- Stated in advance:
  - Neither combination is built to fix RLA's decoding drop or its COCO mAP drop.
  - RLX keeps the augmentation half of the original problem (the instance term still pulls views whose caption content was cropped or
    recoloured); only the push on relation positives is removed.
  - RBH inherits BH-C's limits (section 2.3).
- No adoption, dose, epsilon or seed change after the reading without the user's decision.

## Corrections (2026-11-18 15:42 KST; supervision audit_v8_bhc_rlx_sandbox_20261118; before any cell of these arms; the text above is kept)
Checked at the source before writing. The execution design and the arms are unchanged.
- 3.1 "false-negative elimination outperformed attraction alone in IFND / FNC" is WITHDRAWN. It is wrong for FNC: Table 1 of
  arXiv 2011.11765 (read from the PDF) gives SimCLR 66.41, elimination 67.43 (+1.02), attraction 68.16 (+1.75), and the authors state
  that attraction is superior when the detected false negatives are valid. IFND (arXiv 2106.03719, sec. 3.3, verbatim) prefers
  elimination as "more stable" under noisy clustering pseudo-labels; its sec. 4.4 numbers (elimination 74.0, attraction 70.2, SimCLR
  71.5 on CIFAR-100) were read from a summary of the page, not verbatim. There is no general ranking. The hypothesis of RLX is narrower:
  removing the direct negative logits of the pairs RLA pulls removes the push that conflicts with RLA's pull.
- 3.1 "BH-C acts exactly on the codeword -> base map": same narrowing as PREREGISTRATION_R3_BHC.md corrections (fixed model only;
  during training loss_quant also reaches the pre-VQ tokens through the straight-through head input).
- 3.3 / 3.5 limits of RLX, added: the relation positives come from the clean captions and are copied to all four view blocks; RLX does
  not check that an augmented view still shows the shared element (crop / colour jitter), so the augmentation problem remains. Pairs of
  the same image in different rows (same origin) and the unknown pairs stay negatives. RLX is not claimed to remove changes that reach
  the tokens through other terms or other pairs.
- 3.5 "so that each combination can be read against both of its parts": holds only for RBH (RLA alone and BHC alone both exist).
  RLX - RLA is the increment of adding the exclusion on top of RLA; there is no exclusion-alone arm, and FNE-LEO used a different rule
  (word overlap only), so it is not that part. No extra control is added. A difference outside the RLA seed range is a description,
  not statistical significance.
- 3.4 suite28: rc 0 only marks completion. new_failures.txt is read and each new failure attributed before "no regression" is reported.
