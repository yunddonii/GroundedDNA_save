# Stage V8 round 5 — TXD / TXS: the local text-DNA term on the clean forward, own vs semantic multi-positive (written 2026-11-19 01:38 KST, before any cell)

## Sources and status
- **User order:** 2026-11-18 23:50 (plan v8, step 3).
- **Branch decision:** supervision, after CIR (`directive` in the cross-session message of 2026-11-19, "CIR 완료 감사 및 승인 순서 3단계 진행 지시"). The "semantic alignment insufficient" branch, run as a separate paired comparison from CURRENT. Not combined with CIR.
- **Scope:** seed 42 × COCO / NUS / Flickr × {TXD, TXS} = 6 cells. One identity smoke (G1V11) and two arm smokes come first. No other arm, seed or sweep.
- **Status:** validation rows only. Not a test, not an adoption.

## 5.1 Arms (each = CURRENT seed-42 command + the listed flags)
- **G1V11** (smoke only). CURRENT unchanged under the round-5 source.
  - Its training log must equal the stored CURRENT Flickr log on every train_ column (ALL==cur).
  - Its args.txt is the parser reference, with the two new keys at their defaults: view aug, alpha .5.
- **TXD** (clean diagonal control): `--text_hash_ntxent_view clean --caption_relation_npz pcm_rel_<ds>.npz`.
  - The CURRENT local text-DNA NT-Xent is moved from augmented view 1 to the extra caption-routed clean forward.
  - Same 12-D soft RAW codes per local slot (continuous_code and text_continuous_code of that forward), cosine / τ .07, both directions.
  - The candidates are every batch column, and the target is the own caption, as in CURRENT.
  - Own-caption validity comes from the relation table (`valid_<axis>` of the row). An invalid anchor contributes 0.
  - Reduction: Σ over valid anchors, 4 slots and 2 directions / (2·4·B). When every row is valid this equals CURRENT's mean; this is tested exactly.
- **TXS:** TXD + `--text_hash_ntxent_target relation --text_hash_relation_alpha 0.5`.
  - For anchor i on axis k, P_i / N_i are the relation positives / negatives (opt_train captions only, fixed tables).
  - Candidates C_i = {own} ∪ P_i ∪ N_i. Unknown cross-image pairs and same-image duplicates are excluded.
  - Target Q_i = (1 − α_i) e_own + α_i · uniform(P_i), with α_i = .5 if P_i is non-empty, else 0.
  - The text → image direction applies the same rule to its own rows. The relation is symmetric, so each row is renormalised over its own positives; Q is not transposed (tested).
  - A row whose only candidate is its own column gives exactly 0, and is not counted as a discriminative row.
- **Shared by both arms:**
  - λ_text_hash_ntxent .1 / .05 / .05;
  - λ_caption_relation 0 (no image–image relation term, no CIR / RLA);
  - every other term, weight and path of CURRENT: visual instance NT-Xent, text-code KL, xmodal_commit, VQ, router, global, BIO, optimiser, epochs, the two augmented forwards and their EMA writes.
- **The clean forward is the existing one** (trainer `_rel_on`, now also switched on by the clean view). It writes no EMA, draws no RNG, restores the text trackers, and its first-forward state / RNG check is kept. The criterion is not re-called on it.
- **Validation batches** have no clean forward, so the term is 0 there (val_loss_text_hash_ntxent_add = 0; monitoring only).
- **New monitoring column:** train_text_hash_clean_discriminative = fraction of the 2·4·B anchors that are valid and have ≥ 2 candidates.

## 5.2 α = .5, fixed now (one policy for all datasets, no sweep, no value from earlier design notes)
- The own caption is the only exact image–caption correspondence. The relation positives are pseudo-labels from caption words plus a cosine band: noisy, coarse and not transitive.
- With α = .5 the own caption keeps half of the target mass. The whole positive set gets the other half, so each neighbour gets .5 / |P_i| ≤ .5. No single neighbour, and not the noisy set as a whole, outweighs the exact pair.
- Instance identity is kept: the own column is still the largest single target. Same-element captions are no longer pushed down as negatives.
- α is not tuned on any result.

## 5.3 What each comparison means (stated now)
- **CURRENT → TXD:** the input change (augmented view 1 → clean view) plus the common validity rule (invalid own caption → 0).
- **TXD → TXS:** the target change plus the candidate-mask change together (unknown pairs leave; same-element captions become partial positives). This is not "the attraction alone".
- **Prior art:** this is not an untried principle.
  - PCT / PCR used the same caption relation and 12-D codes with an augmented pairwise BCE and bias / calibration (0 / 9).
  - SIB r2 used an own + neighbour multi-positive CE.
  - The differences here: CURRENT is kept unchanged otherwise; there is a clean control; and only the existing text-DNA term is replaced.
- **Literature (direction only, not evidence of our effect):**
  - SupCon (arXiv 2004.11362): several semantic positives.
  - ALBEF (arXiv 2107.07651): a soft pseudo-target for imperfect image–text pairs. Our fixed caption relation is not ALBEF's momentum teacher.

## 5.4 Risks (recorded now)
- **Same pseudo-relation as CIR.** TXS inherits its errors and its coarse element definition, so codon merging can recur.
- **The text DNA path is also trained.** The text codes are not a fixed natural-language target.
- **CE gradient p − Q.** A positive whose probability exceeds its assigned target share is pushed down. Soft agreement does not guarantee hard or BIOG agreement.
- **Clean input fixes only this term's augmentation mismatch,** not the visual instance term's.
- **Gradient size.** Equal λ does not mean equal gradient size between TXD and TXS. The first-batch report gives the weighted norms on the visual adapter, the codon heads and the text adapter.

## 5.5 Checks before cells
- **`tests/test_text_hash_clean.py`**, 8 tests:
  - TXD = the CURRENT diagonal CE when every row is valid;
  - double-precision hand computation of TXS (α 0 / .5 / 1) and TXD, with invalid and no-positive rows;
  - Q row sums, renormalised reverse (not a transpose);
  - own-only rows are exactly 0, no NaN, malformed masks are refused;
  - same-image duplicates are neither positive nor negative (real CaptionRelation);
  - parser defaults, validator and constructor contract;
  - on the real model forward, D and S change only loss_text_hash_ntxent_add and the total, by exactly λ·Δ; validation gives 0; missing inputs fail;
  - gradient reaches the codon heads, the STE pre-VQ tokens, and the visual and text adapters, but not the EMA bank.
- **Results (GDNA_NUM_SEMANTIC_PARTS=5):**
  - 8 / 8 pass; 53 pass together with the relation, CIR and RLO tests.
  - Existing text-hash tests: 148 pass. The 6 failures are the same 6 tests that fail on the pre-change snapshot, and all are in stagePD/known_failures.txt.
  - Mutants on `/data/yschoi/txds_mut`: 6 / 6 detected:
    - reverse uses Qᵀ;
    - invalid rows counted;
    - α without positives;
    - unknown pairs in the candidates;
    - the aug term still computed;
    - mean over valid rows.
  - The unmutated copy passes.
- **Smokes** through `run_step.sh smoke`: G1V11 (identity), TXD and TXS (Flickr, epochs 0–1).
  - The first-batch weighted gradient norms visual_adapter_text_hash, codon_heads_text_hash and text_adapter_text_hash must be finite and > 0. I read them from the log directly, not only from smoke_ok.
  - Cell guards come from the measured smoke.
- **No full suite.**

## 5.6 Readings and the two separate verdicts
- **Reference screen.** The unchanged PREREGISTRATION_U2 screen against CURRENT s42 (compare_step / check_step), for each arm. Old FAILs and guards are not changed.
- **Reported for each arm against CURRENT, and for TXS against TXD:**
  - the 12 dataset × axis table of E1, precision (p_share_given_d at distance 0), decoding AP, coverage and U1;
  - K → RAW → BIOG unique codes and the codon-stage share;
  - no-label whole-DNA collision (a proxy);
  - mAP@R (guard);
  - S4 and usage.
- **Populations:**
  - near: held-out pairs (Flickr 2,000 rows);
  - decoding: held-out rows (Flickr 500);
  - collisions and K / RAW / BIOG: the opt_train DB.
- **Prospective semantic condition for seeds 43 / 44 (fixed now; only TXS can qualify; TXD is the control).** TXS qualifies if, on ≥ 2 of 3 datasets, all of the following hold against TXD s42:
  1. precision up on ≥ 3 of 4 axes;
  2. E1 not down on ≥ 3 of 4 axes;
  3. mean decoding AP over 4 axes ≥ TXD − .01;
  4. P(collision | no shared label) ≤ TXD;
  5. against CURRENT s42 as well: mean decoding AP ≥ CURRENT − .01.
- **Retrieval.** The guard is reported. A mAP fall alone does not block reproduction. A fall larger than .02 against CURRENT on any dataset is reported to supervision with its size; it is not auto-routed to a tuning branch.
- **Final say.** Supervision review decides the reproduction. The condition is not relaxed after results.
