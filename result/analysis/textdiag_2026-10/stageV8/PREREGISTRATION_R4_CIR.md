# Stage V8 round 4 — CIR = CURRENT + caption relation on the local codon probabilities (written 2026-11-18 23:56 KST, before any CIR cell)

## User order and sources
- **User order of 2026-11-18 23:50 KST**, relayed verbatim by supervision in `docs/research_supervision_20261113/directive_ordered_execution_20261118.txt`:
  "이 진행 순서를 '코딩 에이전트'에게 "plan에 기록하라"고 지시해주고, 이 순서대로 실험 착수를 지시해줘."
- **Approved order:** plan `/home/yschoi/.claude/plans/hidden-tinkering-pine.md`, section "v8". This arm is its step 1.
- **Design:**
  - supervision `review_unrun_plans_20261118.txt` item 1;
  - minimal audit checklist `checklist_ordered_execution_20261118.txt` items 1-5.
- **Status:** one seed, validation rows, not a test, not an adoption.

## 4.1 Arm
- **CIR** = the CURRENT seed-42 command of each dataset + three flags:
  - `--lambda_caption_relation` 1.2 / 1.2 / .8 (COCO / NUS / Flickr);
  - `--caption_relation_npz stagePCM/relation/pcm_rel_<ds>.npz`;
  - `--caption_relation_stage codon`.
- The `codon` stage is new.
  - Every other token is byte-identical to CURRENT.
  - `gen_step.py` checks this on re-read.
- **What the term reads.** The extra clean forward's `continuous_codes_per_codebook[:, 1:]`, shape [B, 4, 3, 4].
  - These are the softmax codon probabilities before argmax.
  - The codon head reads the STE-quantised codeword. CURRENT has `--disable_global_gate`, `codon_residual_gamma` 0 and `codon_input_source` quantized.
- **Similarity:**
  - EH_ij = (1/3) sum_l (1 - sum_b p_ilb p_jlb);
  - s_ij = -EH_ij / (T / 2), with T = `cibhash_temperature` = .3, so the divisor is .15.
- **Reduction.** Unchanged from RLA (`_loss_caption_relation`):
  - SupCon L_out per local slot. Positives are the relation positives. The denominator is positives + relation negatives.
  - Unknown pairs, the self pair and same-image pairs are in neither set.
  - Anchors without a positive are skipped. A slot without any covered anchor contributes 0.
  - The term is the fixed mean over the 4 local slots.
- **Reused from RLA** (`train_siglip2.py`), unchanged:
  - the binding to the opt_train relation tables;
  - the clean forward under `_ema_skip_once`, which writes no codebook EMA state, draws no RNG, and restores the text trackers;
  - the first-forward state/RNG check;
  - the two augmented forwards and their EMA writes.
- **Not added, not removed:**
  - no pre-VQ relation term (RLA's term is not added);
  - every CURRENT term and weight kept: local and global instance NT-Xent, text-DNA NT-Xent, text-code KL, xmodal_commit, codon_joint, quant, VQ, Wasserstein, plan/anchor distill;
  - router, EMA, BIO projection, epochs, optimiser and schedule unchanged.

## 4.2 Fixed before results: temperature and weight
These are rules, not tuned values. No calibration forward was run.
- **Temperature: T / 2.**
  - EH spans [0, 1] and cosine spans [-1, 1]. Halving T gives the same logit span as RLA's cosine logits.
  - For ±1 symbol codes, cos = 1 - 2·EH. The constant drops out of the softmax.
- **Weight: λ = .8 × λ_cibhash_ntxent**, the same rule and values as RLA.

## 4.3 Known differences and risks (recorded now)
- **The position and the similarity both change against RLA.**
  - Codon probabilities with expected Hamming, instead of pre-VQ tokens with cosine.
  - CIR − RLA is therefore not a single-factor effect.
- **Hardening pressure.**
  - EH(p, p) = 1 − Σp²/3 > 0 unless p is one-hot, so pulling positives together also pushes p toward one-hot.
  - This interacts with `loss_quant` (λ .05) and the DNA entropy term, which also sharpen.
- **What can carry the signal.** For a fixed assignment, two images with the same codeword have the same p in the forward. The head alone cannot split codeword collisions. Changes come from:
  - the codon head map (codeword → codon);
  - the STE gradient into the pre-VQ tokens, the visual adapter and the router, which can move assignments later.
- **The EMA bank gets no direct gradient** (it is a buffer).
- **Soft and hard codes can disagree.** A soft improvement does not guarantee a hard RAW or BIOG improvement.
- **Noisy positives.** Wrong relation positives can merge codons of different codewords. Precision and codon-stage merging are reported for this reason.
- **Coverage.** Relation coverage is ~.53 / .65 / .53, as in RLA. Uncovered anchors get no relation gradient of their own.

## 4.4 Checks before cells (supervision checklist 1-5)
- **`tests/test_codon_relation.py`** (real parser, real model forward on synthetic CLIP, real DNACodonHashLoss), 9 tests:
  - explicit codon branch; bridge does not catch it; a missing key fails;
  - the logits equal a double-precision hand computation; one-hot gives the normalised Hamming distance; EH(u, u) = .75;
  - unknown rows, the global slot, empty slots and the fixed /4 mean;
  - no normalisation; both sides carry gradient;
  - gradient reaches the codon heads, the quantizer input through the STE, and the visual adapter; none reaches the global head or the EMA bank;
  - with the term on, every CURRENT component is unchanged and total = off + λ·term; off is CURRENT;
  - parser, validator and constructor agree; vq_bypass and routed codon input are refused.
- **Results (GDNA_NUM_SEMANTIC_PARTS=5):**
  - 9 passed;
  - 78 passed together with the relation / RLO / RLX / bihalf / visual-token-stage tests.
- **Mutants on a sandbox copy** (`/data/yschoi/cir_mut`): 6 / 6 detected:
  - codon branch removed;
  - probabilities cosine-normalised;
  - one side detached;
  - T not halved;
  - mean over covered slots;
  - codon read with cosine.
- **No full suite.** The default path is unchanged: only an elif branch, an extra validator line and a print were added. Supervision: no redundant full-suite expansion.
- **Flickr smoke** through `run_step.sh` (epochs 0-1), then `compare_step.py --check-smoke`:
  - args.txt = the G1V10 reference + the three keys;
  - the relation log lines;
  - loss and coverage > 0 on every epoch;
  - the scorers parse.
  - The cell guards come from the smoke step time.
  - The first-batch report must show `codon_heads_relation` > 0 and `visual_adapter_relation` > 0.

## 4.5 Readings and verdict
- **Verdict:** the unchanged PREREGISTRATION_U2 reference screen against CURRENT seed 42, through `compare_step.py` / `check_step.py`. No gate is relaxed. Old FAILs and old guards are not changed.
- **Reported against CURRENT:**
  - K → RAW → BIOG unique codes and the codon-stage share;
  - E1 = P(same codon | shared element);
  - precision = P(shared element | same codon), from `codon_distance_sharing` per_axis ... by_distance "0" p_share_given_d;
  - decoding AP and coverage per axis;
  - the whole-DNA P(collision | no shared label) proxy;
  - mAP@R as the retrieval guard;
  - U1, N1, S4, u2_usage, dead / unique code ratios.
- **Reported against RLA** (seed 42 and the 42-44 range), by `compare_combo.py CIR`. These are labelled "position + similarity change", not "RLA + something".

## 4.6 Rule for step 2 (seed 43 / 44), fixed now
CIR is a reproduction candidate only if, against CURRENT s42, on at least 2 of the 3 datasets, all four conditions hold:
1. E1 rises on ≥ 3 of 4 axes;
2. precision does not fall on ≥ 3 of 4 axes;
3. mean decoding AP over the 4 axes is ≥ CURRENT − .01;
4. P(collision | no shared label) is ≤ CURRENT.

Further rules:
- **Clear semantic worsening.** If E1 and precision both fall on ≥ 7 of the 12 axis × dataset cells, the arm gets no seed expansion.
- **Retrieval.** The mAP guard is reported. A mAP loss alone does not block reproduction if 1-4 hold, but it routes step 3 to the "retrieval slightly short" branch.
- **Supervision review.** The final pick for step 2 goes to supervision review with these numbers.

## 4.7 Expectations (hypotheses only, no predicted size)
- If the relation reaches the hard codes, E1 should rise without precision falling, and codon-stage merging of semantically different codewords should fall.
- RLA moved the pre-VQ tokens. Its extra codeword distinctions were merged at the codon stage (19-47 % of lost unique codes). CIR acts at the codon stage directly.
- Failure modes:
  - hardening without semantic change, with U/N up and E1 flat;
  - precision down from noisy positives;
  - COCO mAP down, as with RLA.

## Note (2026-11-19 01:21 KST, after the cells; append-only; PINS_CIR refers to the pre-run version b1df7355)
- Supervision audit_CIR_launch_20261119 item 4: T = .15 is a pre-fixed heuristic matching the theoretical logit range (EH in [0, 1] vs cosine in [-1, 1]).
  The ±1 binary identity in 4.2 is not claimed as an exact equivalence for 4-ary DNA codons, nor as equal logit or gradient size with RLA's cosine.
- Results: docs/MODI_PROJECT_LOG.md 2026-11-19 "V8 round 4, CIR"; out/CIR/COMPARE.md, out/CIR/TABLE12_CIR.md, out/COMBO_CIR.md.
