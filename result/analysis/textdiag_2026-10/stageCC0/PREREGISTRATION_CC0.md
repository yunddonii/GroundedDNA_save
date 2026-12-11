# CC0 pre-registration: training-free constrained decoding of CURRENT-BU0 codes (2026-12-06; written before any CC0 outcome)

## 0. Order and scope
- User order (2026-12-06): "5. constrained coding을 시도해보자. 우선 구현 과정에 대해서 '감사 에이전트'의 검토를 받고 통과가 되면 나에게
  계획안을 알려줘." Supervision fc passed the corrected plan; the user then ordered "우선 CC0 진단을 시도하자."
- Validation only: saved BU0 deployment codeword IDs (stageSI n=20 = logged eval rows), val query vs opt-train DB of the setting1 TRAIN
  split. No test / database.txt access, no training, no source change, no baseline. Not an adoption; the frozen main table is unchanged.

## 1. Inputs (18 states)
BU0 seeds 42/43/44 x {P: COCO e044, NUS/Flickr e009; L: e059} x 3 datasets = stageSI/out/codes_<ds>_s<seed>_<P|L>/ (summary.json binds
ckpt_dir, model sha256, eval mAP@R / unique / dead at n = 20).

## 2. Arms
- RAW: saved codes. GF: the frozen deployment projection (stageRA/slot_aware_projection.gf_batch_project_to_valid, GC .40-.60 -> [6, 9],
  run <= 3) of RAW.
- F1 (primary candidate): per slot, the restricted argmax over the frozen set S_m (F1_SETS.json, cc0_sets.py b3a39dfb -> d39d05d7:
  sizes 44/24/24/42/42, 25.41 bits, data-free first maximum; legality proved from per-slot GC extrema 6/9 and 0 adjacent pairs with a run
  > 3) of sum_l log p_l(c_l); exact ties -> smallest codon id. Codon stays a function of the codeword.
- F2 (mechanistic comparison): per image, the legal 15-nt sequence maximizing sum_m log p_m(c_m) (DP states: GC so far 0..9, last base,
  run 0..3); ties -> lexicographically smallest codon-id sequence. Codon may depend on the other slots.
- log p from the rebuilt table: each slot's codon head forward on each of its 64 codewords (eval mode), log-softmax per position, float64.
  Labelled "explicitly rebuilt table decoder" (the training-time STE path can differ in floating rounding; the gate below binds hard codes).

## 3. Gates (any failure stops that state before any arm; no relaxation)
model sha = SI summary; flags top1 / G0 / shared head / quantized input / no residual / no text anchor / no quant centering / no sphere /
Gumbel off (from args.txt and the built model); rebuilt-table hard codon = saved raw codon for every val and DB row (N/N); RAW mAP@R and
DB unique from the same evaluator, population, R and tie rule = SI summary (|d| <= 1e-9); CC0 validity = GF was_valid on RAW (N/N), GF
n_failed 0. Code correctness: cc0_selftest.py (F2 vs exhaustive legal search on 150 synthetic cases incl. ties; F1 inside-set argmax;
validity vs GF; GF identity on legal codes; collision hand case) passed; 3 / 3 mutants (tie rule, GC bound, F1 mask) detected.

## 4. Readings (per state and arm)
valid k/N; slot codon changed vs RAW (k/N per slot) and mean nt changed; GF edits applied to the arm's output (expected 0 for GF/F1/F2);
mAP@R and mAP; DB tuple unique; dead codeword fraction (identity: equal across arms, a control, not capacity evidence); DB merges per slot
(used codewords, distinct modal codons, excess, max codewords per codon, codewords whose codon varies, images off the modal codon);
DB collisions with explicit denominators: code-collision pairs split into label-sharing / label-disjoint / label-missing, and
bad (label-disjoint) / all label-disjoint pairs and bad / all code-collision pairs (NA when a denominator is 0). Disjoint observed labels
do not prove semantic incompatibility.

## 5. Rule (fixed now)
Primary contrast arm - GF, per dataset x endpoint over the 3 seeds: D1 mean dmAP@R >= -.008, D2 not all three < 0, D3 mean dunique >=
-.05 ("no harm" needs all three; a missing or non-finite input = NOT ESTABLISHED). D4 is reported as the identity control. Arm - RAW is
reported as the cost of each legalizing operation. No set, tie rule or arm is changed after any outcome. "No harm" is not adoption or
equivalence; P and L are two states of one training run per seed, not independent replications.

## 6. Execution
run_cc0.sh: CPU only (CUDA_VISIBLE_DEVICES=""), 3 streams (one per dataset), per-state timeout 3600 s, no retry; then cc0_table.py once.
One real state (Flickr s42 P) first as the smoke of the tool on real artifacts.
