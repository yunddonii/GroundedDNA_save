# Stage GM — graded-relevance retrieval metrics beside mAP@R (written 2026-11-21 KST, before any real code set is read)

## Source and scope
- **User order, 2026-11-21 (verbatim, items 2 and 3 of the message):**
  "2. 평가 지표에 label 등급 지표(NDCG/ACG/WAP)를 먼저 병기해보고 baseline(binary hashing, DNA hashing)들의 값과 비교해보자."
  "3. 우선 2번 항목으로 우리 모델의 성능이 뒤쳐진다면, text caption similarity 기반 mAP 계산을 고려해보자."
- **What this stage is.** A second scoring of code sets that already exist, with more metrics. No training, no encode, no checkpoint, no
  new projection rule, no model or baseline re-selection.
- **Which code sets.** Exactly those of the 2026-11-09 comparison, taken from its three stored outputs (the `dir` / `cell` of every record):
  - `stageT/out/terminal_compare_flickr.json` 58f840d6…, `terminal_compare_nus.json` 1e0bb5e8…, `terminal_compare_coco.json` c6184bb1…;
  - per dataset: our final ON runs (seeds 42 / 43 / 44), the nine pinned 30-bit baselines × 3 seeds, and on COCO the W-matched OFF runs.
- **Split.** These are official query / database codes. The baselines have no validation-split codes, so the comparison the user asked
  for exists only here. This is therefore a further read of the official split and needs the supervision's release line (run_gm.sh
  refuses without it). The scorer never opens `stageT/out/test_coco_refit_pds_q10.json`, any quarantine folder or any checkpoint.
- **Not covered.** Native DNA baselines (bee2018, bee2021, koike2024 / 2026): no 15-nt official code set of theirs is in the pinned
  matrix, so they cannot be scored here. The nine baselines are binary-hashing methods whose 30-bit codes are read as 15 nt and pass the
  same projection as ours ("DNA space" comparison, as on 2026-11-09).

## Definitions (fixed now)
Same path as `stageT/terminal_compare.py` for every code set: RAW 15-nt codes → global-first projection (GC .40–.60, max run 3,
compliance 1.0) → base-Hamming distance → ranking with ties in database order (numpy stable sort) → top R = 5000.
Relevance of a database image for a query: r = number of shared labels (DSRH, Zhao et al., CVPR 2015, Sec. 3.2); j = Jaccard of the two
label sets. Per query, over positions i = 1..R:

| metric | definition | source |
|---|---|---|
| mAP@R | binary AP, relevant = r > 0, normalised by the relevant hits within the top R | the paper metric; control |
| ACG@R | (1 / R) Σ r_i | DSRH eq. 12 |
| NDCG@R | Σ (2^r_i − 1) / log2(1 + i), divided by the same sum over the R database images with the largest r | DSRH eq. 2 |
| WAP_retrieved@R | mean of ACG@p over the positions p ≤ R with r_p > 0; 0 when there is none | adaptation of DSRH eq. 13–14 (see below) |
| ACG_J, NDCG_J, WAP_J_retrieved | the same three with the linear gain j in place of r and of 2^r − 1 | the user's "겹치는 비율" reading |

- A query whose ideal list has no gain scores 0 on that metric, as the binary AP does. The count of such queries is reported.
- Dataset value = mean over all queries. Method value = mean ± SD over seeds 42 / 43 / 44.
- Primary graded metrics: NDCG, ACG, WAP (the three used in the hashing literature). The J variants are secondary.
- Primary graded metrics are named NDCG, ACG, WAP_retrieved in every table.

## Controls (per code set; a failure makes that set UNESTABLISHED and the dataset summary incomplete)
- **C1.** The scorer's binary mAP@R equals the value stored on 2026-11-09, |diff| ≤ 1e-9.
- **C2.** Same images and labels as our first ON run, row by row (re-ordered by canonical id if the order differs).
- **C3.** RAW and projected codes are 15 nt, compliance 1.0.
- **Summary completeness.** ON and every one of the nine methods have exactly seeds {42, 43, 44}, all ok.
- **Checked before any real data.** `graded_compare.py selftest` 11 of 11 (hand example for all seven metrics; binary column equal to
  `scripts/apply_bio_projection.map_at_r` on random multi-label data with many ties; single-label identities WAP = mAP, ACG_J = ACG;
  ideal ranking → NDCG 1; a query without relevant rows → 0; the full path through the real loader and projection; a missing method, a
  duplicated seed, a stored-value mismatch and 12-nt codes all hold the summary). Mutants on scratch copies: 12 of 12 detected
  (linear gain, shifted discount, WAP normalised by R, farthest-first ranking, C1 off, wrong Jaccard denominator, missing method
  ignored, reversed tie order, shifted ideal list, length check off, seed set unchecked, ACG over relevant only); the unmutated copy passes.

## Readings (fixed now)
- Every metric × every method × every dataset is reported, whatever the outcome. No metric is dropped or promoted after the values are seen.
- Per metric and dataset: our mean, the best baseline mean, the difference, our rank among the ten methods, per-seed values.
- "뒤쳐진다" (item 3) is read literally and per cell: our 3-seed mean is below the best baseline mean on that metric and dataset.
  The answer to item 3 is the list of such cells; whether to open the caption-based metric stays the user's decision.
- Descriptive only: three seeds, no significance test, no floor judgement. Post hoc metrics on splits already read (COCO once on
  2026-11-09; NUS and Flickr were exposed during development). Nothing — recipe, epoch, projection, baseline set — is re-selected.
- Context reported with the values: label counts per image (query, database). ACG and WAP grow with the number of labels an image
  carries, so they are compared across methods within a dataset, not across datasets.
- A caption-similarity metric (item 3) is not opened by this stage. If the user opens it, its definition is fixed before any value,
  independently of what these tables show.

## Execution
- `run_gm.sh first flickr`: one code set (our ON seed 42); C1 must hold; its wall time sizes the bound of the full run.
- `run_gm.sh all`: the three datasets in parallel on CPU, each once, under `timeout`; outputs `out/graded_<ds>.json`, written once.
- No retry without a new decision. Result table → `out/TABLE_GM.md`, then one MODI entry.

## Amendment 1 (2026-11-21, before any real code set is read; supervision audit_GM_preflight_20261121.txt; the text above is kept except the three edited lines named here)
- **Edited above, in place (no value existed yet):** the WAP row and the J row of the definition table now carry the name
  `WAP_retrieved`; the bullet that said DSRH states no evaluation cutoff is replaced. The rest is unchanged.
- **WAP is an adaptation, not DSRH's evaluation.** Implemented: Σ ACG@p over the relevant hits inside the top R, divided by the NUMBER OF
  HITS INSIDE the top R, R = 5000. This is the truncated, retrieved-hit-normalised form — the same normalisation as the project's binary
  mAP@R control convention — and the denominator is not changed after values are seen. Known property: with relevances {3, 1, 0}, the
  top-2 list [3, 1] scores 2.5 and [3, 0] scores 3, so dropping a weaker positive can raise it. It is not a stand-alone statement about
  retrieval coverage and is read beside NDCG and ACG; all seven metrics stay in every table.
- **Cutoff.** DSRH Sec. 4.2 defines NDCG@p and ACG@p without a value of p; Sec. 4.3 discusses NDCG and ACG for the "top-100 relevant
  items"; the list length M of the weighted mAP in evaluation is not stated (checked on the ar5iv text, 2026-11-21). R = 5000 is this
  project's declared extension, chosen to align with the existing mAP@5000 table. The log base cancels in NDCG; DSRH gives no tie rule,
  and the stable database-order rule is the project's.
- **First-cell smoke cannot read as success when a control fails.** `--only_first` gives status `first_only` and exit 0 only when the
  single record is our ON seed 42 with C1, C2, C3 passing; otherwise `first_failed` (or UNESTABLISHED) and exit 1.
- **Gate of the full run.** `run_gm.sh all` runs only if `out/first_flickr.json` passed and carries this pre-registration's, this
  scorer's and the Flickr reference's digests (`--check_first`); a missing, failed or stale artifact refuses (exit 4).
- **Order.** The runner verifies the approval line before it opens or hashes any official file (need → pins). The approval line now
  also binds the runner's digest: `approve graded_rescoring prereg=<sha> scorer=<sha> runner=<sha>`.
- **Disclosure.** While preparing on 2026-11-21 (before the audit) I opened the three stored 2026-11-09 comparison outputs
  (`stageT/out/terminal_compare_{flickr,nus,coco}.json`) to read their structure — keys, record counts, and one ON and one OH record per
  dataset, values already reported in the 2026-11-09 entry — and hashed them (PINS_GM.txt, and once through the old pins-before-need
  order when I tested the refusal). No code array, label array, checkpoint, sealed file or quarantine folder was opened.
- **Limits of the reading (audit item 5).** Whole-code retrieval utility only; nothing about action / role grounding or same-element
  codon consistency. The nine converted binary-hash baselines are a common DNA-space comparison, not native DNA baselines and not a
  native-binary Hamming benchmark. Small rank differences are conditional on the tie rule, not statistically established wins. A
  below-best cell does not by itself open the caption-based metric and never replaces these tables.
- **Checks after the fixes (synthetic only).** selftest 16 of 16 (new: first-cell C1 / C3 / C2 failures and a first cell that is not ON
  seed 42 all fail; the gate accepts a passed artifact and refuses failed, forged-record, missing, stale-prereg, stale-scorer,
  stale-reference and unbound artifacts); mutants and runner fixtures listed in the reply to the supervision.
