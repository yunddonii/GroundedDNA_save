# LRM Addendum 1: supervision 34 review (2026-12-04, written while the 18 cells run; before any LRM result)

This addendum adds clarifications and reporting conditions. It changes nothing that is pinned or running:
- PREREGISTRATION_LRM.md (3f801484), PINS_LRM.txt (cfdc801b), the runner, the checker, `table_lrm.py` and the decision rule D1-D4 are
  unchanged.
- The verdict strings that `table_lrm.py` writes stay as they are.
- Every report reads them with the context below.

## 1. What each arm removes (checked at the source, current tree)
- **BU0.** `loss_bu = loss_cb_balance + 0.1 * loss_cb_uncorr` (loss_siglip2.py 2957-2986; `rho_cb_uncorr` is not a CLI flag, and the
  loss default is 0.1).
  - Both parts act on the soft assignment `P = softmax(-codebook_distances / tau)` **within each codebook**:
    - `cb_balance` is the MSE of the batch-mean usage per codebook to uniform;
    - `cb_uncorr` is the squared off-diagonal of the per-codebook codeword co-assignment Gram `(K/B) sum_b P[b,m,i] P[b,m,j]`.
  - BU0 does not directly remove a between-slot independence term, or any term on whole-tuple (5-codeword) collisions.
  - (Correction to the pre-registration section 1 wording "codeword use balance + decorrelation": the decorrelation is between
    codewords of one codebook, weight 0.1.)
- **QU0.** `loss_quant = MSE(continuous_code, dna_hash_code_hard.detach())` (loss_siglip2.py 2265-2277). QU0 sets only its weight to 0.
  - The codon heads read `quantized_tokens`, the straight-through quantizer output (model_siglip2.py 1283-1290, 6874-6902). So
    removing this term changes the gradient reaching the codon heads, and through the straight-through path it also changes the
    gradient reaching the encoder / router upstream.
  - VQ, EMA, the quantization itself and the other codon losses (`codon_joint`, `dna` entropy + base balance, `text_hash_ntxent`)
    stay on.
  - QU0 is not a "head-only" change.

## 2. What the metrics are
- `eval_mAP_at_R`, `eval_unique_code_ratio` and `eval_dead_code_ratio_mean` come from the trainer's mid-eval
  (train_siglip2.py 601-640 and 2699-2740). It runs every 5 epochs, so e009, e044 and e059 are evaluated.
  - Query = validation split (val_split_seed 42).
  - DB = the disjoint optimization-train split.
  - Codes = `extraction_siglip2.encode_split`, the RAW codes before any global-first (GF) BIO projection. extraction_siglip2.py has no
    projection step.
  - Code-health values (`evaluate_code_collapse`) are computed on the DB codes.
- Not measured in LRM:
  - retrieval of the final GF-projected DNA;
  - SR and any natural-language interpretability measure.

## 3. Reporting conditions (adopted)
- The table and every report state: "pass / fail of the pre-registered D1-D4 rule; DNA performance after GF projection and SR /
  interpretability not measured; not a final adoption decision."
- "removal supported" and "harm" are never quoted without that context.
  - "harm" means that at least one of D1-D4 failed. It is not a demonstrated statistical deterioration. D2 can fail on three small
    negative seed differences.
  - "removal supported" means no D1-D4 failure on all three datasets. It does not show that the term is useless, and it does not
    adopt anything.
- A lower loss or a higher unique-code rate is not read as better natural-language interpretability.
- CURRENT stays the final model (user decision 12-03). LRM does not change that by itself.

## 4. Scope of Gate R
- Gate R is a limited reproduction check: CUR-B Flickr s42 replayed in the current tree, with rows 0..9 identical and the e004 / e009
  tensors bit-identical.
- It is not a proof that all nine CUR-B trajectories are reproduced by the current tree.
- Its support for the other eight pairings rests on two things:
  - the RO/TSOT diff being default-off, tested by bit-identity on one forward / backward in three configs;
  - the pre-apply sources equalling the CUR-B pins.

## 5. Base provenance (auxiliary record; NOT a pre-launch check)
- PINS_LRM pins the CUR-B command files but not the CUR-B run outputs that `check_lrm.curb_dir` / `table_lrm` read.
- After the smoke and while the 18 cells were running (23:2x KST), the 18 CUR-B text files (9 `args.txt` + 9 `log.csv`), at the exact
  paths LRM reads, were compared with `stageT2CT/manifests/T2_BASE_MANIFEST_CURT2.json` (sha 679cc2169d8f5fb4...):
  - 18/18 path and sha256 equal;
  - record: `out/BASE_TEXT_CHECK_20261204_during_cells.json`;
  - no checkpoint or cache was re-hashed.
- The same comparison is repeated before the table is read in the final report. A mismatch puts the comparison verdict on hold and is
  reported.
