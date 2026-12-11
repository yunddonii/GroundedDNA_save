# Stage CS — caption similarity of Hamming top-k (COCO validation) — pre-registration

Written 2026-12-02 20:5x KST, BEFORE any caption embedding or score is computed. Nothing below changes after scores are seen;
a failed gate stops the run and is reported (no retry with changed rules).

Origin: direct user order 2026-12-02 ~20:45 KST, verbatim item 3: "5번 평가를 실제로 계산하자." Protocol = discussion memo v2
(docs/research_supervision_20261031/caption_similarity_eval_discussion_20261202.md, sha 76b26b58, §1), agreed with supervision
(audit_night5_design_results_20261202). Validation rows of the COCO setting1 TRAIN split only; no official query / DB row,
no sealed file, no model forward, no training.

## 1. Population and captions
- Queries = 1000 validation rows, gallery = 9000 opt_train rows, exactly as stored in the code files (q_paths / g_paths);
  disjoint, so no self-match. Gate G1: identical paths and order in every roster entry; cache image_ids[q_rows] = q_paths.
- Captions: COCO 2014 human captions (gdna_downloads/coco_captions_2014_20261125, PROVENANCE abf890e4), ALL captions of
  each image (loader stageSR/sr_data.coco_captions). Every caption present is used (no minimum, no truncation). Gate G2: every one of the 10,000 images has >= 1 caption; the count distribution is reported. (Amendment 1, see end.)

## 2. Evaluator (fixed)
- sentence-transformers/all-mpnet-base-v2, local HF snapshot e8c3b32edf5434bc2275fc9bab85f82640a19130 (model.safetensors
  sha256 78c0197b6159d926...), loaded with transformers 5.8.0 (sentence_transformers is not installed): token embeddings ->
  mean pooling over the attention mask -> L2 normalisation (the model card's usage), max length 384, fp32, GPU 0.
  Not used in any training of ours or of the baselines. It is "an evaluator not trained in our pipeline", not human
  semantic truth and not independent of pretraining.
- s(q, g) = mean cosine over ALL pairs of the captions of q and g = m_q . m_g, m = mean of the unit caption vectors.
  Gate G3: for 50 random (q, g) pairs, |m_q . m_g - explicit mean of pairwise cosines| <= 1e-5.

## 3. Codes and distance
- Ours: stored final BIOG 15-nt codes q_dna / g_dna (global-first projection, as in every SR / GF table).
- Baselines: stored E* sign bits q_bits / g_bits (30) -> pair packing (2*b0 + b1, 15 bases) -> the SAME global-first
  projection (stageRA/slot_aware_projection.gf_batch_project_to_valid). Gate G7: n_failed 0, compliance 1.0.
- Distance: nucleotide Hamming over the 15 positions. Caption scores are never used for ranking, tie-breaking or query
  selection.

## 4. Roster (fixed now, before any score)
| row | source |
|---|---|
| CURRENT s42 / s43 / s44 | stageSR/out/codes_attempt2_20261125/CURRENT_coco_s{seed}.npz |
| CPD s42 / s43 / s44 | stageTCX/score/out/codes/coco/e044/BASE_coco_s{seed}.npz (CPD base, e044). Gate G5: BASE s42 q_dna and g_dna equal codes_attempt2 CPD_coco_s42 bit for bit (11-24 CPD s42); if not, stop |
| text-OFF s42 / s43 / s44 (matched OFF) | stageSR/out/codes_attempt2_20261125/OFF_coco_s{seed}.npz |
| 9 baselines, seed 42, E* | stageSR/baseline/out_s42/extract14/{bihalf, cibhash, cimon, crovca, greedyhash, hhch, mls3rduh, oh, sdc_paper}_estar.npz |
| reference: caption oracle | rank the gallery by s itself (ceiling of THIS metric only) |
| reference: random | s_rand(q) = mean of s(q, .) over the 9000 gallery images (exact expectation of a random ranking) |
| reference: CLIP image kNN | cosine of the frozen CLIP ViT-B/16 global image feature (plain view, cache visual_global); a continuous comparison row, NOT a ceiling |

## 5. Metrics
- Tie-aware s@k: d_c = k-th smallest distance, N_< = #{d < d_c}; s@k = (1/k)[sum of s over d < d_c + (k - N_<) x mean of s
  over the d_c group]. Same formula for the CLIP row (float distance) and the oracle.
  Gate G4: equals the exact expectation over all tie orders (brute force) on 200 synthetic heavy-tie cases (<= 1e-9); a
  mutant that takes the first k in stable index order must FAIL G4 on the same cases.
- PRIMARY: mean over queries of s@10. Companion: mean of s@10 - s_rand.
- Secondary: s@50, s@100 (tie-aware); centroid version of s@10 (re-normalised means); oracle-normalised
  (s@10 - s_rand) / (s_orac@10 - s_rand) on the query means, NA if the denominator < .01.
- Not computed (memo v2 secondary list, left out to avoid multiplicity): NDCG, symmetric best-match, category masking,
  CxC evaluator check.
- Descriptive tie statistics (not metrics, no test): share of queries with >= 10 gallery images at d = 0, median size of the
  d = 0 group, median distance at rank 10, distinct gallery codes / 9000.

## 6. Statistics and reading rules (fixed now)
- Paired bootstrap over the 1000 queries, B = 2000, numpy default_rng(20261202), percentile 95 % interval, unadjusted,
  conditional on the fixed checkpoints (baseline seed variation not covered).
- Comparisons (primary s@10 only; differences of s@10 - s_rand are identical because s_rand does not depend on the model):
  CURRENT - OFF and CPD - OFF and CURRENT - CPD, each seed-matched (s42, s43, s44); CURRENT s42 - each baseline;
  CPD s42 - each baseline.
- Reading: "higher than matched OFF" only if the interval is > 0 in 3/3 seeds; "lower" only if < 0 in 3/3; else "mixed".
  Against a baseline: per-baseline interval at seed 42 only; no overall ranking claim. Reported apart from mAP@R, SR and
  FGR, never merged. Human-caption sentence similarity can be dominated by object names: this metric alone cannot show
  action / relation discrimination or slot independence.

## 7. Files
- stageCS/cs_embed.py -> out/caption_emb_mpnet.npz (per-image mean vectors + per-caption vectors, paths, sha in a sidecar)
- stageCS/cs_score.py -> out/CS_RESULTS_<date>.json / .md
- Run in tmux with a timeout; GPU 0 for the encoding only (all 6 GPUs idle at 20:47 KST).

## Amendment 1 (2026-12-02, before any embedding or score; supervision note relayed by groundeddna-08)
- G2 relaxed from '>= 5 captions' to '>= 1 caption, all present captions used, distribution reported'; an image with 0
  captions would be handled identically for every model and recorded (never a per-model query removal).
- Representation: ours are the stored final 15-nt codes, used as stored (no second projection); only the baselines'
  30-bit codes go through pack + GF once.
- Hand fixtures (boundary tie, all-tied, normalisation: m_q . m_g vs centroid) are added to G4; the brute-force check stays.
- The OFF rows' checkpoint paths and matched-recipe evidence are recorded from the attempt-2 extract manifest.
- Secondary rows (s@50, s@100, centroid, oracle-normalised) are optional descriptive rows, not added endpoints.
