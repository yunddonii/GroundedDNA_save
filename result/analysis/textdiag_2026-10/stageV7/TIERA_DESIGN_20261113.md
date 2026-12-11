# Tier A — compositional text-query evaluation (design only, 2026-11-13)

Requested by the user (2026-11-12: build a compositional text-query set with an LLM and measure retrieval of images that contain ALL named
elements) and by the supervision audits (audit_v7_g0 section 4, audit_v7_u2_design task 3). Not authorised to run; every model forward
below needs its own approval.

## 1. Question
Given a query naming 2–3 things ("a photo with a person and a car"), does ranking images by their final 15-nt DNA alone put images that
contain all named things first? This tests the compositional use of the code that label-sharing mAP@R does not.

## 2. Data and split (COCO first; NUS / Flickr later only for their object labels)
- Ground truth: the human COCO category labels of setting1 (80 categories). Relevance of a DB image = it carries every query label (AND);
  graded relevance = number of query labels it carries. No caption, VLM or model output enters the ground truth.
- Primary DB: the 1,000 held-out training rows (train_all − opt_train; their captions were never trained on). Secondary DB: the 9,000
  opt_train rows, reported separately and labelled in-sample. No official query / DB split is used.

## 3. Queries (fixed before any score)
- Label sets: all pairs (and triples) of categories with ≥ 30 co-occurring images in opt_train labels, plus the same count of pairs drawn at
  random among categories with ≥ 30 images each but < 5 co-occurrences (rare combinations). Selection uses opt_train label counts only.
- Text: one template per arity ("a photo of a {A} and a {B}") and, separately, one paraphrase per label set written once by an LLM from the
  label names only (fixed prompt, no image, no score; file sha recorded). Template results are primary; paraphrases are a robustness row.
- Slot placement: our code has role slots (primary object = slot 1, other object = slot 2). A query is encoded under every assignment of
  its named things to slots 1–2 (both orders for a pair), and a DB image's score is its best assignment. Slots 3–4 (action, scene) are
  wildcards in Tier A; slot 0 (global) is not used. Triples use the two placements of the 3 labels that put two of them in slots 1–2 and
  require the third through the max over assignments; this structural limit (4 role slots) is reported.

## 4. Query → code and scoring (final DNA only)
- Primary: text path of the trained model (caption-style phrase → CLIP text → per-slot text adapter → the same codebook → codon head →
  global-first projection rules applied to the query's slot codons where defined). Score = Hamming distance between the query codons and the
  DB image's final BIOG codons on the used slots. DB side uses only the stored final DNA.
- Ties: Hamming over ≤ 6 nt has few distinct values; metrics are tie-aware (expected value over random order within a tie), and the
  DB-order tie-break is also reported.
- Reference rows (not hashing): CLIP text–image cosine on the raw embeddings (continuous upper reference) and the label base rate (chance).
- Baselines without a text path (text-OFF model, the nine 30-bit baselines): a small query head (frozen CLIP text features → per-slot code
  prediction) fitted on opt_train images only, with each method's own frozen DB codes; the same head design and budget for every method.
  Our model is also scored with this head, so "our text path" and "the shared head" are both reported.

## 5. Readings
- P@10, P@50, AP over the DB (tie-aware), nDCG@50 with graded relevance.
- Composition breakdown of the top 50: share with all / some / none of the query labels; the "some" share is the direct failure mode.
- Per label set; summaries by arity, by frequent vs rare combinations, and by whether a person is named (COCO relevance is dominated by
  person).
- Uncertainty: bootstrap over label sets (queries) and over DB images; 3 training seeds reported separately, not pooled as replicates.

## 6. Known limits stated in advance
- COCO labels are objects only: action and scene parts of the code are not evaluated in Tier A (Tier B, with VLM-judged elements and a
  human-checked sample, is a separate later design).
- Slot roles make unordered queries need the max over assignments; images where the named things are not the two most prominent objects
  are structurally hard for a 4-slot code.
- Our model was trained with captions; baselines were not. The shared query head equalises the query side only.

## 7. Budget and approvals (estimates)
- No forward: label-set selection, query text generation (LLM, once), ground-truth tables.
- Needs approval: encoding queries through each model's text path (seconds); DB codes for the 1,000 + 9,000 COCO rows for CURRENT and
  OFF (existing scorers, minutes per run on GPU) and for the nine baselines (their encoders on the training rows; not available today);
  fitting the shared query heads (minutes each, CPU / GPU).
- Order: (1) selection + text files + ground truth + scorer with a synthetic positive control (a planted code must rank its own images
  first); (2) CURRENT 3 seeds and OFF; (3) baselines. Each with its own pre-registration.
