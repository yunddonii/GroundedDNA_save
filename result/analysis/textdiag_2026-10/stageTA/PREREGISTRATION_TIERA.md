# Tier A stage 1 — CURRENT COCO object-pair retrieval baseline (written 2026-11-19 00:10 KST, before any query forward)

User order of 2026-11-18 23:50 KST (plan v8 "병행"; supervision directive_ordered_execution_20261118.txt). Design: stageV7/TIERA_DESIGN_20261113_r2.md
+ R2_AMEND1_20261113.md; supervision checklist_ordered_execution_20261118.txt Tier A items 1-5. Evaluation of frozen models only:
no training, no head fitting, labels never enter a model. No official / sealed / test split.

## Models and DB
- CURRENT COCO (T10W15, N44) seeds 42 / 43 / 44: /home/yschoi/GroundedDNA/result/261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s4{2,3,4}+...,
  final epoch checkpoint epoch_ckpt/e044 (the stop epoch; the same checkpoint the V8 scorers read; the run root has no
  model_state_dict.pth), apply_inference_epoch, deployment (caption-free) forward.
- DB = the 1,000 held-out training rows of the run's own val_split carve (same rows for every seed; checked by image-id sha).
  Codes: raw 15 nt from encode_split -> final BIOG (stageRA/slot_aware_projection.batch_global_first). Object slots 1 and 2 =
  bases 3-5 and 6-8 (codebook-major layout, global first).
- The 9,000 opt_train in-sample DB is not run in this first evaluation.

## Queries (fixed now; no selection by any score)
- All 3,160 unordered pairs of the 80 COCO categories (names alphabetical = label columns). No pair is chosen or dropped by results.
- Strata by co-occurrence count in the opt_train rows' labels: frequent >= 30, rare 1-4, zero 0 (r2); 5-29 reported as "mid"
  (outside the r2 strata, reported separately). Each also with / without "person".
- R_AND = number of held-out rows with both labels. R_AND = 0 -> unavailable: every metric None, counted per stratum, never a failure,
  never replaced.
- Single-object template "a photo of a/an {A}" (article by first letter), encoded by the cache's own CLIP ViT-B/16 text tower
  (get_text_features, max_length 64, padding max_length), placed in text column m, then the model's own training text path:
  per-slot whitening (column m) -> text_adapter[m] -> quantizer -> codon head m -> argmax = RAW query codon q_m(A), m = 1, 2.
  No paraphrase set, no probe (not required for the first evaluation).

## Score and readings
- D(A, B; x) = min{ d(q1(A), c1(x)) + d(q2(B), c2(x)), d(q1(B), c1(x)) + d(q2(A), c2(x)) }, base Hamming, lower = closer
  (stageV7/synth/tiera_scorer.evaluate_pair_query, 20/20 synthetic checks).
- Primary: tie-aware binary AND AP, P@10, P@50 (expected over orders inside ties). Auxiliary: graded nDCG@10/50, oracle P@k.
- Controls with the SAME AND relevance:
  - A-only / B-only: single-object query, score min(d(q1(A), c1), d(q2(A), c2)) (best object slot);
  - chance: all scores tied (expected AP of a random order);
  - CLIP reference: cosine of the pair template "a photo of a/an {A} and a/an {B}" with the cached CLIP image embedding (higher =
    closer, direction fixed); a continuous reference, not an upper bound.
- Top-50 expected composition (tie-aware): both / A-only / B-only / neither.
- Aggregation: per seed, mean over available queries per stratum; seeds reported separately and as mean / SD; bootstrap over queries
  (1,000 resamples, seed 0) for the per-seed 95 % interval. Not a test.

## Positive controls (fail-closed: a failed control stops the seed, no Tier A number is read)
- PC1 query path: on the first held-out batch's real captions, the explicit path equals the model's own training-mode text path
  (text codebook indices and argmax codons at slots 1-4; dropout off, EMA skipped, state and RNG restored).
- PC2 labels / ID: the held-out multi-hot labels equal the COCO instances_train2014 categories of the same image id (alphabetical
  columns; person = column 49 expected); the held-out image-id order (sha) is identical across seeds.
- PC3 codes: re-encoding the first batch reproduces its codes; every final code satisfies GC .40-.60 and max run 3.
- PC4 wiring: planted DB (rows with dog AND frisbee get exactly (q1(dog), q2(frisbee)), every other row a codon pair at distance >= 1
  in both placements) -> AP = 1.

## Scope of any claim
Unordered object-set retrieval from the final DNA through the text path, on validation rows used before for selection (not a new
confirmatory test). It does not show same element -> same codon, scene / action / role binding, or general compositionality.
Execution: read-only code snapshot /data/yschoi/tiera_snapshot_20261119 (861 files, sha list next to it), so CIR source work cannot
change it; seed 42 first as the one-cell check, then 43 / 44.

## Correction (2026-11-19 00:27 KST, append-only; supervision audit_CIR_launch_20261119.txt)
- The title time "00:10 KST" was an estimate written without `date`; it is wrong. Evidence:
  - this file's birth time (stat %w) is 2026-11-19 00:02:42;
  - the first launch attempt started at 00:02:55 (tmux tiera_s42) and stopped at an import error before any model load;
  - the only edit after creation (mtime 00:03:42) added the e044 checkpoint-path sentence, in the same command that launched attempt 3 (00:03:42 – 00:04:26);
  - attempt 3 was the first run that reached a query forward.
- So the readings, controls, strata and queries were fixed before any query forward. The checkpoint path was fixed after attempt 2 failed on a missing file, which involved no data reading.
- Attempt 1's status file says rc=0 although the job failed (its runner ended with echo); later runs exit with the child status.
- Readings note: "better single object AP" is per query max(A-only AP, B-only AP), chosen after seeing each query's AP. It is an oracle reference, not a deployable baseline. Pair minus oracle does not by itself show "no pair gain"; the pair is also compared with A-only and B-only separately.
