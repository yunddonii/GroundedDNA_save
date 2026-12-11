# NDB matched run package (54 cells) — for review before launch (2026-12-02 night)

Order: user item 3 (verbatim in experiment_reply 21:2x): after review, retrain the baselines so they emit 15-nt DNA from training with the
minimal change, and compare. Spec NDB_SPEC.md d7d21972 (+ §6 sign-off), implementation /home/yschoi/gdna_ndb_dev (NDB_IMPL_REPORT.md; 31 CPU
tests, 11/11 paired mutants, binary path identical to _orig), supervision review groundeddna-af / -6b / -0c.

## 1. Smoke (done, 2026-12-02 22:37:14-22:38:49, GPU 3, tmux ndb_smoke_20261202 rc 0, 95 s)
GreedyHash Flickr, binary + quaternary, 10 epochs: both cells rc 0; no Traceback; epoch_004 / 009 checkpoints; eval JSON tags (binary base_2bit,
no code_alphabet in config; quaternary base_4ary, code_alphabet quaternary); best_epoch 9 for both; codes q_bases [500,15] / g_bases [4500,15] int8
0..3; GF outputs valid on 100 % of rows (is_valid_batch GC .40-.60, run 3), mean edits .16-.17 nt. Smoke mAP values (10 epochs) are not read.

## 2. Cells
9 methods (BiHalf, CIBHash, CIMON, CroVCA, GreedyHash, HHCH, MLS3RDUH, OH, SDC-paper) x COCO / NUS / Flickr x {binary-rerun, quaternary},
seed 42, author horizon ("-"), E* every 5 epochs by RAW 15-base mAP@R on the validation split (both arms), substitute caches (both arms,
labelled main-ineligible: the driver's decode-failure audit cannot be satisfied by these caches), today's copied driver (not the D6 runner pin).
Six lanes as in NDB_IMPL_REPORT.md §6 (lanes 0 / 2 / 4 binary, 1 / 3 / 5 quaternary, balanced by measured stage-1 time), one GPU each, each lane
inside my local tmux runner with an outer timeout of 4 h; ~464 GPU-min, ~77 min wall on 6 idle GPUs (start-up / extraction share estimated).
Disk: unpruned peak ~24.5 GB vs 69 GB free; all checkpoints kept until scoring.
Per-cell gate = the smoke criteria. A failed cell is NOT retried; it is reported with its log and its pair is listed as missing in every table.

## 3. Scoring (validation only; no official test), fixed before any full-run number
Population: validation queries vs opt_train gallery (COCO 1000 / 9000, NUS 1050 / 9450, Flickr 500 / 4500), identical order to the SR roster
(checked in C11). Per cell:
- RAW mAP@R (selection value) and GF mAP@R (after the one global-first projection; tie-aware AP@R, R 5000 as the existing P0 metric);
- tie statistics on the final GF code (P(d10 = 0), distinct-code rate, P(>= 1 shared label | d = 0)) — descriptive;
- projection edit rate (mean edits per code);
- COCO only: Stage CS s@10 (same evaluator, embeddings 4a0f1353, same tie rule) and per-axis SR A-layer AP (O / A / L, flat-code reading: the
  whole 15-nt code ranks; no slot interpretation for baselines).
Comparisons (seed 42 exploratory; paired query bootstrap B 2000, unadjusted): quaternary - binary-rerun per method and dataset (GF mAP@R per-query
AP and COCO s@10); binary-rerun vs the stored E* codes (cache / code-version drift, descriptive); each arm vs CURRENT s42 and CPD s42 (descriptive
only, no ranking claim). Reading per method: "quaternary higher / lower / mixed" by the interval; all nine reported, adaptations labelled
(analogue: HHCH, MLS3RDUH, GreedyHash, OH, CIBHash; adaptation: CIMON kappa 3/2 with neutral -1/2, BiHalf rotated quotas, SDC calibration in 45
dims, CroVCA MCR b = 45). No adoption, no claim about CURRENT's generation path.

## 4. Launch
When GPUs 0-5 are idle (the caption pilot AX7 currently holds GPUs 1-2): six tmux lanes ndb_l0..l5 via the local runner; then a scorer
(stageNDB/ndb_score.py, written before reading any full-run number) -> NDB_RESULTS.md / .json -> MODI -> user report.
