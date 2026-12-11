# stagePCR — fixed-recipe PCT replication, seeds 43 and 44

Fixed 2026-11-05 before any new result, under decision_pct_completed_repeat_20261105 (sha256 57aacf8e...). Selection-informed replication after a failed seed-42 screen. Not a retroactive pass, not adoption, no official test. CURRENT stays the comparator. The seed-42 verdict stays FAIL on all three datasets, whatever the mean shows.

## What runs
Exactly 6 training cells (one pass, no retry, no resume):
- td1_coco_V6c1fK64apG0PSLT10W15PCT0_N44_s{43,44}: parent td1_coco_V6c1fK64apG0PSLT10W15_N44_s{43,44}, final e044
- td1_nus_V6fK64apG0PSPCT0_N9_s{43,44}: parent td1_nus_V6fK64apG0PS_N9_s{43,44}, final e009
- td1_flickr_V6fK64apG0PSPCT0_N9_s{43,44}: parent td1_flickr_V6fK64apG0PS_N9_s{43,44}, final e009

Objective files are read, not copied: stagePCT/pct_core.py, stagePCT/overlay/{train_siglip2,loss_siglip2}.py, stagePCM/pcm_core.py and the stagePCM relation files, all under the digests in PINS.txt. Only the training seed, the tag and output routes change. Each command is the seed's own parent command with only --tag replaced (checked token by token). Validation split seed 42 and rows stay fixed. If a relation bind assertion fails, the cell fails and is reported; the relation is not rebuilt. gamma is measured in each run on its own first actual train batch, saved before its first update, with all existing refusals. The passed PCT smoke is reused; no new GPU smoke.

## Scoring budget (30 calls, 12 decoders at most)
24 candidate calls (6 cells x mideval, hash-0 decoder, near, collision) and 6 CURRENT hash-0 decoder calls for seeds 43 and 44, whose hash-0 outputs do not exist. All other CURRENT endpoints exist; refs.json names each (dataset, seed) with paths, digests and result_dir. Seed-42 PCT and CURRENT evidence is reused as pinned; no seed-42 rerun. Only admitted validation checkpoints are loaded.

## Aggregation (summarize_pcr.py)
Nine candidate / parent pairs, each axis, per-seed screen and advance. Paired 3-seed mean and sample SD (ddof 1). mAP, U/N, S4, AP: mean of paired seed deltas. Own lift and near at d = 1: mean of per-seed (PCT / CURRENT - 1) per axis, never a ratio of means or pooled counts. DNA strings and dictionaries are never pooled across seeds. Thresholds unchanged, applied to those means: mAP >= -.008; U/N >= -.05; S4 >= 0; every axis own and near rel >= -.05; every axis codon AP >= -.005; every candidate artifact validity 1 and length 15 (not averaged). CURRENT validity reported as unknown. Advance additionally: mean U/N delta >= +.010 and mean paired total-pair delta < 0. P(collision given no shared label) reported raw, per seed and mean, separately. U/N or total-pair gains do not establish fewer unrelated collisions when that rate rises. Absolute sharing (P(share given d = 0, 1)) and coverage are shown. Seeds 43 and 44 are shown separately as an exploratory replication check, not independent official evidence.

Missing, mismatched or undefined -> INCOMPLETE, never substituted, zero-filled or omitted: seed, result_dir, digest of a CURRENT endpoint, rows / captions / split / policy, hash-0 line, undefined ratio, cell exit status.

A 3-seed mean pass is not all-seed success and not adoption. Three selected seeds support descriptive stability only. No threshold, axis omission, per-dataset loss mixture or user trade-off is inferred after results. COCO retrieval and weak-axis losses stay visible.

## Resources
New /data route /data/yschoi/gdna_fixedh_route/pcr; no deletion, no move. Own footprint alert 2800 / pause 3200 MiB; /home launch >= 4120, pause <= 4100 MiB; /data free >= 5000 MiB; at 3 h pause only these jobs and report. 6 idle GPUs by UUID; latest start 2026-11-06 12:30 KST. Nothing follows automatically; next is a selection and contribution review.

## Checks before launch
check_pcr_datafree.py: seed propagation, unchanged recipe, unique paths, per-seed binding, wrong-seed and changed-digest refusals, cell checks replayed on the real seed-42 cells, the rendering path replayed, aggregation on synthetic records. check_pcr_launcher.py: a copy of the real `all` path with a recording interpreter and a temporary output tree, plus mutants and injected faults.
