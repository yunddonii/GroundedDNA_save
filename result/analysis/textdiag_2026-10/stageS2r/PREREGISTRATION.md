# Stage S2-0 pre-registration — scene slot pre-test (S2 re-review, 2026-10-09)

Written 2026-10-09 (KST) before any S2-0 cell. Branch `text-diag-2026-09`, worktree `/home/yschoi/gdna_textdiag`.
Records: `result/analysis/textdiag_2026-10/stageS2r/` (worktree) and the main-tree bundle
`/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2r0_scene_slot_20261009/`; run directories in
`/home/yschoi/GroundedDNA/result/`. Descriptive, n = 3 seeds; no significance test is claimed.

## User decisions (2026-10-09)
- No separate colour/material axis: colour and material appear only as modifiers inside the other axes ("black balloon").
- Time-of-day and weather words are allowed inside the scene phrase (night, sunset are retrieval labels).
- Run this pre-test now, in parallel with S1 (each GPU takes two experiments).
- Still open: the final four-axis set and how the secondary-object field is filled when no second object exists.

## Evidence behind the pre-test (S2 re-review, no training; `stageS2r/*.json`)
- Retrieval labels contain no colour/material word; scene words are 7/24 (Flickr25K), 11/21 (NUS-WIDE), 0/80 (MS-COCO).
- The existing object captions already carry colour words in 50–62 % of rows; the colour caption overlaps the primary
  object caption more than the scene caption does (whitened .12–.20 vs .02–.09).
- 2026-08-10 (PROJECT_LOG): going from 6 to 5 slots removed the scene slot; retrieval fell on Flickr (−.0139) and
  NUS-WIDE (−.0025) and rose on MS-COCO (+.0081), on an older recipe.
- The partial-whitening matrices in use were fitted on all five local fields including the scene field, so this
  pre-test changes one thing only.

## Change (base + one delta)
- **Base S1b** = the B1 (H2) recipe on the S1 compact cache with `--routing_key_source packed_residual` (Stage S1
  cells, already run): slots 1–4 = primary object, secondary object, activity/relation, colour/texture.
- **Arm S20** = S1b with the slot-4 caption field replaced by the EXISTING `C_scene_type` captions (V4 for Flickr25K and
  NUS-WIDE, V5b for MS-COCO, already stored as the sixth text field of every cache). Implemented as a cache variant
  `<S1 cache>_scene4` whose `text_part` columns 4 and 5 are swapped (the fifth local field, now colour, is dropped by
  `GDNA_NUM_SEMANTIC_PARTS=5`); the visual files are hard links to the S1 cache (same bytes, no copy, not symlinks).
  Model code, whitening, flags and every other file are unchanged (the S1 source digests apply).

## Cells (9)
Flickr25K and NUS-WIDE at N = 4, MS-COCO at N = 39, seeds 42/43/44; tags `td1_<flickr|nus|coco>_S20_N<len>_s<seed>`;
`stageL/run_queue_main.sh`, per-cell timeout 2,400 s (Flickr/NUS) and 7,200 s (COCO); at most two experiments per GPU.
First a one-cell smoke (Flickr seed 42). The N+5 stability check is left to the full S2.

## Scoring
A3 v2 deployed forward, exactly as for S1, through `stageS2r/a3_v2_scene.py`: the unchanged `a3_v2` module with its
axis tables set to slot 4 = `C_scene_type` (noun rule, as for the object axes). Both arms (S20 and the S1b cells at the
same length) are scored with it, on the same rows and captions as S1 (Flickr 2,000 rows; NUS/COCO all validation
rows); the text reference stores slot 4 = scene (`SLOT_MAP.json`). Positive control before use: on an S1b run the
wrapper reproduces a3_v2's slot 1–3 R values exactly.

## Endpoints
- **P-RET (per dataset):** mean validation mAP@R(S20) − mean(S1b) ≥ −.008 pass; −.008 to −.03 user decision; < −.03
  stop. Expected signs, stated now: Flickr and NUS-WIDE ≥ 0 (scene words are labels); MS-COCO may be ≤ 0.
- **P-SCENE (per dataset):** deployed codon R(scene) of slot 4, S20 − S1b > 0 on 3/3 paired seeds; codeword level reported.
- **Object axes:** S_obj (codon R averaged over primary and secondary object) S20 − S1b, reported; expected ≈ 0.
- **P-HEALTH:** dead codewords ≤ max(.30, S1b + .05) and unique codes ≥ S1b − .08 on every seed.

## Verdict
The axis swap is supported for the full S2 when P-RET passes on Flickr25K and NUS-WIDE and P-SCENE holds on at least
two of the three datasets; MS-COCO retrieval is reported separately. Every outcome is reported. Limits: the existing
scene captions carry lighting or time words in 52–66 % of rows (the full S2 prompt removes mood and lighting quality);
one training length only.
