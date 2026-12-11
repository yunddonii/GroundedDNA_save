# Stage V8 round 3 — pre-registration (written 2026-11-18 14:52 KST, before any cell of this round)

User decisions of 2026-11-18 (verbatim): "1. 재현을 확인해보자. 2. BH-C". Section 1 is the RLA reproduction. Section 2 (BH-C) is written
before its own smoke, after its source change is tested; nothing of section 2 runs before that section exists.

## 1. RLA at seeds 43 and 44 (reproduction of the seed-42 pattern)

### 1.1 What runs
- Arm RLA unchanged: the caption-relation SupCon term on the clean pre-VQ tokens (PREREGISTRATION.md sections 11-15), per-dataset flags
  exactly as gen_step.ARMS["RLA"] (COCO / NUS lambda_rel 1.2, Flickr 0.8; the dataset's PCM table; stage prevq).
- Cells: seeds 43 and 44 x COCO (T10W15, N44), NUS (N9), Flickr (N9) = 6 cells. Each command = the frozen CURRENT command of that dataset
  and seed (stageV6/cmds_lam, cmds_v6f; they differ from the seed-42 commands only in --tag and --random_seed, checked by gen_seeds.py) + the RLA
  flags; every other token byte-identical.
- Same tree as RLA seed 42: PINS_RLA.txt verifies (model 7a4cde74, loss fb417ce3, train b5fff3ac, config 7053f8b3, caption_relation 6bbeb458,
  the three PCM tables). No source edit until the six cells end. Parser reference = the G1V9 run (identity verified in round 2).
- Before side: the existing CURRENT seed-43 / 44 runs and their stored readings (stageV7/out_v4/CURRENT, digest-pinned); the CURRENT usage
  reading (first 1,000 opt_train rows) at seeds 43 / 44 is read once now with the same u2_usage.py (out/CURRENT/usage/<group>_s4{3,4}.json).
- New launcher path (run_seeds.sh), so one real smoke first: Flickr seed 43, epochs 0-1, through run_seeds.sh, with its five scorers; checks
  as the RLA smoke (rc 0, args = CURRENT seed-43 args + G1V9 parser additions + RLA flags, finite epochs, relation loss and coverage > 0 on
  both epochs, the four relation log lines, scorer outputs parse). Cell guards from this smoke (formula of PREREGISTRATION.md section 5).
- Scorers, readers, the monotone count contract (check_step.check_file) and the decoding hash seed (PYTHONHASHSEED 0) unchanged.

### 1.2 Readings and the reproduction rule (fixed now)
Per dataset and seed s in {43, 44}: change = RLA seed s minus CURRENT seed s (paired, same seed).
Named readings, with their seed-42 direction taken from out/RLA/compare.json (not re-chosen):
  mAP@R; U/N final DNA; P(collision | no shared label) (ratio); E1, U1 and decoding AP on each of the four axes.
A reading reproduces at seed s when its change has the same sign as at seed 42 (a zero change matches neither sign).
Reported per reading and dataset: how many of seeds 43 / 44 agree (0, 1, 2), the three-seed paired mean, min and max.

Headline statements of the seed-42 report, judged the same way (each: both seeds = reproduced, one = partly, none = not reproduced):
  H1  mAP@R rises on NUS and on Flickr, and falls on COCO (three dataset signs).
  H2  P(collision | no shared label) falls on NUS and on Flickr (ratio < 1); the seed-42 size (x.16 / x.22) is reported beside it.
  H3  item (a) of the reference screen holds on NUS and on Flickr (E1 up by at least Delta_gain on >= 3 of 4 axes).
  H4  item (c) (decoding) fails on all three datasets.
  H5  item (d) (harm) fails on all three datasets.
The reference screen (PREREGISTRATION_U2 sections 3-4, unchanged; Delta_gain from the CURRENT 42-44 spread) is also applied per seed,
each seed against CURRENT of the same seed, and its state is reported per seed.

### 1.3 What this decides and what it does not
- It answers whether the seed-42 pattern of RLA (NUS / Flickr retrieval up and unrelated collisions down; decoding and harm failing; COCO
  retrieval down) holds at two more seeds. n = 3 seeds: a reproduction count, not a significance test.
- It does not adopt RLA: the seed-42 screen FAIL stands, and adoption or any follow-up change stays the user's decision.
- Fail-closed: a missing, malformed or non-finite input, a collision file breaking the monotone contract, or a cell check failure gives
  INCOMPLETE (no reading interpreted; not a scientific FAIL). One pass, no relaunch.

### 1.4 Order
gen_seeds.py RLA -> controls (compare_seeds.py --control) -> PINS_R3_RLA.txt -> run_seeds.sh smoke RLA <gpu> -> run_seeds.sh cells RLA
"<6 gpus>" (6 cells at once, then 30 scorer outputs + 6 CURRENT usage readings, then compare_seeds.py RLA) -> MODI entry -> report.
