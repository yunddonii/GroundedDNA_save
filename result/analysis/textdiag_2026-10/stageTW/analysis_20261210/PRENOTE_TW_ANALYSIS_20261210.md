# Stage TW follow-up analyses — prenote (written before any of these readings is computed)

Date: 2026-12-10 (KST), written 23:0x. User order (2026-12-10, verbatim):
"1. 사물 축이 왜 떨어졌는지 분석해줘 2. 왜 자꾸 Flicker는 해석성 평가에서 빠지는 거야? MIRFLICKER도 다운로드 받았잖아.
Flicker에서도 해석성 변화를 추적하고 브리핑해줘."

Scope: post-hoc, descriptive analyses of the finished stage TW (BU0 vs BU0TW; COCO / NUS / Flickr; seeds 42/43/44;
P = COCO e044 / Flickr e009, L = e059). Validation split only (query = val, gallery = opt_train). No training, no
official or sealed test, no test.txt / database.txt read, no source edit, no adoption, no change to any stored result.
Every reading below is labelled post hoc; a pattern is reported as "consistent with", never as a cause.
Already seen before this note (so not blind): the TW SR table (own-slot AP, E1/U1/precision per endpoint), and one
number from the s42 e044 score JSON (slot0/O AP up, interval above 0).

## Q1 — why the COCO object axis (slot 1, O) fell under BU0TW

Intent of TW: fewer slots per patch (sparser allocation). Observed: slot1/O own AP P −.0092 (○▼▼), L −.0065 (▲▼▼);
precision of slot-1 codon sharing down at both endpoints.

Readings (all per seed × endpoint, BU0 → BU0TW and paired Δ; never pooled):

- **R1 where the object information sits (stored score JSON, no recomputation).** B-layer AP for O and O-p on each slot
  0–4, with the stored paired-bootstrap interval; own − other (slot1 − mean of slots 2–4; slot1 − slot0); A-layer
  (whole DNA) O and O-p AP. Reading: if slot1 falls while slot0 / slot2 rise, the object reading moved between slots;
  if the A-layer O AP also falls, it was lost from the whole code.
- **R2 slot-1 codon partition (stored codes npz).** On the 9,000 gallery codes: number of distinct slot-1 codons, codon
  perplexity (exp of the codon entropy), largest codon share; object purity of a codon = P(two gallery images in the
  same slot-1 codon share an O label) = gallery-only precision; and the stored E1 (recall) / precision / lift of
  slot1/O. Reading: fewer / larger codons with lower purity = coarser, less object-pure partition; more codons with
  lower E1 = finer split.
- **R3 which queries lose (stored per-query AP).** Per-query Δ AP of slot1/O (BU0TW − BU0), mean and n per bin, for
  fixed bins: number of O categories in the query (1, 2, 3, ≥4); person present yes / no; largest-object area
  fraction from instances_train2014 (annotation area / image area; bins < .10, .10–.30, ≥ .30). Reading: a drop
  concentrated in multi-object or small-object queries is consistent with slot 1 reading fewer patches.
- **R4 where slot 1 routes (GPU forward, no training, no buffer update).** stageRA/router_probe.py (GDNA_SNAP = the
  worktree, unchanged since TW) with stageRA/coco_targets_v6c1f.npz on the 12 COCO checkpoints (2 arms × 3 seeds ×
  e044 / e059), modes D (deployment route = the codes scored in SR) and T (caption route = what training saw), all
  1,000 validation rows. Readings: per-slot mass ratio on the primary-object map (chance 1), slot1 − mean(slots 2–4)
  on that map, slot-2 mass ratio on the other-object map, per-slot effective patch fraction eff_frac, slot overlap
  (histogram intersection), slot-token cosine. Reading: lower slot-1 primary ratio = slot 1 left the object region;
  a similar or higher ratio with a lower eff_frac = slot 1 reads fewer object patches, not the wrong place.
  One-cell smoke first (BU0 s42 e044, D only); the twelve cells run only if the smoke exits rc 0 with finite readings.

## Q2 — Flickr interpretability with the confirmed label columns

Why it was not read before: (a) user decision 2026-10-09: main claims on COCO · NUS, Flickr "report only";
(b) SR contract 11-25: Flickr marked provisional because the label-column names had no source;
(c) 12-01: official MIRFLICKR-25K v0.80 annotations confirmed all 24 names and their order (0 mismatches on 23,000 rows;
stageFAX/official/OFFICIAL_COLS_CHECK_20261201.json), and the 11-30/12-01 closed definition moved the condition labels
to slot 2 — but sr_axes.PROVISIONAL and the old grouping were carried into stage BI / TW unchanged (oversight).

Re-scoring (CPU, stored TW Flickr codes only; scorer stageSR/sr_score.score_model imported unchanged):

- **Axes** from setting1 train.txt labels only (sr_data.train_split; sr_axes.build_axes is NOT called because it reads
  the official split files). Grouping of the closed definition (FLICKR_CONDITION_AXIS_DEFINITION_20261130.md §3):
  object = 13 labels (people, car, female, male, baby, animals, dog, bird, tree, flower, food, structures, transport)
  → own slot 1; condition = sky, clouds, sunset, night → own slot 2; scene = indoor, sea, lake, river, water → own
  slot 4; portrait, plant_life excluded (ambiguous). The provisional flag is off for this run. The graded nDCG uses the
  three groups (object, condition, scene). Selectivity rows (object|scene, scene|object) as the scorer computes them.
- **Positive control first.** The same wrapper with the old grouping (sr_data.GROUPS flickr, provisional flag and graded
  axes as stored) must reproduce the stored TW Flickr score JSON (stageTW/sr/out/score/F3/flickr/e00{9,59}) exactly:
  every A / B / pairs / equality / coverage value of both models and every bootstrap row. Any difference stops Q2 before
  the new grouping is scored.
- **Readings** per seed × endpoint (e009, e059), BU0TW vs BU0 with the scorer's paired bootstrap (1,000, seed 0):
  own-slot B-layer AP per axis and its chance AP; own − other (own slot minus the mean of the other three local slots);
  A-layer AP per axis; own-slot pair E1 (recall), precision, lift; graded nDCG@10/100/1000. Symbols per seed: ▲ / ▼
  interval above / below 0, ○ interval contains 0. Absolute BU0 readings are also reported (own AP vs chance, own −
  other > 0) so the axis itself can be judged, not only the change.
- Reading of the change follows the TW report: allocation sparsity was the intent; interpretability direction is
  descriptive. No verdict, no adoption.

Outputs: this folder (q1_*.json / .md, q2_*.json / .md, logs), then a MODI entry, the mirror, a supervision reply and
a Korean briefing.
