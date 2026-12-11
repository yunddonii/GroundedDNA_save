# Stage TW follow-up: why COCO slot 1 lost object AP, and Flickr read with the confirmed columns (2026-12-10)

Written 2026-12-10 23:0x KST. User order (verbatim): "1. 사물 축이 왜 떨어졌는지 분석해줘 2. 왜 자꾸 Flicker는 해석성 평가에서
빠지는 거야? MIRFLICKER도 다운로드 받았잖아. Flicker에서도 해석성 변화를 추적하고 브리핑해줘."
Prenote (fixed before these readings): PRENOTE_TW_ANALYSIS_20261210.md (9edd1448). Post hoc and descriptive throughout; validation
split only (query val, gallery opt_train); no training, no official / sealed test, no test.txt / database.txt read, no source edit,
no adoption. A pattern is "consistent with", never a cause. Seeds and endpoints are never pooled (P = COCO e044 / Flickr e009,
L = e059). ▲ / ▼ / ○ = paired-bootstrap interval (1,000, uncorrected) above / below / containing 0.

Runs (all rc 0): q1_coco_tables.py (CPU, 23:02, 20 s); router_probe smoke BU0 s42 e044 D (GPU 0, 21 s; mean slots per patch 3.020 =
the TW probe value); q1_router_runs.sh 12 cells × routes D,T (GPUs 0-5, 23:03-23:04, 67 s, 12/12 rc 0); q2_flickr_rescore.py (CPU,
23:01:38-23:04:31, 173 s). Outputs: out_q1/ (q1_coco_tables.json f6c173f7, Q1_ROUTER_TABLE_20261210.md ad382eb0),
out_q1_router/ (smoke + cells), out_q2/ (q2_flickr_rescore.json a0b13f39, Q2_FLICKR_TABLE_20261210.md aa7703a0, per-query npz).

## Q1 — COCO object axis (slot 1)

Intent of TW (pre-registered): fewer slots per patch. Met (mean slots per patch on route D 2.94-3.02 → 2.14-2.17, 6/6).
The question: why did slot1/O own AP fall (P −.0092 ○▼▼, L −.0065 ▲▼▼)?

**R1 — where the object reading sits (stored score JSON).**
- Object without person (O-p), slot 1: down 6/6, every interval below 0 (P −.0186 / −.0114 / −.0098; L −.0101 / −.0198 / −.0155).
  With person (O) the pattern is ○▼▼ / ▲▼▼: s42 rises, s43 / s44 fall.
- Global slot 0, O-p: up 6/6, every interval above 0 (P +.030 / +.020 / +.027; L +.021 / +.016 / +.017). O on slot 0: ▲○▲ at
  both endpoints. Slot-0 codon-sharing precision on O rose 6/6 (e.g. .62 → .74).
- Slot-1 advantage over slot 0 on O-p shrank 6/6 (P .049 / .071 / .014 → .001 / .040 / −.022; L .039 / .062 / .023 →
  .009 / .027 / −.009); over the mean of slots 2-4 it shrank 6/6.
- Whole DNA (A layer) O-p AP: P ▲▲○, L ▲▲▼. The object reading of the whole code rose in 4/6; seed 44 is the exception.
- Reading: the object category reading moved from slot 1 toward the global slot 0. In 4/6 the whole code did not lose it.

**R2 — slot partition of the 9,000 gallery codes.**
- Slot 1 still uses 51-54 codons (unchanged); codon perplexity ±2.
- Object purity of a slot-1 codon (two gallery images in the same codon share an O label): down in 4/6 (.846 → .796, .819 → .776,
  .828 → .804, .822 → .759), up in 2/6 (.798 → .809 at P s42, .784 → .787 at L s44).
- Slot 0 purity up 6/6 (.643 → .749, .607 → .655, .655 → .715, .650 → .745, .618 → .673, .661 → .752).
- Reading: slot 1 is not coarser. Its codons group images less by category; the global slot groups them more by category.

**R3 — which validation queries lose slot1/O AP (per-query Δ).**
- Queries with ONE COCO category lose more than the average in 6/6 (P −.007 vs +.009, −.054 vs −.015, −.041 vs −.021; L +.019 vs
  +.024, −.049 vs −.018, −.042 vs −.025). n = 222 of 1,000.
- No consistent pattern by person present / absent or by largest-object area (< .10, .10-.30, ≥ .30).

**R4 — where slot 1 routes (router_probe, deployment route D = the route of the scored codes).**
- Slot-1 effective patch fraction down 6/6 (.66 / .62 / .62 → .49 / .49 / .47 at P; same at L).
- Slot-1 mass ratio on the primary-object map UP 6/6 (P 1.79 / 1.89 / 1.88 → 2.02 / 1.92 / 2.03; L 1.74 / 1.85 / 1.86 →
  2.01 / 1.89 / 2.01; chance 1; 821 rows), and its margin over slots 2-4 up 6/6.
- Slot overlap (histogram intersection) down 6/6 (.55 → .32); slot-token cosine down 6/6 (.79 → .71).
- Caption route T: slot-1 primary ratio ++− at both endpoints; overlap down 6/6.
- Reading: slot 1 did not leave the object. It reads fewer patches, more of them on the primary object.

**Synthesis (consistent with; no cause tested).** Under the narrower window slot 1 pools a smaller, more object-centred patch set,
and the slots overlap less. Yet the slot-1 codon groups images less by object category (4/6), its O-p AP falls (6/6), and the global
slot takes over category grouping (6/6). The loss is largest on single-object images. Two hypotheses fit and neither was tested:
(a) a token pooled from fewer patches carries more instance / part appearance than category, so same-category images split across
codons; (b) the category-level role moved to the global slot during training. A training-free what-if could separate the deployment
part from the training part: score the BU0TW checkpoints with the BU0 window at deployment only. Not run; it needs a new decision.

## Q2 — Flickr with the confirmed label columns

**Why Flickr was not read.**
1. User decision 2026-10-09: main claims on COCO · NUS; Flickr "report only".
2. SR contract 11-25: Flickr marked provisional, because the 24 label-column names had no source.
3. 12-01: the official MIRFLICKR-25K v0.80 annotations confirmed all 24 names and their order (0 mismatches on 23,000 rows), and the
   closed definition (11-30 / 12-01) moved the condition labels (sky, clouds, sunset, night) to slot 2. But the provisional flag in
   stageSR/sr_axes.py and the old grouping in stageSR/sr_data.py (condition labels inside "scene", read on slot 4) stayed. Stage BI
   and TW inherited both and wrote "reported, not read". This was my oversight.

**Re-scoring.** Stored TW Flickr codes, scorer sr_score.score_model unchanged, axes from train.txt only. Positive control: the old
grouping reproduced all 6 stored TW Flickr score files exactly (models and bootstrap). Negative control: the new grouping changed the
output in 6/6. New grouping: object (13) → slot 1, condition (4) → slot 2, scene (indoor, sea, lake, river, water) → slot 4;
portrait, plant_life excluded. Queries observed: object 432, condition 206, scene 225 of 500.

**BU0 itself (is each axis read by its slot?).**
- Own-slot AP above chance and above the mean of the other three local slots: object 6/6 (+.030 to +.063), condition 6/6
  (+.033 to +.057), scene 6/6 (+.016 to +.090). With the old grouping, scene own − other was ≤ 0 in 3/6.
- Caveats: scene is read about as well by slot 2 as by slot 4 (P .801 vs .795; L .771 vs .758, 3-seed means). Condition labels are
  common, so its chance AP is high (.776; own AP .85-.88).

**Change under TW (BU0 → BU0TW).**

| axis (own slot) | Δ own AP P | signs | Δ own AP L | signs | pair readings |
|---|---|---|---|---|---|
| object (slot 1) | +.0099 | ▲○▲ | +.0190 | ▲▲○ | precision up 6/6, U1 down 6/6, E1 mixed |
| condition (slot 2) | −.0015 | ▲○▼ | −.0051 | ○▼○ | E1 up 3/3 at L, mixed at P; precision mixed |
| scene (slot 4) | +.0015 | ○▲▼ | −.0068 | ○○▼ | precision down 6/6, U1 up 6/6 |

Whole-DNA graded nDCG (object / condition / scene): 17 of 18 cells ○ (one ▼: P k 1000 s44).

Reading: on Flickr the object axis improved under TW, opposite to COCO; condition did not change consistently; scene codon sharing
became less selective. Allocation sparsity was the intent; these interpretability changes are descriptive, with no verdict and no
adoption.

## Not done / limits
- No cause was tested for Q1; the deployment-window what-if above is proposed, not run.
- The Flickr condition labels cover only part of the slot-2 definition (no-sky light states cannot be judged; .695 of the trained
  captions name light or time only).
- sr_axes.PROVISIONAL and sr_data.GROUPS were not edited (pinned files); the new grouping lives in q2_flickr_rescore.py only.
