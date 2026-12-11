# T2CT SR flickr e004 — CURT2 vs CURB, seeds 42 / 43 / 44

early endpoint (descriptive). CURT2 − CURB. ▲ / ○ / ▼ from the exact ends of the scorer's paired query bootstrap interval (1000 resamples, seed 0), UNCORRECTED and exploratory. 3-seed labels are descriptive, not seed-level joint significance. Flickr axes are PROVISIONAL (reported only). The verdict is t2_verdict.py.

## A layer — whole-code AP

| axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| object | 0.6803 / 0.6742 / +0.0062 [-0.0005, +0.0125] ○ (n=432) | 0.6924 / 0.6915 / +0.0009 [-0.0065, +0.0082] ○ (n=432) | 0.6609 / 0.6660 / -0.0051 [-0.0120, +0.0019] ○ (n=432) | mixed |
| scene | 0.7500 / 0.7199 / +0.0301 [+0.0206, +0.0392] ▲ (n=359) | 0.7394 / 0.7252 / +0.0142 [+0.0054, +0.0237] ▲ (n=359) | 0.7292 / 0.7328 / -0.0036 [-0.0115, +0.0042] ○ (n=359) | mixed |

## B layer — own-slot AP

| slot / axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | 0.5982 / 0.6188 / -0.0207 [-0.0310, -0.0111] ▼ (n=432) | 0.6492 / 0.6244 / +0.0248 [+0.0148, +0.0357] ▲ (n=432) | 0.6259 / 0.6342 / -0.0083 [-0.0182, +0.0015] ○ (n=432) | mixed |
| slot4/scene | 0.6776 / 0.6598 / +0.0179 [+0.0036, +0.0312] ▲ (n=359) | 0.6219 / 0.6146 / +0.0073 [-0.0038, +0.0180] ○ (n=359) | 0.6065 / 0.6197 / -0.0132 [-0.0276, +0.0003] ○ (n=359) | mixed |

## B layer — own − other advantage (own slot AP − mean of the other three local slots, per query; paired bootstrap)

| slot / axis | s42 CURT2 / CURB / Δ [lo, hi] (n) | s43 | s44 | 3-seed |
|---|---|---|---|---|
| slot1/object | -0.0068 / 0.0250 / -0.0318 [-0.0436, -0.0206] ▼ (n=432) | 0.0617 / 0.0184 / +0.0433 [+0.0321, +0.0555] ▲ (n=432) | 0.0551 / 0.0500 / +0.0052 [-0.0052, +0.0169] ○ (n=432) | mixed |
| slot4/scene | 0.0255 / 0.0233 / +0.0023 [-0.0147, +0.0187] ○ (n=359) | -0.0301 / -0.0324 / +0.0023 [-0.0106, +0.0149] ○ (n=359) | -0.0377 / -0.0293 / -0.0084 [-0.0241, +0.0071] ○ (n=359) | mixed |

## Own-slot pair metrics — POINT values from validated integer counts (no interval)

A higher U1 is not an improvement. Read E1 / precision / lift and U1 separately.

| slot / axis | metric | s42 CURT2 / CURB (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | E1 | 0.0545 / 0.0667 (-0.0122) | 0.0860 / 0.0714 (+0.0145) | 0.0710 / 0.0717 (-0.0007) | −+− | mixed |
| slot1/object | U1 | 0.0117 / 0.0134 (-0.0016) | 0.0142 / 0.0136 (+0.0007) | 0.0158 / 0.0201 (-0.0043) | −+− | mixed |
| slot1/object | precision | 0.8131 / 0.8237 (-0.0106) | 0.8498 / 0.8315 (+0.0183) | 0.8081 / 0.7699 (+0.0382) | −++ | mixed |
| slot1/object | lift | 1.6814 / 1.7033 (-0.0219) | 1.7573 / 1.7194 (+0.0379) | 1.6710 / 1.5920 (+0.0791) | −++ | mixed |
| slot1/object | supports | s42 CURT2 S/E/J 817295/54795/1689984, CURB 817295/66173/1689984 | s43 CURT2 S/E/J 817295/82665/1689984, CURB 817295/70193/1689984 | s44 CURT2 S/E/J 817295/71805/1689984, CURB 817295/76076/1689984 | | |
| slot4/scene | E1 | 0.0783 / 0.0881 (-0.0098) | 0.0693 / 0.0693 (-0.0001) | 0.0871 / 0.0766 (+0.0104) | −−+ | mixed |
| slot4/scene | U1 | 0.0103 / 0.0143 (-0.0040) | 0.0178 / 0.0114 (+0.0063) | 0.0379 / 0.0190 (+0.0189) | −++ | mixed |
| slot4/scene | precision | 0.8704 / 0.8447 (+0.0257) | 0.7753 / 0.8432 (-0.0679) | 0.6699 / 0.7806 (-0.1107) | +−− | mixed |
| slot4/scene | lift | 1.8548 / 1.8000 (+0.0548) | 1.6522 / 1.7968 (-0.1447) | 1.4277 / 1.6635 (-0.2359) | +−− | mixed |
| slot4/scene | supports | s42 CURT2 S/E/J 534200/48045/1138389, CURB 534200/55731/1138389 | s43 CURT2 S/E/J 534200/47728/1138389, CURB 534200/43926/1138389 | s44 CURT2 S/E/J 534200/69419/1138389, CURB 534200/52442/1138389 | | |

## Own-slot NEAR pair metrics (own-slot 3-nt Hamming <= 1) — POINT values from t2_near.py counts (no interval)

| slot / axis | metric | s42 T2 / base (Δ) | s43 | s44 | signs | 3-seed |
|---|---|---|---|---|---|---|
| slot1/object | near E1 | 0.2410 / 0.2658 (-0.0249) | 0.3330 / 0.2646 (+0.0684) | 0.2421 / 0.2650 (-0.0229) | −+− | mixed |
| slot1/object | near U1 | 0.1275 / 0.1218 (+0.0056) | 0.1109 / 0.1156 (-0.0048) | 0.1118 / 0.1169 (-0.0051) | +−− | mixed |
| slot1/object | near precision | 0.6390 / 0.6714 (-0.0324) | 0.7377 / 0.6818 (+0.0559) | 0.6697 / 0.6798 (-0.0101) | −+− | mixed |
| slot4/scene | near E1 | 0.3096 / 0.3217 (-0.0121) | 0.2752 / 0.2608 (+0.0144) | 0.2878 / 0.2729 (+0.0149) | −++ | mixed |
| slot4/scene | near U1 | 0.0826 / 0.1080 (-0.0254) | 0.1174 / 0.1208 (-0.0034) | 0.1561 / 0.1102 (+0.0459) | −−+ | mixed |
| slot4/scene | near precision | 0.7681 / 0.7248 (+0.0434) | 0.6745 / 0.6563 (+0.0182) | 0.6199 / 0.6866 (-0.0667) | ++− | mixed |

## Extraction checks

| entry | gate pass | legacy BIOG mAP@R (extraction) | compat |
|---|---|---|---|
| CURB_flickr_s42_e004 | True | 0.743185 | 0.743185 |
| CURB_flickr_s43_e004 | True | 0.755868 | 0.755868 |
| CURB_flickr_s44_e004 | True | 0.736648 | 0.736648 |
| CURT2_flickr_s42_e004 | True | 0.757372 | 0.757372 |
| CURT2_flickr_s43_e004 | True | 0.758018 | 0.758018 |
| CURT2_flickr_s44_e004 | True | 0.735555 | 0.735555 |
