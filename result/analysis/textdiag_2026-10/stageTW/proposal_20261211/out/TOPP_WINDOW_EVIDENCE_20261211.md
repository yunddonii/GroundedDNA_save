# Top-p window evidence per dataset: BU0 window vs TW window (stored stage-TW results, 2026-12-11)

Post hoc, descriptive. Two trained windows per dataset only; no what-if, no new run. Windows (tau_min, tau_max): BU0 {'coco': ['0.6', '0.95'], 'nus': ['0.4', '0.8'], 'flickr': ['0.6', '0.95']}, TW {'coco': ['0.4', '0.8'], 'nus': ['0.3', '0.7'], 'flickr': ['0.4', '0.8']}. P = COCO e044 / NUS e009 / Flickr e009, L = e059 of the same runs; seeds 42/43/44, never pooled into a test. Flickr layer 3 uses the closed-label-group adapter v1 (object 13 labels → slot1, condition {sky, clouds, sunset, night} → slot2, scene {indoor, sea, lake, river, water} → slot4; portrait, plant_life excluded; not provisional). Marks ▲/▼/○: paired bootstrap (1,000, seed 0, uncorrected) above / below / containing 0, per seed. Signs +/−: per-seed point difference TW − BU0.

Sources: SR stageTW/sr/TW_SR_RESULTS_20261210.json sha256 75a1ca23f3c2; Q2 stageTW/analysis_20261210/out_q2/q2_flickr_rescore.json sha256 a0b13f395125; TAB stageTW/out/table/TABLE_TW.json sha256 731fb472d691; PRB stageTW/out/probe_table/PROBE_TW.json sha256 7c6f76711afe

## coco: BU0 ('0.6', '0.95') vs TW ('0.4', '0.8')

### P (e044)

- Retrieval guard D1–D4 (RAW validation mAP@R, unique, dead): **no harm**; ΔmAP +0.0066 / +0.0011 / -0.0096, Δunique mean +0.0313, Δdead mean -0.0031.
- BIOG 15-nt legacy mAP@R: BU0 0.6026 → TW 0.6056; Δ +0.0173 / +0.0014 / -0.0097 (++−).
- Allocation (deployment route D, validation): mean slots per patch 2.9662 → 2.1523; one-slot share 0.0536 → 0.1768; share of 4-slot patches 0.2500 → 0.0000; rho(q1, k) -0.8591 → -0.8906 (negative = fewer slots where the top plan mass is high).
- Label-disjoint pair collision ×1e-4: 1.277 → 1.202 (−+−); U/N 0.4478 → 0.4840 (+++).

| axis (own slot) | n | chance | own AP BU0 → TW (mean) | marks | own−other BU0 → TW | exact precision BU0 → TW (signs) | E1 (signs) | U1 (signs) | A-layer AP marks |
|---|---|---|---|---|---|---|---|---|---|
| O (slot1) | 1000 | 0.1983 | 0.4250 → 0.4159 | ○▼▼ | +0.1261 → +0.1164 | 0.7974 → 0.7594 (+−−) | 0.0790 → 0.0802 (−++) | 0.0106 → 0.0132 (−++) | ▲○▼ |
| A (slot3) | 513 | 0.1102 | 0.2105 → 0.2089 | ○○○ | +0.0552 → +0.0581 | 0.2530 → 0.2809 (+++) | 0.2031 → 0.1908 (−−+) | 0.0728 → 0.0597 (−−−) | ▼○○ |
| L (slot4) | 458 | 0.0688 | 0.3746 → 0.3963 | ▲▲○ | +0.1388 → +0.1770 | 0.5552 → 0.5828 (+++) | 0.3108 → 0.3203 (++−) | 0.0179 → 0.0165 (+−−) | ○▼○ |

own−other > 0 seeds (BU0 / TW): O 3/3 / 3/3, A 3/3 / 3/3, L 3/3 / 3/3

### L (e059)

- Retrieval guard D1–D4 (RAW validation mAP@R, unique, dead): **no harm**; ΔmAP +0.0138 / +0.0047 / -0.0149, Δunique mean +0.0241, Δdead mean -0.0021.
- BIOG 15-nt legacy mAP@R: BU0 0.5982 → TW 0.6034; Δ +0.0223 / +0.0045 / -0.0109 (++−).
- Allocation (deployment route D, validation): mean slots per patch 2.9707 → 2.1525; one-slot share 0.0517 → 0.1755; share of 4-slot patches 0.2483 → 0.0000; rho(q1, k) -0.8558 → -0.8900 (negative = fewer slots where the top plan mass is high).
- Label-disjoint pair collision ×1e-4: 1.117 → 1.327 (−++); U/N 0.4554 → 0.4838 (+++).

| axis (own slot) | n | chance | own AP BU0 → TW (mean) | marks | own−other BU0 → TW | exact precision BU0 → TW (signs) | E1 (signs) | U1 (signs) | A-layer AP marks |
|---|---|---|---|---|---|---|---|---|---|
| O (slot1) | 1000 | 0.1983 | 0.4174 → 0.4110 | ▲▼▼ | +0.1248 → +0.1104 | 0.7841 → 0.7397 (−−+) | 0.0748 → 0.0665 (−−−) | 0.0107 → 0.0121 (−+−) | ▲○▼ |
| A (slot3) | 513 | 0.1102 | 0.2156 → 0.2186 | ○○○ | +0.0617 → +0.0670 | 0.2564 → 0.2776 (++−) | 0.1781 → 0.2028 (−++) | 0.0637 → 0.0654 (−++) | ○○○ |
| L (slot4) | 458 | 0.0688 | 0.3686 → 0.3842 | ▲▲○ | +0.1418 → +0.1665 | 0.5645 → 0.5508 (−−−) | 0.3020 → 0.3026 (−+−) | 0.0168 → 0.0177 (+++) | ▲○▼ |

own−other > 0 seeds (BU0 / TW): O 3/3 / 3/3, A 3/3 / 3/3, L 3/3 / 3/3

## nus: BU0 ('0.4', '0.8') vs TW ('0.3', '0.7')

### P (e009)

- Retrieval guard D1–D4 (RAW validation mAP@R, unique, dead): **no harm**; ΔmAP -0.0057 / -0.0046 / +0.0068, Δunique mean +0.0079, Δdead mean -0.0052.
- BIOG 15-nt legacy mAP@R: BU0 0.6901 → TW 0.6856; Δ -0.0119 / -0.0073 / +0.0057 (−−+).
- Allocation (deployment route D, validation): mean slots per patch 1.9791 → 1.5902; one-slot share 0.2368 → 0.4409; share of 4-slot patches 0.0000 → 0.0000; rho(q1, k) -0.8844 → -0.8753 (negative = fewer slots where the top plan mass is high).
- Label-disjoint pair collision ×1e-4: 2.022 → 1.898 (−−+); U/N 0.5484 → 0.5536 (+−+).

| axis (own slot) | n | chance | own AP BU0 → TW (mean) | marks | own−other BU0 → TW | exact precision BU0 → TW (signs) | E1 (signs) | U1 (signs) | A-layer AP marks |
|---|---|---|---|---|---|---|---|---|---|
| object (slot1) | 637 | 0.1835 | 0.3980 → 0.3913 | ○○○ | +0.1071 → +0.1000 | 0.6846 → 0.6939 (−+−) | 0.1115 → 0.1117 (+−−) | 0.0138 → 0.0134 (+−+) | ▲▼○ |
| scene (slot4) | 844 | 0.5078 | 0.5849 → 0.5879 | ○▲○ | +0.0252 → +0.0286 | 0.8240 → 0.8206 (+−−) | 0.0453 → 0.0447 (−++) | 0.0182 → 0.0183 (−++) | ▼○▲ |

own−other > 0 seeds (BU0 / TW): object 3/3 / 3/3, scene 3/3 / 3/3

### L (e059)

- Retrieval guard D1–D4 (RAW validation mAP@R, unique, dead): **no harm**; ΔmAP +0.0049 / -0.0086 / +0.0013, Δunique mean +0.0067, Δdead mean +0.0000.
- BIOG 15-nt legacy mAP@R: BU0 0.6775 → TW 0.6735; Δ +0.0020 / -0.0138 / -0.0003 (+−−).
- Allocation (deployment route D, validation): mean slots per patch 1.8175 → 1.5125; one-slot share 0.3257 → 0.5081; share of 4-slot patches 0.0000 → 0.0000; rho(q1, k) -0.8923 → -0.8737 (negative = fewer slots where the top plan mass is high).
- Label-disjoint pair collision ×1e-4: 0.974 → 0.901 (−−+); U/N 0.5939 → 0.6014 (0++).

| axis (own slot) | n | chance | own AP BU0 → TW (mean) | marks | own−other BU0 → TW | exact precision BU0 → TW (signs) | E1 (signs) | U1 (signs) | A-layer AP marks |
|---|---|---|---|---|---|---|---|---|---|
| object (slot1) | 637 | 0.1835 | 0.3801 → 0.3808 | ○○○ | +0.1047 → +0.1078 | 0.6766 → 0.6824 (++−) | 0.0948 → 0.0892 (−−−) | 0.0122 → 0.0112 (−−+) | ▼▼▲ |
| scene (slot4) | 844 | 0.5078 | 0.5760 → 0.5890 | ▲▲▲ | +0.0212 → +0.0358 | 0.8476 → 0.8247 (+−−) | 0.0445 → 0.0464 (++−) | 0.0152 → 0.0186 (−++) | ▲▼▲ |

own−other > 0 seeds (BU0 / TW): object 3/3 / 3/3, scene 3/3 / 3/3

## flickr: BU0 ('0.6', '0.95') vs TW ('0.4', '0.8')

### P (e009)

- Retrieval guard D1–D4 (RAW validation mAP@R, unique, dead): **no harm**; ΔmAP -0.0001 / -0.0108 / +0.0040, Δunique mean +0.0385, Δdead mean -0.0302.
- BIOG 15-nt legacy mAP@R: BU0 0.7404 → TW 0.7353; Δ -0.0034 / -0.0101 / -0.0017 (−−−).
- Allocation (deployment route D, validation): mean slots per patch 3.1142 → 2.2499; one-slot share 0.0325 → 0.1476; share of 4-slot patches 0.3406 → 0.0000; rho(q1, k) -0.8647 → -0.8923 (negative = fewer slots where the top plan mass is high).
- Label-disjoint pair collision ×1e-4: 1.840 → 1.019 (−−−); U/N 0.5612 → 0.5965 (+++).

| axis (own slot) | n | chance | own AP BU0 → TW (mean) | marks | own−other BU0 → TW | exact precision BU0 → TW (signs) | E1 (signs) | U1 (signs) | A-layer AP marks |
|---|---|---|---|---|---|---|---|---|---|
| object (slot1) | 432 | 0.4846 | 0.6184 → 0.6283 | ▲○▲ | +0.0407 → +0.0566 | 0.8482 → 0.8785 (+++) | 0.0576 → 0.0574 (+−−) | 0.0095 → 0.0074 (−−−) | ▼▼○ |
| condition (slot2) | 206 | 0.7762 | 0.8679 → 0.8664 | ▲○▼ | +0.0474 → +0.0492 | 0.9775 → 0.9738 (+−−) | 0.2201 → 0.1773 (+−−) | 0.0172 → 0.0148 (−−+) | ○○▼ |
| scene (slot4) | 225 | 0.5999 | 0.7952 → 0.7967 | ○▲▼ | +0.0455 → +0.0509 | 0.9634 → 0.9460 (−−−) | 0.0805 → 0.0779 (−+−) | 0.0044 → 0.0064 (+++) | ○○▼ |

own−other > 0 seeds (BU0 / TW): object 3/3 / 3/3, condition 3/3 / 3/3, scene 3/3 / 3/3

### L (e059)

- Retrieval guard D1–D4 (RAW validation mAP@R, unique, dead): **no harm**; ΔmAP +0.0048 / +0.0037 / +0.0066, Δunique mean +0.0163, Δdead mean -0.0010.
- BIOG 15-nt legacy mAP@R: BU0 0.7046 → TW 0.7077; Δ +0.0040 / +0.0018 / +0.0035 (+++).
- Allocation (deployment route D, validation): mean slots per patch 2.6777 → 1.9101; one-slot share 0.0771 → 0.2673; share of 4-slot patches 0.1134 → 0.0000; rho(q1, k) -0.8472 → -0.8829 (negative = fewer slots where the top plan mass is high).
- Label-disjoint pair collision ×1e-4: 0.626 → 0.505 (+−−); U/N 0.6844 → 0.7061 (+++).

| axis (own slot) | n | chance | own AP BU0 → TW (mean) | marks | own−other BU0 → TW | exact precision BU0 → TW (signs) | E1 (signs) | U1 (signs) | A-layer AP marks |
|---|---|---|---|---|---|---|---|---|---|
| object (slot1) | 432 | 0.4846 | 0.5965 → 0.6155 | ▲▲○ | +0.0440 → +0.0607 | 0.8597 → 0.8879 (+++) | 0.0463 → 0.0461 (+−+) | 0.0071 → 0.0054 (−−−) | ○▲▲ |
| condition (slot2) | 206 | 0.7762 | 0.8513 → 0.8462 | ○▼○ | +0.0444 → +0.0419 | 0.9535 → 0.9604 (+−+) | 0.0941 → 0.1125 (+++) | 0.0158 → 0.0160 (−++) | ▼▼○ |
| scene (slot4) | 225 | 0.5999 | 0.7582 → 0.7513 | ○○▼ | +0.0515 → +0.0276 | 0.9251 → 0.8692 (−−−) | 0.0906 → 0.0906 (++−) | 0.0109 → 0.0206 (+++) | ▲○○ |

own−other > 0 seeds (BU0 / TW): object 3/3 / 3/3, condition 3/3 / 3/3, scene 3/3 / 2/3

