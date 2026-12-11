# Stage V7 step 0 — correction 2026-11-13: same-space comparisons (re-aggregation of existing JSON, no run)

Stored readings are rounded to 4 decimals in out/g0_*.json; differences below are computed from those stored values.

## 1. G-b caption-centroid agreement, same readout space (slots 1-4: primary / slot 2 / action / scene)

Each row reads the plan's pooled frozen-key slot token against the centroids of the stated space. STU|raw vs NEAR-c|c (the 2026-11-12 table) mixed the routing change with the readout space.

| dataset | plan (readout space) | agreement | chance |
|---|---|---|---|
| COCO (3-ckpt mean) | STU (raw) | 0.2493 / 0.2147 / 0.1433 / 0.3763 | 0.0163 / 0.0207 / 0.0216 / 0.0194 |
| COCO (3-ckpt mean) | STU (c) | 0.3553 / 0.2513 / 0.1770 / 0.3923 | 0.0167 / 0.0185 / 0.0194 / 0.0181 |
| COCO (3-ckpt mean) | NEAR-c E (c) | 0.3640 / 0.2320 / 0.1620 / 0.3860 | 0.0171 / 0.0178 / 0.0174 / 0.0174 |
| COCO (3-ckpt mean) | NEAR-c S2 (c) | 0.3630 / 0.2300 / 0.1600 / 0.3870 | 0.0171 / 0.0176 / 0.0172 / 0.0174 |
| COCO (3-ckpt mean) | NEAR E (raw) | 0.2460 / 0.2100 / 0.1420 / 0.3970 | 0.0161 / 0.0184 / 0.0203 / 0.0186 |
| COCO (3-ckpt mean) | NEAR E (c) | 0.3380 / 0.2480 / 0.1790 / 0.3960 | 0.0173 / 0.0190 / 0.0183 / 0.0177 |
| COCO (3-ckpt mean) | MEAN E (raw) | 0.1950 / 0.2060 / 0.1420 / 0.3620 | 0.0158 / 0.0193 / 0.0201 / 0.0188 |
| COCO (3-ckpt mean) | MEAN-c E (c) | 0.2610 / 0.1350 / 0.1330 / 0.3480 | 0.0157 / 0.0134 / 0.0131 / 0.0159 |
| COCO (3-ckpt mean) | CAP E (raw) | 0.3960 / 0.3800 / 0.1980 / 0.4590 | 0.0177 / 0.0208 / 0.0223 / 0.0192 |
| COCO (3-ckpt mean) | CAP-c E (c) | 0.5070 / 0.4640 / 0.2520 / 0.4680 | 0.0175 / 0.0203 / 0.0208 / 0.0183 |
| NUS s42 | STU (raw) | 0.2680 / 0.1790 / 0.1350 / 0.3280 | 0.0215 / 0.0309 / 0.0143 / 0.0291 |
| NUS s42 | STU (c) | 0.2460 / 0.1900 / 0.1980 / 0.2730 | 0.0161 / 0.0278 / 0.0207 / 0.0167 |
| NUS s42 | NEAR-c E (c) | 0.2140 / 0.1790 / 0.1950 / 0.2910 | 0.0150 / 0.0257 / 0.0210 / 0.0156 |
| NUS s42 | NEAR-c S2 (c) | 0.2160 / 0.1800 / 0.1920 / 0.2920 | 0.0149 / 0.0258 / 0.0207 / 0.0156 |
| NUS s42 | NEAR E (raw) | 0.2630 / 0.2070 / 0.1360 / 0.3710 | 0.0212 / 0.0349 / 0.0133 / 0.0259 |
| NUS s42 | NEAR E (c) | 0.2590 / 0.2190 / 0.1880 / 0.2930 | 0.0175 / 0.0327 / 0.0201 / 0.0160 |
| NUS s42 | MEAN E (raw) | 0.2380 / 0.2230 / 0.1390 / 0.3770 | 0.0227 / 0.0358 / 0.0136 / 0.0263 |
| NUS s42 | MEAN-c E (c) | 0.1320 / 0.0480 / 0.0970 / 0.2540 | 0.0110 / 0.0066 / 0.0116 / 0.0154 |
| NUS s42 | CAP E (raw) | 0.4240 / 0.2460 / 0.1630 / 0.4460 | 0.0218 / 0.0384 / 0.0142 / 0.0271 |
| NUS s42 | CAP-c E (c) | 0.3920 / 0.2670 / 0.2450 / 0.3710 | 0.0171 / 0.0351 / 0.0235 / 0.0166 |
| Flickr s42 | STU (raw) | 0.3140 / 0.1320 / 0.0980 / 0.3360 | 0.0240 / 0.0271 / 0.0151 / 0.0414 |
| Flickr s42 | STU (c) | 0.2660 / 0.1340 / 0.1220 / 0.2540 | 0.0171 / 0.0159 / 0.0159 / 0.0169 |
| Flickr s42 | NEAR-c E (c) | 0.2580 / 0.1060 / 0.1320 / 0.2460 | 0.0182 / 0.0135 / 0.0140 / 0.0152 |
| Flickr s42 | NEAR-c S2 (c) | 0.2620 / 0.1140 / 0.1300 / 0.2440 | 0.0182 / 0.0140 / 0.0139 / 0.0151 |
| Flickr s42 | NEAR E (raw) | 0.3320 / 0.1080 / 0.1200 / 0.3180 | 0.0242 / 0.0240 / 0.0131 / 0.0311 |
| Flickr s42 | NEAR E (c) | 0.2720 / 0.1280 / 0.1380 / 0.2360 | 0.0190 / 0.0168 / 0.0147 / 0.0160 |
| Flickr s42 | MEAN E (raw) | 0.2940 / 0.1160 / 0.1140 / 0.3260 | 0.0233 / 0.0249 / 0.0151 / 0.0376 |
| Flickr s42 | MEAN-c E (c) | 0.1940 / 0.0840 / 0.1160 / 0.2140 | 0.0148 / 0.0086 / 0.0127 / 0.0144 |
| Flickr s42 | CAP E (raw) | 0.4920 / 0.1540 / 0.1360 / 0.4040 | 0.0240 / 0.0242 / 0.0143 / 0.0361 |
| Flickr s42 | CAP-c E (c) | 0.4380 / 0.1640 / 0.1960 / 0.3160 | 0.0175 / 0.0167 / 0.0182 / 0.0176 |

| dataset | difference in the centred space | primary | slot 2 | action | scene |
|---|---|---|---|---|---|
| COCO | NEAR-c E - STU | +0.0087 | -0.0193 | -0.0150 | -0.0063 |
| COCO | NEAR-c S2 - STU | +0.0077 | -0.0213 | -0.0170 | -0.0053 |
| COCO | STU centred - STU raw (readout only) | +0.1060 | +0.0367 | +0.0337 | +0.0160 |
| NUS | NEAR-c E - STU | -0.0320 | -0.0110 | -0.0030 | +0.0180 |
| NUS | NEAR-c S2 - STU | -0.0300 | -0.0100 | -0.0060 | +0.0190 |
| NUS | STU centred - STU raw (readout only) | -0.0220 | +0.0110 | +0.0630 | -0.0550 |
| Flickr | NEAR-c E - STU | -0.0080 | -0.0280 | +0.0100 | -0.0080 |
| Flickr | NEAR-c S2 - STU | -0.0040 | -0.0200 | +0.0080 | -0.0100 |
| Flickr | STU centred - STU raw (readout only) | -0.0480 | +0.0020 | +0.0240 | -0.0820 |

## 2. G-a per checkpoint (COCO): candidate is one fixed routing; STU is three trained checkpoints

| checkpoint | STU primary / other | NEAR-c E: d primary / d other | NEAR-c S2: d primary / d other |
|---|---|---|---|
| coco_s42 | 0.5725 / 0.2921 | -0.0006 / +0.1078 | -0.0049 / +0.1105 |
| coco_s43 | 0.6047 / 0.3226 | -0.0328 / +0.0773 | -0.0371 / +0.0800 |
| coco_s44 | 0.6022 / 0.3141 | -0.0303 / +0.0858 | -0.0346 / +0.0885 |

Frozen routing readings (top-1, mass ratio, slots per patch, zero rows) are identical across the three COCO checkpoints; the slot-token cosine is not, because it pools each checkpoint's adapted values:

| variant | slot-token cos s42 / s43 / s44 |
|---|---|
| STU | 0.7672 / 0.7732 / 0.7701 |
| CAP|E | 0.6721 / 0.6744 / 0.6576 |
| MEAN|E | 0.9180 / 0.9200 / 0.9139 |
| NEAR|E | 0.7569 / 0.7569 / 0.7497 |
| NEAR-c|E | 0.6678 / 0.6676 / 0.6509 |
| NEAR-c|S2 | 0.6516 / 0.6514 / 0.6332 |

## 3. Codebook use, full range over every stored variant (not only the tabled ones)

| run | min used of 64 (variant, slot) | NEAR-c E used, slots 1-4 |
|---|---|---|
| coco_s42 | 52 (MEAN-c|E|raw, slot 1) | 62 / 61 / 62 / 62 |
| coco_s43 | 52 (MEAN-c|E|raw, slot 1) | 62 / 61 / 62 / 62 |
| coco_s44 | 52 (MEAN-c|E|raw, slot 1) | 62 / 61 / 62 / 62 |
| nus_s42 | 43 (MEAN-c|S10|raw, slot 2) | 56 / 58 / 62 / 60 |
| flickr_s42 | 45 (CAP-c|S10|raw, slot 2) | 62 / 59 / 59 / 63 |
