# Router grounding — does the OT plan take the patches the slot's caption describes? (2026-10-23)

1,000 held-out rows per run (COCO: rows with GT maps), final checkpoints of the adopted v6 recipe (COCO V6c1fK64apG0PS N44, NUS/Flickr V6fK64apG0PS N9) and the COCO text-OFF N44; seeds 42–44, mean (SD over seeds). T own captions (training routing); TS another image's captions (COCO: disjoint primary categories); TX own captions with the slot-1 and slot-2 captions exchanged; D deployment (student / OFF codebook mean). entry = probability that target mass goes to the slot (chance = the slot's mass share ≈ .25); input share = share of the slot's pooled input that comes from the target (chance = target area); kept = target patches that reach the slot at all after the mask; top = target patches whose largest share goes to the slot; hit = the slot's heaviest patch lies on the target. Descriptive, no test.

## COCO: primary object (named in the slot-1 caption) → slot 1

| reading | T | TS | TX | D student | OFF |
|---|---|---|---|---|---|
| entry into slot 1 | 0.44 (0.02) | 0.24 (0.00) | 0.18 (0.03) | 0.44 (0.02) | 0.25 (0.01) |
|   chance (slot 1 mass share) | 0.26 (0.00) | 0.25 (0.00) | 0.24 (0.00) | 0.25 (0.00) | 0.25 (0.00) |
| input share of slot 1 from the target | 0.32 (0.02) | 0.20 (0.00) | 0.17 (0.02) | 0.32 (0.01) | 0.20 (0.00) |
|   chance (target area) | 0.20 (0.00) | 0.20 (0.00) | 0.20 (0.00) | 0.20 (0.00) | 0.20 (0.00) |
| target patches kept in slot 1 | 0.66 (0.03) | 0.62 (0.01) | 0.37 (0.04) | 0.86 (0.02) | 0.76 (0.01) |
| target patches whose top slot is 1 | 0.47 (0.03) | 0.22 (0.00) | 0.17 (0.03) | 0.54 (0.04) | 0.23 (0.03) |
| slot 1 heaviest patch on target | 0.52 (0.04) | 0.20 (0.03) | 0.18 (0.07) | 0.51 (0.04) | 0.19 (0.02) |
|   chance | 0.20 (0.00) | 0.20 (0.00) | 0.20 (0.00) | 0.20 (0.00) | 0.20 (0.00) |
| images with input share > area, slot 1 | 0.78 (0.06) | 0.43 (0.02) | 0.31 (0.07) | 0.86 (0.02) | 0.47 (0.04) |
| entry of this target into slots 1 / 2 / 3 / 4 | 0.44 (0.02) / 0.19 (0.00) / 0.23 (0.01) / 0.15 (0.01) | 0.24 (0.00) / 0.25 (0.01) / 0.25 (0.01) / 0.27 (0.01) | 0.18 (0.03) / 0.42 (0.00) / 0.24 (0.01) / 0.15 (0.01) | 0.44 (0.02) / 0.21 (0.01) / 0.22 (0.01) / 0.14 (0.01) | 0.25 (0.01) / 0.26 (0.01) / 0.24 (0.00) / 0.25 (0.01) |
| n images | 821 | 821 | 821 | 821 | 821 |

## COCO: other object (slot-2 caption) → slot 2

| reading | T | TS | TX | D student | OFF |
|---|---|---|---|---|---|
| entry into slot 2 | 0.48 (0.04) | 0.25 (0.01) | 0.16 (0.02) | 0.33 (0.00) | 0.25 (0.01) |
|   chance (slot 2 mass share) | 0.25 (0.00) | 0.25 (0.00) | 0.23 (0.00) | 0.26 (0.00) | 0.25 (0.00) |
| input share of slot 2 from the target | 0.24 (0.02) | 0.13 (0.00) | 0.10 (0.01) | 0.17 (0.00) | 0.13 (0.00) |
|   chance (target area) | 0.13 (0.00) | 0.13 (0.00) | 0.13 (0.00) | 0.13 (0.00) | 0.13 (0.00) |
| target patches kept in slot 2 | 0.72 (0.03) | 0.61 (0.01) | 0.33 (0.02) | 0.84 (0.02) | 0.74 (0.04) |
| target patches whose top slot is 2 | 0.53 (0.04) | 0.26 (0.03) | 0.13 (0.02) | 0.33 (0.01) | 0.23 (0.02) |
| slot 2 heaviest patch on target | 0.40 (0.05) | 0.11 (0.01) | 0.09 (0.00) | 0.26 (0.01) | 0.12 (0.02) |
|   chance | 0.13 (0.00) | 0.13 (0.00) | 0.13 (0.00) | 0.13 (0.00) | 0.13 (0.00) |
| images with input share > area, slot 2 | 0.77 (0.05) | 0.46 (0.01) | 0.25 (0.04) | 0.66 (0.00) | 0.45 (0.02) |
| entry of this target into slots 1 / 2 / 3 / 4 | 0.16 (0.01) / 0.48 (0.04) / 0.19 (0.02) / 0.17 (0.02) | 0.27 (0.01) / 0.25 (0.01) / 0.24 (0.00) / 0.24 (0.00) | 0.47 (0.01) / 0.16 (0.02) / 0.20 (0.01) / 0.18 (0.01) | 0.24 (0.01) / 0.33 (0.00) / 0.24 (0.01) / 0.20 (0.01) | 0.25 (0.01) / 0.25 (0.01) / 0.25 (0.01) / 0.25 (0.01) |
| n images | 292 | 292 | 292 | 292 | 292 |

## COCO: background, 1 − all instances (slot-4 scene caption) → slot 4

| reading | T | TS | TX | D student | OFF |
|---|---|---|---|---|---|
| entry into slot 4 | 0.30 (0.01) | 0.24 (0.00) | 0.31 (0.01) | 0.31 (0.00) | 0.25 (0.00) |
|   chance (slot 4 mass share) | 0.25 (0.00) | 0.25 (0.00) | 0.26 (0.00) | 0.25 (0.00) | 0.25 (0.00) |
| input share of slot 4 from the target | 0.63 (0.01) | 0.53 (0.01) | 0.63 (0.01) | 0.64 (0.01) | 0.54 (0.01) |
|   chance (target area) | 0.54 (0.00) | 0.54 (0.00) | 0.54 (0.00) | 0.54 (0.00) | 0.54 (0.00) |
| target patches kept in slot 4 | 0.56 (0.02) | 0.61 (0.02) | 0.58 (0.02) | 0.79 (0.01) | 0.76 (0.00) |
| target patches whose top slot is 4 | 0.31 (0.01) | 0.24 (0.00) | 0.32 (0.01) | 0.36 (0.01) | 0.25 (0.00) |
| slot 4 heaviest patch on target | 0.68 (0.02) | 0.61 (0.01) | 0.68 (0.02) | 0.73 (0.01) | 0.51 (0.06) |
|   chance | 0.53 (0.00) | 0.53 (0.00) | 0.53 (0.00) | 0.53 (0.00) | 0.53 (0.00) |
| images with input share > area, slot 4 | 0.71 (0.05) | 0.45 (0.02) | 0.72 (0.06) | 0.80 (0.03) | 0.50 (0.03) |
| entry of this target into slots 1 / 2 / 3 / 4 | 0.22 (0.01) / 0.24 (0.00) / 0.24 (0.00) / 0.30 (0.01) | 0.25 (0.00) / 0.25 (0.00) / 0.26 (0.00) / 0.24 (0.00) | 0.25 (0.01) / 0.21 (0.00) / 0.24 (0.00) / 0.31 (0.01) | 0.20 (0.01) / 0.25 (0.00) / 0.24 (0.00) / 0.31 (0.00) | 0.25 (0.00) / 0.25 (0.00) / 0.25 (0.00) / 0.25 (0.00) |
| n images | 535 | 535 | 535 | 535 | 535 |

## Caption dependence (all datasets): histogram intersection of each slot's weight map with its map under T (1 = unchanged)

| dataset | TS slots 1–4 | TX slots 1–4 | TX slot 1 vs T slot 2 / vs T slot 1 | TX slot 2 vs T slot 1 / vs T slot 2 | D slots 1–4 |
|---|---|---|---|---|---|
| COCO N44 | 0.41 (0.00) / 0.39 (0.01) / 0.39 (0.00) / 0.41 (0.01) | 0.42 (0.01) / 0.38 (0.01) / 0.80 (0.01) / 0.80 (0.01) | 0.51 (0.02) / 0.42 (0.01) | 0.53 (0.02) / 0.38 (0.01) | 0.58 (0.01) / 0.51 (0.01) / 0.52 (0.01) / 0.58 (0.02) |
| NUS N9 | 0.36 (0.00) / 0.28 (0.01) / 0.30 (0.02) / 0.35 (0.01) | 0.41 (0.02) / 0.36 (0.01) / 0.73 (0.02) / 0.75 (0.02) | 0.37 (0.02) / 0.41 (0.02) | 0.43 (0.01) / 0.36 (0.01) | 0.55 (0.01) / 0.55 (0.01) / 0.49 (0.02) / 0.58 (0.02) |
| Flickr N9 | 0.48 (0.00) / 0.45 (0.01) / 0.47 (0.01) / 0.46 (0.00) | 0.47 (0.01) / 0.48 (0.01) / 0.79 (0.01) / 0.80 (0.01) | 0.54 (0.01) / 0.47 (0.01) | 0.51 (0.02) / 0.48 (0.01) | 0.65 (0.01) / 0.60 (0.02) / 0.58 (0.01) / 0.63 (0.01) |

