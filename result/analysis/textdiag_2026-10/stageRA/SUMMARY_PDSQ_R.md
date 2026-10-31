# Addendum PDSQ-R: PDS + Deploy-time Sparse OT (γ 10) vs the v6 base D (COCO N44 e044, seed-paired)

| reading | base D (42 / 43 / 44) | PDS + Q10 (42 / 43 / 44) | Δ per seed | mean Δ |
|---|---|---|---|---|
| mAP | 0.603 / 0.604 / 0.614 | 0.628 / 0.630 / 0.630 | +0.025 / +0.026 / +0.016 | +0.0223 |
| unique | 0.502 / 0.499 / 0.510 | 0.505 / 0.503 / 0.490 | +0.003 / +0.004 / -0.020 | -0.0042 |
| S4 | 0.512 / 0.593 / 0.555 | 0.545 / 0.605 / 0.685 | +0.032 / +0.012 / +0.130 | +0.0581 |
| cos | 0.741 / 0.731 / 0.746 | 0.610 / 0.617 / 0.600 | -0.131 / -0.114 / -0.146 | -0.1305 |
| slots_per_patch | 2.788 / 2.725 / 2.784 | 1.362 / 1.354 / 1.368 | -1.426 / -1.371 / -1.416 | -1.4043 |
| R_C_primary_object | 0.659 / 0.856 / 0.996 | 0.899 / 0.936 / 0.978 | +0.240 / +0.080 / -0.018 | +0.1004 |
| R_C_other_object | 0.462 / 0.482 / 0.121 | 0.747 / 0.400 / 0.424 | +0.285 / -0.083 / +0.303 | +0.1684 |
| R_C_action | 0.096 / -0.134 / 0.391 | -0.231 / 0.454 / 0.504 | -0.327 / +0.588 / +0.113 | +0.1249 |
| R_C_scene_type | 0.834 / 1.166 / 0.713 | 0.764 / 0.631 / 0.834 | -0.070 / -0.535 / +0.120 | -0.1614 |

PDS + Q10 mean val mAP@R 0.6293 (anchor recipe 0.6356: -0.0063)

- mechanism: mean Δ deployed slots per patch < 0: ✓
- claim: mean Δ codon S4 >= 0: ✓
- claim: P1 + P2 + P3 3/3 (carried from PDS): ✓
- guard: mean Δ val mAP@R >= -.008: ✓
- guard: mean Δ unique >= -.05: ✓
- guard: mean Δ slot cosine <= +.05: ✓
- guard (나): mean val mAP@R >= 0.6276: ✓
- axis rule (b) C_primary_object: fewer than 2 of 3 seeds < -0.09: ✓
- axis rule (b) C_other_object: fewer than 2 of 3 seeds < -0.09: ✓
- axis rule (b) C_action: fewer than 2 of 3 seeds < -0.09: ✓
- axis rule (b) C_scene_type: fewer than 2 of 3 seeds < -0.09: ✓

Reading (pre-registered): EVERY ITEM HOLDS — PDS + Q10 replaces PDS as the COCO final (user decision 1)
