# VB2D0 D3 — reporting amendment 1 (2026-11-27 20:12 KST)

Source: supervision review `result/research_supervision_20261113/VB2D0_D3_result_review_20261127.json` (cross-session message, 2026-11-27 20:1x KST).
Nothing was rerun. `out_d3/` (D3_shift.json c7a1c2f3, D3_TABLE.md f3c05c11, REPRODUCTION_GATE.json 1738316d), the PIN and the tool are unchanged.

## 1. Scope of `out_d3/D3_TABLE.md`

- The table's second heading reads "Trajectory (every saved epoch checkpoint, endpoints included; secondary)". That heading is inherited from the accepted tool `d3_shift.py` (886af97b).
- This run read **only the 9 fixed endpoints** (FZ / VB2 / VB2D0 × Flickr e009, NUS e009, COCO e044). The "Trajectory" section therefore repeats the same 9 rows.
- **No trajectory was measured.** No statement about how the shift develops over epochs follows from this run.

## 2. Values to quote (recomputed from D3_shift.json; norm ratio = sqrt(1 + 2·radial + rel²))

| dataset | arm | scope | rel | radial | orth_rel | norm ratio |
|---|---|---|---|---|---|---|
| Flickr e009 | VB2 | all 32 tensors | .102404 | −.032877 | .096983 | .971973 |
| Flickr e009 | VB2D0 | all 32 tensors | .008978 | −.000093 | .008977 | .999947 |
| Flickr e009 | VB2 | 12 weight matrices | .314498 | −.285384 | .132154 | .726733 |
| Flickr e009 | VB2D0 | 12 weight matrices | .027579 | −.000582 | .027573 | .999798 |
| NUS e009 | VB2 | all 32 tensors | .176200 | −.059688 | .165782 | .954814 |
| NUS e009 | VB2D0 | all 32 tensors | .012511 | −.000087 | .012511 | .999991 |
| NUS e009 | VB2 | 12 weight matrices | .540850 | −.510971 | .177277 | .520170 |
| NUS e009 | VB2D0 | 12 weight matrices | .038447 | −.000669 | .038442 | 1.000070 |
| COCO e044 | VB2 | all 32 tensors | .320902 | −.127296 | .294574 | .921078 |
| COCO e044 | VB2D0 | all 32 tensors | .027149 | −.000114 | .027149 | 1.000255 |
| COCO e044 | VB2 | 12 weight matrices | .978094 | −.976532 | .055258 | .060035 |
| COCO e044 | VB2D0 | 12 weight matrices | .083434 | −.001518 | .083420 | 1.001960 |

## 3. Reading, narrowed

- Removing the weight decay and the disappearance of the large radial contraction occur together. Only that association is recorded.
- **Not every direction change got smaller.** For the COCO weight matrices orth_rel rises from .055258 (VB2) to .083420 (VB2D0). On Flickr and NUS it falls (.132 → .028, .177 → .038).
- "max_abs / (lr × steps)" (VB2 1.04 / 1.02 / 1.00, VB2D0 .54 / .37 / .25) is a descriptive ratio only. It is **not** Adam's real per-step bound and **not** evidence of a cause. My MODI wording "at Adam's per-step size for the whole run" and "consistent with that" is withdrawn.
- A parameter shift is not a function change. One seed. The VB2 rows are historical (11-25) runs; comparability on the current tree is covered only by G1V16 (one Flickr 2-epoch bitwise reproduction).
- The D-a readings of the same cells stay mixed, and unrelated-pair collisions rose on all three datasets.
