# Addendum U — FLICKR25K: per-slot fixed-statistic centering (arm) vs per-image axis centering (v6 base)

Paired by seed; deployed codes, codon level; T = 0.1; n = 3, descriptive, no test. Rule fixed in addendum U.

## N4 (V6K64apG0PS_N4 vs V6K64apG0_N4)

| seed | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base | slot cos arm / base | P2 arm vs OFF |
|---|---|---|---|---|---|---|---|
| 42 | +0.467 / +0.271 | +0.950 / +0.150 / +0.255 / +0.514 | +0.311 / +0.229 / +0.120 / +0.422 | 0.751 / 0.759 | 0.496 / 0.526 | 0.897 / 0.855 | +0.969 |
| 43 | +0.441 / +0.280 | +0.526 / +0.322 / +0.443 / +0.473 | +0.525 / +0.106 / +0.230 / +0.259 | 0.755 / 0.757 | 0.523 / 0.512 | 0.886 / 0.874 | +0.703 |
| 44 | +0.451 / +0.437 | +0.746 / +0.306 / +0.331 / +0.421 | +0.579 / +0.282 / +0.309 / +0.578 | 0.736 / 0.744 | 0.532 / 0.553 | 0.892 / 0.861 | +0.772 |

- (a) P1 {42: True, 43: True, 44: True}, P2 Δ vs OFF [0.969, 0.703, 0.772] → holds

## N9 (V6K64apG0PS_N9 vs V6K64apG0_N9)

| seed | S4 arm / base | R primary / condition / action / scene, arm | same, base | mAP@R arm / base | unique arm / base | slot cos arm / base | P2 arm vs OFF |
|---|---|---|---|---|---|---|---|
| 42 | +0.496 / +0.404 | +0.675 / +0.409 / +0.462 / +0.439 | +0.688 / +0.256 / +0.324 / +0.348 | 0.759 / 0.742 | 0.566 / 0.604 | 0.873 / 0.806 | +0.887 |
| 43 | +0.452 / +0.456 | +0.722 / +0.281 / +0.343 / +0.463 | +0.743 / +0.234 / +0.315 / +0.532 | 0.757 / 0.749 | 0.581 / 0.631 | 0.843 / 0.798 | +0.739 |
| 44 | +0.613 / +0.519 | +1.022 / +0.522 / +0.583 / +0.326 | +0.798 / +0.290 / +0.305 / +0.683 | 0.739 / 0.742 | 0.597 / 0.622 | 0.841 / 0.810 | +1.146 |

- (a) P1 {42: True, 43: True, 44: True}, P2 Δ vs OFF [0.887, 0.739, 1.146] → holds

## Rule (flickr25k)

- (a) P1 + P2 at both lengths: True
- (b) mean Δ mAP@R +0.0008 (≥ −.008): True
- (c) mean Δ R ≥ −T/2 per axis: primary_object +0.166 ok; condition +0.099 ok; action +0.136 ok; scene_type -0.031 ok
- dataset passes: **True**

