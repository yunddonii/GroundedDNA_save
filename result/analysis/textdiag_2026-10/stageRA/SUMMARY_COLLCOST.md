# Diagnostic A — retrieval cost of exact DNA collisions (2026-11-01; global-first DNA, validation, seed means)

EXACT_BUCKET: DB images with an identical 15-nt code keep the rank positions they occupy in each query's stable ranking; only their internal order
changes. ALL_HAMMING_TIES (separate): the same inside groups of equal query distance (different codes included). Oracle / feature orders use
information outside the DNA (diagnostic bounds, not DNA retrieval). The EXACT oracle bounds re-ordering with the current bucket rank positions fixed;
it is not an improvement bound for a new collision-free code. ALL_HAMMING_TIES is a larger permitted set, not a causal decomposition of losses. Configured R 5000 = effective min(R, DB). Δ vs stable.

| dataset / setting | stable mAP@R | EXACT random (3 seeds) | EXACT oracle + / − | EXACT feature | TIES random | TIES oracle + / − | TIES feature | DB rows in multi-member groups |
|---|---|---|---|---|---|---|---|---|
| coco_base | 0.5935 | -0.0002 | +0.0104 / -0.0103 | +0.0023 | -0.0003 | +0.0567 / -0.0511 | +0.0219 | 0.631 |
| coco_T10W15 | 0.6145 | -0.0001 | +0.0115 / -0.0111 | +0.0030 | -0.0002 | +0.0536 / -0.0487 | +0.0196 | 0.652 |
| nus_base | 0.6930 | -0.0001 | +0.0103 / -0.0108 | +0.0017 | +0.0000 | +0.0515 / -0.0495 | +0.0160 | 0.568 |
| flickr25k_base | 0.7382 | +0.0001 | +0.0077 / -0.0075 | +0.0017 | +0.0002 | +0.0437 / -0.0406 | +0.0114 | 0.549 |

Controls: stable order == the scorer's mAP@R on 12 / 12; synthetic order / boundary self-test passed. Reading: re-ordering exact-code groups moves
mAP@R by at most ±.008-.012 even with oracle knowledge, +.002-.003 with image features; the coarse Hamming resolution (ties between different
codes) allows more re-ordering (oracle ±.04-.06, feature +.011-.022); this is room for re-ordering, not proof that Hamming resolution causes a larger loss. Limited to the effect of exact collisions on current retrieval; it says nothing about
weak axes, absolute decoding reliability or compositionality.
