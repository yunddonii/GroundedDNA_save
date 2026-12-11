# RO / TSOT verdict — base CURB (seed 42; validation)

candidate iff dataset met on >= 2 of 3 (per arm x endpoint). BINDING reading: R2 (Flickr SR guards not evaluable); R1 = descriptive sensitivity only.

| arm | endpoint | coco | nus | flickr R2 | VERDICT (R2, binding) | flickr R1 | R1 (sensitivity only) |
|---|---|---|---|---|---|---|---|
| CURBRO | P | not met | not met | not met | not a seed-expansion candidate (0/3) | not met | not a seed-expansion candidate (0/3) |
| CURBRO | L | not met | not met | not met | not a seed-expansion candidate (0/3) | not met | not a seed-expansion candidate (0/3) |
| CURBTSOT | P | not met | not met | not met | not a seed-expansion candidate (0/3) | not met | not a seed-expansion candidate (0/3) |
| CURBTSOT | L | not met | not met | not met | not a seed-expansion candidate (0/3) | not met | not a seed-expansion candidate (0/3) |

A seed-expansion candidate is not adoption, not a claim that all datasets improved and not universal improvement. RO and TSOT, and the two bases, are separate comparisons. Seeds 43 / 44 only by a later decision. Under the binding R2 Flickr is not evaluable for the semantic verdict, which is not evidence that the intervention worsened it. Passing a point-tolerance guard, or an s@10 interval that includes zero, is not proof of equivalence. The query bootstrap is not training-seed uncertainty. P(>= 1 shared label | d = 0) is a label-overlap proxy (unlabelled gallery items stay in its denominator), not confirmed-negative precision.
