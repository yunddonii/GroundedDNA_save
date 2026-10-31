# Addendum P15B — P1-P5 on the global-first DNA (BIOG) next to the RAW readings (addenda W / X)

Same definitions and thresholds. N = the training checkpoint (--stop_after_epoch, 0-indexed: N9 = 10 epochs), not a DNA length; every code is 5 x 3 = 15 nt. P1-P4 on the final
training checkpoints (COCO N44, NUS / Flickr N9); P5 on the existing permutation arms (COCO N44, NUS N9, Flickr N4 only: the Flickr P5 reading does
not extend to the final N9 checkpoint as a permutation control).

| dataset | P1 RAW / BIOG | P2 RAW / BIOG (Δ S_obj per seed, BIOG) | P3 RAW / BIOG | P4 RAW / BIOG | P5 RAW / BIOG (R[slot4, primary] per seed, BIOG) |
|---|---|---|---|---|---|
| coco | PASS / PASS | PASS / PASS (+0.591 / +0.668 / +0.568) | PASS / PASS | PASS / PASS | FOLLOWS / FOLLOWS + slot-2 axis moves (+0.946 / +0.882 / +0.872) |
| nus | PASS / PASS | PASS / PASS (+0.667 / +1.125 / +0.530) | PASS / PASS | PASS / PASS | FOLLOWS / FOLLOWS + slot-2 axis moves (+0.772 / +0.441 / +0.787) |
| flickr25k | PASS / PASS | PASS / PASS (+1.013 / +0.570 / +0.907) | PASS / PASS | fail / fail | FOLLOWS / FOLLOWS + slot-2 axis moves (+0.706 / +0.683 / +0.848) |
