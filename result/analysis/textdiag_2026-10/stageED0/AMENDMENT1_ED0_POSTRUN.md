# ED0 amendment 1 (2026-12-07, written AFTER the 18-state run; PREREGISTRATION_ED0.md 6eeb4902 is unchanged)

Supervision 78 reviewed the initial prereg while the run was already launched (15:35:55; finished 15:38:14, rc 0, 139 s). Its review
arrived after the launch. This amendment re-labels the reporting to the supervision definition; no threshold or statistic is changed
after the results, and the 18-state outputs are kept.
1. Primary = the 6 states of the reviewed definition (s42; COCO e044 / e059, NUS and Flickr e009 / e059), route B only. s43 / s44 and
   route A are supplementary with separate denominators (route A: the loss reads the bank after both views' EMA writes, the stored
   indices come from the pre-write bank).
2. Required gate for route B (was "reported, not a gate" in prereg sec. 4): Euclidean argmin recomputed on the same bank / support /
   tokens equals the frozen-bank lookup. Result: 0 differences in all 18 states x 4 slots (image and captioned text), so "cosine mode !=
   stored index" equals "cosine mode != Euclidean mode on the same bank" here.
3. Added for the 6 primary states (ed0_ties.py, same route B, reproduces ed0 counts in 24/24 slot-states): non-finite and zero-norm
   tokens, exact / near ties of cosine and Euclidean top-1 vs top-2. All 0.
4. Wording: "<= .05 -> mismatch not active in practice" is replaced by "low confidence-weighted mode disagreement on these sampled
   states". Neither .05 nor .20 shows semantic harm or harmlessness, and a different argmax does not show that a Euclidean loss would
   improve retrieval, codon reading, SR or grounding. W is descriptive (not the loss value, not a share of the gradient).
5. The confidence convention is the source's: conf = 1 - H(p_t) / log K with K = 64 (all 64 codewords active in every slot / state).
