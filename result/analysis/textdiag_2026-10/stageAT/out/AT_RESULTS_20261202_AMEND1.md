# AT_RESULTS_20261202 — wording addendum 1 (labels only; numbers and v1 files unchanged)

The v1 labels "where (H1-a side)" / "what is read (H1-b side)" are withdrawn as names: they read like causes. Renamed below.
f = (pc(A1) - pc(T2post)) / (pc(A1) - pc(teacher anchors)) is the share of the within-image anchor-similarity gap removed by
replacing the student attention with the teacher post-mask plan weights. It is not a retrieval / SR improvement rate. The
substituted teacher plan is itself broad and W_v was trained under the student's own attention, so T2 also changes the input
distribution of W_v: broad attention, the common component of the patch features and the value map are not separated.

`agree` = share of patches whose top slot in the TRAINING-MODE PRE-MASK plan built from the student anchors equals the top slot
of the caption (teacher) pre-mask plan (model output free_plan_agree). It is not deployment post-mask routing accuracy and not
semantic correctness.

| cell | closure f (s42 / s43 / s44) | renamed T2 reading | T1 reading |
|---|---|---|---|
| cur_coco | 0.104 / 0.156 / 0.154 | teacher-weight substitution reduced the anchor-similarity gap by <= 20 % in 3/3 seeds (incl. negative = more alike) | the three pre-registered conditions not met in 3/3 seeds at any scale |
| cur_nus | -0.333 / -0.227 / -0.356 | teacher-weight substitution reduced the anchor-similarity gap by <= 20 % in 3/3 seeds (incl. negative = more alike) | the three pre-registered conditions not met in 3/3 seeds at any scale |
| cur_flickr (reported only) | 0.045 / 0.066 / 0.096 | teacher-weight substitution reduced the anchor-similarity gap by <= 20 % in 3/3 seeds (incl. negative = more alike) | the three pre-registered conditions not met in 3/3 seeds at any scale |
| cpd_coco | -0.153 / -0.011 / -0.055 | teacher-weight substitution reduced the anchor-similarity gap by <= 20 % in 3/3 seeds (incl. negative = more alike) | the three pre-registered conditions not met in 3/3 seeds at any scale |
| cpd_nus | -0.318 / -0.49 / -0.516 | teacher-weight substitution reduced the anchor-similarity gap by <= 20 % in 3/3 seeds (incl. negative = more alike) | the three pre-registered conditions not met in 3/3 seeds at any scale |
| cpd_flickr (reported only) | -0.32 / -0.173 / -0.077 | teacher-weight substitution reduced the anchor-similarity gap by <= 20 % in 3/3 seeds (incl. negative = more alike) | the three pre-registered conditions not met in 3/3 seeds at any scale |

Observed directions (judged cells, CURRENT and CPD x COCO and NUS): T1 lowered cos to the teacher in all 36 (3 scales x 3 seeds
x 4 cells); T2post raised `agree` in all 12 checkpoints, while cos to the teacher rose on COCO and fell on NUS. These measures are
not combined into one semantic-quality change. Final 15-nt DNA SR / retrieval were not measured.
