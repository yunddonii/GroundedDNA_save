# Stage DA — reference ladder for the decoding AP (pre-note, written before any number)

Written 2026-11-24 17:24:38 KST. User request 2026-11-24: review two hypotheses about why no arm raised the decoding AP — (H1) frozen CLIP gives no clearly
axis-separated embedding and the limit carries to the end of the model; (H2) the decoding-AP evaluation does not show the intended contribution.
The logs hold the code-side readings (shuffled floor, text-OFF, CURRENT codon / codeword, G5 text-space partition, G1 token probes). They do
not hold the references below. This is a descriptive, training-free CPU diagnostic on the validation rows the decoder already uses (opt_train
rows to fit, train_all − opt_train rows to read). No test / official / sealed split, no GPU, no source change, no model forward, no verdict.

## Readings (per dataset, per axis; the decoder's own vocabulary, labels and `decode_slot`, alpha 1, min support 10, PYTHONHASHSEED 0)
- R0 prior: every image gets the same code, so the table is the smoothed training word frequency. The metric's value with no image information.
- Rr random: a random 64-state code (seed 0) for training and held-out rows. Harness control: must be near R0, not above the informed rows.
- Rc CLIP-kmeans: k-means (64, n_init 4, seed 0) on the L2-normalised frozen CLIP global image feature, fitted on training rows; one code per
  image, read for every axis. A text-free, training-free 64-state code from the backbone alone.
- Rs CLIP-semantic: ridge (alpha 10, standardised feature) from the frozen CLIP global feature to the axis's word indicators, fitted on training
  rows; k-means (64) on the predicted word scores; held-out rows assigned from their predicted scores (image-only). The G5 P2 construction with
  the frozen feature in place of the trained slot token.
- Rp CLIP-probe: the same ridge's scores ranked directly (G1's `ap_rows`). Not bounded by 64 states.
- Ro label-oracle: k-means (64) on the training rows' true word indicators; held-out rows assigned by their TRUE indicators. A reference for
  what a 64-cell lookup can reach when the cells follow the axis's words exactly (uses held-out labels: an upper reference, not a method).
- Parity: n_train, n_heldout and vocabulary sizes must equal the stored CURRENT seed-42 decoding file of the dataset; otherwise stop.

## How the numbers will be read (fixed here)
- H2 side: the span R0 → Ro is the metric's usable range at 64 states. The stored text-OFF and CURRENT own-slot values are placed in it. A
  narrow span, or CURRENT close to Ro, means the metric has little room left; CURRENT far below Ro means the room exists and was not reached.
- H1 side: if Rs (frozen CLIP + a linear map learned from captions + 64 cells) is at or above CURRENT's own-slot codeword AP on an axis, the
  frozen backbone is not what caps that axis at this budget. If Rp is low on an axis relative to the other axes and to Ro, the backbone's
  content limits that axis.
- Limits: caption words are VLM pseudo-labels; one k-means seed; the global feature only (not patch tokens); these references are not
  retrieval codes and say nothing about mAP@R, collisions or slot specificity.
