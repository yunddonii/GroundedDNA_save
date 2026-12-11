# TABLE_R7 — Amendment 2 (2026-11-23 23:26 KST): the axis guard and the reading of the redundancy and merging rows

Source: supervision completed-result audit of 2026-11-23 (R7 HPL / SDC). TABLE_R7.md (3782e35d…), TABLE_R7.json (edd1e0a2…) and TABLE_R7_AMEND1.md (3bdc9282…) are kept unchanged. Nothing was re-trained, re-extracted or re-scored: every value below is read from the stored comparison, usage and table files. The overall verdict does not change: both arms FAIL the reference screen and neither meets the candidacy on ≥ 2 of 3 datasets.

## 1. Axis guard of section 5 — what was pre-registered and what was computed

- Pre-registered text: "An axis whose patch share (HPL) or usage (SDC) falls together with its decoding or coverage blocks the candidacy."
- **HPL: the original guard is NA.** CURRENT has no patch-share reading, so a fall of the patch share cannot be evaluated. The usage comparison printed in TABLE_R7.md is an exploratory substitute, not the pre-registered check. HPL fails other necessary items on all three datasets, so the guard decides nothing.
- **SDC: the usage statistic and its cohort were not fixed in advance.** Two readings exist in the stored files, and they differ on NUS:
  - full opt_train DB (collision scorer, the form TABLE_R7.md used): codewords used by the slot below CURRENT;
  - first 1,000 opt_train rows (the stage's own usage scorer, `u2_usage.py`): codewords used below CURRENT.

| arm | dataset | used on the full DB, slots 1-4: CUR → arm | guard axes, full-DB reading | used on the first 1,000 rows: CUR → arm | perplexity, first 1,000 rows: CUR → arm | guard axes, first-1,000 reading |
|---|---|---|---|---|---|---|
| HPL | coco_T10W15 | 64,64,64,64 → 64,64,64,64 | none | 64,63,64,63 → 63,63,63,63 | 51.6,50.4,40.1,51.4 → 52.2,48.7,47.3,51.7 | action |
| HPL | nus_base | 64,63,64,64 → 64,64,64,64 | none | 64,63,64,64 → 64,64,63,64 | 54.1,54.6,49.0,55.4 → 55.4,53.4,50.4,52.8 | action |
| HPL | flickr25k_base | 62,60,60,62 → 64,64,63,64 | none | 60,59,57,61 → 64,63,63,64 | 53.4,51.4,50.3,55.6 → 57.6,52.3,54.1,56.2 | none |
| SDC | coco_T10W15 | 64,64,64,64 → 64,64,64,64 | none | 64,63,64,63 → 64,64,64,64 | 51.6,50.4,40.1,51.4 → 54.6,56.2,56.1,54.9 | none |
| SDC | nus_base | 64,63,64,64 → 64,63,64,64 | none | 64,63,64,64 → 63,63,62,64 | 54.1,54.6,49.0,55.4 → 51.6,48.2,44.4,53.6 | action |
| SDC | flickr25k_base | 62,60,60,62 → 64,64,64,64 | none | 60,59,57,61 → 63,64,63,63 | 53.4,51.4,50.3,55.6 → 53.3,44.0,48.2,53.2 | none |

- SDC NUS action under the first-1,000 reading: used 64 → 62, perplexity 49.0 → 44.4, decoding AP 0.64279 → 0.63924 (-0.00355): the guard is hit. Under the full-DB reading used is 64 → 64: no hit.

## 2. Candidacy as it should be read (replaces the last column and the "datasets meeting all" rows of TABLE_R7.md)

| arm | dataset | aggregate necessary items (precision ≥ 3, E1 ≥ 3, decoding, no-label, mAP, mechanism) | axis guard |
|---|---|---|---|
| HPL | coco_T10W15 | not met | NA (no CURRENT patch share); usage substitute is exploratory |
| HPL | nus_base | not met | NA (no CURRENT patch share); usage substitute is exploratory |
| HPL | flickr25k_base | not met | NA (no CURRENT patch share); usage substitute is exploratory |
| SDC | coco_T10W15 | not met | definition not fixed in advance: full-DB reading no hit, first-1,000 reading no hit |
| SDC | nus_base | met | definition not fixed in advance: full-DB reading no hit, first-1,000 reading hit (action) |
| SDC | flickr25k_base | not met | definition not fixed in advance: full-DB reading no hit, first-1,000 reading no hit |

- **HPL:** aggregate necessary items met on 0 / 3 datasets; guard NA. Not a candidate.
- **SDC:** aggregate necessary items met on 1 / 3 datasets (NUS). With the guard: conditionally 1 / 3 under the full-DB usage reading, 0 / 3 under the first-1,000 usage reading. The unconditional statement "SDC meets every section-5 item on 1 / 3 datasets" is withdrawn. Either way fewer than 2 datasets: not a candidate.
- No definition is chosen after the fact, and nothing is re-run to resolve the ambiguity.

## 3. How the redundancy rows are to be read

- AMI is a chance-adjusted, normalised dependence between two assignments: AMI = (MI − E[MI]) / (mean(H_a, H_b) − E[MI]). It is **not** a share of bits, of code positions or of "information held in common". A mean AMI of about .5 does not mean the slots share half of their code information.
- What is measured: over images, the dependence between the codeword IDs that two local slots of the same image receive. Not vector cosine, not similarity between images, not duplication in the final codons. db = opt_train rows, val = held-out rows; they are different cohorts.
- Natural co-occurrence of elements and noise both move it; a lower AMI alone is not a successful separation of meanings.
- Mean AMI db / val: CURRENT COCO .5009 / .4068, NUS .4797 / .3958, Flickr .5275 / .4439; HPL .4750 / .3784, .4692 / .3846, .4617 / .3529; SDC .6391 / .5555, .2887 / .2219, .5343 / .4149. On Flickr, SDC moves in opposite directions on db (up) and val (down).

## 4. Wording limits for SDC

- "No collapse" means only: on these rows no local slot's codeword marginal became constant (63–64 of 64 codewords used on the full DB, high entropy). It is not a proof that meanings, slots or the whole DNA did not degrade.
- Flickr unique codes K → RAW → final: CURRENT 2850 → 2509 → 2414, SDC 3177 → 2136 → 2045. More codeword → codon merging and less selective element sharing were observed together; the training cause is not separated. It is not shown that the E1 rise is entirely indiscriminate merging, nor that the codon head alone causes it (the supervision's reading of the stored decoding record: codeword-level decoding AP also falls on 3 of 4 axes).
- The no-shared-label collision rate uses coarse labels; it is a proxy and does not classify every such pair as semantically unrelated.
- The reconstruction readings (L_rec / L0, L_shuf − L_rec) concern the pre-VQ slot tokens only.
- SDC NUS must be reported with its action-axis loss: E1 .38694 → .23239, precision .19432 → .10189, U1 ×1.277, decoding AP .64279 → .63924.

## 5. Scope

These results concern the two fixed settings at seed 42. They do not refute hard pooling or feature-reconstruction objectives in general. R7 is closed: complete, not adopted; CURRENT stays the control.
