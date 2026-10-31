# Interpretability metric names (user decision 2026-10-27)

Report names to use in every report to the user and in new MODI entries. Code keys and JSON fields stay unchanged; this table is the map.
Axes: **object** (C_primary_object), **slot-2 axis** (NUS / Flickr: condition, C_condition; COCO: other object, C_other_object), **action** (C_action), **scene** (C_scene_type).

| report name | short | old name / code key | meaning |
|---|---|---|---|
| Word-Match Pairs | — | lexical pair rule (a3_v2 / global_stratified `lexical`) | held-out image pairs whose axis-m captions share a key word |
| Own-Slot Lift | — | `lift_own` | how many times more often a word-match pair gets the same codon in slot m than a random pair does |
| Other-Slot Lift | — | `lift_other_mean` | the same lift averaged over the other three local slots |
| **Slot Specificity [axis]** | SlotSpec[axis] | R(m), `codon_R_<axis>` | log(Own-Slot Lift / Other-Slot Lift); > 0 = the axis's information sits in its own slot more than in the others |
| **Mean Slot Specificity** | SlotSpec[mean] | S4, `codon_S4` (+ `codon_S4ci`) | mean of the four Slot Specificity values, image-bootstrap CI |
| Object Slot Specificity | SlotSpec[object] | S_obj, `codon_Sobj` | object axis (COCO: mean of object and other-object) |
| Exclusive Slot Specificity [axis] | xSlotSpec[axis] | axis-exclusive R, `lexical_axis_exclusive` | Slot Specificity on pairs that match on this axis and on no other axis |
| Slot-Axis Matrix | — | slot × axis matrix (`slot_axis_matrix.py`) | lift of every slot for every axis's word-match pairs |
| **Code-to-Word AP** | Code2Word AP | codon → word decoding AP (`codon_word_decoding.py`, `own_slot`, `own_slot_advantage`) | how well a slot's codon predicts its axis's caption words on held-out images |
| **Train-Deploy Agreement** | TrainDeploy | d4d6 (`d4d6_*.py`) | share of images whose codeword is the same under caption routing (training) and caption-free routing (deployment) |
| **Unique Code Rate** | Unique | unique | share of distinct full codes |
| **Slot Similarity** | SlotSim | slot cos, deployed slot-token cosine | how alike the slot tokens are (lower = slots more distinct) |
| Dead Code Rate | Dead | dead | share of unused codewords |
| **Mask Hit Ratio** (COCO) | MaskHit | d7c router mass on GT mask / mask area | router mass on the named object's ground-truth mask, relative to chance (= 1) |
| **Object Entry Rate** (COCO) | ObjEntry | router_grounding mode D | probability that the named object's patches enter the named slot |
| Tag NMI | TagNMI | label nMI (`label_code_nmi.py`) | I(tag; slot codon) / H(tag) minus its mean over 5 tag shuffles (label-normalised MI = HuBERT PNMI / V-measure homogeneity form, not the symmetric NMI); tags such as sky / clouds / sunset |
| **Slot CLIPScore** (REQUIRED from the next experiment, user decision 2026-10-27; built + COCO-validated 2026-10-28: ρ with Object Entry Rate .91 / .87 over 18 runs) | SlotCLIPScore | `stageRA/slot_clipscore.py` `slot_clipscore` | own-axis minus other-axis caption score of the region a slot reads (router-weighted pooling of SigLIP 2 dense patch tokens), scorer SigLIP 2 (not the backbone), normalised so a same-size random region = 0 and the GT region = 1 (action: gap − random only); sanity: random router, shuffled captions, text-only baseline; scale inflated on CLIP-space-routed arms (compare across routing spaces by rank); design in docs/INTERPRETABILITY_METRICS_RELATED_WORK_2026-10-27.md §11.6, MODI 2026-10-28 |
| Text-OFF control | OFF | OFF | the same recipe trained without any text |
| Pass threshold | T | T | NUS .15, Flickr .10, COCO .18 |
| Specificity check | — | P1 | Mean Slot Specificity CI lower bound > 0 and ≥ 3 of 4 axes > 0 |
| Text-gain check | — | P2 | Object Slot Specificity − OFF ≥ T |
| Slot-2 check | — | P3 | slot-2 axis Slot Specificity > 0 and > OFF |
| Tag check | — | P4 | slot-2 Tag NMI > OFF |
| Permutation check | — | P5 | with the axes rotated in training, the object signal follows its caption to the new slot |

**Default report set (user choice 2026-10-27):** Slot Specificity per axis + Mean Slot Specificity; Code-to-Word AP; Train-Deploy Agreement;
Unique Code Rate + Slot Similarity; COCO only: Mask Hit Ratio / Object Entry Rate; plus Slot CLIPScore (required from the next experiment on; until its COCO validation passes it is reported as a plausibility reading, not a decision item). Retrieval (val mAP@R)
always. Add others when the experiment targets them (e.g. Object Slot Specificity for an object-axis change; Exclusive Slot Specificity when
co-occurrence may explain a change). Pass/keep verdicts still follow the pre-registered rule and are given in one line.

Related work, reading and differences per metric: `docs/INTERPRETABILITY_METRICS_RELATED_WORK_2026-10-27.md` (text branch 6d9764ba, main 3638b6f1).
