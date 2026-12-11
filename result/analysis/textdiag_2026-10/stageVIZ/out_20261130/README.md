# Interpretation figures, CURRENT seed 42 (2026-11-30, user order item 4)

All figures come from STORED validation codes (stageSR/out/codes_attempt2_20261125: final BIOG 15-nt, global-first projection).
- Population: validation queries vs the opt_train gallery (training images).
- Model: CURRENT, COCO e044 / NUS e009.
- No model was run. Images were read from the remote copy (0 missing). PNG and PDF of every figure; metadata in figs_record.json.

Rules fixed before any figure was looked at (make_figs.py, RNG seed 20261130):
- **Queries.** 4 random validation queries. COCO queries need O, A and L elements observed; NUS queries need >= 1 object and
  >= 1 scene label.
- **Ranking.** Nucleotide Hamming; ties broken by ONE fixed random permutation of the gallery.
- **Relevance (border colour).** Row 1 (full DNA): shares >= 1 dataset label. Slot rows: the SR axis of that slot (COCO
  slot1 O / slot3 A / slot4 L; NUS slot1 object / slot4 scene). NUS slot2 (condition) has no human label group: grey, not
  judged.
- **Codon dictionaries.** 3 random codons with >= 15 members in the training gallery; 8 random members each. Elements listed
  if count >= max(3, 20 % of members), ranked by lift.
- **Baseline.** Seed-42 E* validation codes (COCO CroVCA, NUS OH; best official baselines): native bits -> 15 bases -> DP
  projection to the same DNA constraints.

| file | content |
|---|---|
| fig1_<ds>_slot_retrieval_q1..q4 | Row 1 = deployed full-code retrieval. Rows 2-4 = DIAGNOSTIC retrieval by one slot's 3-nt codon only (not a deployment mode) |
| fig2_<ds>_codon_dict_slot* | Codon dictionary: what images share one slot codon (meaning set on training images) |
| fig3_<ds>_top10_vs_<baseline> | Standard top-10, CURRENT vs the best baseline, same queries and tie rule |
| p6_current_vs_off.json | Mean P@6 of every fig-1 row over ALL eligible queries (COCO 225, NUS 433), CURRENT vs text-OFF, 3 seeds |

**Correction (2026-12-01, supervision 1f).** The table below is the PRECISION AMONG JUDGED top-6 items: the denominator varies, and
queries whose top-6 holds no judged item are dropped (COCO 225 eligible, 219-225 used; NUS 433, 430-433 used). It is neither the
usual P@6 nor the SR P@6. The fixed-denominator reading is p6_fixed_denominator.json: denominator 6, every eligible query,
lower = yes/6, upper = (yes + unknown)/6, coverage = judged/6 (bounds given the human-label annotations). Input check: VIZ_INPUTCHECK_20261201.json.

| row (reading) | CURRENT s42 / s43 / s44 | text OFF s42 / s43 / s44 |
|---|---|---|
| COCO full DNA, lower (= upper, coverage 1) | .92 / .90 / .89 | .89 / .88 / .82 |
| COCO slot1 O, lower (= upper, coverage 1) | .83 / .83 / .84 | .64 / .70 / .68 |
| COCO slot3 A, lower | .20 / .20 / .21 | .15 / .15 / .12 |
| COCO slot3 A, upper | .60 / .58 / .62 | .63 / .62 / .62 |
| COCO slot3 A, coverage | .60 / .61 / .58 | .51 / .54 / .50 |
| COCO slot4 L, lower | .23 / .29 / .30 | .23 / .24 / .24 |
| COCO slot4 L, upper | .65 / .70 / .67 | .59 / .51 / .54 |
| NUS slot1 object, lower | .51 / .49 / .47 | .36 / .37 / .38 |
| NUS slot1 object, upper | .76 / .77 / .79 | .63 / .73 / .69 |
| NUS slot4 scene, lower | .64 / .66 / .69 | .60 / .63 / .57 |
| NUS slot4 scene, upper | .79 / .82 / .85 | .78 / .79 / .76 |

**Other notes (v2).**
- Fig 3 compares CURRENT final BIOG (global-first tie-break) with the baseline under the default DP projection. The constraint
  is the same; the projection objective and tie policy are not. It is NOT an identical-BIOG comparison.
- Images are centre-cropped squares for display, so surrounding detail can be hidden. Any detail-condition judgement must use
  the full image.
- Cases kept as shown, failures included:
  - NUS fig1 q1, slot 1: visually related sky / tree images are red because of the tree vs plants label difference. This is an
    annotation mismatch, not necessarily a semantic error.
  - COCO dog case: both models return dogs. Neither row shows that the action also matches.

Earlier reading — precision among judged top-6 items (variable denominator), CURRENT s42 / s43 / s44 vs text-OFF s42 / s43 / s44:

| row | CURRENT | text OFF |
|---|---|---|
| COCO full DNA | .92 / .90 / .89 | .89 / .88 / .82 |
| COCO slot1 O | .83 / .83 / .84 | .64 / .70 / .68 |
| COCO slot3 A | .31 / .25 / .34 | .20 / .24 / .18 |
| COCO slot4 L | .36 / .46 / .48 | .34 / .32 / .35 |
| NUS full DNA | .92 / .93 / .92 | .88 / .90 / .90 |
| NUS slot1 object | .62 / .64 / .63 | .48 / .51 / .50 |
| NUS slot4 scene | .75 / .76 / .79 | .71 / .72 / .67 |

Chance: COCO labels and O .42, A .10, L .06; NUS labels .56, object .21, scene .60.

Slot-only rankings are mostly exact-codon ties. Their P@6 depends on the tie permutation by a few points (NUS s42 slot1: .63
with the figure's permutation, .62 in the table).
