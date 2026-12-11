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

Mean P@6 over all eligible queries, CURRENT s42 / s43 / s44 vs text-OFF s42 / s43 / s44:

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
