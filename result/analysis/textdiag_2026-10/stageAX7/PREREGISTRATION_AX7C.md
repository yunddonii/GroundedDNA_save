# Stage AX7C — v7c caption pilot, COCO (pre-registration, written before any v7c generation and before the scorer reads any v7c output)

Origin: user order 2026-12-03 ~00:0x KST, verbatim item 2: "v7c pilot을 돌린 후 결과를 보고 다시 논의하자." Plan:
docs/research_supervision_20261031/v7c_plan_20261202.md v2 (supervision audit_v7c_plan_NDB_score_closure_20261202 applied).
Prompt stageAX7/prompt_v7c.txt (sha cdf57b76; v7b + C1 role priority partner vs supporting surface, C2 colour only to disambiguate, C3 one link word
on / with / beside / under); generator tools/qwen3_axes_v7c.py (v7b generator + prompt_v7c + VERSION axes_v7c + --rows_file).
Rows: old500 = the v6 / v7 / v7b COCO pilot rows (seed 20261202) -> greedy, paired descriptive readings (exploratory); fresh500 =
stageAX7/fresh500_coco_rows.json (sha 3caad7bf; opt_train minus old500, default_rng(20261203)) -> greedy + sampled (seed 1), screening verdict.
fresh500 is a pilot sample separate from the design rows, not a test set; it is not reused as a verdict set after any prompt revision.

## v7c-specific evaluation rules (fixed now; the shared parser and the v7 / v7b verdicts are unchanged)
- Partner element: strip the leading link phrase (single- or multi-word: on, with, beside, under, next to, holding, riding, carrying, in front of,
  behind, near, ...) and take the head noun of the remaining noun phrase (addendum-S noun rule); the unknown phrase is a separate state counted as
  coverage, never an element.
- G1: rows with a problem after the retry <= .01 (empty, none, kept placeholder); median length in range (main 1-6, partner 2-6, activity 1-4,
  setting 2-6 words).
- G2: top-phrase share <= .30 and >= 20 distinct elements, every field (unknown phrases included in the top-phrase share).
- G3: share of images on which two fields share a noun element <= .10, every one of the 6 field pairs (addendum-S noun rule; partner via the rule
  above). A lexical proxy: lower overlap alone is not semantic separation.
- G4: (i) partner noun stability = element Jaccard over rows where both greedy and sampled give a partner noun (denominator stated);
  (ii) unknown-state agreement over all 500 rows (reported). Provisional screening bar for (i): .846 (historical reference line, not the same
  measurement as the old G4).
- G5: rows with a partner noun; elements with >= 20 positive AND >= 20 negative rows; 5-fold CV AUC from cached visual_global (addendum-S cv_auc);
  if fewer than 5 such elements: "not evaluable" (not pass). Provisional screening bar .795 (historical reference line).
- G6: pose-only share of the activity field <= .50 (addendum-S rule).
- Reported (no gate): partner unknown share and partner class-detection (COCO human-caption rule, with conditional denominators); main colour /
  clothing-hair shares; setting with an object noun; image excess raw and with the reused v6 whitening (sensitivity); top-10 genericness;
  human-reading posture-only value (separate from G6). old500: v6 / v7b / v7c paired readings.
No bar or rule changes after any v7c value is seen. Passing = a pilot quality condition only; no retrieval / SR / collision claim.
