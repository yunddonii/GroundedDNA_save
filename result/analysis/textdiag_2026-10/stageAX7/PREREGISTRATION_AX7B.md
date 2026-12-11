# Stage AX7B — v7b caption pilot (pre-registration, written before any v7b generation)

Origin: user order 2026-12-02 night, verbatim: "v7b로 세 데이터셋 pilot 다시 진행하자. 이때 우리가 v6 프롬프트를 설계하면서 유사도 관련해서 고려했던
점들을 PROJECT_LOG/MODI_PROJECT_LOG 파일에 기록된 사항들을 바탕으로 v7b에서도 규칙 설계에 반영하도록 유의해."
Prompt stageAX7/prompt_v7b.txt (sha a8802f07); generator tools/qwen3_axes_v7b.py (= v7 generator + prompt_v7b + VERSION axes_v7b + a kept
"<...>" placeholder counts as a bad field). Same 500 opt_train rows per dataset as v7 (default_rng(20261202)); greedy, plus a sampled run
(--sample_seed 1, T .7, top-p .9) on the same rows for G4, as in the v6 pilot (addendum S).

## v6 lessons carried into the rules (MODI 2026-10-20 / 10-21, 10-09; stageV6/PREREGISTRATION.md addendum S)
- Each fact in one field; nouns are not repeated across fields (10-20: the activity field named the other object in half of the images and
  the scene listed countable objects; v6 cut cross-field noun overlap to <= .05). v7 allowed repeating the partner noun; v7b does not.
- Activity = noun-free verb phrase; verb-like relations (holding, riding, carrying, leaning) keep the meaning without the object; a state for
  things that do not act; pose words only when nothing else (pose-only ceiling, few-state risk).
- Main entity without verbs, held objects or place; at most one colour word, main entity only; no mood / camera words; never none / empty.
- Setting = place + spread-out surfaces; countable things, sky / weather / time / light belong elsewhere.
- Similarity goal (10-09 S2 full captions): lower IMAGE EXCESS (within-image cross-axis caption cosine minus cross-image same-axis-pair
  cosine), not lower raw cosine: short generic phrases raise raw cosine while the four captions share less of their image.

## Gates (addendum S, adapted field names; each dataset)
- G1: rows with any problem after the retry <= .01 (empty, none, kept placeholder); median length inside the range: main 1-6, partner 2-6,
  activity 1-4, setting 2-6 words.
- G2: top-phrase share <= .30 and >= 20 distinct elements, every field (unknown phrases included; their shares also reported).
- G3: share of images on which two fields share a noun element <= .10, every one of the 6 field pairs (v6 noun rule, a3_v2_s2 elements).
- G4: partner-field greedy-vs-sampled element Jaccard >= the v6 bar (v3 secondary + .10): NUS .788, Flickr .810, COCO .846 (bars measured on the
  v6 pilot rows, seed 20261009, not these rows).
- G5: partner-field 5-fold CV AUC from cached visual_global >= the v6 bar (v3 secondary): NUS .769, Flickr .767, COCO .795.
- G6: pose-only share of the activity field <= .50 (addendum S word rule).

## Reported readings (no gate), v7b vs v7 vs v6 on the same rows
1. image excess (raw, and after the v6 per-slot whitening of each dataset's cache) and raw within-image cross-field cosine (CLIP ViT-B/16 text);
   axis identification (chance .25); the same readings recomputed for v7 (post hoc for v7, labelled);
2. unknown shares; 'plain backdrop' share; top-10 genericness;
3. COCO only: human-caption mention proxy per field, main = consensus first object, partner = rule-derived human second object, colour / clothing
   in main (as AX7).
Reading: the pilot informs the user's decision (full generation, or another version). No retrieval / collision effect is measured.
