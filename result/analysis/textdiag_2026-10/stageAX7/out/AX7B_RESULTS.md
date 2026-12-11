# AX7B — v7b caption pilot: gates G1-G6 (addendum S rules, AX7B mapping) and readings, v7b vs v7 vs v6 on the same 500 opt_train rows per dataset

Wording: support / mention values are proxies, not error rates; cosine and excess differences are descriptive; no cause is attributed without a controlled comparison. v7 readings are post hoc (labelled). Helper sha256 (first 16): {'stageV6/pilot_v6_eval.py': '55b43cfd900efb9b', 'stagePD/diag6/pilot_slot2_eval.py': 'fac38294fd5dbca9', 'stageS2/validate_pilot.py': '40547c8f99e32e05', 'stageS2/pilot_diagnostics.py': 'b827dbaa5d2d4bb1', 'stageS2/a3_v2_s2.py': 'bf2150ac78430848', 'a3_v2.py': '4cc79e60dd3ee00f', 'stageAX7/ax7_analyse.py': 'aa419c986d1998de', 'stageAX/ax_lex.py': 'a7c8c561ebf80781', 'stageAX/ax_fieldstats.py': '293124cc3e31bff0'}

## mscoco
rows: {'n_rows': 500, 'all_opt_train': True, 'equals_generator_draw(seed 20261202)': True}

**Gates (v7b)**: {'G1': True, 'G2': True, 'G3': False, 'G4': True, 'G5': True, 'G6': True} -> all pass: **False**
- G1 main: problem 0.0, median 2.0 in [1, 6]; partner: problem 0.0, median 4.0 in [2, 6]; activity: problem 0.0, median 1.0 in [1, 4]; setting: problem 0.0, median 2.0 in [2, 6] (sampled run problems 0.0)
- G2 main: top 'man' 0.072, distinct 191, unknown {'exact': 0.0, 'deviation': 0.0}; partner: top 'no other object clearly visible' 0.138, distinct 151, unknown {'exact': 0.138, 'deviation': 0.0}; activity: top 'standing' 0.238, distinct 130, unknown {'exact': 0.0, 'deviation': 0.0}; setting: top 'grass field' 0.096, distinct 187, unknown {'exact': 0.0, 'deviation': 0.0}
- G3 main~partner 0.052 [('motorcycle', 5), ('umbrella', 2)]; main~activity 0.002 [('toothbrush', 1)]; main~setting 0.016 [('train', 5), ('kitchen', 2)]; partner~activity 0.038 [('hanging', 3), ('tenni', 3)]; partner~setting 0.144 FAIL [('table', 8), ('tenni', 7)]; activity~setting 0.01 [('tenni', 2), ('plate', 1)]
  - G3 diagnostic, rows without unknown phrases: main~partner 0.0603; main~activity 0.002; main~setting 0.016; partner~activity 0.0441; partner~setting 0.1671; activity~setting 0.01
- G4 partner Jaccard 0.884 vs bar 0.846 (exact phrase agreement 0.794); diagnostic, rows without the unknown phrase in either run: {'n': 428, 'partner_jaccard': 0.8762}
- G5 partner AUC 0.8924 (8 elements) vs bar 0.795; elements [('clearly', 0.823), ('next', 0.6916), ('skateboard', 0.9978), ('table', 0.895), ('racket', 1.0), ('bat', 0.9986), ('bench', 0.7592), ('ski', 0.9741)]
- G6 pose-only 0.378
- diagnostic (not the fixed rule): partner head noun after stripping a multi-word link: {'rows_with_multiword_link': 0.118, 'head_noun_is_next': 0.118, 'jaccard': 0.888, 'auc': 0.9234, 'n_elements': 8}
- context (same rows, not gates): v6 {'G2_top_phrase_share': {'primary_object': 0.02, 'other_object': 0.092, 'action': 0.182, 'scene_type': 0.05}, 'G3_noun_shared': {'primary_object~other_object': 0.054, 'primary_object~action': 0.002, 'primary_object~scene_type': 0.02, 'other_object~action': 0.002, 'other_object~scene_type': 0.076, 'action~scene_type': 0.0}, 'G6_pose_only': 0.298}
- context: v7 {'G2_top_phrase_share': {'main_entity': 0.084, 'partner': 0.12, 'activity_state': 0.074, 'setting': 0.06}, 'G3_noun_shared': {'main_entity~partner': 0.06, 'main_entity~activity_state': 0.056, 'main_entity~setting': 0.038, 'partner~activity_state': 0.218, 'partner~setting': 0.2, 'activity_state~setting': 0.23}, 'G6_pose_only': 0.092}

**Similarity** (CLIP ViT-B/16 text; whitened = per-slot v6 cache whitening text_whiten_v6c1f_perSlot_optTrain.npz, gamma .25; encoder check {'max_abs_diff': 0.0039, 'mean_cos': 1.0})
| row set | version | raw within | raw excess | raw axis-id | whitened within | whitened excess | whitened axis-id |
|---|---|---|---|---|---|---|---|
| all_500_rows | v6 | 0.7027 | 0.0216 | 0.872 | 0.0538 | 0.0534 | 0.309 |
| all_500_rows | v7b | 0.732 | 0.0254 | 0.925 | 0.0517 | 0.0518 | 0.621 |
| all_500_rows | v7_post_hoc_empty_as_missing | 0.7328 | 0.0494 | 0.8589 | 0.0925 | 0.0896 | 0.7282 |
| v7_filled_rows(n=440) | v6 | 0.6985 | 0.0194 | 0.875 | 0.0512 | 0.0511 | 0.2773 |
| v7_filled_rows(n=440) | v7b | 0.7292 | 0.025 | 0.9148 | 0.051 | 0.0513 | 0.6136 |
| v7_filled_rows(n=440) | v7_post_hoc | 0.7309 | 0.0488 | 0.8386 | 0.09 | 0.0864 | 0.7148 |

unknown (v7b): {'main': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0, 'deviations': []}, 'partner': {'exact': 0.138, 'deviation': 0.0, 'empty': 0.0, 'deviations': []}, 'activity': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0, 'deviations': []}, 'setting': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0, 'deviations': []}}
unknown (v7): {'main': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0, 'deviations': []}, 'partner': {'exact': 0.058, 'deviation': 0.03, 'empty': 0.12, 'deviations': [('not identifiable', 15)]}, 'activity': {'exact': 0.0, 'deviation': 0.074, 'empty': 0.01, 'deviations': [('not identifiable', 37)]}, 'setting': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0, 'deviations': []}}
plain backdrop: {'v7b': 0.018, 'v7': 0.018, 'v6': 0.042}
top-10 genericness: {'main': {'v7b_top10': 0.298, 'v7_top10': 0.366, 'v6_top10': 0.124, 'v7b_top3': [('man', 0.072), ('woman', 0.064), ('person', 0.044)]}, 'partner': {'v7b_top10': 0.256, 'v7_top10': 0.324, 'v6_top10': 0.316, 'v7b_top3': [('no other object clearly visible', 0.138), ('on a skateboard', 0.024), ('with a tennis racket', 0.018)]}, 'activity': {'v7b_top10': 0.596, 'v7_top10': 0.202, 'v6_top10': 0.564, 'v7b_top3': [('standing', 0.238), ('sitting', 0.088), ('parked', 0.088)]}, 'setting': {'v7b_top10': 0.298, 'v7_top10': 0.242, 'v6_top10': 0.242, 'v7b_top3': [('grass field', 0.096), ('city street', 0.04), ('snowy mountain slope', 0.024)]}}

### coco_human_v7b_vs_v6 (human captions of the same opt_train images, first five)
- mention proxy main: new >=1 0.676 / >=2 0.518 (skipped unknown/empty 0); v6 >=1 0.556 / >=2 0.419
- mention proxy partner: new >=1 0.647 / >=2 0.461 (skipped unknown/empty 69); v6 >=1 0.666 / >=2 0.448
- mention proxy activity: new >=1 0.622 / >=2 0.423 (skipped unknown/empty 0); v6 >=1 0.632 / >=2 0.44
- mention proxy setting: new >=1 0.379 / >=2 0.174 (skipped unknown/empty 0); v6 >=1 0.345 / >=2 0.16
- main: object class detected {'share': 0.968, 'n': 500} -> = consensus first {'share': 0.877, 'n': 479}; v6 primary detected {'share': 0.962, 'n': 500} -> {'share': 0.887, 'n': 477}
- partner: object class detected {'share': 0.634, 'n': 500} -> = human second (both exist) {'share': 0.593, 'n': 268}, named by >=1 human {'share': 0.89, 'n': 317}; v6 other detected {'share': 0.792, 'n': 500} -> {'share': 0.433, 'n': 305}, >=1 human {'share': 0.841, 'n': 396}; human second exists 0.692
- main appearance: {'v7': {'colour': 0.51, 'material': 0.038, 'size': 0.008, 'clothing_or_hair': 0.122, 'any_appearance': 0.56, 'supplementary_age_gender_word': 0.306, 'n': 500}, 'v6_primary': {'colour': 0.576, 'material': 0.042, 'size': 0.022, 'clothing_or_hair': 0.348, 'any_appearance': 0.69, 'supplementary_age_gender_word': 0.378, 'n': 500}}
- setting object noun (noun count): {'v7': {'with_object_noun': 0.202, 'excl_structure_plant': 0.178, 'n': 500}, 'v6_scene': {'with_object_noun': 0.166, 'excl_structure_plant': 0.142, 'n': 500}}; posture: {'v7': {'posture_only': 0.416, 'first_verb_posture': 0.416, 'no_verb_by_rule': 0.032, 'n': 500}, 'v6_action': {'posture_only': 0.336, 'first_verb_posture': 0.336, 'no_verb_by_rule': 0.042, 'n': 500}}

### coco_human_v7_vs_v6(post hoc, as AX7) (human captions of the same opt_train images, first five)
- mention proxy main: new >=1 0.768 / >=2 0.623 (skipped unknown/empty 0); v6 >=1 0.556 / >=2 0.419
- mention proxy partner: new >=1 0.647 / >=2 0.448 (skipped unknown/empty 104); v6 >=1 0.666 / >=2 0.448
- mention proxy activity: new >=1 0.621 / >=2 0.424 (skipped unknown/empty 42); v6 >=1 0.632 / >=2 0.44
- mention proxy setting: new >=1 0.383 / >=2 0.167 (skipped unknown/empty 0); v6 >=1 0.345 / >=2 0.16
- main: object class detected {'share': 0.95, 'n': 500} -> = consensus first {'share': 0.901, 'n': 473}; v6 primary detected {'share': 0.962, 'n': 500} -> {'share': 0.887, 'n': 477}
- partner: object class detected {'share': 0.546, 'n': 500} -> = human second (both exist) {'share': 0.637, 'n': 234}, named by >=1 human {'share': 0.897, 'n': 273}; v6 other detected {'share': 0.792, 'n': 500} -> {'share': 0.433, 'n': 305}, >=1 human {'share': 0.841, 'n': 396}; human second exists 0.692
- main appearance: {'v7': {'colour': 0.248, 'material': 0.036, 'size': 0.018, 'clothing_or_hair': 0.044, 'any_appearance': 0.306, 'supplementary_age_gender_word': 0.248, 'n': 500}, 'v6_primary': {'colour': 0.576, 'material': 0.042, 'size': 0.022, 'clothing_or_hair': 0.348, 'any_appearance': 0.69, 'supplementary_age_gender_word': 0.378, 'n': 500}}
- setting object noun (noun count): {'v7': {'with_object_noun': 0.23, 'excl_structure_plant': 0.186, 'n': 500}, 'v6_scene': {'with_object_noun': 0.166, 'excl_structure_plant': 0.142, 'n': 500}}; posture: {'v7': {'posture_only': 0.297, 'first_verb_posture': 0.308, 'no_verb_by_rule': 0.033, 'n': 458}, 'v6_action': {'posture_only': 0.336, 'first_verb_posture': 0.336, 'no_verb_by_rule': 0.042, 'n': 500}}

## nuswide
rows: {'n_rows': 500, 'all_opt_train': True, 'equals_generator_draw(seed 20261202)': True}

**Gates (v7b)**: {'G1': True, 'G2': False, 'G3': False, 'G4': True, 'G5': False, 'G6': False} -> all pass: **False**
- G1 main: problem 0.0, median 2.0 in [1, 6]; partner: problem 0.0, median 5.0 in [2, 6]; activity: problem 0.0, median 1.0 in [1, 4]; setting: problem 0.0, median 2.0 in [2, 6] (sampled run problems 0.0)
- G2 main: top 'group of people' 0.038, distinct 232, unknown {'exact': 0.016, 'deviation': 0.0}; partner: top 'no other object clearly visible' 0.588, distinct 88, unknown {'exact': 0.588, 'deviation': 0.0}; activity: top 'standing' 0.452, distinct 76, unknown {'exact': 0.016, 'deviation': 0.004}; setting: top 'grass field' 0.096, distinct 150, unknown {'exact': 0.0, 'deviation': 0.0}
- G3 main~partner 0.018 [('boat', 4), ('fire', 1)]; main~activity 0.018 [('identifiable', 8), ('frozen', 1)]; main~setting 0.03 [('mountain', 8), ('snowy', 6)]; partner~activity 0.006 [('water', 1), ('hand', 1)]; partner~setting 0.116 FAIL [('water', 13), ('grass', 7)]; activity~setting 0.006 [('water', 2), ('frozen', 1)]
  - G3 diagnostic, rows without unknown phrases: main~partner 0.0437; main~activity 0.002; main~setting 0.0305; partner~activity 0.0146; partner~setting 0.2816; activity~setting 0.0061
- G4 partner Jaccard 0.872 vs bar 0.788 (exact phrase agreement 0.804); diagnostic, rows without the unknown phrase in either run: {'n': 191, 'partner_jaccard': 0.8115}
- G5 partner AUC 0.7243 (3 elements) vs bar 0.769; elements [('clearly', 0.7095), ('next', 0.6554), ('water', 0.8081)]
- G6 pose-only 0.524
- diagnostic (not the fixed rule): partner head noun after stripping a multi-word link: {'rows_with_multiword_link': 0.102, 'head_noun_is_next': 0.1, 'jaccard': 0.868, 'auc': 0.7167, 'n_elements': 2}
- context (same rows, not gates): v6 {'G2_top_phrase_share': {'primary_object': 0.028, 'condition': 0.16, 'action': 0.232, 'scene_type': 0.096}, 'G3_noun_shared': {'primary_object~condition': 0.012, 'primary_object~action': 0.006, 'primary_object~scene_type': 0.05, 'condition~action': 0.002, 'condition~scene_type': 0.022, 'action~scene_type': 0.01}, 'G6_pose_only': 0.32}
- context: v7 {'G2_top_phrase_share': {'main_entity': 0.078, 'partner': 0.63, 'activity_state': 0.162, 'setting': 0.054}, 'G3_noun_shared': {'main_entity~partner': 0.01, 'main_entity~activity_state': 0.006, 'main_entity~setting': 0.026, 'partner~activity_state': 0.086, 'partner~setting': 0.118, 'activity_state~setting': 0.222}, 'G6_pose_only': 0.262}

**Similarity** (CLIP ViT-B/16 text; whitened = per-slot v6 cache whitening text_whiten_v6f_perSlot_optTrain.npz, gamma .25; encoder check {'max_abs_diff': 0.0038, 'mean_cos': 1.0})
| row set | version | raw within | raw excess | raw axis-id | whitened within | whitened excess | whitened axis-id |
|---|---|---|---|---|---|---|---|
| all_500_rows | v6 | 0.6978 | 0.0171 | 0.915 | 0.0393 | 0.039 | 0.39 |
| all_500_rows | v7b | 0.7441 | 0.0165 | 0.843 | 0.0415 | 0.0356 | 0.651 |
| all_500_rows | v7_post_hoc_empty_as_missing | 0.7441 | 0.0396 | 0.7823 | 0.0876 | 0.0825 | 0.6832 |
| v7_filled_rows(n=185) | v6 | 0.6869 | 0.0181 | 0.9538 | 0.0399 | 0.0386 | 0.3614 |
| v7_filled_rows(n=185) | v7b | 0.7417 | 0.0215 | 0.875 | 0.0536 | 0.0438 | 0.75 |
| v7_filled_rows(n=185) | v7_post_hoc | 0.7447 | 0.0425 | 0.8152 | 0.0913 | 0.0858 | 0.7446 |

unknown (v7b): {'main': {'exact': 0.016, 'deviation': 0.0, 'empty': 0.0, 'deviations': []}, 'partner': {'exact': 0.588, 'deviation': 0.0, 'empty': 0.0, 'deviations': []}, 'activity': {'exact': 0.016, 'deviation': 0.004, 'empty': 0.0, 'deviations': [('not identifiable', 2)]}, 'setting': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0, 'deviations': []}}
unknown (v7): {'main': {'exact': 0.078, 'deviation': 0.0, 'empty': 0.0, 'deviations': []}, 'partner': {'exact': 0.072, 'deviation': 0.036, 'empty': 0.63, 'deviations': [('not identifiable', 18)]}, 'activity': {'exact': 0.0, 'deviation': 0.068, 'empty': 0.088, 'deviations': [('not identifiable', 34)]}, 'setting': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0, 'deviations': []}}
plain backdrop: {'v7b': 0.046, 'v7': 0.05, 'v6': 0.096}
top-10 genericness: {'main': {'v7b_top10': 0.166, 'v7_top10': 0.308, 'v6_top10': 0.114, 'v7b_top3': [('group of people', 0.038), ('woman', 0.022), ('person', 0.018)]}, 'partner': {'v7b_top10': 0.66, 'v7_top10': 0.786, 'v6_top10': 0.748, 'v7b_top3': [('no other object clearly visible', 0.588), ('on water', 0.022), ('on calm water', 0.012)]}, 'activity': {'v7b_top10': 0.736, 'v7_top10': 0.486, 'v6_top10': 0.604, 'v7b_top3': [('standing', 0.452), ('parked', 0.088), ('floating', 0.034)]}, 'setting': {'v7b_top10': 0.37, 'v7_top10': 0.222, 'v6_top10': 0.218, 'v7b_top3': [('grass field', 0.096), ('sandy beach', 0.06), ('sandy ground', 0.05)]}}

## flickr25k
rows: {'n_rows': 500, 'all_opt_train': True, 'equals_generator_draw(seed 20261202)': True}

**Gates (v7b)**: {'G1': True, 'G2': False, 'G3': False, 'G4': True, 'G5': False, 'G6': True} -> all pass: **False**
- G1 main: problem 0.0, median 2.0 in [1, 6]; partner: problem 0.0, median 4.0 in [2, 6]; activity: problem 0.0, median 1.0 in [1, 4]; setting: problem 0.0, median 2.0 in [2, 6] (sampled run problems 0.0)
- G2 main: top 'woman' 0.088, distinct 315, unknown {'exact': 0.002, 'deviation': 0.0}; partner: top 'no other object clearly visible' 0.416, distinct 150, unknown {'exact': 0.416, 'deviation': 0.0}; activity: top 'standing' 0.286, distinct 133, unknown {'exact': 0.004, 'deviation': 0.004}; setting: top 'plain backdrop' 0.172, distinct 193, unknown {'exact': 0.0, 'deviation': 0.0}
- G3 main~partner 0.028 [('woman', 3), ('child', 2)]; main~activity 0.004 [('identifiable', 1), ('open', 1)]; main~setting 0.016 [('graffiti', 1), ('textile', 1)]; partner~activity 0.01 [('tattoo', 1), ('cap', 1)]; partner~setting 0.102 FAIL [('surface', 12), ('floor', 5)]; activity~setting 0.006 [('water', 1), ('wall', 1)]
  - G3 diagnostic, rows without unknown phrases: main~partner 0.0479; main~activity 0.002; main~setting 0.016; partner~activity 0.0171; partner~setting 0.1747; activity~setting 0.006
- G4 partner Jaccard 0.898 vs bar 0.81 (exact phrase agreement 0.814); diagnostic, rows without the unknown phrase in either run: {'n': 284, 'partner_jaccard': 0.8838}
- G5 partner AUC 0.7395 (4 elements) vs bar 0.767; elements [('clearly', 0.7084), ('next', 0.6499), ('surface', 0.7445), ('chair', 0.8553)]
- G6 pose-only 0.442
- diagnostic (not the fixed rule): partner head noun after stripping a multi-word link: {'rows_with_multiword_link': 0.082, 'head_noun_is_next': 0.08, 'jaccard': 0.898, 'auc': 0.7694, 'n_elements': 3}
- context (same rows, not gates): v6 {'G2_top_phrase_share': {'primary_object': 0.014, 'condition': 0.178, 'action': 0.18, 'scene_type': 0.288}, 'G3_noun_shared': {'primary_object~condition': 0.008, 'primary_object~action': 0.002, 'primary_object~scene_type': 0.02, 'condition~action': 0.0, 'condition~scene_type': 0.022, 'action~scene_type': 0.004}, 'G6_pose_only': 0.318}
- context: v7 {'G2_top_phrase_share': {'main_entity': 0.088, 'partner': 0.374, 'activity_state': 0.074, 'setting': 0.14}, 'G3_noun_shared': {'main_entity~partner': 0.03, 'main_entity~activity_state': 0.022, 'main_entity~setting': 0.026, 'partner~activity_state': 0.118, 'partner~setting': 0.16, 'activity_state~setting': 0.148}, 'G6_pose_only': 0.186}

**Similarity** (CLIP ViT-B/16 text; whitened = per-slot v6 cache whitening text_whiten_v6f_perSlot_optTrain.npz, gamma .25; encoder check {'max_abs_diff': 0.0039, 'mean_cos': 1.0})
| row set | version | raw within | raw excess | raw axis-id | whitened within | whitened excess | whitened axis-id |
|---|---|---|---|---|---|---|---|
| all_500_rows | v6 | 0.6953 | 0.0133 | 0.937 | 0.0341 | 0.0335 | 0.3 |
| all_500_rows | v7b | 0.738 | 0.0184 | 0.858 | 0.0467 | 0.0409 | 0.601 |
| all_500_rows | v7_post_hoc_empty_as_missing | 0.7377 | 0.0387 | 0.7757 | 0.0838 | 0.0816 | 0.7444 |
| v7_filled_rows(n=313) | v6 | 0.6853 | 0.0125 | 0.9407 | 0.0308 | 0.0301 | 0.4006 |
| v7_filled_rows(n=313) | v7b | 0.7335 | 0.0218 | 0.9183 | 0.0551 | 0.0474 | 0.5865 |
| v7_filled_rows(n=313) | v7_post_hoc | 0.7341 | 0.0379 | 0.8381 | 0.0794 | 0.0758 | 0.7228 |

unknown (v7b): {'main': {'exact': 0.002, 'deviation': 0.0, 'empty': 0.0, 'deviations': []}, 'partner': {'exact': 0.416, 'deviation': 0.0, 'empty': 0.0, 'deviations': []}, 'activity': {'exact': 0.004, 'deviation': 0.004, 'empty': 0.0, 'deviations': [('not identifiable', 2)]}, 'setting': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0, 'deviations': []}}
unknown (v7): {'main': {'exact': 0.008, 'deviation': 0.0, 'empty': 0.0, 'deviations': []}, 'partner': {'exact': 0.094, 'deviation': 0.03, 'empty': 0.374, 'deviations': [('not identifiable', 15)]}, 'activity': {'exact': 0.0, 'deviation': 0.074, 'empty': 0.02, 'deviations': [('not identifiable', 37)]}, 'setting': {'exact': 0.0, 'deviation': 0.006, 'empty': 0.0, 'deviations': [('not identifiable', 3)]}}
plain backdrop: {'v7b': 0.172, 'v7': 0.14, 'v6': 0.288}
top-10 genericness: {'main': {'v7b_top10': 0.282, 'v7_top10': 0.366, 'v6_top10': 0.074, 'v7b_top3': [('woman', 0.088), ('man', 0.05), ('person', 0.042)]}, 'partner': {'v7b_top10': 0.49, 'v7_top10': 0.562, 'v6_top10': 0.706, 'v7b_top3': [('no other object clearly visible', 0.416), ('on a chair', 0.012), ('on a wooden surface', 0.012)]}, 'activity': {'v7b_top10': 0.604, 'v7_top10': 0.298, 'v6_top10': 0.492, 'v7b_top3': [('standing', 0.286), ('sitting', 0.076), ('lying', 0.056)]}, 'setting': {'v7b_top10': 0.378, 'v7_top10': 0.294, 'v6_top10': 0.356, 'v7b_top3': [('plain backdrop', 0.172), ('grass field', 0.042), ('wooden floor', 0.032)]}}

