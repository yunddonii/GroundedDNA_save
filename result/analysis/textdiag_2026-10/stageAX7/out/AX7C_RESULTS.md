# AX7C — v7c caption pilot, MS-COCO (PREREGISTRATION_AX7C.md)

prereg 00809034, scorer e78cc941, rows file 3caad7bf, prompt cdf57b76; dry run: False
Wording: passing = a pilot quality condition only (no retrieval / SR / collision claim); G4 / G5 bars are provisional screening bars taken from historical reference lines (not the same measurement as the old G4 / G5); G3 is a lexical proxy; mention values are proxies, not error rates; cosine / excess differences are descriptive.

rows: old500 {'n_rows': 500, 'all_opt_train': True, 'equals_generator_draw(seed 20261202)': True}; fresh500 {'n_rows': 500, 'disjoint_from_old500': True, 'rule_reproduces_rows_file': True}

## fresh500 — screening verdict
**{'G1': 'pass', 'G2': 'pass', 'G3': 'pass', 'G4(i) provisional': 'pass', 'G5 provisional': 'not evaluable', 'G6': 'pass', 'all_pass': False}**

- G1: rows with a problem 0.0 (sampled run 0.0); median words main 2.0 in [1, 6]; partner 3.0 in [2, 6]; activity 1.0 in [1, 4]; setting 2.0 in [2, 6]
- G2: main top 'man' 0.128, distinct 192; partner top 'no other object clearly visible' 0.24, distinct 178; activity top 'standing' 0.25, distinct 112; setting top 'grass field' 0.08, distinct 171
- G3 (lexical proxy): main~partner 0.052; main~activity 0.004; main~setting 0.018; partner~activity 0.006; partner~setting 0.034; activity~setting 0.012
- G4 (i) noun stability 0.8737 over 380 rows where both runs give a noun (provisional bar 0.846); (ii) unknown-state agreement 0.982 over 500 rows; unknown share greedy 0.24 / sampled 0.222
- G5: not evaluable; mean AUC None over None elements (1 qualify with >= 20 pos / >= 20 neg among 380 rows with a partner noun; cap 15 applied: False); provisional bar 0.795; per element None
- G6: pose-only 0.444
- partner states {'noun': 0.76, 'unknown': 0.24}; first words [('with', 237), ('no', 120), ('on', 82), ('beside', 47), ('under', 13), ('hanging', 1)]

### fresh500 readings (no gate)
- unknown shares: {'main': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0}, 'partner': {'exact': 0.24, 'deviation': 0.0, 'empty': 0.0}, 'activity': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0}, 'setting': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0}}
- top-10 genericness: {'main_entity': 0.398, 'partner': 0.382, 'activity_state': 0.6, 'setting': 0.404}
- human captions (first five, n 500; human second object exists 0.73):
  - mention proxy: {'main': {'new': {'words': 847, 'in_ge1_human': 0.809, 'in_ge2_human': 0.612, 'rows_excluded_unknown_or_empty': 0}}, 'partner': {'new': {'words': 517, 'in_ge1_human': 0.687, 'in_ge2_human': 0.489, 'rows_excluded_unknown_or_empty': 120}}, 'activity': {'new': {'words': 546, 'in_ge1_human': 0.59, 'in_ge2_human': 0.401, 'rows_excluded_unknown_or_empty': 0}}, 'setting': {'new': {'words': 1071, 'in_ge1_human': 0.378, 'in_ge2_human': 0.21, 'rows_excluded_unknown_or_empty': 0}}}
  - main vs human: {'new': {'has_object_class': {'share': 0.964, 'n': 500}, 'class==human_consensus_first': {'share': 0.871, 'n': 480}, 'class_named_by_ge2_humans': {'share': 0.967, 'n': 482}}}
  - partner class detection and conditional agreement: {'new': {'has_object_class': {'share': 0.614, 'n': 500}, 'class==human_consensus_second(when both exist)': {'share': 0.49, 'n': 263}, 'class_named_by_ge1_human': {'share': 0.866, 'n': 307}, 'class_named_by_ge2_humans': {'share': 0.736, 'n': 307}, 'supplementary_same_class_as_main': {'share': 0.114, 'n': 298}}}
  - main appearance: {'new': {'colour': 0.246, 'material': 0.028, 'size': 0.002, 'clothing_or_hair': 0.038, 'any_appearance': 0.28, 'supplementary_age_gender_word': 0.306, 'n': 500}}
  - setting with an object noun (noun count): {'new': {'with_object_noun': 0.238, 'excl_structure_plant': 0.212, 'n': 500}}
  - posture, human-reading rule (separate from G6): {'new': {'posture_only': 0.482, 'first_verb_posture': 0.482, 'no_verb_by_rule': 0.056, 'n': 500}}
- similarity(whitening sensitivity: text_whiten_v6c1f_perSlot_optTrain.npz): v7c: raw within 0.7492, raw excess 0.0205, whitened excess 0.0431, axis-id raw 0.875 / whitened 0.63

## old500 — paired descriptive readings (exploratory; v6 / v7b / v7c on the same rows)
- v7c gate statistics (descriptive): problems 0.0; G2 top main 0.112; partner 0.238; activity 0.284; setting 0.106; G3 main~partner 0.036; main~activity 0.004; main~setting 0.018; partner~activity 0.01; partner~setting 0.042; activity~setting 0.01; G6 0.428; partner states {'noun': 0.76, 'unknown': 0.238, 'no_noun': 0.002}
- unknown shares: {'v7c': {'main': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0}, 'partner': {'exact': 0.238, 'deviation': 0.0, 'empty': 0.0}, 'activity': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0}, 'setting': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0}}, 'v7b': {'main': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0}, 'partner': {'exact': 0.138, 'deviation': 0.0, 'empty': 0.0}, 'activity': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0}, 'setting': {'exact': 0.0, 'deviation': 0.0, 'empty': 0.0}}}
- top-10 genericness: {'v7c': {'main_entity': 0.396, 'partner': 0.368, 'activity_state': 0.628, 'setting': 0.37}, 'v7b': {'main_entity': 0.298, 'partner': 0.256, 'activity_state': 0.596, 'setting': 0.298}, 'v6': {'primary_object': 0.124, 'other_object': 0.316, 'action': 0.564, 'scene_type': 0.242}}
- human captions v7c_vs_v6: partner {'new': {'has_object_class': {'share': 0.626, 'n': 500}, 'class==human_consensus_second(when both exist)': {'share': 0.605, 'n': 258}, 'class_named_by_ge1_human': {'share': 0.872, 'n': 313}, 'class_named_by_ge2_humans': {'share': 0.764, 'n': 313}, 'supplementary_same_class_as_main': {'share': 0.105, 'n': 304}}, 'v6': {'has_object_class': {'share': 0.792, 'n': 500}, 'class==human_consensus_second(when both exist)': {'share': 0.433, 'n': 305}, 'class_named_by_ge1_human': {'share': 0.841, 'n': 396}, 'class_named_by_ge2_humans': {'share': 0.732, 'n': 396}, 'supplementary_same_class_as_main': {'share': 0.238, 'n': 382}}}
  - main appearance {'new': {'colour': 0.26, 'material': 0.028, 'size': 0.014, 'clothing_or_hair': 0.04, 'any_appearance': 0.308, 'supplementary_age_gender_word': 0.28, 'n': 500}, 'v6': {'colour': 0.576, 'material': 0.042, 'size': 0.022, 'clothing_or_hair': 0.348, 'any_appearance': 0.69, 'supplementary_age_gender_word': 0.378, 'n': 500}}; setting object noun {'new': {'with_object_noun': 0.242, 'excl_structure_plant': 0.216, 'n': 500}, 'v6': {'with_object_noun': 0.166, 'excl_structure_plant': 0.142, 'n': 500}}; posture (human rule) {'new': {'posture_only': 0.452, 'first_verb_posture': 0.452, 'no_verb_by_rule': 0.03, 'n': 500}, 'v6': {'posture_only': 0.336, 'first_verb_posture': 0.336, 'no_verb_by_rule': 0.042, 'n': 500}}
  - mention proxy {'main': {'new': {'words': 853, 'in_ge1_human': 0.771, 'in_ge2_human': 0.617, 'rows_excluded_unknown_or_empty': 0}, 'v6': {'words': 1246, 'in_ge1_human': 0.556, 'in_ge2_human': 0.419, 'rows_excluded_unknown_or_empty': 0}}, 'partner': {'new': {'words': 508, 'in_ge1_human': 0.699, 'in_ge2_human': 0.516, 'rows_excluded_unknown_or_empty': 119}, 'v6': {'words': 605, 'in_ge1_human': 0.666, 'in_ge2_human': 0.448, 'rows_excluded_unknown_or_empty': 0}}, 'activity': {'new': {'words': 550, 'in_ge1_human': 0.609, 'in_ge2_human': 0.418, 'rows_excluded_unknown_or_empty': 0}, 'v6': {'words': 546, 'in_ge1_human': 0.632, 'in_ge2_human': 0.44, 'rows_excluded_unknown_or_empty': 0}}, 'setting': {'new': {'words': 1088, 'in_ge1_human': 0.419, 'in_ge2_human': 0.188, 'rows_excluded_unknown_or_empty': 0}, 'v6': {'words': 1320, 'in_ge1_human': 0.345, 'in_ge2_human': 0.16, 'rows_excluded_unknown_or_empty': 0}}}
- human captions v7b: partner {'new': {'has_object_class': {'share': 0.634, 'n': 500}, 'class==human_consensus_second(when both exist)': {'share': 0.593, 'n': 268}, 'class_named_by_ge1_human': {'share': 0.89, 'n': 317}, 'class_named_by_ge2_humans': {'share': 0.763, 'n': 317}, 'supplementary_same_class_as_main': {'share': 0.094, 'n': 310}}}
  - main appearance {'new': {'colour': 0.51, 'material': 0.038, 'size': 0.008, 'clothing_or_hair': 0.122, 'any_appearance': 0.56, 'supplementary_age_gender_word': 0.306, 'n': 500}}; setting object noun {'new': {'with_object_noun': 0.202, 'excl_structure_plant': 0.178, 'n': 500}}; posture (human rule) {'new': {'posture_only': 0.416, 'first_verb_posture': 0.416, 'no_verb_by_rule': 0.032, 'n': 500}}
  - mention proxy {'main': {'new': {'words': 1051, 'in_ge1_human': 0.676, 'in_ge2_human': 0.518, 'rows_excluded_unknown_or_empty': 0}}, 'partner': {'new': {'words': 657, 'in_ge1_human': 0.647, 'in_ge2_human': 0.461, 'rows_excluded_unknown_or_empty': 69}}, 'activity': {'new': {'words': 574, 'in_ge1_human': 0.622, 'in_ge2_human': 0.423, 'rows_excluded_unknown_or_empty': 0}}, 'setting': {'new': {'words': 1193, 'in_ge1_human': 0.379, 'in_ge2_human': 0.174, 'rows_excluded_unknown_or_empty': 0}}}

| version | raw within | raw excess | raw axis-id | whitened within | whitened excess | whitened axis-id |
|---|---|---|---|---|---|---|
| v6 | 0.7027 | 0.0216 | 0.872 | 0.0538 | 0.0534 | 0.309 |
| v7b | 0.732 | 0.0254 | 0.925 | 0.0517 | 0.0518 | 0.621 |
| v7c | 0.75 | 0.0203 | 0.915 | 0.045 | 0.0438 | 0.642 |
