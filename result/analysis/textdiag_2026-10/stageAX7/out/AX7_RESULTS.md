# AX7 pilot results — axes_v7 vs v6 on the same 500 opt_train rows per dataset (pre-registered readings 1-6)

Readings are descriptive (no pass / fail) except the format gate. Support = mention proxy (the word appears in a human caption), not an error rate. Object nouns in the setting are noun counts, not errors.
Empty-field treatment (decided after the gate failure was seen, not pre-registered): empty / none-like values are their own category in readings 1, 2, 4; reading 3 primary = rows with all four v7 fields non-empty ('clean'), paired with v6 on the same rows, secondary = all rows with '' encoded as is; reading 5 skips empty or unknown values per field.

## mscoco
rows: {'n_rows': 500, 'all_opt_train': True, 'equals_generator_draw(seed 20261202)': True}
**format gate**: n=500, retried=72 (fixed by retry 12), bad after retry=60 (recheck 60), share 0.12 -> gate <= 1 %: **False**; empty/none by field {'main': 0, 'partner': 60, 'activity': 5, 'setting': 0}; prompt sha ok True; clean rows 440

| field | empty/none | unknown exact phrase | unknown deviation | deviations (top) |
|---|---|---|---|---|
| main | 0.0 | 0.0 | 0.0 | [] |
| partner | 0.12 | 0.058 | 0.03 | [('not identifiable', 15)] |
| activity | 0.01 | 0.0 | 0.074 | [('not identifiable', 37)] |
| setting | 0.0 | 0.0 | 0.0 | [] |
plain backdrop: v7 setting 0.018 (contains 'backdrop' 0.022); v6 scene 0.042 (contains 0.044); rows with any v7 unknown phrase 0.156

| field (v6 field) | v7 top1 | v7 top10 | v6 top1 | v6 top10 | clean rows v7 / v6 top1, top10 | v7 top phrases | v6 top phrases |
|---|---|---|---|---|---|---|---|
| main (v6 primary_object) | 0.084 | 0.366 | 0.02 | 0.124 | 0.091, 0.375 / 0.02, 0.114 (n 440) | man 0.084; person 0.072; group of people 0.062 | giraffe 0.02; person in blue jacket 0.016; white toilet 0.014 |
| partner (v6 other_object) | 0.12 | 0.324 | 0.092 | 0.316 | 0.066, 0.243 / 0.095, 0.316 (n 440) | <empty> 0.12; no other object clearly visible 0.058; not identifiable 0.03 | person 0.092; table 0.05; building 0.034 |
| activity (v6 action) | 0.074 | 0.202 | 0.182 | 0.564 | 0.075, 0.211 / 0.168, 0.561 (n 440) | not identifiable 0.074; standing 0.028; standing upright 0.022 | standing 0.182; parked 0.108; sitting 0.078 |
| setting (v6 scene_type) | 0.06 | 0.242 | 0.05 | 0.242 | 0.055, 0.239 / 0.048, 0.241 (n 440) | grass field 0.06; city street 0.034; wooden table surface 0.022 | city street 0.05; plain backdrop 0.042; bathroom with tiled floor 0.028 |

**CLIP text cosine** (raw ViT-B/16 text features, L2-normalised, mean of 6 field pairs per image)
- clean rows (n 440): v7 0.731 / v6 0.699; paired diff v7-v6 0.032 (95 % CI [0.027, 0.038], SD 0.061); share of images with v7 lower 0.302
- per field pair (v7 / v6): {'main~partner': [0.722, 0.687], 'main~activity': [0.727, 0.681], 'main~setting': [0.673, 0.627], 'partner~activity': [0.807, 0.782], 'partner~setting': [0.731, 0.715], 'activity~setting': [0.726, 0.698]}
- clean rows without any v7 unknown phrase: {'n': 366, 'v7_mean': 0.73, 'v6_mean': 0.696, 'paired_diff': 0.034}
- encoder check: v6 texts re-encoded here vs cache text_part (cosine): {'C_primary_object': {'mean': 1.0, 'min': 1.0}, 'C_other_object': {'mean': 1.0, 'min': 1.0}, 'C_action': {'mean': 1.0, 'min': 1.0}, 'C_scene_type': {'mean': 1.0, 'min': 1.0}}
- secondary, all rows with '' encoded as is (n 500): v7 0.734 / v6 0.703; diff 0.032 (95 % CI [0.026, 0.037])

**uncertainty coefficient** (U - shuffled, mean over 12 ordered pairs): all rows v7 0.116 / v6 0.092 (n 500); clean rows v7 0.116 / v6 0.089 (n 440)
- U(partner|main): 0.082 | v6 U(other_object|primary_object): 0.076
- U(activity|main): 0.17 | v6 U(action|primary_object): 0.143
- U(setting|main): 0.072 | v6 U(scene_type|primary_object): 0.068
- U(main|partner): 0.096 | v6 U(primary_object|other_object): 0.087
- U(activity|partner): 0.134 | v6 U(action|other_object): 0.046
- U(setting|partner): 0.101 | v6 U(scene_type|other_object): 0.081
- U(main|activity): 0.201 | v6 U(primary_object|action): 0.177
- U(partner|activity): 0.143 | v6 U(other_object|action): 0.051
- U(setting|activity): 0.102 | v6 U(scene_type|action): 0.095
- U(main|setting): 0.079 | v6 U(primary_object|scene_type): 0.09
- U(partner|setting): 0.118 | v6 U(other_object|scene_type): 0.098
- U(activity|setting): 0.097 | v6 U(action|scene_type): 0.095

### reading 5 (COCO; human captions of the same opt_train images, first five)
- support main: v7 >=1 0.768 / >=2 0.623 (rows skipped: unknown or empty 0); v6 >=1 0.556 / >=2 0.419
- support partner: v7 >=1 0.647 / >=2 0.448 (rows skipped: unknown or empty 104); v6 >=1 0.666 / >=2 0.448
- support activity: v7 >=1 0.621 / >=2 0.424 (rows skipped: unknown or empty 42); v6 >=1 0.632 / >=2 0.44
- support setting: v7 >=1 0.383 / >=2 0.167 (rows skipped: unknown or empty 0); v6 >=1 0.345 / >=2 0.16
- main_entity_vs_human: {'v7': {'has_object_class': {'share': 0.95, 'n': 500}, 'class==human_consensus_first': {'share': 0.901, 'n': 473}, 'class_named_by_ge2_humans': {'share': 0.973, 'n': 475}}, 'v6_primary': {'has_object_class': {'share': 0.962, 'n': 500}, 'class==human_consensus_first': {'share': 0.887, 'n': 477}, 'class_named_by_ge2_humans': {'share': 0.958, 'n': 481}}}
- partner_vs_human_second: {'v7': {'has_object_class': {'share': 0.546, 'n': 500}, 'class==human_consensus_second(when both exist)': {'share': 0.637, 'n': 234}, 'class_named_by_ge1_human': {'share': 0.897, 'n': 273}, 'class_named_by_ge2_humans': {'share': 0.769, 'n': 273}, 'supplementary_same_class_as_main': {'share': 0.074, 'n': 270}}, 'v6_other': {'has_object_class': {'share': 0.792, 'n': 500}, 'class==human_consensus_second(when both exist)': {'share': 0.433, 'n': 305}, 'class_named_by_ge1_human': {'share': 0.841, 'n': 396}, 'class_named_by_ge2_humans': {'share': 0.732, 'n': 396}, 'supplementary_same_class_as_main': {'share': 0.238, 'n': 382}}}
- human_consensus_second_exists: 0.692
- setting_with_object_noun(noun count, see note): {'v7': {'with_object_noun': 0.23, 'excl_structure_plant': 0.186, 'n': 500}, 'v6_scene': {'with_object_noun': 0.166, 'excl_structure_plant': 0.142, 'n': 500}}
- appearance_words_in_main_entity: {'v7': {'colour': 0.248, 'material': 0.036, 'size': 0.018, 'clothing_or_hair': 0.044, 'any_appearance': 0.306, 'supplementary_age_gender_word': 0.248, 'n': 500}, 'v6_primary': {'colour': 0.576, 'material': 0.042, 'size': 0.022, 'clothing_or_hair': 0.348, 'any_appearance': 0.69, 'supplementary_age_gender_word': 0.378, 'n': 500}}
- posture_in_activity: {'v7': {'posture_only': 0.297, 'first_verb_posture': 0.308, 'no_verb_by_rule': 0.033, 'n': 458}, 'v6_action': {'posture_only': 0.336, 'first_verb_posture': 0.336, 'no_verb_by_rule': 0.042, 'n': 500}}

**cost**: {'gen_loop_img_per_s': 1.24, 'gen_loop_seconds': 402, 'images': 500, 'log_retried': 72, 'log_still_bad': 60, 'gpu': '0', 'rc': '0', 'wall_seconds_incl_load': 485, 'wall_img_per_s': 1.031, 'note': '3 jobs ran at the same time on GPUs 0 / 1 / 2 (one dataset each); batch 8, greedy, bf16'}

## nuswide
rows: {'n_rows': 500, 'all_opt_train': True, 'equals_generator_draw(seed 20261202)': True}
**format gate**: n=500, retried=335 (fixed by retry 20), bad after retry=315 (recheck 315), share 0.63 -> gate <= 1 %: **False**; empty/none by field {'main': 0, 'partner': 315, 'activity': 44, 'setting': 0}; prompt sha ok True; clean rows 185

| field | empty/none | unknown exact phrase | unknown deviation | deviations (top) |
|---|---|---|---|---|
| main | 0.0 | 0.078 | 0.0 | [] |
| partner | 0.63 | 0.072 | 0.036 | [('not identifiable', 18)] |
| activity | 0.088 | 0.0 | 0.068 | [('not identifiable', 34)] |
| setting | 0.0 | 0.0 | 0.0 | [] |
plain backdrop: v7 setting 0.05 (contains 'backdrop' 0.058); v6 scene 0.096 (contains 0.096); rows with any v7 unknown phrase 0.238

| field (v6 field) | v7 top1 | v7 top10 | v6 top1 | v6 top10 | clean rows v7 / v6 top1, top10 | v7 top phrases | v6 top phrases |
|---|---|---|---|---|---|---|---|
| main (v6 primary_object) | 0.078 | 0.308 | 0.028 | 0.114 | 0.086, 0.341 / 0.016, 0.108 (n 185) | no distinct main entity identifiable 0.078; group of people 0.06; group of trees 0.05 | rock formation 0.028; lone tree 0.02; snow-capped mountain peak 0.014 |
| partner (v6 condition) | 0.63 | 0.786 | 0.16 | 0.748 | 0.195, 0.432 / 0.151, 0.681 (n 185) | <empty> 0.63; no other object clearly visible 0.072; not identifiable 0.036 | clear sky in daytime 0.16; overcast sky 0.154; sunset sky with clouds 0.114 |
| activity (v6 action) | 0.162 | 0.486 | 0.232 | 0.604 | 0.086, 0.319 / 0.184, 0.643 (n 185) | standing still 0.162; <empty> 0.088; not identifiable 0.068 | standing 0.232; reflected 0.088; parked 0.056 |
| setting (v6 scene_type) | 0.054 | 0.222 | 0.096 | 0.218 | 0.065, 0.259 / 0.108, 0.222 (n 185) | grass field 0.054; plain backdrop 0.05; sandy ground 0.032 | plain backdrop 0.096; sandy beach by the sea 0.024; green grassy field 0.018 |

**CLIP text cosine** (raw ViT-B/16 text features, L2-normalised, mean of 6 field pairs per image)
- clean rows (n 185): v7 0.745 / v6 0.687; paired diff v7-v6 0.058 (95 % CI [0.049, 0.067], SD 0.063); share of images with v7 lower 0.173
- per field pair (v7 / v6): {'main~partner': [0.737, 0.641], 'main~activity': [0.733, 0.693], 'main~setting': [0.681, 0.641], 'partner~activity': [0.805, 0.744], 'partner~setting': [0.761, 0.696], 'activity~setting': [0.751, 0.706]}
- clean rows without any v7 unknown phrase: {'n': 130, 'v7_mean': 0.744, 'v6_mean': 0.684, 'paired_diff': 0.06}
- encoder check: v6 texts re-encoded here vs cache text_part (cosine): {'C_primary_object': {'mean': 1.0, 'min': 1.0}, 'C_condition': {'mean': 1.0, 'min': 1.0}, 'C_action': {'mean': 1.0, 'min': 1.0}, 'C_scene_type': {'mean': 1.0, 'min': 1.0}}
- secondary, all rows with '' encoded as is (n 500): v7 0.748 / v6 0.698; diff 0.051 (95 % CI [0.045, 0.056])

**uncertainty coefficient** (U - shuffled, mean over 12 ordered pairs): all rows v7 0.107 / v6 0.099 (n 500); clean rows v7 0.062 / v6 0.094 (n 185)
- U(partner|main): 0.118 | v6 U(condition|primary_object): 0.127
- U(activity|main): 0.279 | v6 U(action|primary_object): 0.205
- U(setting|main): 0.074 | v6 U(scene_type|primary_object): 0.058
- U(main|partner): 0.078 | v6 U(primary_object|condition): 0.036
- U(activity|partner): 0.068 | v6 U(action|condition): 0.049
- U(setting|partner): 0.025 | v6 U(scene_type|condition): 0.036
- U(main|activity): 0.262 | v6 U(primary_object|action): 0.216
- U(partner|activity): 0.101 | v6 U(condition|action): 0.154
- U(setting|activity): 0.071 | v6 U(scene_type|action): 0.067
- U(main|setting): 0.083 | v6 U(primary_object|scene_type): 0.054
- U(partner|setting): 0.045 | v6 U(condition|scene_type): 0.122
- U(activity|setting): 0.075 | v6 U(action|scene_type): 0.065

**cost**: {'gen_loop_img_per_s': 0.68, 'gen_loop_seconds': 739, 'images': 500, 'log_retried': 335, 'log_still_bad': 315, 'gpu': '1', 'rc': '0', 'wall_seconds_incl_load': 821, 'wall_img_per_s': 0.609, 'note': '3 jobs ran at the same time on GPUs 0 / 1 / 2 (one dataset each); batch 8, greedy, bf16'}

## flickr25k
rows: {'n_rows': 500, 'all_opt_train': True, 'equals_generator_draw(seed 20261202)': True}
**format gate**: n=500, retried=203 (fixed by retry 16), bad after retry=187 (recheck 187), share 0.374 -> gate <= 1 %: **False**; empty/none by field {'main': 0, 'partner': 187, 'activity': 10, 'setting': 0}; prompt sha ok True; clean rows 313

| field | empty/none | unknown exact phrase | unknown deviation | deviations (top) |
|---|---|---|---|---|
| main | 0.0 | 0.008 | 0.0 | [] |
| partner | 0.374 | 0.094 | 0.03 | [('not identifiable', 15)] |
| activity | 0.02 | 0.0 | 0.074 | [('not identifiable', 37)] |
| setting | 0.0 | 0.0 | 0.006 | [('not identifiable', 3)] |
plain backdrop: v7 setting 0.14 (contains 'backdrop' 0.15); v6 scene 0.288 (contains 0.29); rows with any v7 unknown phrase 0.188

| field (v6 field) | v7 top1 | v7 top10 | v6 top1 | v6 top10 | clean rows v7 / v6 top1, top10 | v7 top phrases | v6 top phrases |
|---|---|---|---|---|---|---|---|
| main (v6 primary_object) | 0.088 | 0.366 | 0.014 | 0.074 | 0.121, 0.412 / 0.013, 0.086 (n 313) | person 0.088; woman 0.086; group of people 0.066 | person in dark clothes 0.014; group of people 0.012; woman in black clothes 0.008 |
| partner (v6 condition) | 0.374 | 0.562 | 0.178 | 0.706 | 0.15, 0.31 / 0.224, 0.767 (n 313) | <empty> 0.374; no other object clearly visible 0.094; not identifiable 0.03 | indoor lamp light 0.178; daylight in shade 0.092; dim light 0.09 |
| activity (v6 action) | 0.074 | 0.298 | 0.18 | 0.492 | 0.064, 0.281 / 0.15, 0.518 (n 313) | not identifiable 0.074; standing still 0.056; standing 0.044 | standing 0.18; sitting 0.056; resting 0.044 |
| setting (v6 scene_type) | 0.14 | 0.294 | 0.288 | 0.356 | 0.153, 0.332 / 0.272, 0.367 (n 313) | plain backdrop 0.14; tiled wall 0.036; grass field 0.022 | plain backdrop 0.288; city street 0.014; wooden floor 0.008 |

**CLIP text cosine** (raw ViT-B/16 text features, L2-normalised, mean of 6 field pairs per image)
- clean rows (n 313): v7 0.734 / v6 0.685; paired diff v7-v6 0.049 (95 % CI [0.043, 0.055], SD 0.054); share of images with v7 lower 0.176
- per field pair (v7 / v6): {'main~partner': [0.72, 0.647], 'main~activity': [0.728, 0.678], 'main~setting': [0.675, 0.617], 'partner~activity': [0.801, 0.755], 'partner~setting': [0.754, 0.71], 'activity~setting': [0.726, 0.704]}
- clean rows without any v7 unknown phrase: {'n': 241, 'v7_mean': 0.731, 'v6_mean': 0.682, 'paired_diff': 0.048}
- encoder check: v6 texts re-encoded here vs cache text_part (cosine): {'C_primary_object': {'mean': 1.0, 'min': 1.0}, 'C_condition': {'mean': 1.0, 'min': 1.0}, 'C_action': {'mean': 1.0, 'min': 1.0}, 'C_scene_type': {'mean': 1.0, 'min': 1.0}}
- secondary, all rows with '' encoded as is (n 500): v7 0.743 / v6 0.695; diff 0.048 (95 % CI [0.043, 0.052])

**uncertainty coefficient** (U - shuffled, mean over 12 ordered pairs): all rows v7 0.073 / v6 0.084 (n 500); clean rows v7 0.067 / v6 0.063 (n 313)
- U(partner|main): 0.046 | v6 U(condition|primary_object): 0.105
- U(activity|main): 0.119 | v6 U(action|primary_object): 0.133
- U(setting|main): 0.045 | v6 U(scene_type|primary_object): 0.038
- U(main|partner): 0.048 | v6 U(primary_object|condition): 0.039
- U(activity|partner): 0.06 | v6 U(action|condition): 0.028
- U(setting|partner): 0.077 | v6 U(scene_type|condition): 0.063
- U(main|activity): 0.15 | v6 U(primary_object|action): 0.167
- U(partner|activity): 0.07 | v6 U(condition|action): 0.1
- U(setting|activity): 0.052 | v6 U(scene_type|action): 0.043
- U(main|setting): 0.059 | v6 U(primary_object|scene_type): 0.045
- U(partner|setting): 0.1 | v6 U(condition|scene_type): 0.209
- U(activity|setting): 0.051 | v6 U(action|scene_type): 0.039

**cost**: {'gen_loop_img_per_s': 0.87, 'gen_loop_seconds': 572, 'images': 500, 'log_retried': 203, 'log_still_bad': 187, 'gpu': '2', 'rc': '0', 'wall_seconds_incl_load': 655, 'wall_img_per_s': 0.763, 'note': '3 jobs ran at the same time on GPUs 0 / 1 / 2 (one dataset each); batch 8, greedy, bf16'}

