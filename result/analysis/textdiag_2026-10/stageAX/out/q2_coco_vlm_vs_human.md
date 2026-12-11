# Q2 COCO VLM axis captions (v6r3a) vs human captions, opt_train 9,000 images

## C_primary_object
distinct 3460 (0.384/img), top1 0.02, top10 0.108, top20 0.161, eff-n 1379.3
top: man with dark hair 0.02; giraffe 0.017; zebra 0.013; group of adults 0.012; man with glasses 0.01; white toilet 0.009; dog 0.007; person in blue jacket 0.007; sheep 0.006; red stop sign 0.006; elephant 0.006; woman with dark hair 0.006
word rates: {'colour': 0.592, 'material': 0.036, 'age_gender': 0.394, 'clothing_or_hair': 0.386, 'count_word': 0.025, 'spatial_prep': 0.29, 'light_camera_drift_word': 0.003, 'condition_word': 0.05, 'photo_word': 0.006, 'mean_tokens': 3.112}
support: {'content_word_in_ge1_human_caption': 0.551, 'content_word_in_ge2_human_captions': 0.405, 'content_word_in_no_human_caption(halluc_proxy)': 0.449, 'field_all_words_supported_ge1': 0.355, 'field_with_ge1_unsupported_word': 0.645, 'top_unsupported_stems': [('hair', 836), ('black', 726), ('shirt', 582), ('whit', 580), ('dark', 433), ('blu', 425), ('red', 414), ('jacket', 413), ('young', 293), ('man', 261), ('brown', 230), ('gray', 222), ('woman', 173), ('green', 173), ('cap', 165), ('yellow', 132), ('short', 130), ('blond', 119), ('adult', 109), ('pink', 103), ('helmet', 100), ('coat', 99), ('orang', 89), ('elderly', 89), ('glass', 87)]}

## C_other_object
distinct 1386 (0.154/img), top1 0.116, top10 0.286, top20 0.378, eff-n 243.5
top: person 0.116; table 0.03; building 0.028; car 0.027; tree 0.026; laptop 0.013; surfboard 0.012; man 0.012; horse 0.011; woman 0.011; bench 0.01; sign 0.01
word rates: {'colour': 0.033, 'material': 0.034, 'age_gender': 0.055, 'clothing_or_hair': 0.019, 'count_word': 0.007, 'spatial_prep': 0.014, 'light_camera_drift_word': 0.003, 'condition_word': 0.001, 'photo_word': 0.002, 'mean_tokens': 1.199}
support: {'content_word_in_ge1_human_caption': 0.645, 'content_word_in_ge2_human_captions': 0.456, 'content_word_in_no_human_caption(halluc_proxy)': 0.355, 'field_all_words_supported_ge1': 0.64, 'field_with_ge1_unsupported_word': 0.359, 'top_unsupported_stems': [('person', 448), ('build', 143), ('car', 127), ('tre', 114), ('wooden', 86), ('tabl', 65), ('wall', 63), ('sign', 57), ('chair', 55), ('glass', 45), ('adult', 44), ('man', 43), ('woman', 38), ('rock', 36), ('shirt', 36), ('traffic_light', 36), ('fenc', 34), ('sofa', 34), ('blu', 34), ('whit', 34), ('black', 34), ('red', 34), ('ston', 31), ('tennis_racket', 30), ('truck', 30)]}

## C_action
distinct 531 (0.059/img), top1 0.168, top10 0.55, top20 0.702, eff-n 51.9
top: standing 0.168; sitting 0.106; parked 0.088; walking 0.04; lying 0.027; open 0.027; holding 0.026; eating 0.023; riding 0.023; hanging 0.023; served 0.019; flying 0.018
word rates: {'colour': 0.0, 'material': 0.0, 'age_gender': 0.0, 'clothing_or_hair': 0.002, 'count_word': 0.0, 'spatial_prep': 0.022, 'light_camera_drift_word': 0.011, 'condition_word': 0.011, 'photo_word': 0.003, 'mean_tokens': 1.109}
support: {'content_word_in_ge1_human_caption': 0.624, 'content_word_in_ge2_human_captions': 0.425, 'content_word_in_no_human_caption(halluc_proxy)': 0.376, 'field_all_words_supported_ge1': 0.605, 'field_with_ge1_unsupported_word': 0.395, 'top_unsupported_stems': [('stand', 681), ('park', 405), ('sit', 174), ('open', 161), ('serv', 160), ('lie', 153), ('rest', 124), ('hang', 115), ('walk', 97), ('slic', 94), ('lean', 85), ('lit', 77), ('stack', 72), ('hold', 60), ('mov', 60), ('look', 60), ('display', 50), ('eat', 45), ('run', 41), ('graz', 41), ('jump', 38), ('bend', 30), ('rid', 27), ('swing', 27), ('throw', 25)]}
leakage: {'share_with_noun': 0.048, 'top_nouns': [('phone', 63), ('skateboard', 31), ('water', 27), ('food', 25), ('bat', 22), ('tooth', 21), ('ball', 16), ('kite', 16), ('frisbee', 15), ('umbrella', 13), ('cake', 11), ('hair', 8), ('snowboard', 8), ('smoke', 8), ('tie', 8)]}

## C_scene_type
distinct 3237 (0.36/img), top1 0.045, top10 0.226, top20 0.295, eff-n 818.3
top: city street 0.045; plain backdrop 0.04; kitchen with tiled floor 0.033; snowy mountain slope 0.025; grass field 0.017; wooden table 0.015; green grass field 0.015; bathroom with tiled floor 0.014; grass field with trees 0.012; wooden table surface 0.01; room with carpeted floor 0.008; baseball field with dirt 0.008
word rates: {'colour': 0.109, 'material': 0.234, 'age_gender': 0.0, 'clothing_or_hair': 0.0, 'count_word': 0.0, 'spatial_prep': 0.038, 'light_camera_drift_word': 0.002, 'condition_word': 0.061, 'photo_word': 0.001, 'mean_tokens': 3.158}
support: {'content_word_in_ge1_human_caption': 0.338, 'content_word_in_ge2_human_captions': 0.172, 'content_word_in_no_human_caption(halluc_proxy)': 0.662, 'field_all_words_supported_ge1': 0.105, 'field_with_ge1_unsupported_word': 0.895, 'top_unsupported_stems': [('floor', 1058), ('wooden', 936), ('til', 639), ('grass', 622), ('pav', 392), ('backdrop', 383), ('city_street', 377), ('plain', 369), ('wall', 334), ('dirt', 311), ('tre', 306), ('field', 303), ('room', 292), ('green', 290), ('kitchen', 264), ('surfac', 253), ('grassy', 230), ('snowy', 223), ('area', 200), ('carpet', 190), ('sandy', 172), ('tabl', 153), ('concret', 152), ('indoor', 151), ('baseball_field', 150)]}
leakage: {'share_with_noun': 0.19, 'top_nouns': [('table', 648), ('building', 128), ('bed', 97), ('shelf', 96), ('counter', 94), ('window', 62), ('couch', 47), ('plate', 44), ('food', 40), ('gate', 38), ('car', 36), ('furniture', 34), ('tray', 33), ('glass', 29), ('chair', 27)], 'share_with_countable_excl_structure_plant': 0.165}
plain backdrop: 0.04

## alignment
- primary_head_has_object_class: 0.965
- primary_class==human_consensus_first: 0.86
- primary_class_named_by_ge2_humans: 0.956
- primary_class_named_by_ge1_human: 0.982
- other_head_has_object_class: 0.813
- other_is_part_fallback(body/part word, no object): 0.006
- other_is_person: 0.188
- other_class_named_by_ge1_human: 0.83
- other_class_named_by_ge2_humans: 0.717
- other_class==human_consensus_second(when humans have one): 0.388
- human_consensus_second_exists: 0.718
- other_class_same_as_primary_class: 0.238
- action_has_verb(rule): 0.949
- action_verb_in_ge1_human_caption: 0.584
- action_verb_in_ge2_human_captions: 0.377
- action_is_posture_class: 0.378
- action_is_state_class: 0.147
- scene_has_place_or_stuff_word: 0.823
- scene_place_or_stuff_word_in_ge1_human: 0.581
- human_ge2_place_or_stuff_exists: 0.489

## cross-axis overlap
{'primary_object~other_object': {'share_ge1_shared_word': 0.059, 'mean_jaccard': 0.029}, 'primary_object~action': {'share_ge1_shared_word': 0.013, 'mean_jaccard': 0.005}, 'primary_object~scene_type': {'share_ge1_shared_word': 0.016, 'mean_jaccard': 0.004}, 'other_object~action': {'share_ge1_shared_word': 0.006, 'mean_jaccard': 0.004}, 'other_object~scene_type': {'share_ge1_shared_word': 0.067, 'mean_jaccard': 0.025}, 'action~scene_type': {'share_ge1_shared_word': 0.005, 'mean_jaccard': 0.001}, 'any_pair': 0.158}

primary classes: [('person', 3942), (None, 311), ('cat', 257), ('train', 241), ('dog', 209), ('airplane', 178), ('bus', 172), ('giraffe', 160), ('food', 157), ('toilet', 138), ('zebra', 135), ('clock', 131), ('pizza', 126), ('elephant', 123), ('horse', 116)]
other classes: [('person', 1689), (None, 1679), ('table', 390), ('building', 369), ('car', 284), ('sign', 129), ('laptop', 126), ('surfboard', 122), ('chair', 115), ('truck', 112), ('horse', 107), ('plate', 100), ('bench', 98), ('shelf', 97), ('dog', 93)]

### pair split same_label_set
| value | cov | p_differ | split |
|---|---|---|---|
| C_primary_object:phrase | 1.0 | 0.856 | 0.856 |
| C_primary_object:head | 1.0 | 0.148 | 0.148 |
| C_other_object:phrase | 1.0 | 0.815 | 0.815 |
| C_other_object:head | 1.0 | 0.76 | 0.76 |
| C_action:phrase | 1.0 | 0.745 | 0.745 |
| C_action:head | 1.0 | 0.722 | 0.722 |
| C_scene_type:phrase | 1.0 | 0.901 | 0.901 |
| C_scene_type:head | 1.0 | 0.701 | 0.701 |
### pair split same_exact_code(CURRENT s42)
| value | cov | p_differ | split |
|---|---|---|---|
| C_primary_object:phrase | 1.0 | 0.895 | 0.895 |
| C_primary_object:head | 1.0 | 0.334 | 0.334 |
| C_other_object:phrase | 1.0 | 0.811 | 0.811 |
| C_other_object:head | 1.0 | 0.703 | 0.703 |
| C_action:phrase | 1.0 | 0.654 | 0.654 |
| C_action:head | 1.0 | 0.632 | 0.632 |
| C_scene_type:phrase | 1.0 | 0.793 | 0.793 |
| C_scene_type:head | 1.0 | 0.446 | 0.446 |
### pair split all_pairs(reference)
| value | cov | p_differ | split |
|---|---|---|---|
| C_primary_object:phrase | 1.0 | 0.998 | 0.998 |
| C_primary_object:head | 1.0 | 0.802 | 0.802 |
| C_other_object:phrase | 1.0 | 0.98 | 0.98 |
| C_other_object:head | 0.999 | 0.955 | 0.954 |
| C_action:phrase | 1.0 | 0.944 | 0.944 |
| C_action:head | 0.999 | 0.942 | 0.941 |
| C_scene_type:phrase | 1.0 | 0.992 | 0.992 |
| C_scene_type:head | 1.0 | 0.97 | 0.97 |

## concept dependency U(B|A) (observed / shuffled / diff)
### vlm_head_dependency
- U(other_object|primary_object): n=8995 U=0.148 shuf=0.024 diff=0.124
- U(action|primary_object): n=8995 U=0.246 shuf=0.019 diff=0.227
- U(scene_type|primary_object): n=9000 U=0.162 shuf=0.018 diff=0.143
- U(primary_object|other_object): n=8995 U=0.153 shuf=0.025 diff=0.129
- U(action|other_object): n=8990 U=0.126 shuf=0.02 diff=0.107
- U(scene_type|other_object): n=8995 U=0.167 shuf=0.018 diff=0.149
- U(primary_object|action): n=8995 U=0.316 shuf=0.025 diff=0.291
- U(other_object|action): n=8990 U=0.157 shuf=0.023 diff=0.134
- U(scene_type|action): n=8995 U=0.178 shuf=0.019 diff=0.159
- U(primary_object|scene_type): n=9000 U=0.207 shuf=0.024 diff=0.182
- U(other_object|scene_type): n=8995 U=0.207 shuf=0.024 diff=0.183
- U(action|scene_type): n=8995 U=0.178 shuf=0.019 diff=0.159
### human_dependency_on_first_object
- second_object: n=6460 U=0.183 shuf=0.027 diff=0.156
- place_or_stuff: n=4300 U=0.26 shuf=0.035 diff=0.225
- verb: n=5991 U=0.195 shuf=0.028 diff=0.168
- age_gender: n=2911 U=0.039 shuf=0.016 diff=0.023
- colour: n=1562 U=0.188 shuf=0.064 diff=0.123
- count: n=1942 U=0.179 shuf=0.068 diff=0.111
- prep_specific: n=2454 U=0.137 shuf=0.058 diff=0.079
### human_dependency_pairs
- U(second_object|first_object): n=6460 U=0.183 shuf=0.027 diff=0.156
- U(place_or_stuff|first_object): n=4300 U=0.26 shuf=0.035 diff=0.225
- U(verb|first_object): n=5991 U=0.195 shuf=0.028 diff=0.168
- U(first_object|second_object): n=6460 U=0.246 shuf=0.037 diff=0.209
- U(place_or_stuff|second_object): n=2573 U=0.321 shuf=0.062 diff=0.259
- U(verb|second_object): n=4402 U=0.28 shuf=0.04 diff=0.24
- U(first_object|place_or_stuff): n=4300 U=0.309 shuf=0.044 diff=0.265
- U(second_object|place_or_stuff): n=2573 U=0.335 shuf=0.065 diff=0.27
- U(verb|place_or_stuff): n=2849 U=0.228 shuf=0.054 diff=0.174
- U(first_object|verb): n=5991 U=0.267 shuf=0.038 diff=0.229
- U(second_object|verb): n=4402 U=0.266 shuf=0.037 diff=0.229
- U(place_or_stuff|verb): n=2849 U=0.213 shuf=0.053 diff=0.16
