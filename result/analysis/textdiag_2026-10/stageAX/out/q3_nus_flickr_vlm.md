# Q3 nus VLM axis captions (opt_train 9450 images)

## C_primary_object
distinct 4763 (0.504/img), top1 0.031, top10 0.102, top20 0.135, eff-n 2351.2
top: rock formation 0.031; lone tree 0.012; snow-capped mountain peak 0.01; person in dark clothes 0.01; mountain peak 0.009; bare tree 0.008; snowy mountain peak 0.008; waterfall 0.005; golden sun 0.005; stone bridge 0.005; sailboat 0.004; white lighthouse 0.004
word rates: {'colour': 0.421, 'material': 0.08, 'age_gender': 0.087, 'clothing_or_hair': 0.108, 'count_word': 0.044, 'spatial_prep': 0.164, 'light_camera_drift_word': 0.022, 'condition_word': 0.055, 'photo_word': 0.003, 'mean_tokens': 2.745}

## C_condition
distinct 568 (0.06/img), top1 0.157, top10 0.734, top20 0.819, eff-n 32.8
top: clear sky in daytime 0.157; overcast sky 0.143; partly cloudy sky 0.111; sunset sky with clouds 0.093; daylight in shade 0.076; sunset sky 0.047; dim light 0.029; daylight 0.028; night sky 0.025; indoor lamp light 0.025; bright daylight 0.016; dim light at night 0.014
word rates: {'colour': 0.027, 'material': 0.0, 'age_gender': 0.0, 'clothing_or_hair': 0.0, 'count_word': 0.0, 'spatial_prep': 0.313, 'light_camera_drift_word': 0.329, 'condition_word': 0.902, 'photo_word': 0.0, 'mean_tokens': 3.017}
category: {'sky': 0.68, 'light_only': 0.273, 'weather': 0.023, 'light+time': 0.021, 'time_only': 0.002, 'other': 0.001}
top_by_category: {'sky': [('clear sky in daytime', 1485), ('overcast sky', 1348), ('partly cloudy sky', 1046), ('sunset sky with clouds', 878), ('sunset sky', 448), ('night sky', 240)], 'weather': [('foggy morning light', 30), ('misty morning light', 21), ('snowfall', 17), ('snowy weather', 13), ('misty daylight', 11), ('foggy day with dim light', 10)], 'light_only': [('daylight in shade', 721), ('dim light', 270), ('daylight', 268), ('indoor lamp light', 233), ('bright daylight', 147), ('studio light', 123)], 'light+time': [('dim light at night', 132), ('night light', 14), ('night with artificial light', 12), ('night with artificial lights', 3), ('artificial light at night', 3), ('evening light', 3)], 'time_only': [('night with streetlights', 8), ('night with street lights', 8), ('night with street light', 1), ('night with colorful reflections', 1), ('night with wet pavement', 1)], 'other': [('motion blur', 1), ('plain backdrop', 1), ('orange glow from behind', 1), ('purple and orange hues', 1), ('darkness with firelight', 1), ('dark backdrop', 1)]}

## C_action
distinct 724 (0.077/img), top1 0.21, top10 0.597, top20 0.728, eff-n 52.9
top: standing 0.21; reflected 0.102; blooming 0.052; parked 0.042; moored 0.041; towering 0.035; sitting 0.032; lit 0.029; floating 0.028; walking 0.026; resting 0.02; leaning 0.017
word rates: {'colour': 0.0, 'material': 0.0, 'age_gender': 0.0, 'clothing_or_hair': 0.0, 'count_word': 0.001, 'spatial_prep': 0.044, 'light_camera_drift_word': 0.039, 'condition_word': 0.033, 'photo_word': 0.002, 'mean_tokens': 1.211}
leakage: {'share_with_noun': 0.044, 'top_nouns': [('water', 147), ('snow', 46), ('wave', 27), ('smoke', 19), ('cloud', 12), ('hand', 10), ('arm', 10), ('flower', 8), ('person', 6), ('net', 6), ('camera', 6), ('sand', 6), ('bicycle', 5), ('rock', 5), ('head', 5)]}
verb_class: {'posture': 0.336, 'state': 0.06, 'activity': 0.386}
no_verb_rule: 0.218

## C_scene_type
distinct 3790 (0.401/img), top1 0.09, top10 0.206, top20 0.251, eff-n 1091.2
top: plain backdrop 0.09; calm water surface 0.022; snowy mountain slope 0.017; sandy beach 0.014; sandy beach by the sea 0.013; green grass field 0.012; green grassy field 0.011; city street 0.01; sandy beach with water 0.008; rocky shoreline with water 0.007; grass field 0.006; harbor with water 0.005
word rates: {'colour': 0.088, 'material': 0.052, 'age_gender': 0.0, 'clothing_or_hair': 0.0, 'count_word': 0.002, 'spatial_prep': 0.071, 'light_camera_drift_word': 0.001, 'condition_word': 0.065, 'photo_word': 0.0, 'mean_tokens': 3.297}
leakage: {'share_with_noun': 0.072, 'top_nouns': [('building', 283), ('car', 48), ('boat', 47), ('flower', 34), ('plant', 32), ('bridge', 31), ('bed', 21), ('table', 19), ('person', 16), ('window', 14), ('food', 14), ('chair', 12), ('airplane', 10), ('pole', 10), ('bench', 9)], 'share_with_countable_excl_structure_plant': 0.031}
plain_backdrop_exact: 0.09
contains_backdrop: 0.091

- plain_backdrop_x_condition: {'light_only': 612, 'sky': 213, 'light+time': 16, 'other': 3, 'weather': 3}
- primary_is_person: 0.151
- primary_head_class_top: [(None, 4662), ('person', 1430), ('building', 752), ('boat', 518), ('car', 269), ('flower', 258), ('bird', 137), ('bridge', 131), ('airplane', 130), ('truck', 93), ('orange', 81), ('dog', 81), ('train', 62), ('horse', 59), ('cow', 54)]
- action_top_nonperson_primary: [('standing', 0.203), ('reflected', 0.12), ('blooming', 0.061), ('parked', 0.05), ('moored', 0.049), ('towering', 0.041), ('lit', 0.034), ('floating', 0.029), ('resting', 0.023), ('flying', 0.018)]
- action_top_person_primary: [('standing', 0.25), ('sitting', 0.148), ('walking', 0.127), ('running', 0.029), ('smiling', 0.027), ('riding', 0.025), ('looking', 0.024), ('floating', 0.022), ('jumping', 0.022), ('leaning', 0.021)]
- cross_axis_overlap: {'primary_object~condition': {'share_ge1_shared_word': 0.016, 'mean_jaccard': 0.005}, 'primary_object~action': {'share_ge1_shared_word': 0.027, 'mean_jaccard': 0.009}, 'primary_object~scene_type': {'share_ge1_shared_word': 0.061, 'mean_jaccard': 0.017}, 'condition~action': {'share_ge1_shared_word': 0.002, 'mean_jaccard': 0.001}, 'condition~scene_type': {'share_ge1_shared_word': 0.018, 'mean_jaccard': 0.004}, 'action~scene_type': {'share_ge1_shared_word': 0.011, 'mean_jaccard': 0.003}, 'any_pair': 0.126}
- labels: {'mean_labels_per_image': 3.236, 'share_no_label': 0.0, 'freq': {'sky': 0.538, 'clouds': 0.413, 'water': 0.336, 'lake': 0.185, 'grass': 0.148, 'ocean': 0.144, 'plants': 0.129, 'person': 0.122, 'buildings': 0.12, 'reflection': 0.112, 'animal': 0.11, 'sunset': 0.108, 'window': 0.102, 'rocks': 0.099, 'mountain': 0.094, 'road': 0.092, 'beach': 0.088, 'snow': 0.079, 'tree': 0.077, 'vehicle': 0.073, 'flowers': 0.067}, 'share_ge1_object_group_label': 0.615, 'share_ge1_scene_group_label': 0.798, 'share_only_scene_group_labels': 0.251, 'groups(sr_data, provisional for flickr)': {'object': ['animal', 'buildings', 'flowers', 'person', 'plants', 'tree', 'vehicle', 'window'], 'scene': ['beach', 'clouds', 'grass', 'lake', 'mountain', 'ocean', 'road', 'sky', 'snow', 'sunset', 'water'], 'ambiguous': ['reflection', 'rocks']}}
- condition_vs_labels: {'sunset': {'P(word|label)': 0.946, 'P(word|no label)': 0.094, 'n_label': 1024}, 'clouds': {'P(word|label)': 0.619, 'P(word|no label)': 0.212, 'n_label': 3906}, 'sky(category)': {'P(sky cat|label)': 0.954, 'P(sky cat|no label)': 0.362, 'n_label': 5081}}
- person_labels_vs_primary: {}
- code_collisions: {'images_in_exact_code_groups': 0.565, 'n_groups': 1069, 'max_group': 212, 'pair_same_label_set': 0.255}
- label_groups: {'images_in_shared_label_set': 0.894}

### pair split same_label_set
| value | cov | p_differ | split |
|---|---|---|---|
| C_primary_object:phrase | 1.0 | 0.993 | 0.993 |
| C_primary_object:head | 1.0 | 0.696 | 0.696 |
| C_condition:phrase | 1.0 | 0.864 | 0.864 |
| C_condition:head | 1.0 | 0.224 | 0.224 |
| C_action:phrase | 1.0 | 0.804 | 0.804 |
| C_action:head | 0.996 | 0.781 | 0.778 |
| C_scene_type:phrase | 1.0 | 0.873 | 0.873 |
| C_scene_type:head | 1.0 | 0.819 | 0.819 |

### pair split same_exact_code(CURRENT s42)
| value | cov | p_differ | split |
|---|---|---|---|
| C_primary_object:phrase | 1.0 | 0.956 | 0.956 |
| C_primary_object:head | 1.0 | 0.698 | 0.698 |
| C_condition:phrase | 1.0 | 0.784 | 0.784 |
| C_condition:head | 1.0 | 0.163 | 0.163 |
| C_action:phrase | 1.0 | 0.501 | 0.501 |
| C_action:head | 0.993 | 0.463 | 0.46 |
| C_scene_type:phrase | 1.0 | 0.621 | 0.621 |
| C_scene_type:head | 1.0 | 0.512 | 0.512 |

### pair split all_pairs(reference)
| value | cov | p_differ | split |
|---|---|---|---|
| C_primary_object:phrase | 1.0 | 0.998 | 0.998 |
| C_primary_object:head | 1.0 | 0.958 | 0.958 |
| C_condition:phrase | 1.0 | 0.922 | 0.922 |
| C_condition:head | 1.0 | 0.462 | 0.462 |
| C_action:phrase | 1.0 | 0.933 | 0.933 |
| C_action:head | 0.992 | 0.914 | 0.906 |
| C_scene_type:phrase | 1.0 | 0.99 | 0.99 |
| C_scene_type:head | 1.0 | 0.957 | 0.957 |

### head dependency U(B|A)
- U(condition|primary_object): n=9450 U=0.139 shuf=0.008 diff=0.131
- U(action|primary_object): n=9412 U=0.28 shuf=0.019 diff=0.261
- U(scene_type|primary_object): n=9450 U=0.114 shuf=0.018 diff=0.096
- U(primary_object|condition): n=9450 U=0.046 shuf=0.003 diff=0.043
- U(action|condition): n=9412 U=0.045 shuf=0.003 diff=0.042
- U(scene_type|condition): n=9450 U=0.049 shuf=0.003 diff=0.046
- U(primary_object|action): n=9412 U=0.315 shuf=0.02 diff=0.295
- U(condition|action): n=9412 U=0.153 shuf=0.009 diff=0.145
- U(scene_type|action): n=9412 U=0.133 shuf=0.017 diff=0.116
- U(primary_object|scene_type): n=9450 U=0.138 shuf=0.02 diff=0.117
- U(condition|scene_type): n=9450 U=0.178 shuf=0.009 diff=0.169
- U(action|scene_type): n=9412 U=0.142 shuf=0.019 diff=0.123

# Q3 flickr VLM axis captions (opt_train 4500 images)

## C_primary_object
distinct 3368 (0.748/img), top1 0.01, top10 0.053, top20 0.078, eff-n 2571.3
top: woman in black clothes 0.01; man in black clothes 0.009; person in dark clothes 0.008; rock formation 0.006; person in black clothes 0.004; group of people 0.003; woman with dark hair 0.003; man in white shirt 0.003; man in dark clothes 0.003; woman in black dress 0.003; woman in white dress 0.003; woman in white shirt 0.003
word rates: {'colour': 0.498, 'material': 0.071, 'age_gender': 0.238, 'clothing_or_hair': 0.245, 'count_word': 0.045, 'spatial_prep': 0.287, 'light_camera_drift_word': 0.029, 'condition_word': 0.052, 'photo_word': 0.013, 'mean_tokens': 3.155}

## C_condition
distinct 340 (0.076/img), top1 0.173, top10 0.687, top20 0.849, eff-n 32.1
top: indoor lamp light 0.173; dim light 0.1; daylight in shade 0.083; overcast sky 0.069; clear sky in daytime 0.068; studio light 0.052; partly cloudy sky 0.046; direct sunlight 0.04; daylight 0.03; sunset sky with clouds 0.028; night sky 0.025; indoor daylight 0.024
word rates: {'colour': 0.017, 'material': 0.0, 'age_gender': 0.0, 'clothing_or_hair': 0.0, 'count_word': 0.0, 'spatial_prep': 0.241, 'light_camera_drift_word': 0.689, 'condition_word': 0.624, 'photo_word': 0.0, 'mean_tokens': 2.775}
category: {'light_only': 0.644, 'sky': 0.309, 'light+time': 0.032, 'weather': 0.012, 'time_only': 0.002, 'other': 0.001}
top_by_category: {'light+time': [('dim light at night', 100), ('night light', 18), ('night with artificial light', 5), ('night with dim light', 2), ('night with bokeh lights', 1), ('night light from street', 1)], 'light_only': [('indoor lamp light', 777), ('dim light', 452), ('daylight in shade', 372), ('studio light', 232), ('direct sunlight', 179), ('daylight', 133)], 'weather': [('foggy morning light', 7), ('snowfall', 6), ('foggy weather', 5), ('foggy day with dim light', 4), ('rain falling', 3), ('rainy weather', 2)], 'time_only': [('night with streetlights', 2), ('night', 2), ('night with wet pavement', 1), ('night with water spray', 1), ('night with street light', 1), ('night with streetlight glow', 1)], 'sky': [('overcast sky', 312), ('clear sky in daytime', 305), ('partly cloudy sky', 206), ('sunset sky with clouds', 124), ('night sky', 113), ('sunset sky', 51)], 'other': [('plain backdrop', 2), ('red background', 1), ('dark backdrop with red spray', 1), ('yellow wash background', 1), ('blue textured backdrop', 1)]}

## C_action
distinct 645 (0.143/img), top1 0.157, top10 0.479, top20 0.626, eff-n 88.8
top: standing 0.157; resting 0.061; sitting 0.053; blooming 0.039; leaning 0.037; smiling 0.031; parked 0.027; lying 0.027; walking 0.024; floating 0.023; lit 0.02; looking 0.02
word rates: {'colour': 0.002, 'material': 0.0, 'age_gender': 0.001, 'clothing_or_hair': 0.004, 'count_word': 0.001, 'spatial_prep': 0.065, 'light_camera_drift_word': 0.026, 'condition_word': 0.021, 'photo_word': 0.012, 'mean_tokens': 1.278}
leakage: {'share_with_noun': 0.065, 'top_nouns': [('hand', 40), ('arm', 31), ('camera', 30), ('water', 24), ('face', 14), ('head', 13), ('sign', 11), ('mouth', 8), ('person', 7), ('tongue', 7), ('book', 6), ('finger', 5), ('hair', 5), ('flower', 5), ('food', 5)]}
verb_class: {'posture': 0.379, 'state': 0.081, 'activity': 0.472}
no_verb_rule: 0.068

## C_scene_type
distinct 2165 (0.481/img), top1 0.265, top10 0.332, top20 0.364, eff-n 373.9
top: plain backdrop 0.265; city street 0.012; wooden floor 0.011; kitchen with tiled floor 0.008; tiled floor 0.007; green grassy field 0.007; sandy beach 0.006; calm water surface 0.006; wooden table surface 0.006; room with wooden floor 0.004; sandy beach by the sea 0.004; urban street with buildings 0.004
word rates: {'colour': 0.082, 'material': 0.165, 'age_gender': 0.0, 'clothing_or_hair': 0.0, 'count_word': 0.001, 'spatial_prep': 0.042, 'light_camera_drift_word': 0.002, 'condition_word': 0.028, 'photo_word': 0.002, 'mean_tokens': 3.013}
leakage: {'share_with_noun': 0.138, 'top_nouns': [('building', 118), ('table', 111), ('bed', 36), ('shelf', 29), ('train', 24), ('car', 22), ('window', 19), ('couch', 19), ('chair', 19), ('plant', 18), ('plate', 18), ('flower', 17), ('bench', 16), ('bridge', 16), ('book', 14)], 'share_with_countable_excl_structure_plant': 0.099}
plain_backdrop_exact: 0.265
contains_backdrop: 0.27

- plain_backdrop_x_condition: {'light_only': 990, 'sky': 166, 'light+time': 28, 'other': 6, 'weather': 2}
- primary_is_person: 0.315
- primary_head_class_top: [(None, 1564), ('person', 1418), ('building', 186), ('flower', 105), ('dog', 94), ('bird', 85), ('food', 69), ('car', 69), ('sign', 63), ('statue', 58), ('orange', 42), ('boat', 39), ('cat', 36), ('glass', 35), ('bridge', 29)]
- action_top_nonperson_primary: [('standing', 0.183), ('resting', 0.086), ('blooming', 0.057), ('parked', 0.04), ('leaning', 0.036), ('floating', 0.033), ('sitting', 0.033), ('lit', 0.03), ('lying', 0.026), ('stacked', 0.023)]
- action_top_person_primary: [('standing', 0.1), ('sitting', 0.096), ('smiling', 0.09), ('walking', 0.071), ('looking', 0.044), ('leaning', 0.04), ('looking up', 0.038), ('lying', 0.03), ('looking down', 0.021), ('looking forward', 0.016)]
- cross_axis_overlap: {'primary_object~condition': {'share_ge1_shared_word': 0.016, 'mean_jaccard': 0.005}, 'primary_object~action': {'share_ge1_shared_word': 0.038, 'mean_jaccard': 0.013}, 'primary_object~scene_type': {'share_ge1_shared_word': 0.043, 'mean_jaccard': 0.01}, 'condition~action': {'share_ge1_shared_word': 0.001, 'mean_jaccard': 0.0}, 'condition~scene_type': {'share_ge1_shared_word': 0.021, 'mean_jaccard': 0.006}, 'action~scene_type': {'share_ge1_shared_word': 0.006, 'mean_jaccard': 0.002}, 'any_pair': 0.118}
- labels: {'mean_labels_per_image': 3.735, 'share_no_label': 0.017, 'freq': {'people': 0.412, 'structures': 0.399, 'plant_life': 0.355, 'indoor': 0.333, 'sky': 0.321, 'female': 0.249, 'male': 0.242, 'tree': 0.185, 'clouds': 0.152, 'portrait': 0.151, 'water': 0.135, 'animals': 0.132, 'transport': 0.118, 'night': 0.1, 'sunset': 0.089, 'flower': 0.078, 'sea': 0.058, 'car': 0.046, 'food': 0.04, 'river': 0.039, 'lake': 0.035, 'dog': 0.028, 'bird': 0.027, 'baby': 0.01}, 'share_ge1_object_group_label': 0.869, 'share_ge1_scene_group_label': 0.705, 'share_only_scene_group_labels': 0.092, 'groups(sr_data, provisional for flickr)': {'object': ['people', 'car', 'female', 'male', 'baby', 'animals', 'dog', 'bird', 'tree', 'flower', 'food', 'structures', 'transport'], 'scene': ['indoor', 'night', 'sunset', 'sky', 'clouds', 'sea', 'lake', 'river', 'water'], 'ambiguous': ['portrait', 'plant_life']}}
- condition_vs_labels: {'night': {'P(word|label)': 0.748, 'P(word|no label)': 0.129, 'n_label': 452}, 'sunset': {'P(word|label)': 0.575, 'P(word|no label)': 0.01, 'n_label': 402}, 'clouds': {'P(word|label)': 0.764, 'P(word|no label)': 0.053, 'n_label': 686}, 'sky(category)': {'P(sky cat|label)': 0.873, 'P(sky cat|no label)': 0.043, 'n_label': 1443}, 'indoor->plain_backdrop': {'P(pb|indoor)': 0.318, 'P(pb|not indoor)': 0.239}}
- person_labels_vs_primary: {'female': {'P(word in primary|label)': 0.42, 'P(word in primary|no label)': 0.003, 'n_label': 1120}, 'male': {'P(word in primary|label)': 0.373, 'P(word in primary|no label)': 0.003, 'n_label': 1091}, 'baby': {'P(word in primary|label)': 0.533, 'P(word in primary|no label)': 0.002, 'n_label': 45}}
- code_collisions: {'images_in_exact_code_groups': 0.572, 'n_groups': 487, 'max_group': 72, 'pair_same_label_set': 0.247}
- label_groups: {'images_in_shared_label_set': 0.852}

### pair split same_label_set
| value | cov | p_differ | split |
|---|---|---|---|
| C_primary_object:phrase | 1.0 | 0.996 | 0.996 |
| C_primary_object:head | 1.0 | 0.741 | 0.741 |
| C_condition:phrase | 1.0 | 0.748 | 0.748 |
| C_condition:head | 1.0 | 0.07 | 0.07 |
| C_action:phrase | 1.0 | 0.853 | 0.853 |
| C_action:head | 0.994 | 0.835 | 0.83 |
| C_scene_type:phrase | 1.0 | 0.824 | 0.824 |
| C_scene_type:head | 1.0 | 0.772 | 0.772 |

### pair split same_exact_code(CURRENT s42)
| value | cov | p_differ | split |
|---|---|---|---|
| C_primary_object:phrase | 1.0 | 0.988 | 0.988 |
| C_primary_object:head | 1.0 | 0.722 | 0.722 |
| C_condition:phrase | 1.0 | 0.769 | 0.769 |
| C_condition:head | 1.0 | 0.172 | 0.172 |
| C_action:phrase | 1.0 | 0.763 | 0.763 |
| C_action:head | 0.997 | 0.733 | 0.731 |
| C_scene_type:phrase | 1.0 | 0.769 | 0.769 |
| C_scene_type:head | 1.0 | 0.683 | 0.683 |

### pair split all_pairs(reference)
| value | cov | p_differ | split |
|---|---|---|---|
| C_primary_object:phrase | 1.0 | 0.999 | 0.999 |
| C_primary_object:head | 1.0 | 0.895 | 0.895 |
| C_condition:phrase | 1.0 | 0.933 | 0.933 |
| C_condition:head | 1.0 | 0.489 | 0.489 |
| C_action:phrase | 1.0 | 0.959 | 0.959 |
| C_action:head | 0.996 | 0.951 | 0.946 |
| C_scene_type:phrase | 1.0 | 0.929 | 0.929 |
| C_scene_type:head | 1.0 | 0.913 | 0.913 |

### head dependency U(B|A)
- U(condition|primary_object): n=4500 U=0.149 shuf=0.014 diff=0.135
- U(action|primary_object): n=4490 U=0.211 shuf=0.034 diff=0.177
- U(scene_type|primary_object): n=4500 U=0.086 shuf=0.035 diff=0.05
- U(primary_object|condition): n=4500 U=0.061 shuf=0.006 diff=0.055
- U(action|condition): n=4490 U=0.041 shuf=0.005 diff=0.035
- U(scene_type|condition): n=4500 U=0.072 shuf=0.005 diff=0.067
- U(primary_object|action): n=4490 U=0.299 shuf=0.05 diff=0.249
- U(condition|action): n=4490 U=0.141 shuf=0.017 diff=0.124
- U(scene_type|action): n=4490 U=0.109 shuf=0.04 diff=0.069
- U(primary_object|scene_type): n=4500 U=0.109 shuf=0.045 diff=0.064
- U(condition|scene_type): n=4500 U=0.224 shuf=0.018 diff=0.206
- U(action|scene_type): n=4490 U=0.098 shuf=0.036 diff=0.061

