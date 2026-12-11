# Q1 COCO human captions (opt_train 9,000 images x first 5 captions)

lexicon residual (content tokens not covered by any hand list): 0.14

| type | caption share | img >=1/5 | img >=2/5 | img >=3/5 |
|---|---|---|---|---|
| object_any | 0.971 | 1.0 | 0.998 | 0.993 |
| person | 0.447 | 0.537 | 0.48 | 0.449 |
| nonperson_object | 0.871 | 0.983 | 0.953 | 0.908 |
| two_plus_object_classes | 0.628 | 0.888 | 0.778 | 0.658 |
| count_exact | 0.113 | 0.257 | 0.147 | 0.093 |
| count_vague_or_collective | 0.123 | 0.317 | 0.164 | 0.085 |
| count_any | 0.231 | 0.449 | 0.305 | 0.213 |
| colour | 0.162 | 0.465 | 0.213 | 0.09 |
| material | 0.036 | 0.127 | 0.039 | 0.012 |
| size | 0.105 | 0.349 | 0.12 | 0.042 |
| pattern | 0.007 | 0.028 | 0.004 | 0.001 |
| age_gender_of_person | 0.28 | 0.414 | 0.346 | 0.287 |
| clothing | 0.055 | 0.153 | 0.064 | 0.034 |
| hair | 0.003 | 0.008 | 0.003 | 0.002 |
| state_adjective | 0.102 | 0.321 | 0.122 | 0.046 |
| subjective_adjective | 0.019 | 0.086 | 0.008 | 0.001 |
| verb_any | 0.715 | 0.976 | 0.897 | 0.771 |
| verb_activity | 0.452 | 0.759 | 0.584 | 0.453 |
| verb_posture | 0.244 | 0.582 | 0.328 | 0.184 |
| verb_state_participle | 0.107 | 0.35 | 0.122 | 0.043 |
| posture_or_state_only | 0.264 | 0.632 | 0.375 | 0.197 |
| sport_or_event_noun | 0.062 | 0.129 | 0.086 | 0.055 |
| action_any(activity verb|sport|event) | 0.466 | 0.765 | 0.593 | 0.465 |
| prep_specific_spatial | 0.362 | 0.803 | 0.532 | 0.3 |
| prep_generic_on_in_at_by | 0.591 | 0.958 | 0.84 | 0.637 |
| prep_any_spatial | 0.812 | 0.993 | 0.962 | 0.887 |
| with | 0.243 | 0.657 | 0.342 | 0.153 |
| obj_obj_relation(any prep) | 0.329 | 0.69 | 0.456 | 0.286 |
| obj_obj_relation(specific prep) | 0.14 | 0.437 | 0.172 | 0.067 |
| layout_word(background, air, corner..) | 0.037 | 0.143 | 0.031 | 0.008 |
| place_noun | 0.294 | 0.588 | 0.393 | 0.262 |
| indoor_outdoor_word | 0.028 | 0.111 | 0.021 | 0.007 |
| stuff_any | 0.245 | 0.479 | 0.324 | 0.217 |
| setting_any(place|stuff|in/out) | 0.491 | 0.764 | 0.618 | 0.493 |
| condition(sky/weather/time/light) | 0.032 | 0.113 | 0.031 | 0.011 |
| photo_word(photo, picture, close up..) | 0.068 | 0.239 | 0.066 | 0.023 |
| stuff:sky | 0.012 | 0.04 | 0.012 | 0.005 |
| stuff:vegetation | 0.062 | 0.152 | 0.081 | 0.047 |
| stuff:water | 0.052 | 0.09 | 0.065 | 0.051 |
| stuff:snow_ice | 0.026 | 0.048 | 0.036 | 0.027 |
| stuff:ground | 0.068 | 0.194 | 0.084 | 0.039 |
| stuff:wall_fence | 0.023 | 0.072 | 0.027 | 0.011 |
| stuff:terrain | 0.02 | 0.051 | 0.026 | 0.013 |

person captions: {'n': 20096, 'age_gender_given_person': 0.627, 'clothing_or_hair_given_person': 0.105}

## value consensus (same value in >= 2 of 5)
| value type | img share | distinct | top values |
|---|---|---|---|
| object | 0.994 | 116 | person:0.48, food:0.105, table:0.088, plate:0.047, building:0.043, dog:0.036, ball:0.034, train:0.033 |
| place | 0.311 | 78 | street:0.048, field:0.045, bathroom:0.028, kitchen:0.023, beach:0.022, room:0.018, living_room:0.015, park:0.011 |
| stuff | 0.257 | 56 | water:0.038, grass:0.03, snow:0.029, tree:0.026, road:0.017, wall:0.016, track:0.015, ocean:0.013 |
| stuff_group | 0.292 | 8 | ground:0.084, vegetation:0.081, water:0.065, snow_ice:0.036, wall_fence:0.027, terrain:0.026, sky:0.012, other:0.008 |
| verb(any) | 0.668 | 253 | sit:0.138, stand:0.113, hold:0.067, ride:0.043, play:0.036, walk:0.033, park:0.025, fly:0.023 |
| verb(activity) | 0.416 | 211 | hold:0.067, ride:0.043, play:0.036, walk:0.033, fly:0.023, look:0.023, eat:0.022, wear:0.017 |
| sport_event | 0.076 | 25 | baseball:0.027, tennis:0.02, game:0.016, trick:0.006, soccer:0.005, birthday:0.003, frisbee:0.002, wedding:0.002 |
| colour | 0.176 | 22 | white:0.055, red:0.034, black:0.024, blue:0.023, green:0.021, yellow:0.015, brown:0.011, pink:0.006 |
| count_exact | 0.137 | 15 | two:0.101, three:0.024, four:0.007, pair:0.004, five:0.002, 3:0.0, six:0.0, seven:0.0 |
| count_any | 0.217 | 34 | two:0.101, group:0.048, three:0.024, couple:0.013, several:0.008, herd:0.007, four:0.007, many:0.006 |
| prep_specific | 0.274 | 32 | next_to:0.063, down:0.045, in_front_of:0.025, near:0.022, up:0.017, over:0.014, on_top_of:0.014, through:0.011 |
| age_gender | 0.323 | 32 | man:0.186, woman:0.091, young:0.03, boy:0.025, girl:0.023, child:0.022, baby:0.011, little:0.009 |
| clothing | 0.051 | 37 | tie:0.01, hat:0.009, suit:0.008, glasses:0.006, shirt:0.006, shoe:0.003, uniform:0.003, jacket:0.002 |
| layout | 0.025 | 11 | air:0.014, corner:0.004, background:0.003, edge:0.001, rear:0.001, center:0.001, left:0.0, middle:0.0 |
| material | 0.028 | 19 | wooden:0.01, brick:0.004, glass:0.003, metal:0.002, steel:0.001, stone:0.001, paper:0.001, plastic:0.001 |
| obj_obj_rel | 0.273 | 467 | on>table:0.037, on>plate:0.017, at>table:0.015, on>skateboard:0.012, on>bed:0.011, on>bench:0.01, on>phone:0.009, on>surfboard:0.008 |

## objects per image
{'per_caption_distinct_classes': {'mean': 1.814, 'dist': {'0': 0.029, '1': 0.343, '2': 0.448, '3': 0.151, '4+': 0.029}}, 'per_image_union_classes': {'mean': 3.027, 'median': 3.0, 'dist': {'0': 0.0, '1': 0.093, '2': 0.304, '3': 0.295, '4': 0.172, '5': 0.087, '6+': 0.05}}, 'per_image_consensus_ge2_classes': {'mean': 2.115, 'dist': {'0': 0.006, '1': 0.246, '2': 0.459, '3': 0.218, '4+': 0.071}}, 'per_image_consensus_ge2_nonperson_classes': {'mean': 1.635, 'dist': {'0': 0.065, '1': 0.463, '2': 0.299, '3': 0.126, '4+': 0.047}}}

first object coverage 0.986, second 0.718

| first | n | 2nd cov | distinct 2nd | GS | top 2nd |
|---|---|---|---|---|---|
| person | 3923 | 0.856 | 108 | 0.97 | [('skateboard', 0.063), ('ball', 0.063), ('surfboard', 0.058), ('skis', 0.045), ('table', 0.044)] |
| cat | 253 | 0.901 | 54 | 0.96 | [('laptop', 0.075), ('chair', 0.07), ('bed', 0.07), ('toilet', 0.061), ('window', 0.061)] |
| train | 229 | 0.354 | 13 | 0.763 | [('person', 0.407), ('building', 0.185), ('bridge', 0.148), ('car', 0.111), ('bus', 0.025)] |
| dog | 207 | 0.845 | 42 | 0.936 | [('frisbee', 0.143), ('bed', 0.137), ('couch', 0.074), ('person', 0.074), ('chair', 0.057)] |
| food | 206 | 0.854 | 26 | 0.894 | [('plate', 0.25), ('table', 0.119), ('cake', 0.091), ('tray', 0.08), ('pizza', 0.051)] |
| airplane | 201 | 0.194 | 13 | 0.789 | [('person', 0.41), ('building', 0.128), ('car', 0.103), ('truck', 0.077), ('boat', 0.051)] |
| bus | 172 | 0.413 | 17 | 0.776 | [('person', 0.38), ('building', 0.254), ('car', 0.099), ('airplane', 0.028), ('truck', 0.028)] |
| giraffe | 151 | 0.285 | 12 | 0.847 | [('person', 0.279), ('zebra', 0.163), ('building', 0.14), ('food', 0.116), ('animal', 0.093)] |
| plate | 144 | 0.979 | 17 | 0.541 | [('food', 0.667), ('sandwich', 0.099), ('hot_dog', 0.035), ('pizza', 0.028), ('broccoli', 0.028)] |
| zebra | 133 | 0.173 | 8 | 0.76 | [('animal', 0.348), ('giraffe', 0.304), ('person', 0.13), ('food', 0.043), ('elephant', 0.043)] |
| toilet | 132 | 0.598 | 14 | 0.806 | [('sink', 0.354), ('bathtub', 0.177), ('chair', 0.152), ('door', 0.076), ('trash', 0.051)] |
| bird | 124 | 0.452 | 30 | 0.95 | [('bench', 0.125), ('flag', 0.071), ('person', 0.071), ('banana', 0.054), ('gate', 0.054)] |
| clock | 118 | 0.856 | 15 | 0.497 | [('building', 0.703), ('pole', 0.059), ('window', 0.03), ('table', 0.03), ('book', 0.03)] |
| pizza | 115 | 0.913 | 10 | 0.787 | [('food', 0.324), ('plate', 0.257), ('tray', 0.143), ('table', 0.114), ('box', 0.067)] |
| horse | 111 | 0.468 | 15 | 0.804 | [('person', 0.308), ('cart', 0.288), ('building', 0.077), ('dog', 0.077), ('bird', 0.038)] |
| table | 106 | 0.877 | 33 | 0.92 | [('computer', 0.194), ('food', 0.14), ('plate', 0.086), ('laptop', 0.054), ('chair', 0.054)] |
| cow | 100 | 0.36 | 10 | 0.81 | [('animal', 0.333), ('person', 0.194), ('building', 0.139), ('camera', 0.111), ('dog', 0.056)] |
| elephant | 99 | 0.333 | 10 | 0.54 | [('person', 0.667), ('statue', 0.091), ('luggage', 0.03), ('ball', 0.03), ('pillow', 0.03)] |
| sign | 98 | 0.714 | 18 | 0.882 | [('stop_sign', 0.186), ('pole', 0.186), ('building', 0.143), ('person', 0.114), ('traffic_light', 0.086)] |
| bed | 87 | 0.552 | 19 | 0.918 | [('table', 0.146), ('pillow', 0.146), ('shelf', 0.083), ('chair', 0.083), ('window', 0.083)] |

## pair splitting (cov = both defined; p_differ | defined; split = defined & differ / all pairs)
### same_first_object (ordered pairs 15937844)
| value | cov | p_differ | split |
|---|---|---|---|
| first_object | 1.0 | 0.0 | 0.0 |
| second_object | 0.723 | 0.968 | 0.699 |
| consensus_object_set | 1.0 | 0.962 | 0.962 |
| place | 0.073 | 0.896 | 0.065 |
| stuff | 0.05 | 0.882 | 0.044 |
| stuff_group | 0.063 | 0.753 | 0.048 |
| verb(any) | 0.721 | 0.933 | 0.673 |
| verb(activity) | 0.454 | 0.932 | 0.423 |
| sport_event | 0.026 | 0.791 | 0.021 |
| colour | 0.009 | 0.831 | 0.008 |
| count_exact | 0.021 | 0.397 | 0.008 |
| count_any | 0.061 | 0.704 | 0.043 |
| prep_specific | 0.067 | 0.891 | 0.06 |
| age_gender | 0.494 | 0.631 | 0.312 |
| clothing | 0.008 | 0.905 | 0.007 |
| layout | 0.001 | 0.411 | 0.0 |
| material | 0.0 | 0.635 | 0.0 |
| place_or_stuff | 0.191 | 0.942 | 0.18 |
### same_label_set (ordered pairs 271402)
| value | cov | p_differ | split |
|---|---|---|---|
| first_object | 0.988 | 0.138 | 0.136 |
| second_object | 0.457 | 0.335 | 0.153 |
| consensus_object_set | 0.993 | 0.514 | 0.51 |
| place | 0.135 | 0.409 | 0.055 |
| stuff | 0.31 | 0.645 | 0.2 |
| stuff_group | 0.369 | 0.336 | 0.124 |
| verb(any) | 0.582 | 0.728 | 0.423 |
| verb(activity) | 0.345 | 0.687 | 0.237 |
| sport_event | 0.057 | 0.123 | 0.007 |
| colour | 0.039 | 0.712 | 0.028 |
| count_exact | 0.036 | 0.41 | 0.015 |
| count_any | 0.072 | 0.684 | 0.05 |
| prep_specific | 0.094 | 0.776 | 0.073 |
| age_gender | 0.242 | 0.504 | 0.122 |
| clothing | 0.015 | 0.704 | 0.011 |
| layout | 0.004 | 0.1 | 0.0 |
| material | 0.001 | 0.452 | 0.001 |
| place_or_stuff | 0.513 | 0.7 | 0.359 |
### same_exact_code(CURRENT s42) (ordered pairs 118762)
| value | cov | p_differ | split |
|---|---|---|---|
| first_object | 0.966 | 0.313 | 0.302 |
| second_object | 0.518 | 0.572 | 0.296 |
| consensus_object_set | 0.99 | 0.734 | 0.727 |
| place | 0.284 | 0.274 | 0.078 |
| stuff | 0.171 | 0.458 | 0.078 |
| stuff_group | 0.196 | 0.178 | 0.035 |
| verb(any) | 0.371 | 0.682 | 0.253 |
| verb(activity) | 0.224 | 0.665 | 0.149 |
| sport_event | 0.127 | 0.171 | 0.022 |
| colour | 0.058 | 0.583 | 0.034 |
| count_exact | 0.024 | 0.379 | 0.009 |
| count_any | 0.05 | 0.622 | 0.031 |
| prep_specific | 0.059 | 0.73 | 0.043 |
| age_gender | 0.122 | 0.389 | 0.048 |
| clothing | 0.003 | 0.554 | 0.001 |
| layout | 0.003 | 0.136 | 0.0 |
| material | 0.005 | 0.745 | 0.003 |
| place_or_stuff | 0.477 | 0.423 | 0.202 |
### all_pairs(reference) (ordered pairs 80991000)
| value | cov | p_differ | split |
|---|---|---|---|
| first_object | 0.972 | 0.797 | 0.775 |
| second_object | 0.515 | 0.979 | 0.505 |
| consensus_object_set | 0.987 | 0.992 | 0.979 |
| place | 0.097 | 0.935 | 0.091 |
| stuff | 0.066 | 0.941 | 0.062 |
| stuff_group | 0.085 | 0.808 | 0.069 |
| verb(any) | 0.446 | 0.934 | 0.417 |
| verb(activity) | 0.173 | 0.951 | 0.165 |
| sport_event | 0.006 | 0.808 | 0.005 |
| colour | 0.031 | 0.855 | 0.027 |
| count_exact | 0.019 | 0.429 | 0.008 |
| count_any | 0.047 | 0.747 | 0.035 |
| prep_specific | 0.075 | 0.902 | 0.068 |
| age_gender | 0.105 | 0.636 | 0.066 |
| clothing | 0.003 | 0.916 | 0.002 |
| layout | 0.001 | 0.661 | 0.0 |
| material | 0.001 | 0.817 | 0.001 |
| place_or_stuff | 0.239 | 0.966 | 0.231 |

code collisions: {'images_in_exact_code_groups': 0.649, 'n_groups': 1015, 'max_group': 105, 'pairs': 59381, 'pair_same_label_set': 0.257, 'pair_share_ge1_label': 0.956}
label groups: {'images_in_shared_label_set': 0.687, 'n_groups': 754}

colour binding (noun after colour word): {'no_noun_within_2': 0.234, 'obj:animal': 0.12, 'obj:vehicle': 0.116, 'stuff_or_place': 0.101, 'clothing_or_hair': 0.083, 'obj:furniture': 0.071, 'obj:outdoor': 0.058, 'obj:kitchen': 0.049, 'obj:indoor': 0.043, 'obj:sports': 0.031, 'obj:food': 0.031, 'obj:plant': 0.016, 'obj:appliance': 0.012, 'obj:structure': 0.011, 'obj:electronic': 0.01, 'obj:person': 0.01, 'other': 0.007}
