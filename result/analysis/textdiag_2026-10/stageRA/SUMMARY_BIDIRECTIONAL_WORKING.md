# Bidirectional absolute rates on the global-first DNA — working recipes and their OFF controls (existing validation outputs)

share = the two images share an element of that axis (lexical rule); d = base distance between the two images' codons in that axis's slot.
lift_d = P(share | d) / P(share) = P(d | share) / P(d) (same pair population). Seed means over 42-44. global_differs = pairs whose GLOBAL
CODEWORD differs (it does not control all other context and is not an unseen-combination test). OFF-W15 / OFF are system controls.

| dataset | model | axis | stratum | P(d=0 | share) | P(d=1 | share) | P(d=0) | P(d=1) | P(share | d=0) | P(share | d=1) | lift_0 | lift_1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| COCO | T10W15 (working) | primary_object | all_pairs | 0.202 | 0.268 | 0.035 | 0.142 | 0.233 | 0.076 | 5.77 | 1.88 |
| COCO | T10W15 (working) | primary_object | global_differs | 0.136 | 0.284 | 0.028 | 0.141 | 0.172 | 0.071 | 4.85 | 2.01 |
| COCO | T10W15 (working) | other_object | all_pairs | 0.182 | 0.189 | 0.041 | 0.140 | 0.104 | 0.032 | 4.46 | 1.35 |
| COCO | T10W15 (working) | other_object | global_differs | 0.155 | 0.191 | 0.035 | 0.138 | 0.096 | 0.030 | 4.36 | 1.38 |
| COCO | T10W15 (working) | action | all_pairs | 0.292 | 0.234 | 0.072 | 0.127 | 0.066 | 0.030 | 4.14 | 1.88 |
| COCO | T10W15 (working) | action | global_differs | 0.245 | 0.253 | 0.067 | 0.126 | 0.052 | 0.028 | 3.75 | 2.04 |
| COCO | T10W15 (working) | scene_type | all_pairs | 0.183 | 0.257 | 0.036 | 0.133 | 0.377 | 0.142 | 5.09 | 1.92 |
| COCO | T10W15 (working) | scene_type | global_differs | 0.146 | 0.258 | 0.031 | 0.131 | 0.323 | 0.134 | 4.74 | 1.96 |
| COCO | OFF-W15 (system control, CTLW) | primary_object | all_pairs | 0.218 | 0.102 | 0.158 | 0.089 | 0.056 | 0.046 | 1.38 | 1.14 |
| COCO | OFF-W15 (system control, CTLW) | primary_object | global_differs | 0.185 | 0.094 | 0.153 | 0.089 | 0.043 | 0.037 | 1.20 | 1.06 |
| COCO | OFF-W15 (system control, CTLW) | other_object | all_pairs | 0.177 | 0.128 | 0.134 | 0.099 | 0.031 | 0.030 | 1.33 | 1.30 |
| COCO | OFF-W15 (system control, CTLW) | other_object | global_differs | 0.151 | 0.125 | 0.130 | 0.099 | 0.026 | 0.028 | 1.18 | 1.28 |
| COCO | OFF-W15 (system control, CTLW) | action | all_pairs | 0.200 | 0.134 | 0.146 | 0.095 | 0.022 | 0.022 | 1.37 | 1.41 |
| COCO | OFF-W15 (system control, CTLW) | action | global_differs | 0.159 | 0.138 | 0.142 | 0.095 | 0.016 | 0.020 | 1.12 | 1.45 |
| COCO | OFF-W15 (system control, CTLW) | scene_type | all_pairs | 0.221 | 0.099 | 0.156 | 0.084 | 0.105 | 0.087 | 1.42 | 1.17 |
| COCO | OFF-W15 (system control, CTLW) | scene_type | global_differs | 0.197 | 0.094 | 0.151 | 0.084 | 0.089 | 0.077 | 1.30 | 1.12 |
| NUS | base (working) | primary_object | all_pairs | 0.208 | 0.287 | 0.031 | 0.137 | 0.169 | 0.053 | 6.71 | 2.10 |
| NUS | base (working) | primary_object | global_differs | 0.155 | 0.298 | 0.025 | 0.135 | 0.136 | 0.048 | 6.19 | 2.20 |
| NUS | base (working) | condition | all_pairs | 0.191 | 0.212 | 0.058 | 0.130 | 0.468 | 0.232 | 3.28 | 1.63 |
| NUS | base (working) | condition | global_differs | 0.182 | 0.213 | 0.055 | 0.129 | 0.469 | 0.230 | 3.34 | 1.64 |
| NUS | base (working) | action | all_pairs | 0.318 | 0.169 | 0.040 | 0.123 | 0.191 | 0.033 | 7.84 | 1.36 |
| NUS | base (working) | action | global_differs | 0.274 | 0.175 | 0.035 | 0.122 | 0.167 | 0.031 | 7.67 | 1.42 |
| NUS | base (working) | scene_type | all_pairs | 0.186 | 0.284 | 0.035 | 0.141 | 0.333 | 0.126 | 5.34 | 2.02 |
| NUS | base (working) | scene_type | global_differs | 0.162 | 0.284 | 0.030 | 0.139 | 0.313 | 0.120 | 5.35 | 2.05 |
| NUS | OFF (matched to base) | primary_object | all_pairs | 0.131 | 0.195 | 0.048 | 0.122 | 0.069 | 0.040 | 2.76 | 1.60 |
| NUS | OFF (matched to base) | primary_object | global_differs | 0.083 | 0.194 | 0.043 | 0.121 | 0.042 | 0.035 | 1.92 | 1.61 |
| NUS | OFF (matched to base) | condition | all_pairs | 0.059 | 0.133 | 0.043 | 0.120 | 0.198 | 0.158 | 1.39 | 1.11 |
| NUS | OFF (matched to base) | condition | global_differs | 0.050 | 0.131 | 0.039 | 0.119 | 0.184 | 0.155 | 1.31 | 1.10 |
| NUS | OFF (matched to base) | action | all_pairs | 0.102 | 0.193 | 0.040 | 0.127 | 0.062 | 0.037 | 2.56 | 1.53 |
| NUS | OFF (matched to base) | action | global_differs | 0.062 | 0.191 | 0.036 | 0.126 | 0.038 | 0.034 | 1.75 | 1.54 |
| NUS | OFF (matched to base) | scene_type | all_pairs | 0.103 | 0.178 | 0.041 | 0.125 | 0.161 | 0.089 | 2.58 | 1.42 |
| NUS | OFF (matched to base) | scene_type | global_differs | 0.080 | 0.176 | 0.036 | 0.124 | 0.132 | 0.083 | 2.26 | 1.41 |
| Flickr | base (working) | primary_object | all_pairs | 0.177 | 0.296 | 0.033 | 0.139 | 0.155 | 0.061 | 5.41 | 2.12 |
| Flickr | base (working) | primary_object | global_differs | 0.132 | 0.299 | 0.026 | 0.137 | 0.130 | 0.056 | 5.07 | 2.17 |
| Flickr | base (working) | condition | all_pairs | 0.176 | 0.257 | 0.074 | 0.157 | 0.212 | 0.147 | 2.39 | 1.65 |
| Flickr | base (working) | condition | global_differs | 0.166 | 0.258 | 0.070 | 0.156 | 0.208 | 0.145 | 2.39 | 1.67 |
| Flickr | base (working) | action | all_pairs | 0.223 | 0.250 | 0.045 | 0.144 | 0.082 | 0.029 | 4.97 | 1.74 |
| Flickr | base (working) | action | global_differs | 0.178 | 0.259 | 0.039 | 0.143 | 0.068 | 0.027 | 4.52 | 1.82 |
| Flickr | base (working) | scene_type | all_pairs | 0.119 | 0.231 | 0.034 | 0.145 | 0.146 | 0.067 | 3.50 | 1.59 |
| Flickr | base (working) | scene_type | global_differs | 0.102 | 0.230 | 0.030 | 0.143 | 0.136 | 0.064 | 3.39 | 1.60 |
| Flickr | OFF (matched to base) | primary_object | all_pairs | 0.092 | 0.166 | 0.027 | 0.133 | 0.099 | 0.036 | 3.46 | 1.25 |
| Flickr | OFF (matched to base) | primary_object | global_differs | 0.057 | 0.164 | 0.021 | 0.131 | 0.069 | 0.032 | 2.66 | 1.25 |
| Flickr | OFF (matched to base) | condition | all_pairs | 0.053 | 0.164 | 0.028 | 0.135 | 0.166 | 0.108 | 1.87 | 1.21 |
| Flickr | OFF (matched to base) | condition | global_differs | 0.042 | 0.163 | 0.024 | 0.134 | 0.155 | 0.106 | 1.78 | 1.21 |
| Flickr | OFF (matched to base) | action | all_pairs | 0.111 | 0.190 | 0.027 | 0.136 | 0.067 | 0.023 | 4.09 | 1.40 |
| Flickr | OFF (matched to base) | action | global_differs | 0.066 | 0.193 | 0.022 | 0.135 | 0.046 | 0.021 | 3.05 | 1.43 |
| Flickr | OFF (matched to base) | scene_type | all_pairs | 0.078 | 0.179 | 0.026 | 0.137 | 0.125 | 0.055 | 2.99 | 1.31 |
| Flickr | OFF (matched to base) | scene_type | global_differs | 0.060 | 0.177 | 0.021 | 0.136 | 0.114 | 0.053 | 2.84 | 1.31 |

Inputs missing: none

## Appendix — integer counts per seed (pairs, share_pairs, n_d / share_d for d = 0 and 1)

| dataset | model | axis | stratum | seed | pairs | share_pairs | n_0 | share_0 | n_1 | share_1 |
|---|---|---|---|---|---|---|---|---|---|---|
| COCO | T10W15 (working) | primary_object | all_pairs | 42 | 499500 | 20181 | 16518 | 4108 | 74129 | 5671 |
| COCO | T10W15 (working) | primary_object | all_pairs | 43 | 499500 | 20181 | 17163 | 4031 | 69328 | 4902 |
| COCO | T10W15 (working) | primary_object | all_pairs | 44 | 499500 | 20181 | 18952 | 4087 | 69991 | 5660 |
| COCO | T10W15 (working) | primary_object | global_differs | 42 | 491007 | 17371 | 12944 | 2299 | 72388 | 5217 |
| COCO | T10W15 (working) | primary_object | global_differs | 43 | 490875 | 17429 | 13298 | 2348 | 67604 | 4522 |
| COCO | T10W15 (working) | primary_object | global_differs | 44 | 490447 | 17364 | 15228 | 2451 | 67900 | 5050 |
| COCO | T10W15 (working) | other_object | all_pairs | 42 | 499500 | 11663 | 21290 | 2503 | 67141 | 2387 |
| COCO | T10W15 (working) | other_object | all_pairs | 43 | 499500 | 11663 | 18919 | 1851 | 72955 | 1939 |
| COCO | T10W15 (working) | other_object | all_pairs | 44 | 499500 | 11663 | 20727 | 2009 | 69380 | 2272 |
| COCO | T10W15 (working) | other_object | global_differs | 42 | 491007 | 10793 | 18189 | 2065 | 65323 | 2242 |
| COCO | T10W15 (working) | other_object | global_differs | 43 | 490875 | 10719 | 16285 | 1404 | 71057 | 1794 |
| COCO | T10W15 (working) | other_object | global_differs | 44 | 490447 | 10761 | 17481 | 1525 | 67488 | 2121 |
| COCO | T10W15 (working) | action | all_pairs | 42 | 499500 | 7927 | 35908 | 2113 | 65043 | 2097 |
| COCO | T10W15 (working) | action | all_pairs | 43 | 499500 | 7927 | 31075 | 2492 | 74496 | 1776 |
| COCO | T10W15 (working) | action | all_pairs | 44 | 499500 | 7927 | 40258 | 2344 | 50512 | 1696 |
| COCO | T10W15 (working) | action | global_differs | 42 | 491007 | 6882 | 32738 | 1463 | 63605 | 1986 |
| COCO | T10W15 (working) | action | global_differs | 43 | 490875 | 6923 | 28245 | 1916 | 72970 | 1683 |
| COCO | T10W15 (working) | action | global_differs | 44 | 490447 | 6738 | 36927 | 1653 | 49110 | 1532 |
| COCO | T10W15 (working) | scene_type | all_pairs | 42 | 499500 | 36979 | 18040 | 6927 | 62659 | 8381 |
| COCO | T10W15 (working) | scene_type | all_pairs | 43 | 499500 | 36979 | 15418 | 6116 | 70398 | 10471 |
| COCO | T10W15 (working) | scene_type | all_pairs | 44 | 499500 | 36979 | 20883 | 7302 | 66709 | 9649 |
| COCO | T10W15 (working) | scene_type | global_differs | 42 | 491007 | 33682 | 15279 | 5129 | 60722 | 7720 |
| COCO | T10W15 (working) | scene_type | global_differs | 43 | 490875 | 33570 | 12535 | 4263 | 68264 | 9592 |
| COCO | T10W15 (working) | scene_type | global_differs | 44 | 490447 | 33128 | 17787 | 5237 | 63924 | 8549 |
| COCO | OFF-W15 (system control, CTLW) | primary_object | all_pairs | 42 | 499500 | 20181 | 80568 | 4704 | 41984 | 2071 |
| COCO | OFF-W15 (system control, CTLW) | primary_object | all_pairs | 43 | 499500 | 20181 | 71711 | 4035 | 41904 | 1775 |
| COCO | OFF-W15 (system control, CTLW) | primary_object | all_pairs | 44 | 499500 | 20181 | 84346 | 4462 | 50143 | 2320 |
| COCO | OFF-W15 (system control, CTLW) | primary_object | global_differs | 42 | 491294 | 17337 | 76932 | 3452 | 41074 | 1684 |
| COCO | OFF-W15 (system control, CTLW) | primary_object | global_differs | 43 | 490898 | 17337 | 68418 | 2917 | 40798 | 1364 |
| COCO | OFF-W15 (system control, CTLW) | primary_object | global_differs | 44 | 490760 | 17321 | 80718 | 3236 | 48900 | 1829 |
| COCO | OFF-W15 (system control, CTLW) | other_object | all_pairs | 42 | 499500 | 11663 | 59582 | 2034 | 53426 | 1349 |
| COCO | OFF-W15 (system control, CTLW) | other_object | all_pairs | 43 | 499500 | 11663 | 67225 | 2118 | 46827 | 1601 |
| COCO | OFF-W15 (system control, CTLW) | other_object | all_pairs | 44 | 499500 | 11663 | 74095 | 2035 | 48394 | 1522 |
| COCO | OFF-W15 (system control, CTLW) | other_object | global_differs | 42 | 491294 | 10751 | 56295 | 1597 | 52331 | 1215 |
| COCO | OFF-W15 (system control, CTLW) | other_object | global_differs | 43 | 490898 | 10730 | 63817 | 1694 | 45760 | 1451 |
| COCO | OFF-W15 (system control, CTLW) | other_object | global_differs | 44 | 490760 | 10695 | 70687 | 1574 | 47146 | 1360 |
| COCO | OFF-W15 (system control, CTLW) | action | all_pairs | 42 | 499500 | 7927 | 79076 | 1711 | 44226 | 1041 |
| COCO | OFF-W15 (system control, CTLW) | action | all_pairs | 43 | 499500 | 7927 | 67776 | 1487 | 42945 | 900 |
| COCO | OFF-W15 (system control, CTLW) | action | all_pairs | 44 | 499500 | 7927 | 72303 | 1552 | 55849 | 1252 |
| COCO | OFF-W15 (system control, CTLW) | action | global_differs | 42 | 491294 | 6877 | 75615 | 1218 | 43635 | 934 |
| COCO | OFF-W15 (system control, CTLW) | action | global_differs | 43 | 490898 | 6872 | 64349 | 1003 | 42152 | 801 |
| COCO | OFF-W15 (system control, CTLW) | action | global_differs | 44 | 490760 | 6887 | 68916 | 1065 | 54691 | 1114 |
| COCO | OFF-W15 (system control, CTLW) | scene_type | all_pairs | 42 | 499500 | 36979 | 75738 | 7955 | 38380 | 3305 |
| COCO | OFF-W15 (system control, CTLW) | scene_type | all_pairs | 43 | 499500 | 36979 | 79297 | 8649 | 45785 | 3321 |
| COCO | OFF-W15 (system control, CTLW) | scene_type | all_pairs | 44 | 499500 | 36979 | 78214 | 7889 | 42316 | 4313 |
| COCO | OFF-W15 (system control, CTLW) | scene_type | global_differs | 42 | 491294 | 33680 | 72255 | 6445 | 37561 | 2901 |
| COCO | OFF-W15 (system control, CTLW) | scene_type | global_differs | 43 | 490898 | 33408 | 75772 | 7023 | 44815 | 2731 |
| COCO | OFF-W15 (system control, CTLW) | scene_type | global_differs | 44 | 490760 | 33331 | 74683 | 6291 | 41319 | 3785 |
| NUS | base (working) | primary_object | all_pairs | 42 | 550725 | 13876 | 17140 | 2783 | 72006 | 3644 |
| NUS | base (working) | primary_object | all_pairs | 43 | 550725 | 13876 | 17540 | 3536 | 81091 | 3833 |
| NUS | base (working) | primary_object | all_pairs | 44 | 550725 | 13876 | 16454 | 2353 | 73819 | 4469 |
| NUS | base (working) | primary_object | global_differs | 42 | 541374 | 11988 | 13681 | 1805 | 69828 | 3258 |
| NUS | base (working) | primary_object | global_differs | 43 | 540379 | 11690 | 13907 | 2334 | 78396 | 3363 |
| NUS | base (working) | primary_object | global_differs | 44 | 540967 | 11904 | 12825 | 1370 | 71542 | 3967 |
| NUS | base (working) | condition | all_pairs | 42 | 550725 | 78590 | 28292 | 13356 | 63694 | 15980 |
| NUS | base (working) | condition | all_pairs | 43 | 550725 | 78590 | 33753 | 16012 | 67924 | 13854 |
| NUS | base (working) | condition | all_pairs | 44 | 550725 | 78590 | 34343 | 15683 | 82778 | 20037 |
| NUS | base (working) | condition | global_differs | 42 | 541374 | 75986 | 25621 | 12152 | 62445 | 15559 |
| NUS | base (working) | condition | global_differs | 43 | 540379 | 75794 | 31311 | 14966 | 66466 | 13365 |
| NUS | base (working) | condition | global_differs | 44 | 540967 | 75806 | 31749 | 14390 | 80994 | 19505 |
| NUS | base (working) | action | all_pairs | 42 | 550725 | 13413 | 26708 | 5190 | 62760 | 1662 |
| NUS | base (working) | action | all_pairs | 43 | 550725 | 13413 | 20636 | 4280 | 66090 | 2483 |
| NUS | base (working) | action | all_pairs | 44 | 550725 | 13413 | 19511 | 3344 | 74680 | 2638 |
| NUS | base (working) | action | global_differs | 42 | 541374 | 11830 | 23664 | 4166 | 61279 | 1483 |
| NUS | base (working) | action | global_differs | 43 | 540379 | 11756 | 17605 | 3314 | 64072 | 2173 |
| NUS | base (working) | action | global_differs | 44 | 540967 | 11735 | 16188 | 2214 | 73214 | 2508 |
| NUS | base (working) | scene_type | all_pairs | 42 | 550725 | 34364 | 21396 | 6773 | 77731 | 11296 |
| NUS | base (working) | scene_type | all_pairs | 43 | 550725 | 34364 | 16802 | 5093 | 78405 | 8904 |
| NUS | base (working) | scene_type | all_pairs | 44 | 550725 | 34364 | 19257 | 7323 | 76894 | 9103 |
| NUS | base (working) | scene_type | global_differs | 42 | 541374 | 31646 | 18664 | 5417 | 74793 | 10420 |
| NUS | base (working) | scene_type | global_differs | 43 | 540379 | 31515 | 14114 | 3979 | 75854 | 8080 |
| NUS | base (working) | scene_type | global_differs | 44 | 540967 | 31608 | 16168 | 5919 | 74480 | 8445 |
| NUS | OFF (matched to base) | primary_object | all_pairs | 42 | 550725 | 13876 | 20993 | 1543 | 74861 | 3064 |
| NUS | OFF (matched to base) | primary_object | all_pairs | 43 | 550725 | 13876 | 32621 | 2093 | 60968 | 2832 |
| NUS | OFF (matched to base) | primary_object | all_pairs | 44 | 550725 | 13876 | 25654 | 1814 | 65805 | 2218 |
| NUS | OFF (matched to base) | primary_object | global_differs | 42 | 541166 | 11927 | 18177 | 781 | 72827 | 2595 |
| NUS | OFF (matched to base) | primary_object | global_differs | 43 | 540566 | 11790 | 29578 | 1165 | 59165 | 2388 |
| NUS | OFF (matched to base) | primary_object | global_differs | 44 | 540967 | 11904 | 22753 | 1002 | 64157 | 1937 |
| NUS | OFF (matched to base) | condition | all_pairs | 42 | 550725 | 78590 | 24265 | 4940 | 68741 | 11796 |
| NUS | OFF (matched to base) | condition | all_pairs | 43 | 550725 | 78590 | 26390 | 4818 | 67435 | 10934 |
| NUS | OFF (matched to base) | condition | all_pairs | 44 | 550725 | 78590 | 20339 | 4239 | 61859 | 8719 |
| NUS | OFF (matched to base) | condition | global_differs | 42 | 541166 | 75934 | 21612 | 4126 | 66964 | 11253 |
| NUS | OFF (matched to base) | condition | global_differs | 43 | 540566 | 75815 | 23477 | 3928 | 65560 | 10410 |
| NUS | OFF (matched to base) | condition | global_differs | 44 | 540967 | 75806 | 17685 | 3422 | 60078 | 8235 |
| NUS | OFF (matched to base) | action | all_pairs | 42 | 550725 | 13413 | 21736 | 1295 | 68078 | 2803 |
| NUS | OFF (matched to base) | action | all_pairs | 43 | 550725 | 13413 | 20221 | 1353 | 80385 | 2580 |
| NUS | OFF (matched to base) | action | all_pairs | 44 | 550725 | 13413 | 24264 | 1462 | 61800 | 2375 |
| NUS | OFF (matched to base) | action | global_differs | 42 | 541166 | 11804 | 18788 | 650 | 66362 | 2465 |
| NUS | OFF (matched to base) | action | global_differs | 43 | 540566 | 11856 | 17558 | 725 | 77884 | 2168 |
| NUS | OFF (matched to base) | action | global_differs | 44 | 540967 | 11735 | 21462 | 833 | 59997 | 2145 |
| NUS | OFF (matched to base) | scene_type | all_pairs | 42 | 550725 | 34364 | 21412 | 3471 | 67806 | 5819 |
| NUS | OFF (matched to base) | scene_type | all_pairs | 43 | 550725 | 34364 | 17446 | 3164 | 73993 | 6529 |
| NUS | OFF (matched to base) | scene_type | all_pairs | 44 | 550725 | 34364 | 28157 | 3954 | 65350 | 5992 |
| NUS | OFF (matched to base) | scene_type | global_differs | 42 | 541166 | 31715 | 18801 | 2493 | 66039 | 5305 |
| NUS | OFF (matched to base) | scene_type | global_differs | 43 | 540566 | 31497 | 14443 | 2126 | 72127 | 5941 |
| NUS | OFF (matched to base) | scene_type | global_differs | 44 | 540967 | 31608 | 25463 | 2980 | 63514 | 5408 |
| Flickr | base (working) | primary_object | all_pairs | 42 | 1999000 | 57220 | 61641 | 10487 | 269773 | 14165 |
| Flickr | base (working) | primary_object | all_pairs | 43 | 1999000 | 57220 | 70659 | 9723 | 273414 | 15836 |
| Flickr | base (working) | primary_object | all_pairs | 44 | 1999000 | 57220 | 64661 | 10126 | 290343 | 20821 |
| Flickr | base (working) | primary_object | global_differs | 42 | 1962874 | 50184 | 47071 | 6547 | 262027 | 12778 |
| Flickr | base (working) | primary_object | global_differs | 43 | 1962592 | 50472 | 55935 | 6386 | 265498 | 14000 |
| Flickr | base (working) | primary_object | global_differs | 44 | 1962029 | 50233 | 51031 | 6945 | 280898 | 18375 |
| Flickr | base (working) | condition | all_pairs | 42 | 1999000 | 177579 | 139651 | 28005 | 320128 | 40943 |
| Flickr | base (working) | condition | all_pairs | 43 | 1999000 | 177579 | 173450 | 34807 | 251879 | 40512 |
| Flickr | base (working) | condition | all_pairs | 44 | 1999000 | 177579 | 131951 | 30977 | 368732 | 55710 |
| Flickr | base (working) | condition | global_differs | 42 | 1962874 | 171051 | 128496 | 25150 | 312963 | 39697 |
| Flickr | base (working) | condition | global_differs | 43 | 1962592 | 170700 | 161589 | 31719 | 245463 | 38888 |
| Flickr | base (working) | condition | global_differs | 44 | 1962029 | 170884 | 121753 | 28145 | 359632 | 53824 |
| Flickr | base (working) | action | all_pairs | 42 | 1999000 | 32919 | 87324 | 6525 | 280817 | 8689 |
| Flickr | base (working) | action | all_pairs | 43 | 1999000 | 32919 | 80267 | 6820 | 274944 | 8041 |
| Flickr | base (working) | action | all_pairs | 44 | 1999000 | 32919 | 101265 | 8715 | 307816 | 7930 |
| Flickr | base (working) | action | global_differs | 42 | 1962874 | 29575 | 74361 | 4527 | 273589 | 8072 |
| Flickr | base (working) | action | global_differs | 43 | 1962592 | 29205 | 67396 | 4512 | 267711 | 7485 |
| Flickr | base (working) | action | global_differs | 44 | 1962029 | 29255 | 88800 | 6638 | 299369 | 7271 |
| Flickr | base (working) | scene_type | all_pairs | 42 | 1999000 | 83520 | 56664 | 8320 | 268079 | 16405 |
| Flickr | base (working) | scene_type | all_pairs | 43 | 1999000 | 83520 | 63221 | 9216 | 299888 | 21183 |
| Flickr | base (working) | scene_type | all_pairs | 44 | 1999000 | 83520 | 84736 | 12398 | 299265 | 20310 |
| Flickr | base (working) | scene_type | global_differs | 42 | 1962874 | 78792 | 47021 | 6291 | 260391 | 15321 |
| Flickr | base (working) | scene_type | global_differs | 43 | 1962592 | 78849 | 53780 | 7419 | 291809 | 19817 |
| Flickr | base (working) | scene_type | global_differs | 44 | 1962029 | 78926 | 75243 | 10338 | 291645 | 19272 |
| Flickr | OFF (matched to base) | primary_object | all_pairs | 42 | 1999000 | 57220 | 55495 | 5334 | 264663 | 10026 |
| Flickr | OFF (matched to base) | primary_object | all_pairs | 43 | 1999000 | 57220 | 54406 | 5240 | 274704 | 10030 |
| Flickr | OFF (matched to base) | primary_object | all_pairs | 44 | 1999000 | 57220 | 50436 | 5264 | 256486 | 8489 |
| Flickr | OFF (matched to base) | primary_object | global_differs | 42 | 1962412 | 50526 | 42662 | 2615 | 257482 | 9027 |
| Flickr | OFF (matched to base) | primary_object | global_differs | 43 | 1963617 | 50763 | 43389 | 3076 | 266831 | 8666 |
| Flickr | OFF (matched to base) | primary_object | global_differs | 44 | 1964236 | 50443 | 40228 | 2964 | 249813 | 7221 |
| Flickr | OFF (matched to base) | condition | all_pairs | 42 | 1999000 | 177579 | 57138 | 9704 | 281089 | 30388 |
| Flickr | OFF (matched to base) | condition | all_pairs | 43 | 1999000 | 177579 | 62734 | 10232 | 265302 | 28882 |
| Flickr | OFF (matched to base) | condition | all_pairs | 44 | 1999000 | 177579 | 50965 | 8469 | 264972 | 28173 |
| Flickr | OFF (matched to base) | condition | global_differs | 42 | 1962412 | 170942 | 45470 | 7066 | 274053 | 29146 |
| Flickr | OFF (matched to base) | condition | global_differs | 43 | 1963617 | 171203 | 51988 | 7955 | 258242 | 27544 |
| Flickr | OFF (matched to base) | condition | global_differs | 44 | 1964236 | 171257 | 41166 | 6467 | 257902 | 26829 |
| Flickr | OFF (matched to base) | action | all_pairs | 42 | 1999000 | 32919 | 53396 | 4014 | 273803 | 7079 |
| Flickr | OFF (matched to base) | action | all_pairs | 43 | 1999000 | 32919 | 51565 | 3241 | 272949 | 5827 |
| Flickr | OFF (matched to base) | action | all_pairs | 44 | 1999000 | 32919 | 58704 | 3749 | 269764 | 5906 |
| Flickr | OFF (matched to base) | action | global_differs | 42 | 1962412 | 29433 | 40083 | 2008 | 267242 | 6582 |
| Flickr | OFF (matched to base) | action | global_differs | 43 | 1963617 | 29486 | 40180 | 1747 | 267147 | 5105 |
| Flickr | OFF (matched to base) | action | global_differs | 44 | 1964236 | 29627 | 47439 | 2075 | 263486 | 5433 |
| Flickr | OFF (matched to base) | scene_type | all_pairs | 42 | 1999000 | 83520 | 47892 | 5936 | 269699 | 15154 |
| Flickr | OFF (matched to base) | scene_type | all_pairs | 43 | 1999000 | 83520 | 57323 | 7831 | 270851 | 15028 |
| Flickr | OFF (matched to base) | scene_type | all_pairs | 44 | 1999000 | 83520 | 50792 | 5820 | 279833 | 14723 |
| Flickr | OFF (matched to base) | scene_type | global_differs | 42 | 1962412 | 78673 | 36333 | 3978 | 261863 | 14096 |
| Flickr | OFF (matched to base) | scene_type | global_differs | 43 | 1963617 | 79051 | 46135 | 5817 | 263365 | 14140 |
| Flickr | OFF (matched to base) | scene_type | global_differs | 44 | 1964236 | 78999 | 41004 | 4398 | 273254 | 13733 |
