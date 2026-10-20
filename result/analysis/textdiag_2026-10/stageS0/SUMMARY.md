# Stage S0 summary (input-side diagnostics, no training)

## D7 MS-COCO pointing game (1,000 held-out images)

| test | feature | hit − chance | mass ratio (chance 1) | AUC (chance .5) |
|---|---|---|---|---|
| D7a | current | -0.063 [-0.0729, -0.0518] | 0.37 [0.3492, 0.3922] | 0.239 |
| D7a | clear | +0.458 [0.4375, 0.4783] | 8.33 [7.9017, 8.7199] | 0.890 |
| D7a | value | +0.348 [0.3276, 0.3689] | 8.05 [7.6175, 8.508] | 0.824 |
| D7a | oracle | +0.843 [0.834, 0.8505] | 18.76 [17.9906, 19.556] | 1.000 |
| D7a | shuffled_current | -0.030 [-0.0463, -0.0137] | 0.89 [0.8319, 0.963] | 0.467 |
| D7a | shuffled_clear | +0.046 [0.0298, 0.0639] | 1.27 [1.1848, 1.3612] | 0.547 |
| D7b | current | -0.047 [-0.0798, -0.0134] | 0.46 [0.3775, 0.5301] | 0.213 |
| D7b | clear | +0.509 [0.4587, 0.5572] | 7.79 [6.8493, 8.8419] | 0.924 |
| D7b | value | +0.512 [0.4615, 0.5573] | 7.32 [6.438, 8.3324] | 0.898 |
| D7b | oracle | +0.810 [0.7886, 0.8303] | 14.38 [12.7949, 16.2505] | 1.000 |
| D7b | shuffled_current | -0.035 [-0.0963, 0.036] | 0.74 [0.6195, 0.8696] | 0.434 |
| D7b | shuffled_clear | +0.099 [0.0174, 0.1859] | 1.66 [1.119, 2.5007] | 0.614 |

S1 pass rule: {'D7a ratio diff CI>0': True, 'D7a hit-excess diff CI>0': True, 'D7b ratio diff CI>0': True, 'clear D7a ratio CI>1': True, 'S1_pass': True}

Post-hoc (not pre-registered) same-image wrong-category control: current right 0.37 vs wrong 0.63; clear right 8.84 vs wrong 0.91; value right 8.71 vs wrong 0.69

## D7c trained B1 router (slot mass ratio on the named object; chance 1)

| seed | routing | primary | secondary | activity | colour | primary − others |
|---|---|---|---|---|---|---|
| 42 | caption_routed | 1.71 | 0.77 | 0.90 | 0.77 | +0.90 [0.7213, 1.0934] |
| 42 | deployed | 1.20 | 0.81 | 1.25 | 0.80 | +0.25 [0.1153, 0.3753] |
| 43 | caption_routed | 1.53 | 0.68 | 0.97 | 0.96 | +0.66 [0.5016, 0.8309] |
| 43 | deployed | 1.39 | 0.94 | 0.75 | 0.97 | +0.50 [0.4064, 0.6212] |
| 44 | caption_routed | 1.59 | 0.72 | 1.00 | 0.82 | +0.74 [0.5784, 0.9325] |
| 44 | deployed | 1.17 | 0.54 | 0.78 | 1.58 | +0.20 [0.1053, 0.291] |

## D8 axis-caption distinctness

| dataset | space | within-image cross-axis cos | cross-image same-axis cos | axis-id acc (chance .25) |
|---|---|---|---|---|
| flickr25k | raw | 0.600 | 0.491 | 0.701 |
| flickr25k | whitened | 0.200 | 0.021 | 0.758 |
| nuswide | raw | 0.617 | 0.512 | 0.717 |
| nuswide | whitened | 0.178 | 0.023 | 0.781 |
| mscoco | raw | 0.583 | 0.531 | 0.787 |
| mscoco | whitened | 0.138 | 0.031 | 0.870 |

## D8e / D9 probe ceiling per axis and headroom over B1

| dataset (T) | axis | probe R global | probe R clear-mean | probe R current-mean | oracle R | B1 deployed codon R | headroom | kept |
|---|---|---|---|---|---|---|---|---|
| flickr25k (0.1) | primary_object | 0.3072 | 0.1994 | 0.229 | 0.9762 | 0.4488 | -0.1416 | True |
| flickr25k (0.1) | secondary_object | -0.0045 | 0.1201 | -0.0157 | 1.083 | 0.1368 | -0.0167 | True |
| flickr25k (0.1) | activity_or_relation | -0.0351 | -0.0671 | -0.0621 | 0.9368 | 0.1009 | -0.136 | False |
| flickr25k (0.1) | color_texture | 0.2523 | 0.2515 | 0.2702 | 0.8946 | -0.0657 | 0.3359 | True |
| nuswide (0.15) | primary_object | 0.3816 | 0.2562 | 0.2143 | 0.7906 | 0.1148 | 0.2668 | True |
| nuswide (0.15) | secondary_object | 0.0244 | 0.0018 | -0.0396 | 0.7901 | 0.0339 | -0.0095 | False |
| nuswide (0.15) | activity_or_relation | 0.3102 | 0.2859 | 0.1121 | 1.0222 | -0.0585 | 0.3687 | True |
| nuswide (0.15) | color_texture | 0.4497 | 0.2713 | 0.2503 | 1.1489 | 0.0764 | 0.3733 | True |
| mscoco (0.18) | primary_object | 0.2124 | 0.1469 | 0.1133 | 0.7524 | 0.1024 | 0.11 | True |
| mscoco (0.18) | secondary_object | 0.2411 | 0.185 | 0.1892 | 0.9163 | -0.0082 | 0.2493 | True |
| mscoco (0.18) | activity_or_relation | 0.2676 | 0.0712 | 0.0828 | 0.7834 | 0.0345 | 0.2331 | True |
| mscoco (0.18) | color_texture | 0.0664 | 0.0453 | 0.0311 | 0.8775 | 0.0674 | -0.001 | False |

PC5 (modified d3 reproduces existing probe R with the original feature): {'flickr25k': True, 'nuswide': True, 'mscoco': True}
Note: Flickr B1 scores use 2,000 rows (500 val + 1,500 eval-DB); the probe uses the 500 validation rows.
