# Stage PD addendum E: epoch sensitivity (PD1m runs with 5-epoch checkpoints; student vs codebook-mean routing on the same network)

Means of seeds 42-44 per epoch checkpoint; Δ = student − codebook-mean (seeds up). The codebook-mean row is the S2c base network at that epoch (bit-identical). Within-run epochs carry this run's Sinkhorn-epsilon schedule. Descriptive, no test.

## coco N44

| epoch | routing | mAP | unique | dead | S_obj | R_primary | R_scene | label_lift1 | d7_slot1 | agree | cos | overlap | nmi | kept_student |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | cbmean | 0.620 | 0.272 | 0.002 | +0.092 | +0.127 | +0.070 | 1.927 | 1.036 | 0.902 | 0.960 | 0.924 | 0.829 | — |
| 4 | student | 0.622 | 0.261 | 0.002 | +0.122 | +0.177 | +0.074 | 1.991 | 1.075 | 0.949 | 0.989 | 0.959 | 0.836 | 3.994 |
| 4 | Δ | ΔmAP +0.002 (2/3 up); ΔS_obj +0.031 (3/3 up); ΔR_primary +0.050 (3/3 up); Δcos +0.029 (3/3 up); Δunique -0.011 (0/3 up) | | | | | | | | | | | | |
| 9 | cbmean | 0.616 | 0.294 | 0.002 | +0.085 | +0.163 | +0.132 | 2.050 | 1.111 | 0.805 | 0.897 | 0.911 | 0.812 | — |
| 9 | student | 0.629 | 0.284 | 0.000 | +0.197 | +0.299 | +0.141 | 2.225 | 1.172 | 0.874 | 0.944 | 0.923 | 0.825 | 3.956 |
| 9 | Δ | ΔmAP +0.013 (3/3 up); ΔS_obj +0.113 (3/3 up); ΔR_primary +0.136 (2/3 up); Δcos +0.046 (2/3 up); Δunique -0.010 (1/3 up) | | | | | | | | | | | | |
| 14 | cbmean | 0.617 | 0.303 | 0.007 | +0.137 | +0.162 | +0.137 | 2.043 | 1.085 | 0.764 | 0.916 | 0.906 | 0.808 | — |
| 14 | student | 0.629 | 0.304 | 0.002 | +0.263 | +0.437 | +0.139 | 2.334 | 1.305 | 0.834 | 0.911 | 0.876 | 0.805 | 3.879 |
| 14 | Δ | ΔmAP +0.012 (3/3 up); ΔS_obj +0.125 (3/3 up); ΔR_primary +0.276 (3/3 up); Δcos -0.005 (2/3 up); Δunique +0.001 (1/3 up) | | | | | | | | | | | | |
| 19 | cbmean | 0.615 | 0.327 | 0.009 | +0.136 | +0.205 | +0.097 | 2.153 | 1.099 | 0.697 | 0.907 | 0.865 | 0.789 | — |
| 19 | student | 0.629 | 0.335 | 0.001 | +0.277 | +0.475 | +0.205 | 2.389 | 1.498 | 0.780 | 0.862 | 0.801 | 0.784 | 3.733 |
| 19 | Δ | ΔmAP +0.015 (3/3 up); ΔS_obj +0.141 (3/3 up); ΔR_primary +0.270 (3/3 up); Δcos -0.045 (0/3 up); Δunique +0.008 (2/3 up) | | | | | | | | | | | | |
| 24 | cbmean | 0.620 | 0.359 | 0.017 | +0.107 | +0.097 | -0.045 | 2.098 | 1.108 | 0.629 | 0.887 | 0.799 | 0.759 | — |
| 24 | student | 0.632 | 0.372 | 0.001 | +0.307 | +0.517 | +0.233 | 2.500 | 1.641 | 0.730 | 0.813 | 0.718 | 0.756 | 3.544 |
| 24 | Δ | ΔmAP +0.012 (3/3 up); ΔS_obj +0.200 (3/3 up); ΔR_primary +0.420 (3/3 up); Δcos -0.074 (0/3 up); Δunique +0.013 (3/3 up) | | | | | | | | | | | | |
| 29 | cbmean | 0.613 | 0.391 | 0.027 | +0.036 | +0.184 | +0.021 | 2.052 | 1.108 | 0.559 | 0.808 | 0.676 | 0.726 | — |
| 29 | student | 0.631 | 0.410 | 0.001 | +0.299 | +0.560 | +0.204 | 2.471 | 1.800 | 0.685 | 0.774 | 0.626 | 0.738 | 3.298 |
| 29 | Δ | ΔmAP +0.018 (3/3 up); ΔS_obj +0.263 (3/3 up); ΔR_primary +0.376 (3/3 up); Δcos -0.034 (1/3 up); Δunique +0.018 (3/3 up) | | | | | | | | | | | | |
| 34 | cbmean | 0.612 | 0.413 | 0.033 | +0.084 | +0.107 | +0.057 | 2.130 | 1.110 | 0.499 | 0.794 | 0.568 | 0.708 | — |
| 34 | student | 0.627 | 0.432 | 0.001 | +0.310 | +0.581 | +0.246 | 2.525 | 1.896 | 0.637 | 0.754 | 0.533 | 0.721 | 3.016 |
| 34 | Δ | ΔmAP +0.015 (3/3 up); ΔS_obj +0.226 (3/3 up); ΔR_primary +0.474 (3/3 up); Δcos -0.040 (0/3 up); Δunique +0.019 (3/3 up) | | | | | | | | | | | | |
| 39 | cbmean | 0.602 | 0.430 | 0.032 | +0.028 | +0.177 | +0.023 | 1.966 | 1.160 | 0.450 | 0.722 | 0.402 | 0.686 | — |
| 39 | student | 0.624 | 0.449 | 0.001 | +0.287 | +0.592 | +0.287 | 2.437 | 1.974 | 0.616 | 0.747 | 0.451 | 0.717 | 2.759 |
| 39 | Δ | ΔmAP +0.022 (3/3 up); ΔS_obj +0.259 (3/3 up); ΔR_primary +0.415 (3/3 up); Δcos +0.024 (3/3 up); Δunique +0.019 (3/3 up) | | | | | | | | | | | | |
| 44 | cbmean | 0.601 | 0.439 | 0.033 | +0.097 | +0.137 | -0.122 | 2.046 | 1.158 | 0.442 | 0.704 | 0.336 | 0.685 | — |
| 44 | student | 0.622 | 0.453 | 0.000 | +0.292 | +0.621 | +0.233 | 2.477 | 1.954 | 0.604 | 0.745 | 0.417 | 0.711 | 2.643 |
| 44 | Δ | ΔmAP +0.021 (3/3 up); ΔS_obj +0.195 (3/3 up); ΔR_primary +0.484 (3/3 up); Δcos +0.042 (3/3 up); Δunique +0.014 (3/3 up) | | | | | | | | | | | | |

Best epoch per metric: cbmean:mAP e4 (0.620); cbmean:unique e44 (0.439); cbmean:dead e9 (0.002); cbmean:S_obj e14 (0.137); cbmean:R_primary e19 (0.205); cbmean:R_scene e14 (0.137); cbmean:label_lift1 e19 (2.153); cbmean:d7_slot1 e39 (1.160); cbmean:agree e4 (0.902); cbmean:cos e44 (0.704); cbmean:overlap e44 (0.336); cbmean:nmi e44 (0.685); student:mAP e24 (0.632); student:unique e44 (0.453); student:dead e9 (0.000); student:S_obj e34 (0.310); student:R_primary e44 (0.621); student:R_scene e39 (0.287); student:label_lift1 e34 (2.525); student:d7_slot1 e39 (1.974); student:agree e4 (0.949); student:cos e44 (0.745); student:overlap e44 (0.417); student:nmi e44 (0.711); student:kept_student e44 (2.643)

## flickr25k N19

| epoch | routing | mAP | unique | dead | S_obj | R_primary | R_scene | label_lift1 | d7_slot1 | agree | cos | overlap | nmi | kept_student |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | cbmean | 0.749 | 0.445 | 0.231 | +0.359 | +0.579 | -0.064 | 1.582 | — | 0.739 | 0.846 | 0.920 | 0.752 | — |
| 4 | student | 0.759 | 0.410 | 0.221 | +0.289 | +0.451 | +0.082 | 1.577 | — | 0.880 | 0.952 | 0.964 | 0.817 | 3.991 |
| 4 | Δ | ΔmAP +0.010 (3/3 up); ΔS_obj -0.071 (1/3 up); ΔR_primary -0.127 (0/3 up); Δcos +0.107 (2/3 up); Δunique -0.035 (0/3 up) | | | | | | | | | | | | |
| 9 | cbmean | 0.742 | 0.562 | 0.016 | +0.374 | +0.595 | +0.041 | 1.484 | — | 0.736 | 0.860 | 0.816 | 0.793 | — |
| 9 | student | 0.749 | 0.519 | 0.004 | +0.254 | +0.391 | +0.144 | 1.483 | — | 0.832 | 0.924 | 0.913 | 0.829 | 3.938 |
| 9 | Δ | ΔmAP +0.006 (3/3 up); ΔS_obj -0.120 (0/3 up); ΔR_primary -0.204 (0/3 up); Δcos +0.064 (2/3 up); Δunique -0.043 (0/3 up) | | | | | | | | | | | | |
| 14 | cbmean | 0.730 | 0.643 | 0.015 | +0.354 | +0.473 | +0.055 | 1.525 | — | 0.608 | 0.788 | 0.570 | 0.745 | — |
| 14 | student | 0.739 | 0.605 | 0.002 | +0.294 | +0.487 | +0.217 | 1.542 | — | 0.724 | 0.871 | 0.697 | 0.793 | 3.475 |
| 14 | Δ | ΔmAP +0.009 (2/3 up); ΔS_obj -0.060 (1/3 up); ΔR_primary +0.015 (2/3 up); Δcos +0.083 (3/3 up); Δunique -0.038 (0/3 up) | | | | | | | | | | | | |
| 19 | cbmean | 0.722 | 0.679 | 0.014 | +0.139 | +0.123 | -0.034 | 1.473 | — | 0.515 | 0.750 | 0.342 | 0.716 | — |
| 19 | student | 0.732 | 0.649 | 0.002 | +0.296 | +0.469 | +0.262 | 1.518 | — | 0.636 | 0.834 | 0.498 | 0.768 | 2.903 |
| 19 | Δ | ΔmAP +0.011 (3/3 up); ΔS_obj +0.158 (3/3 up); ΔR_primary +0.346 (3/3 up); Δcos +0.084 (3/3 up); Δunique -0.030 (0/3 up) | | | | | | | | | | | | |

Best epoch per metric: cbmean:mAP e4 (0.749); cbmean:unique e19 (0.679); cbmean:dead e19 (0.014); cbmean:S_obj e9 (0.374); cbmean:R_primary e9 (0.595); cbmean:R_scene e14 (0.055); cbmean:label_lift1 e4 (1.582); cbmean:agree e4 (0.739); cbmean:cos e19 (0.750); cbmean:overlap e19 (0.342); cbmean:nmi e19 (0.716); student:mAP e4 (0.759); student:unique e19 (0.649); student:dead e19 (0.002); student:S_obj e19 (0.296); student:R_primary e14 (0.487); student:R_scene e19 (0.262); student:label_lift1 e4 (1.577); student:agree e4 (0.880); student:cos e19 (0.834); student:overlap e19 (0.498); student:nmi e19 (0.768); student:kept_student e19 (2.903)

## nus N19

| epoch | routing | mAP | unique | dead | S_obj | R_primary | R_scene | label_lift1 | d7_slot1 | agree | cos | overlap | nmi | kept_student |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | cbmean | 0.727 | 0.521 | 0.058 | +0.258 | +0.258 | +0.200 | 1.633 | — | 0.540 | 0.731 | 0.487 | 0.683 | — |
| 4 | student | 0.723 | 0.536 | 0.005 | +0.401 | +0.401 | +0.291 | 1.687 | — | 0.639 | 0.670 | 0.444 | 0.706 | 2.586 |
| 4 | Δ | ΔmAP -0.003 (0/3 up); ΔS_obj +0.143 (3/3 up); ΔR_primary +0.143 (3/3 up); Δcos -0.060 (0/3 up); Δunique +0.014 (3/3 up) | | | | | | | | | | | | |
| 9 | cbmean | 0.709 | 0.550 | 0.068 | +0.218 | +0.218 | +0.124 | 1.608 | — | 0.479 | 0.702 | 0.443 | 0.661 | — |
| 9 | student | 0.715 | 0.559 | 0.001 | +0.530 | +0.530 | +0.299 | 1.683 | — | 0.630 | 0.614 | 0.348 | 0.702 | 2.239 |
| 9 | Δ | ΔmAP +0.006 (3/3 up); ΔS_obj +0.312 (3/3 up); ΔR_primary +0.312 (3/3 up); Δcos -0.088 (0/3 up); Δunique +0.009 (2/3 up) | | | | | | | | | | | | |
| 14 | cbmean | 0.710 | 0.558 | 0.081 | +0.101 | +0.101 | +0.146 | 1.504 | — | 0.434 | 0.666 | 0.310 | 0.639 | — |
| 14 | student | 0.716 | 0.570 | 0.003 | +0.441 | +0.441 | +0.275 | 1.678 | — | 0.621 | 0.609 | 0.254 | 0.698 | 1.918 |
| 14 | Δ | ΔmAP +0.006 (3/3 up); ΔS_obj +0.340 (3/3 up); ΔR_primary +0.340 (3/3 up); Δcos -0.058 (0/3 up); Δunique +0.012 (2/3 up) | | | | | | | | | | | | |
| 19 | cbmean | 0.700 | 0.584 | 0.065 | +0.107 | +0.107 | +0.196 | 1.491 | — | 0.421 | 0.638 | 0.204 | 0.621 | — |
| 19 | student | 0.710 | 0.581 | 0.001 | +0.451 | +0.451 | +0.288 | 1.621 | — | 0.611 | 0.608 | 0.204 | 0.691 | 1.741 |
| 19 | Δ | ΔmAP +0.010 (3/3 up); ΔS_obj +0.343 (3/3 up); ΔR_primary +0.343 (3/3 up); Δcos -0.030 (0/3 up); Δunique -0.003 (1/3 up) | | | | | | | | | | | | |

Best epoch per metric: cbmean:mAP e4 (0.727); cbmean:unique e19 (0.584); cbmean:dead e4 (0.058); cbmean:S_obj e4 (0.258); cbmean:R_primary e4 (0.258); cbmean:R_scene e4 (0.200); cbmean:label_lift1 e4 (1.633); cbmean:agree e4 (0.540); cbmean:cos e19 (0.638); cbmean:overlap e19 (0.204); cbmean:nmi e19 (0.621); student:mAP e4 (0.723); student:unique e19 (0.581); student:dead e9 (0.001); student:S_obj e9 (0.530); student:R_primary e9 (0.530); student:R_scene e9 (0.299); student:label_lift1 e4 (1.687); student:agree e4 (0.639); student:cos e19 (0.608); student:overlap e19 (0.204); student:nmi e19 (0.691); student:kept_student e19 (1.741)

