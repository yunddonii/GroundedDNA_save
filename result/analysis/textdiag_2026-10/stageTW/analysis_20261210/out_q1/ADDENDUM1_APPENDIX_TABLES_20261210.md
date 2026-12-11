# Addendum 1 appendix tables (report-only aggregation of existing JSON; 2026-12-10)

Sources: out_q2/q2_flickr_rescore.json, the stored stage-TW Flickr score files (old grouping), out_q1_router/cells/rp_*.json. No recomputation. ▲ / ▼ / ○ = stored paired-bootstrap interval above / below / containing 0 (uncorrected).

## A. Flickr (closed-label-group adapter v1) — whole-DNA (A-layer) AP per axis

| endpoint | axis | n query | BU0 s42/43/44 | BU0TW s42/43/44 | Δ mean | signs |
|---|---|---|---|---|---|---|
| e009 | object | 432 | 0.6598 / 0.6709 / 0.6589 | 0.6514 / 0.6647 / 0.6606 | -0.0042692 | ▼▼○ |
| e009 | condition | 206 | 0.8601 / 0.8618 / 0.8742 | 0.8666 / 0.8605 / 0.8578 | -0.0037314 | ○○▼ |
| e009 | scene | 225 | 0.8404 / 0.8390 / 0.8518 | 0.8498 / 0.8414 / 0.8402 | +0.0000471 | ○○▼ |
| e059 | object | 432 | 0.6365 / 0.6294 / 0.6317 | 0.6319 / 0.6422 / 0.6437 | +0.0067349 | ○▲▲ |
| e059 | condition | 206 | 0.8541 / 0.8441 / 0.8499 | 0.8464 / 0.8350 / 0.8439 | -0.0076323 | ▼▼○ |
| e059 | scene | 225 | 0.8082 / 0.8064 / 0.8105 | 0.8354 / 0.8048 / 0.8114 | +0.0087995 | ▲○○ |

## B. Flickr own-slot exact-codon pair readings: lift (stored scorer pairs) and selectivity S

Lift = precision / base rate of the axis. Selectivity S as computed by sr_score (slot1: object | scene; slot4: scene | object). Per seed BU0 → BU0TW.

| endpoint | reading | s42 | s43 | s44 |
|---|---|---|---|---|
| e009 | lift object (slot1) | 1.696 → 1.785 | 1.813 → 1.836 | 1.752 → 1.828 |
| e009 | lift condition (slot2) | 1.253 → 1.271 | 1.259 → 1.255 | 1.270 → 1.242 |
| e009 | lift scene (slot4) | 1.624 → 1.597 | 1.603 → 1.601 | 1.601 → 1.544 |
| e009 | S slot1/selectivity(object|scene) | -0.0032 → +0.0125 | +0.0292 → +0.0251 | -0.0088 → +0.0175 |
| e009 | S slot4/selectivity(scene|object) | +0.0805 → +0.0456 | +0.0429 → +0.0441 | +0.0389 → +0.0374 |
| e059 | lift object (slot1) | 1.789 → 1.873 | 1.746 → 1.782 | 1.798 → 1.853 |
| e059 | lift condition (slot2) | 1.228 → 1.241 | 1.238 → 1.237 | 1.224 → 1.238 |
| e059 | lift scene (slot4) | 1.581 → 1.431 | 1.516 → 1.503 | 1.540 → 1.422 |
| e059 | S slot1/selectivity(object|scene) | +0.0138 → +0.0217 | +0.0042 → +0.0114 | +0.0192 → +0.0196 |
| e059 | S slot4/selectivity(scene|object) | +0.0566 → +0.0475 | +0.0293 → +0.0424 | +0.0539 → +0.0387 |

## C. Flickr coverage of the adapter axes (validation queries, BU0 e009 s42; identical across arms, seeds, endpoints by construction)

| axis | observed queries (of 500) | coverage | queries with no judged gallery item | mean judged-pair exclusion rate |
|---|---|---|---|---|
| object | 432 | 0.864 | 68 | 0.249 |
| condition | 206 | 0.412 | 294 | 0.841 |
| scene | 225 | 0.450 | 275 | 0.792 |

## D. Regrouping sensitivity (old merged-scene grouping vs adapter v1), numeric comparison of stored outputs

| endpoint | seed | object A-AP equal (both arms) | slot1/object B-AP equal (both arms) | scene A-AP differs | scene coverage differs | graded nDCG@100 differs |
|---|---|---|---|---|---|---|
| e009 | 42 | AP yes (flag differs) | yes | yes | yes | yes |
| e009 | 43 | AP yes (flag differs) | yes | yes | yes | yes |
| e009 | 44 | AP yes (flag differs) | yes | yes | yes | yes |
| e059 | 42 | AP yes (flag differs) | yes | yes | yes | yes |
| e059 | 43 | AP yes (flag differs) | yes | yes | yes | yes |
| e059 | 44 | AP yes (flag differs) | yes | yes | yes | yes |

## E. COCO router_probe, every local slot (image means; BU0 → BU0TW per seed; Δ signs)

eff_frac = exp(H(normalised slot weights)) / 196 (entropy-based effective support, not a count of nonzero or object patches). Mass ratio = Σ_p w_m(p)·cov(p) / mean_p cov(p) on the caption-primary-category / other-object / foreground / largest-object maps (chance 1; primary map 821 valid rows). Route T = fixed-checkpoint diagnostic forward with captions, not the stochastic training trajectory.

### route D, e044

| reading | slot | s42 | s43 | s44 | signs |
|---|---|---|---|---|---|
| eff_frac | 1 | 0.655 → 0.488 | 0.619 → 0.494 | 0.617 → 0.470 | −−− |
| eff_frac | 2 | 0.756 → 0.562 | 0.763 → 0.565 | 0.758 → 0.566 | −−− |
| eff_frac | 3 | 0.714 → 0.442 | 0.683 → 0.479 | 0.674 → 0.477 | −−− |
| eff_frac | 4 | 0.707 → 0.537 | 0.685 → 0.528 | 0.691 → 0.527 | −−− |
| slot_mass | 1 | 0.245 → 0.251 | 0.246 → 0.253 | 0.246 → 0.248 | +++ |
| slot_mass | 2 | 0.253 → 0.248 | 0.256 → 0.244 | 0.256 → 0.249 | −−− |
| slot_mass | 3 | 0.244 → 0.226 | 0.239 → 0.227 | 0.240 → 0.231 | −−− |
| slot_mass | 4 | 0.258 → 0.274 | 0.259 → 0.276 | 0.258 → 0.271 | +++ |
| max_ratio | 1 | 3.170 → 3.776 | 3.371 → 3.723 | 3.373 → 3.869 | +++ |
| max_ratio | 2 | 2.515 → 3.207 | 2.439 → 3.294 | 2.458 → 3.199 | +++ |
| max_ratio | 3 | 2.885 → 4.348 | 3.047 → 4.008 | 3.143 → 4.008 | +++ |
| max_ratio | 4 | 2.738 → 3.264 | 2.800 → 3.378 | 2.808 → 3.368 | +++ |
| mass_ratio_primary | 1 | 1.791 → 2.023 | 1.890 → 1.918 | 1.883 → 2.027 | +++ |
| mass_ratio_primary | 2 | 0.791 → 0.685 | 0.757 → 0.844 | 0.818 → 0.722 | −+− |
| mass_ratio_primary | 3 | 0.885 → 0.900 | 0.940 → 1.054 | 0.844 → 0.936 | +++ |
| mass_ratio_primary | 4 | 0.528 → 0.479 | 0.501 → 0.323 | 0.525 → 0.405 | −−− |
| mass_ratio_other | 1 | 1.047 → 0.977 | 1.033 → 1.040 | 1.047 → 1.022 | −+− |
| mass_ratio_other | 2 | 1.302 → 1.183 | 1.264 → 1.373 | 1.249 → 1.298 | −++ |
| mass_ratio_other | 3 | 0.989 → 1.205 | 0.945 → 1.175 | 0.911 → 0.968 | +++ |
| mass_ratio_other | 4 | 0.742 → 0.685 | 0.795 → 0.554 | 0.831 → 0.732 | −−− |
| mass_ratio_fg | 1 | 1.522 → 1.597 | 1.587 → 1.569 | 1.604 → 1.627 | +−+ |
| mass_ratio_fg | 2 | 0.968 → 0.857 | 0.909 → 0.995 | 0.956 → 0.900 | −+− |
| mass_ratio_fg | 3 | 0.924 → 1.019 | 0.931 → 1.132 | 0.874 → 0.988 | +++ |
| mass_ratio_fg | 4 | 0.626 → 0.582 | 0.633 → 0.430 | 0.635 → 0.547 | −−− |
| mass_ratio_largest | 1 | 1.568 → 1.665 | 1.636 → 1.652 | 1.653 → 1.707 | +++ |
| mass_ratio_largest | 2 | 0.926 → 0.801 | 0.874 → 0.925 | 0.940 → 0.859 | −+− |
| mass_ratio_largest | 3 | 0.941 → 1.035 | 0.951 → 1.123 | 0.884 → 0.968 | +++ |
| mass_ratio_largest | 4 | 0.610 → 0.569 | 0.608 → 0.428 | 0.601 → 0.532 | −−− |

### route D, e059

| reading | slot | s42 | s43 | s44 | signs |
|---|---|---|---|---|---|
| eff_frac | 1 | 0.655 → 0.485 | 0.627 → 0.496 | 0.619 → 0.468 | −−− |
| eff_frac | 2 | 0.760 → 0.558 | 0.767 → 0.565 | 0.757 → 0.567 | −−− |
| eff_frac | 3 | 0.716 → 0.445 | 0.691 → 0.482 | 0.669 → 0.479 | −−− |
| eff_frac | 4 | 0.701 → 0.539 | 0.683 → 0.520 | 0.686 → 0.526 | −−− |
| slot_mass | 1 | 0.246 → 0.252 | 0.246 → 0.253 | 0.247 → 0.249 | +++ |
| slot_mass | 2 | 0.253 → 0.248 | 0.256 → 0.245 | 0.256 → 0.250 | −−− |
| slot_mass | 3 | 0.244 → 0.228 | 0.240 → 0.229 | 0.239 → 0.233 | −−− |
| slot_mass | 4 | 0.257 → 0.272 | 0.257 → 0.273 | 0.259 → 0.269 | +++ |
| max_ratio | 1 | 3.183 → 3.796 | 3.336 → 3.730 | 3.391 → 3.890 | +++ |
| max_ratio | 2 | 2.512 → 3.233 | 2.436 → 3.317 | 2.495 → 3.192 | +++ |
| max_ratio | 3 | 2.895 → 4.352 | 3.038 → 3.991 | 3.188 → 4.013 | +++ |
| max_ratio | 4 | 2.769 → 3.307 | 2.840 → 3.455 | 2.840 → 3.406 | +++ |
| mass_ratio_primary | 1 | 1.741 → 2.014 | 1.846 → 1.889 | 1.860 → 2.014 | +++ |
| mass_ratio_primary | 2 | 0.796 → 0.688 | 0.766 → 0.851 | 0.822 → 0.716 | −+− |
| mass_ratio_primary | 3 | 0.904 → 0.886 | 0.953 → 1.071 | 0.866 → 0.937 | −++ |
| mass_ratio_primary | 4 | 0.538 → 0.489 | 0.496 → 0.321 | 0.517 → 0.413 | −−− |
| mass_ratio_other | 1 | 1.049 → 0.981 | 1.020 → 0.989 | 1.032 → 1.014 | −−− |
| mass_ratio_other | 2 | 1.261 → 1.183 | 1.254 → 1.380 | 1.243 → 1.315 | −++ |
| mass_ratio_other | 3 | 0.978 → 1.218 | 0.974 → 1.214 | 0.948 → 0.968 | +++ |
| mass_ratio_other | 4 | 0.776 → 0.681 | 0.787 → 0.540 | 0.811 → 0.717 | −−− |
| mass_ratio_fg | 1 | 1.491 → 1.588 | 1.553 → 1.530 | 1.584 → 1.631 | +−+ |
| mass_ratio_fg | 2 | 0.962 → 0.857 | 0.914 → 1.008 | 0.954 → 0.893 | −+− |
| mass_ratio_fg | 3 | 0.926 → 1.015 | 0.947 → 1.146 | 0.892 → 0.975 | +++ |
| mass_ratio_fg | 4 | 0.641 → 0.590 | 0.631 → 0.429 | 0.630 → 0.551 | −−− |
| mass_ratio_largest | 1 | 1.538 → 1.660 | 1.601 → 1.611 | 1.630 → 1.695 | +++ |
| mass_ratio_largest | 2 | 0.919 → 0.799 | 0.881 → 0.947 | 0.941 → 0.862 | −+− |
| mass_ratio_largest | 3 | 0.944 → 1.027 | 0.962 → 1.135 | 0.900 → 0.957 | +++ |
| mass_ratio_largest | 4 | 0.625 → 0.576 | 0.608 → 0.423 | 0.602 → 0.538 | −−− |

### route T, e044

| reading | slot | s42 | s43 | s44 | signs |
|---|---|---|---|---|---|
| eff_frac | 1 | 0.435 → 0.354 | 0.434 → 0.355 | 0.428 → 0.353 | −−− |
| eff_frac | 2 | 0.418 → 0.342 | 0.415 → 0.333 | 0.421 → 0.338 | −−− |
| eff_frac | 3 | 0.409 → 0.317 | 0.405 → 0.319 | 0.403 → 0.315 | −−− |
| eff_frac | 4 | 0.452 → 0.366 | 0.452 → 0.382 | 0.463 → 0.379 | −−− |
| slot_mass | 1 | 0.256 → 0.261 | 0.256 → 0.260 | 0.256 → 0.256 | ++− |
| slot_mass | 2 | 0.243 → 0.244 | 0.243 → 0.238 | 0.243 → 0.243 | +−0 |
| slot_mass | 3 | 0.238 → 0.233 | 0.238 → 0.228 | 0.234 → 0.226 | −−− |
| slot_mass | 4 | 0.263 → 0.262 | 0.264 → 0.274 | 0.266 → 0.274 | −++ |
| max_ratio | 1 | 4.635 → 4.918 | 4.612 → 4.938 | 4.664 → 5.037 | +++ |
| max_ratio | 2 | 4.968 → 5.132 | 4.836 → 5.331 | 4.864 → 5.124 | +++ |
| max_ratio | 3 | 5.043 → 5.538 | 5.041 → 5.501 | 5.144 → 5.632 | +++ |
| max_ratio | 4 | 4.282 → 4.691 | 4.283 → 4.372 | 4.215 → 4.367 | +++ |
| mass_ratio_primary | 1 | 1.890 → 2.076 | 1.945 → 1.996 | 2.033 → 2.003 | ++− |
| mass_ratio_primary | 2 | 0.773 → 0.777 | 0.793 → 0.861 | 0.796 → 0.857 | +++ |
| mass_ratio_primary | 3 | 1.062 → 0.901 | 1.028 → 1.116 | 0.971 → 1.056 | −++ |
| mass_ratio_primary | 4 | 0.556 → 0.588 | 0.543 → 0.432 | 0.496 → 0.480 | +−− |
| mass_ratio_other | 1 | 0.605 → 0.612 | 0.595 → 0.573 | 0.729 → 0.600 | +−− |
| mass_ratio_other | 2 | 2.416 → 2.248 | 2.381 → 2.317 | 2.412 → 2.482 | −−+ |
| mass_ratio_other | 3 | 0.801 → 0.915 | 0.811 → 1.036 | 0.735 → 0.737 | +++ |
| mass_ratio_other | 4 | 0.557 → 0.637 | 0.591 → 0.533 | 0.582 → 0.598 | +−+ |
| mass_ratio_fg | 1 | 1.478 → 1.538 | 1.510 → 1.483 | 1.599 → 1.515 | +−− |
| mass_ratio_fg | 2 | 1.046 → 1.033 | 1.067 → 1.112 | 1.068 → 1.120 | −++ |
| mass_ratio_fg | 3 | 1.015 → 0.955 | 0.983 → 1.158 | 0.956 → 1.046 | −++ |
| mass_ratio_fg | 4 | 0.657 → 0.692 | 0.650 → 0.534 | 0.593 → 0.598 | +−+ |
| mass_ratio_largest | 1 | 1.519 → 1.552 | 1.536 → 1.529 | 1.612 → 1.553 | +−− |
| mass_ratio_largest | 2 | 1.027 → 1.019 | 1.033 → 1.074 | 1.050 → 1.076 | −++ |
| mass_ratio_largest | 3 | 1.006 → 0.955 | 0.996 → 1.142 | 0.952 → 1.033 | −++ |
| mass_ratio_largest | 4 | 0.634 → 0.663 | 0.636 → 0.510 | 0.571 → 0.585 | +−+ |

### route T, e059

| reading | slot | s42 | s43 | s44 | signs |
|---|---|---|---|---|---|
| eff_frac | 1 | 0.434 → 0.353 | 0.426 → 0.351 | 0.433 → 0.352 | −−− |
| eff_frac | 2 | 0.415 → 0.340 | 0.408 → 0.333 | 0.419 → 0.338 | −−− |
| eff_frac | 3 | 0.406 → 0.316 | 0.400 → 0.318 | 0.399 → 0.316 | −−− |
| eff_frac | 4 | 0.450 → 0.362 | 0.446 → 0.380 | 0.456 → 0.373 | −−− |
| slot_mass | 1 | 0.256 → 0.261 | 0.255 → 0.259 | 0.256 → 0.257 | +++ |
| slot_mass | 2 | 0.243 → 0.244 | 0.244 → 0.238 | 0.245 → 0.244 | +−− |
| slot_mass | 3 | 0.237 → 0.233 | 0.239 → 0.229 | 0.232 → 0.229 | −−− |
| slot_mass | 4 | 0.264 → 0.262 | 0.262 → 0.274 | 0.266 → 0.270 | −++ |
| max_ratio | 1 | 4.663 → 4.880 | 4.698 → 4.962 | 4.611 → 5.032 | +++ |
| max_ratio | 2 | 4.982 → 5.164 | 4.915 → 5.388 | 4.885 → 5.152 | +++ |
| max_ratio | 3 | 5.036 → 5.603 | 5.128 → 5.538 | 5.263 → 5.556 | +++ |
| max_ratio | 4 | 4.296 → 4.666 | 4.338 → 4.401 | 4.263 → 4.437 | +++ |
| mass_ratio_primary | 1 | 1.865 → 2.071 | 1.949 → 1.980 | 1.979 → 2.002 | +++ |
| mass_ratio_primary | 2 | 0.790 → 0.767 | 0.791 → 0.814 | 0.800 → 0.827 | −++ |
| mass_ratio_primary | 3 | 1.040 → 0.895 | 1.026 → 1.152 | 0.976 → 1.073 | −++ |
| mass_ratio_primary | 4 | 0.558 → 0.605 | 0.547 → 0.444 | 0.519 → 0.494 | +−− |
| mass_ratio_other | 1 | 0.609 → 0.616 | 0.608 → 0.567 | 0.710 → 0.617 | +−− |
| mass_ratio_other | 2 | 2.429 → 2.251 | 2.410 → 2.251 | 2.413 → 2.402 | −−− |
| mass_ratio_other | 3 | 0.796 → 0.921 | 0.787 → 1.088 | 0.735 → 0.777 | +++ |
| mass_ratio_other | 4 | 0.557 → 0.630 | 0.569 → 0.550 | 0.586 → 0.636 | +−+ |
| mass_ratio_fg | 1 | 1.463 → 1.538 | 1.506 → 1.471 | 1.575 → 1.520 | +−− |
| mass_ratio_fg | 2 | 1.063 → 1.021 | 1.061 → 1.067 | 1.064 → 1.083 | −++ |
| mass_ratio_fg | 3 | 0.995 → 0.954 | 1.003 → 1.191 | 0.954 → 1.064 | −++ |
| mass_ratio_fg | 4 | 0.663 → 0.703 | 0.647 → 0.546 | 0.603 → 0.617 | +−+ |
| mass_ratio_largest | 1 | 1.511 → 1.548 | 1.541 → 1.522 | 1.591 → 1.544 | +−− |
| mass_ratio_largest | 2 | 1.044 → 1.011 | 1.028 → 1.042 | 1.044 → 1.040 | −+− |
| mass_ratio_largest | 3 | 0.985 → 0.951 | 1.009 → 1.158 | 0.956 → 1.063 | −++ |
| mass_ratio_largest | 4 | 0.634 → 0.674 | 0.631 → 0.523 | 0.578 → 0.605 | +−+ |

