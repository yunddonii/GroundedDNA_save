# Stage TW follow-up Q1 R4: where the local slots route on COCO (router_probe, BU0 vs BU0TW)

Post hoc, descriptive; 1,000 validation rows; GT maps from stageRA/coco_targets_v6c1f.npz (primary = caption primary object matched to a COCO category; mass ratio = Σ_p w_m(p)·cov(p) / mean_p cov(p), chance 1; rows with coverage outside [.01, .80] skipped by the probe). Route D = deployment (caption-free student, the route of the scored codes); route T = caption route seen in training. Per seed BU0 → BU0TW; Δ signs over s42/s43/s44. Slot numbering: slot1 = object, slot2 = other objects, slot3 = action, slot4 = place.

## route D, e044

| reading | s42 | s43 | s44 | Δ signs |
|---|---|---|---|---|
| patches: mean slots per patch | 3.020 → 2.139 | 2.943 → 2.173 | 2.936 → 2.145 | −−− |
| slot1 effective patch fraction | 0.655 → 0.488 | 0.619 → 0.494 | 0.617 → 0.470 | −−− |
| slot2 effective patch fraction | 0.756 → 0.562 | 0.763 → 0.565 | 0.758 → 0.566 | −−− |
| slot1 mass share | 0.245 → 0.251 | 0.246 → 0.253 | 0.246 → 0.248 | +++ |
| slot1 mass ratio on primary-object map (chance 1) | 1.791 → 2.023 | 1.890 → 1.918 | 1.883 → 2.027 | +++ |
| slot2 mass ratio on primary-object map | 0.791 → 0.685 | 0.757 → 0.844 | 0.818 → 0.722 | −+− |
| primary map: slot1 − mean(slot2-4) | 1.056 → 1.335 | 1.157 → 1.178 | 1.154 → 1.340 | +++ |
| slot2 mass ratio on other-object map | 1.302 → 1.183 | 1.264 → 1.373 | 1.249 → 1.298 | −++ |
| slot1 mass ratio on other-object map | 1.047 → 0.977 | 1.033 → 1.040 | 1.047 → 1.022 | −+− |
| slot1 mass ratio on foreground map | 1.522 → 1.597 | 1.587 → 1.569 | 1.604 → 1.627 | +−+ |
| slot1 mass ratio on largest-object map | 1.568 → 1.665 | 1.636 → 1.652 | 1.653 → 1.707 | +++ |
| slot overlap (histogram intersection, mean over pairs) | 0.547 → 0.318 | 0.522 → 0.329 | 0.518 → 0.321 | −−− |
| slot-token cosine (mean over pairs) | 0.791 → 0.710 | 0.767 → 0.710 | 0.782 → 0.708 | −−− |

(primary-map rows n = 821)

## route D, e059

| reading | s42 | s43 | s44 | Δ signs |
|---|---|---|---|---|
| patches: mean slots per patch | 3.021 → 2.139 | 2.963 → 2.170 | 2.928 → 2.148 | −−− |
| slot1 effective patch fraction | 0.655 → 0.485 | 0.627 → 0.496 | 0.619 → 0.468 | −−− |
| slot2 effective patch fraction | 0.760 → 0.558 | 0.767 → 0.565 | 0.757 → 0.567 | −−− |
| slot1 mass share | 0.246 → 0.252 | 0.246 → 0.253 | 0.247 → 0.249 | +++ |
| slot1 mass ratio on primary-object map (chance 1) | 1.741 → 2.014 | 1.846 → 1.889 | 1.860 → 2.014 | +++ |
| slot2 mass ratio on primary-object map | 0.796 → 0.688 | 0.766 → 0.851 | 0.822 → 0.716 | −+− |
| primary map: slot1 − mean(slot2-4) | 0.995 → 1.327 | 1.108 → 1.141 | 1.125 → 1.326 | +++ |
| slot2 mass ratio on other-object map | 1.261 → 1.183 | 1.254 → 1.380 | 1.243 → 1.315 | −++ |
| slot1 mass ratio on other-object map | 1.049 → 0.981 | 1.020 → 0.989 | 1.032 → 1.014 | −−− |
| slot1 mass ratio on foreground map | 1.491 → 1.588 | 1.553 → 1.530 | 1.584 → 1.631 | +−+ |
| slot1 mass ratio on largest-object map | 1.538 → 1.660 | 1.601 → 1.611 | 1.630 → 1.695 | +++ |
| slot overlap (histogram intersection, mean over pairs) | 0.547 → 0.318 | 0.527 → 0.328 | 0.514 → 0.322 | −−− |
| slot-token cosine (mean over pairs) | 0.794 → 0.709 | 0.770 → 0.709 | 0.781 → 0.703 | −−− |

(primary-map rows n = 821)

## route T, e044

| reading | s42 | s43 | s44 | Δ signs |
|---|---|---|---|---|
| patches: mean slots per patch | 1.944 → 1.490 | 1.931 → 1.500 | 1.942 → 1.496 | −−− |
| slot1 effective patch fraction | 0.435 → 0.354 | 0.434 → 0.355 | 0.428 → 0.353 | −−− |
| slot2 effective patch fraction | 0.418 → 0.342 | 0.415 → 0.333 | 0.421 → 0.338 | −−− |
| slot1 mass share | 0.256 → 0.261 | 0.256 → 0.260 | 0.256 → 0.256 | ++− |
| slot1 mass ratio on primary-object map (chance 1) | 1.890 → 2.076 | 1.945 → 1.996 | 2.033 → 2.003 | ++− |
| slot2 mass ratio on primary-object map | 0.773 → 0.777 | 0.793 → 0.861 | 0.796 → 0.857 | +++ |
| primary map: slot1 − mean(slot2-4) | 1.094 → 1.320 | 1.157 → 1.193 | 1.278 → 1.205 | ++− |
| slot2 mass ratio on other-object map | 2.416 → 2.248 | 2.381 → 2.317 | 2.412 → 2.482 | −−+ |
| slot1 mass ratio on other-object map | 0.605 → 0.612 | 0.595 → 0.573 | 0.729 → 0.600 | +−− |
| slot1 mass ratio on foreground map | 1.478 → 1.538 | 1.510 → 1.483 | 1.599 → 1.515 | +−− |
| slot1 mass ratio on largest-object map | 1.519 → 1.552 | 1.536 → 1.529 | 1.612 → 1.553 | +−− |
| slot overlap (histogram intersection, mean over pairs) | 0.228 → 0.128 | 0.225 → 0.130 | 0.227 → 0.129 | −−− |
| slot-token cosine (mean over pairs) | 0.580 → 0.559 | 0.567 → 0.565 | 0.577 → 0.560 | −−− |

(primary-map rows n = 821)

## route T, e059

| reading | s42 | s43 | s44 | Δ signs |
|---|---|---|---|---|
| patches: mean slots per patch | 1.935 → 1.484 | 1.907 → 1.496 | 1.937 → 1.492 | −−− |
| slot1 effective patch fraction | 0.434 → 0.353 | 0.426 → 0.351 | 0.433 → 0.352 | −−− |
| slot2 effective patch fraction | 0.415 → 0.340 | 0.408 → 0.333 | 0.419 → 0.338 | −−− |
| slot1 mass share | 0.256 → 0.261 | 0.255 → 0.259 | 0.256 → 0.257 | +++ |
| slot1 mass ratio on primary-object map (chance 1) | 1.865 → 2.071 | 1.949 → 1.980 | 1.979 → 2.002 | +++ |
| slot2 mass ratio on primary-object map | 0.790 → 0.767 | 0.791 → 0.814 | 0.800 → 0.827 | −++ |
| primary map: slot1 − mean(slot2-4) | 1.069 → 1.315 | 1.161 → 1.176 | 1.214 → 1.205 | ++− |
| slot2 mass ratio on other-object map | 2.429 → 2.251 | 2.410 → 2.251 | 2.413 → 2.402 | −−− |
| slot1 mass ratio on other-object map | 0.609 → 0.616 | 0.608 → 0.567 | 0.710 → 0.617 | +−− |
| slot1 mass ratio on foreground map | 1.463 → 1.538 | 1.506 → 1.471 | 1.575 → 1.520 | +−− |
| slot1 mass ratio on largest-object map | 1.511 → 1.548 | 1.541 → 1.522 | 1.591 → 1.544 | +−− |
| slot overlap (histogram intersection, mean over pairs) | 0.225 → 0.126 | 0.218 → 0.129 | 0.225 → 0.128 | −−− |
| slot-token cosine (mean over pairs) | 0.579 → 0.557 | 0.558 → 0.561 | 0.575 → 0.551 | −+− |

(primary-map rows n = 821)

