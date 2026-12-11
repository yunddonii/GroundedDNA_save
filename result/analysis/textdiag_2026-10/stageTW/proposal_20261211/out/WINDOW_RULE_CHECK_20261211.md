# Rule check: TW window vs current window (post hoc rule, PROPOSAL_TOPP_WINDOW_20261211.md §2)

| dataset | endpoint | R1 own−other>0 3/3 | R2 no own AP ▼≥2/3 | R3 no (prec↓ & U1↑)≥2/3 | R4 D1–D4 | R5 gain | failing axes |
|---|---|---|---|---|---|---|---|
| coco | P | pass | FAIL | FAIL | pass | yes | O: own AP ▼ 2/3; O: prec↓&U1↑ 2/3 |
| coco | L | pass | FAIL | FAIL | pass | yes | O: own AP ▼ 2/3; L: prec↓&U1↑ 3/3 |
| nus | P | pass | pass | FAIL | pass | no | object: prec↓&U1↑ 2/3; scene: prec↓&U1↑ 2/3 |
| nus | L | pass | pass | FAIL | pass | yes | scene: prec↓&U1↑ 2/3 |
| flickr | P | pass | pass | FAIL | pass | yes | scene: prec↓&U1↑ 3/3 |
| flickr | L | FAIL | pass | FAIL | pass | yes | scene: own−other>0 2/3; scene: prec↓&U1↑ 3/3 |

Sensitivity (same evidence, looser rule; TW recommended only if the kept rules pass at P and at L):

| dataset | full rule | drop R3 | drop R5 | drop R3 and R5 | P only (full rule) |
|---|---|---|---|---|---|
| coco | current | current | current | current | current |
| nus | current | current | current | TW | current |
| flickr | current | current | current | current | current |

- coco: recommended window (tau_min, tau_max) = ('0.6', '0.95') (current CURRENT-BU0 window kept).
- nus: recommended window (tau_min, tau_max) = ('0.4', '0.8') (current CURRENT-BU0 window kept).
- flickr: recommended window (tau_min, tau_max) = ('0.6', '0.95') (current CURRENT-BU0 window kept).
