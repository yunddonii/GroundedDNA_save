# Addendum WG — Wasserstein gradient share, base vs Sparse OT (COCO N44, no training)

`wgrad.py` on epoch checkpoints e004 / e044, seeds 42–44, first 64 training rows, CPU (12 of 12 measured; outputs `out/*.json`).
Share = ‖∇(λ_w · W)‖ / ‖∇ total‖ (λ_w = .05). 3-seed means; one batch per checkpoint, descriptive, no test.

| | W value | share, all params | share, routing adapters (per seed) | cos(∇λW, rest), adapters |
|---|---|---|---|---|
| base e004 (ε .98) | 4.770 | .0557 | .0613 (.0616 / .0595 / .0627) | −.065 |
| Sparse OT e004 (γ 393) | 0.434 | .0039 | .0042 (.0038 / .0043 / .0045) | +.059 |
| base e044 (ε .10) | 0.613 | .0104 | .0128 (.0123 / .0129 / .0132) | +.027 |
| Sparse OT e044 (γ 40) | 0.468 | .0063 | .0074 (.0066 / .0082 / .0073) | +.031 |

Ratio Sparse OT / base (adapters): e004 .069 (≈ 1/15), e044 .58.
Positive control: the one-batch W is close to the logged epoch means at e004 / e044 (base 4.81 / .60, Sparse OT .43 / .46).

Rule (addendum WG): "large difference" needs ratio ≤ .5 at BOTH e004 and e044 → e004 yes, e044 no (.58) → **no Lower Wasserstein Weight arm**.
