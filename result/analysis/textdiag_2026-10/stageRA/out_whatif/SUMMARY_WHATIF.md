## 2026-10-23 [analysis, no training] Inference-time what-if for the two routing knobs (COCO s42 N44): relaxing the slot marginal (λ_b 1 → .3 → .1) leaves the slot masses and the grounding essentially unchanged; a sharper top-p window raises the deployed precision a little (primary entry .42 → .47–.48) without changing which slot each target patch prefers

**Status:** 🟡 analysis (user question: would slot-marginal relaxation or top-p adjustment fix the weak selection?). `stageRA/router_grounding.py --set KEY=VALUE` (overrides applied before the model is built; trained weights unchanged), CPU, 1,000 held-out COCO rows, V6c1fK64apG0PS N44 s42; outputs `stageRA/out_whatif/`. Areas: primary .20, other .13, background .54.

| variant (inference only) | T entry primary→s1 / other→s2 / bg→s4 | T input share s1 / s2 | D entry primary→s1 / other→s2 / bg→s4 | D input share s1 / s2 | target patches whose top slot is right, D (s1 / s2) | slot mass shares D |
|---|---|---|---|---|---|---|
| base (λ_b 1, top-p .6/.95) | .42 / .52 / .29 | .30 / .25 | .42 / .33 / .30 | .31 / .17 | .52 / .32 | .25 .26 .24 .26 |
| top-p .3/.7 | .43 / .53 / .29 | .31 / .26 | .47 / .34 / .33 | .33 / .19 | .52 / .32 | .25 .24 .23 .27 |
| top-p .2/.6 | .43 / .53 / .29 | .31 / .26 | .48 / .33 / .34 | .33 / .20 | .52 / .32 | .26 .23 .24 .27 |
| λ_b .3 | .43 / .52 / .29 | .30 / .24 | .42 / .34 / .31 | .31 / .17 | .52 / .34 | .25 .26 .22 .27 |
| λ_b .1 | .44 / .53 / .29 | .30 / .24 | .42 / .35 / .32 | .31 / .17 | .52 / .36 | .25 .27 .19 .29 |
| λ_b .3 + top-p .3/.7 | .44 / .54 / .30 | .31 / .25 | .47 / .35 / .34 | .33 / .19 | .52 / .34 | .26 .25 .21 .28 |

**Reading.** (1) The slot marginal is not the binding limit of the current plan: at ε = .1, λ_b = .1 still gives τ_b = .5, and with the flat anchor–patch cost the freed mass moves from the action slot to slots 1/4, not away from the small-object slot; grounding moves ≤ .02. (2) The top-p mask can only drop a patch's minor slots — it never changes a patch's top slot — so it trims non-target mass at deployment (where the student keeps ~3 slots per patch) and does nothing at training, where the caption plan is already sharper. (3) The limit is the plan's preference itself: only about half of the target patches (.44–.56 T, .32–.52 D) have the named slot as their top slot. Training with either knob could adapt anchors and keys, which an inference what-if cannot show. Prior training records: λ_b was only ever raised (1 → 5/20: mAP −.017 to −.032, 2026-08); top-p .20/.60 helped Flickr codebook health and retrieval but not MS-COCO, and the role metric was flat across seven windows (2026-09-21, Gumbel-ON exploratory runs); no slot starvation on the three multi-label datasets at any window; NUS already trains at .4/.8 and has the lowest slot overlap (.14).

---

