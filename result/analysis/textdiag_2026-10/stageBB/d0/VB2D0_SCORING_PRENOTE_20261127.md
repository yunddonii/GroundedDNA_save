# VB2D0 scoring pre-note — fixed before the three cells run (2026-11-27; supervision 16:05 §2, 78e8d221 §2)

This is written before any VB2D0 cell exists, and nothing in it changes after the results are seen. It restates §5 of the VB2D0 package (`VB2D0_PACKAGE_20261127.md`, 16:11) as one fixed contract and adds the comparability and reading rules. The scoring itself is a separate package that is reviewed before it runs.

## 1. Runs and endpoints

| arm | runs | role |
|---|---|---|
| **VB2D0** | COCO s42 (stop 44), NUS s42 (stop 9), Flickr s42 (stop 9), current tree | the change: VB2 + `--weight_decay 0.0` on the vision-suffix group (Adam with coupled L2, not AdamW) |
| **VB2** | the 11-25 seed-42 cells | **primary comparator** (one flag differs) |
| **FZ** | the 11-25 seed-42 cells | secondary comparator |
| CTRL | CURRENT s42 COCO e044 | bitwise gate of the scorer path, run first (as in TCRTSR) |

**Primary endpoints:** COCO e044, NUS e009, Flickr e009 (the same endpoints as D-a). No other epoch is read. There is no best-epoch choice.

**Comparability condition.** VB2D0 − VB2 and VB2D0 − FZ are read **only if** G1V16 passes (the VB2 Flickr smoke reproduced bit for bit on the current tree). The scope of G1V16 and G1V15 is stated in the G1V16 package. If G1V16 fails:
- these two contrasts are "Not shown";
- VB2D0 is reported alone, descriptively;
- re-running VB2 or FZ on the current tree would be a separate proposal, never automatic.

## 2. SR population and axes (the existing SR contract v2 / v2.1, `eval_contract_SR_20261125.md`; unchanged)

- **Population:** query = validation rows, gallery = opt_train rows, as in the contract:

  | dataset | query / gallery |
  |---|---|
  | COCO | 1,000 / 9,000 |
  | NUS | 1,050 / 9,450 |
  | Flickr | 500 / 4,500 |

- **Codes:** BIOG final DNA, plain view, at the endpoint checkpoint.
- **COCO axes:**
  - O: 80 categories, human labels.
  - O-p: sensitivity only.
  - A and L: caption-word proxies from human captions, with agreement ≥ 2 and a dictionary built from opt_train.
- **NUS axes:** the object and scene/condition label groups.
- **Flickr:** **provisional.** It is reported but excluded from every reading, because the column-name basis is missing.
- **Eligible queries** (judged mask, support > 0) are fixed by the contract and reported per axis and metric. The query and support sets differ across axes (for example COCO 1000 / 999 / 513 / 458). Axes are **never** read as the same quantity, and no average over axes is used.
- **Prior identity:** extraction follows the TCRTSR rules — a static identity check over all entries (file = sidecar = manifest = PIN) before extraction 1, then the CTRL bitwise gate first.

## 3. Metrics (all descriptive; single seed)

1. **A layer:** whole-code AP per axis. Paired difference with the scorer's paired bootstrap (1000, fixed queries; uncorrected exploratory interval). ▲ / ○ / ▼ come from the interval ends.
2. **B layer:** own-slot AP. COCO: slot1/O, slot3/A, slot4/L. NUS: slot1/object, slot4/scene. Same interval rule.
3. **Own-slot pair metrics** from exact integer counts: E1, precision, lift, U1. These are point values, read by sign only, and always shown with their supports (S / E / J) and coverage.
4. **D3 parameter shift:** the D3 tool and definitions unchanged (`d3_shift.py`):
   - rel, radial and orth;
   - ‖θ‖/‖θ0‖ for the all-part and matrices-only norms;
   - for VB2D0 and VB2 against the same pretrained init (the verified prefix snapshot);
   - reported as VB2D0 vs VB2.
5. The five D-a scorers inside the runner are kept for continuity. They are descriptive only.

## 4. Reading rules (fixed)

- **Shared meaning and unshared collisions are separate claims.** Shared meaning is read from E1, precision and lift. Unshared collisions are read from U1, where lower is better. One never substitutes for the other, and fewer collisions is not reported as more shared meaning. There is no composite score.
- **Per dataset, per metric:** the sign or interval class only. Counts such as "k of n axes" are descriptive, with no threshold.
- **D3** (A05 §5a): if the norm shrink remains without decay, it is not explained by the decay alone. If it disappears, only that association is recorded, not a cause. With Adam's coupled L2, a large shrink alone is not attributed to decay.
- **Unchanged by any result:**
  - the D-a and D-b 0/3 screen verdicts and every earlier failure gate;
  - the SR definitions and population;
  - the endpoints.
- **No follow-up runs automatically:** no adoption gate, no seed 43 / 44, no other epoch or arm, no sweep.
- **Not claimed from this:** a retrieval improvement, a relation or action understanding claim, or the text-unfreeze effect.

## 5. Order

1. VB2D0 recovery (one CPU re-check, after clearance).
2. G1V16 (one run, after clearance).
3. VB2D0 three cells (separate clearance).
4. Scoring package: manifest + PIN + static identity + CTRL gate.
5. Review.
6. Scoring.
7. Report.
