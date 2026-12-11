# Top-p window per dataset: which tested value shows the contribution pattern (proposal for supervision verification, 2026-12-11)

## 0. Order and scope

- User order (2026-12-11 ~00:2x KST, verbatim): "(a) 진행하지 말고, 각 데이터셋 마다 "contribution"에 적절한 양상을 보여주는, top-p
  하이퍼파라미터 값을 제시해줘. 그리고 이것을 감사 에이전트에게 "검증"받아."
- "진행하지 말고" refers to the deployment-window what-if I had offered after the 12-10 follow-up. It is not run. No training, no
  scoring of new codes, no official or sealed test, no adoption. CURRENT-BU0 stays the final recipe until the user decides.
- Evidence = stored stage-TW results only. Each dataset has exactly two trained windows (tau_min, tau_max) of the confidence-adaptive
  top-p mask, both on CURRENT-BU0, seeds 42/43/44, endpoints P (COCO e044, NUS / Flickr e009) and L (e059):

  | dataset | current window (CURRENT-BU0) | TW window (stage TW) | reachable tau, current → TW (signal s ≤ .75, MODI 12-07 #1) |
  |---|---|---|---|
  | MS-COCO | (.60, .95) | (.40, .80) | [.60, .8625] → [.40, .70] |
  | NUS-WIDE | (.40, .80) | (.30, .70) | [.40, .70] → [.30, .60] |
  | Flickr25K | (.60, .95) | (.40, .80) | [.60, .8625] → [.40, .70] |

- Stage TR (full-range signal, current windows) has no SR scoring, so it cannot speak to interpretability; it is not used here.
- **Post hoc.** The rule in §2 was written on 2026-12-11 after the stage-TW results and the 12-10 follow-up had been read. It is one rule
  for every dataset and every axis (no slot or axis identity), and it keeps the current window unless the other window passes it.
- Flickr is evaluated like the other two (user decision (b) of the same message: the provisional status is lifted; interpretability is
  always evaluated on all three datasets). Flickr layer 3 uses the closed-label-group adapter v1 (`stageTW/analysis_20261210/out_q2`,
  sha a0b13f39): object 13 labels → slot 1, condition {sky, clouds, sunset, night} → slot 2, scene {indoor, sea, lake, river, water} →
  slot 4; portrait and plant_life excluded. This grouping becomes SR contract v2.2 (`docs/research_supervision_20261031/
  eval_contract_SR_v22_20261211.md`, submitted with this proposal).

## 1. What "contribution-appropriate" means here

- The paper's contribution is that a slot's codon can be read: images that share an element of axis m share the slot-m codon, the own
  slot reads its axis better than the other slots, and this sharing is selective (it does not spread to images without the element).
  The user's 12-07 rule applies: a change that weakens codon reading moves away from the contribution, even if retrieval gains.
- Retrieval is a guard (pre-registered D1–D4 of stage TW), not a target.
- The mask's own purpose (user, 12-09): UOT places every patch on nearly all slots; the mask places each patch, by confidence, on its
  high-plan-probability slots. Both windows allocate by confidence (rho(q1, k) < 0 in 18/18 dataset × seed × endpoint each, on the deployment route D and on the training route T); the TW window is
  sparser in every dataset. The sparsity level is reported, but it is a means: it does not decide the proposal by itself.

## 2. Rule (post hoc; TW recommended only if R1–R5 all hold at P AND at L)

| id | rule (per dataset, per endpoint, TW vs current, paired by seed) | reads |
|---|---|---|
| R1 | slot specificity kept: under TW, own − other > 0 in 3/3 seeds for every own axis | own-slot B-layer AP − mean of the other 3 local slots |
| R2 | own reading not harmed: no own axis with own-slot AP ▼ in ≥ 2/3 seeds | paired bootstrap 1,000, seed 0, uncorrected |
| R3 | sharing not less selective: no own axis where, in ≥ 2/3 seeds, exact own-slot precision falls AND U1 rises in the same seed | point estimates (no interval) |
| R4 | retrieval guard: stage-TW D1–D4 "no harm" | trainer RAW validation mAP@R / unique / dead |
| R5 | a gain exists: some own axis with ▲ in ≥ 2/3 seeds, or precision up AND U1 down in ≥ 2/3 seeds | as R2 / R3 |

Own axes: COCO O → slot 1, A → slot 3, L → slot 4 (O-p not used: it is a sensitivity of O); NUS object → slot 1, scene → slot 4;
Flickr object → slot 1, condition → slot 2, scene → slot 4. E1 = P(same own-slot codon | share), U1 = P(same own-slot codon | judged,
no shared label), precision = P(share | same own-slot codon, judged).

## 3. Evidence (full tables: `out/TOPP_WINDOW_EVIDENCE_20261211.md`; rule application: `out/WINDOW_RULE_CHECK_20261211.md`)

| dataset | endpoint | R1 | R2 | R3 | R4 | R5 | where it fails |
|---|---|---|---|---|---|---|---|
| COCO | P | pass | FAIL | FAIL | pass | yes | O own AP ○▼▼ (.4250 → .4159); O precision↓ & U1↑ in s43, s44 |
| COCO | L | pass | FAIL | FAIL | pass | yes | O own AP ▲▼▼ (.4174 → .4110); L precision −−− & U1 +++ |
| NUS | P | pass | pass | FAIL | pass | no | object precision↓ & U1↑ in s42, s44; scene in s43, s44 |
| NUS | L | pass | pass | FAIL | pass | yes | scene precision↓ & U1↑ in s43, s44 (s43: precision −.077, U1 +115 %) |
| Flickr | P | pass | pass | FAIL | pass | yes | scene precision −−− & U1 +++ (U1 +30 / +47 / +56 %) |
| Flickr | L | FAIL | pass | FAIL | pass | yes | scene own − other ≤ 0 in s44 (−.0147); scene precision −−− & U1 +++ (U1 +224 / +34 / +65 %) |

What the TW window gives in exchange (same tables): COCO place (L) own AP ▲▲○ at both endpoints and precision +++ at P; NUS scene own AP
▲▲▲ at L; Flickr object own AP ▲○▲ / ▲▲○ with precision +++ and U1 −−− at both endpoints; label-disjoint pair collision down in 2/3
or 3/3 seeds everywhere except COCO L (up 2/3); U/N up in ≥ 2/3 seeds everywhere; D1–D4 no harm everywhere. The TW gain sits on one axis per dataset and the loss on
another.

Allocation on the deployment route (validation; current → TW, mean of 3 seeds): mean slots per patch COCO 2.97 → 2.15, NUS 1.98 → 1.59,
Flickr 3.11 → 2.25 (P); share of patches on all 4 slots COCO .250 → 0, Flickr .341 → 0, NUS 0 → 0 (P).

## 4. Proposal

| dataset | proposed window (tau_min, tau_max) | strength | reason |
|---|---|---|---|
| MS-COCO | **(.60, .95)**, the current window | clear | TW lowers the object-axis own-slot reading (▼ in 2/3 seeds at both endpoints) and its sharing precision; the object axis is COCO's human-labelled axis (80 categories). R2 and R3 fail at P and at L. |
| NUS-WIDE | **(.40, .80)**, the current window | weak | TW raises scene own AP (▲▲▲ at L) and lowers collisions, but scene sharing turns less selective at both endpoints (R3), and at P there is no gain (R5). NUS pair metrics swing strongly by seed (object precision at P −.054 / +.103 / −.021): if R3 and R5 are both dropped, TW passes (sensitivity table). |
| Flickr25K | **(.60, .95)**, the current window | clear | TW improves the object axis (AP and precision) but makes scene sharing clearly less selective (precision −−−, U1 +++ at both endpoints) and loses scene slot specificity in one seed at L. R3 fails at P and L, R1 at L. |

Sensitivity (`out/WINDOW_RULE_CHECK_20261211.md`): COCO and Flickr stay "current" under every looser variant (drop R3, drop R5, drop
both, P only). NUS flips to TW only when R3 and R5 are both dropped.

## 5. What this proposal does not say

- It does not find an optimum. Only two values per dataset were trained; a value between them, or outside them, is untested. The rule
  only says which of the two tested values shows the contribution pattern better.
- It is not an adoption and changes no recipe. CURRENT-BU0 already uses the three proposed windows.
- Tension, reported not resolved: the mask's stated purpose (fewer slots per patch) is met only by the TW window; under the current
  COCO / Flickr window a quarter to a third of patches still go to all four slots at P. In these runs the sparser allocation did not make
  codon sharing more selective overall: it helped one axis and hurt another in each dataset.
- R3 and R5 read pair statistics without intervals; R2 uses uncorrected intervals; n = 3 seeds; none of this is a test.
- Flickr condition (206 queries, chance .776) and scene (225, chance .600) carry high chance AP and large judged-exclusion rates
  (.841 / .792); Flickr numbers are therefore less precise than COCO's.

## 6. Verification asked of the supervision

1. Do the tables reproduce from the four stored sources (`topp_window_evidence.py` 36961cd1 → `out/topp_window_evidence_20261211.json`
   9b829899; sources SR 75a1ca23, Q2 a0b13f39, TAB 731fb472, PRB 7c6f7671)?
2. Is the rule application right (`window_rule_check.py` 810a3999 → `out/window_rule_check_20261211.json` 8dbe2c1b)?
3. Is R1–R5 a fair reading of "contribution-appropriate" for this paper, and is it axis-agnostic and labelled post hoc enough?
4. Are the per-dataset proposal and its strength labels (COCO clear, NUS weak, Flickr clear) supported, and is any wording over-reaching?
