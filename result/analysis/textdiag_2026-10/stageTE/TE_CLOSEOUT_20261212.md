# Stage TE close-out: one end of the confidence-adaptive top-p window moved by one step (round 1)

Written 2026-12-12 07:21 KST, after the chain ended (07:13:07 KST, rc 0) and after reading the supervision's terminal audit.
This is a separate close-out document. The pre-registration (+ AMEND1), the PIN lists and the generated results are unchanged, and
nothing here changes a rule or a verdict. Every number below was re-read or recomputed from `sr/TE_RESULTS_20261212.json`,
`out/table/TABLE_TE.md`, `out/cells/*` and the chain log on 2026-12-12 07:16–07:21 KST.

## 1. Intent

- User order (2026-12-11 ~23:5x KST, verbatim): "그러면 window 한쪽 끝만 움직이는 실험도 해보자".
- Question: per dataset, does moving ONLY the lower end a, or ONLY the upper end b, of the window by one .05 step show the
  contribution pattern better than the proposed window (BU0)? The direction was not fixed in advance, so four neighbours were run.
- Not the question: an optimum, an adoption, a paper table. CURRENT-BU0 stays the recipe until the user decides.

## 2. Measure and expected direction (fixed in PREREGISTRATION_TE.md before any run)

| dataset | BU0 (a, b) | AD (a − .05) | AU (a + .05) | BD (b − .05) | BU (b + .05) |
|---|---|---|---|---|---|
| MS-COCO | (.60, .95) | (.55, .95) | (.65, .95) | (.60, .90) | (.60, .99) |
| NUS-WIDE | (.40, .80) | (.35, .80) | (.45, .80) | (.40, .75) | (.40, .85) |
| Flickr25K | (.60, .95) | (.55, .95) | (.65, .95) | (.60, .90) | (.60, .99) |

The COCO / Flickr b-up end is .99 (a step of +.04), because the mask needs tau_max < 1.

- Layer 1, mechanism. Expected: AD and BD lower the validation mean effective k AND raise the one-slot share; AU and BU do the
  reverse. Retrieval guard vs the seed-paired BU0 run: D1 mean ΔmAP@R ≥ −.008; D2 not all three seeds < 0; D3 mean Δunique ≥ −.05;
  D4 mean Δdead ≤ +.05 (trainer validation, RAW codes).
- Layer 2, decision. SR contract v2.2 on validation (validation query vs opt_train gallery), rule R1–R5 per neighbour at P
  (COCO e044, NUS / Flickr e009) and at L (e059). A neighbour is admissible only if R1–R5 all hold at P AND at L.
  One admissible neighbour = "rule-preferred among the tested windows", not an optimized or certified optimum.

## 3. Execution (one chain, one attempt; key `TE_chain_once_20261212`, spent)

tmux `te_chain_20261212`, 2026-12-12 00:51:55–07:13:07 KST, rc 0, 22,872 s. No step was retried.

| step | time (KST) | result |
|---|---|---|
| 1 smoke: 4 arms, Flickr s42, epochs 0–1, GPUs 0–3 | 00:51:55–00:53:56 | 4 of 4 cells rc 0 (65–68 s); check 4 entries × 25 items all true; SMOKE_OK 07e07e98 |
| 2 cells: 4 arms × 3 datasets × seeds 42/43/44, GPUs 0–5 | 00:53:56–05:57:13 | 36 of 36 cells rc 0, 0 not started; COCO 3,388–3,616 s, NUS 3,556–3,710 s, Flickr 1,757–1,848 s; check 36 entries × 38 items all true (cells_check f173cceb); CELLS_OK 3343d73f; 36 run folders, 815,125,645–815,126,476 bytes each, 29,344,531,626 bytes (27,985 MiB) in total |
| 3 SR manifest | 05:57:13–05:57:20 | te_sr_manifest.json 58989a92, 90 entries (72 arm + 18 BU0 bridge) |
| 4 SR pins | 05:57:20–05:57:28 | PINS_TESR.txt e8c3b68d (513 lines) / .json 42354a7f |
| 5 SR run, 6 CPU streams | 05:57:28–07:13:06 | static identity 90 of 90 ok; 6 of 6 streams rc 0; post-run pins rc 0; caps ok (SR 756 files, 341,586,051 bytes of 1 GiB; D-a 360 files, 1,244,882 bytes of 200 MiB; 343,047,490 bytes overall) |
| 6 report | 07:13:06–07:13:07 | `sr/TE_RESULTS_20261212.md` 0e3e24b3 / `.json` 057e2a14; problems 0; BU0 cross-check vs stored TW / Q2 values: 192 compared, 0 mismatches |

After the run (07:18:55–07:19:30 KST): `sha256sum --check` of PINS_TE.txt (2a07044f, 972 paths) rc 0 and of PINS_TESR.txt rc 0;
PINS_TE.txt equals `out/cells/PINS_at_start.txt`; no trainer or scorer process left; /home free 57,755 MiB.

Report-only item (AMEND2 predicate of stage TF, used from the start): validation mean effective k was exactly 4 in early rows of
8 of the 36 cells, all Flickr (TEAD s43 row 0, s44 row 0; TEAU s42 rows 0–1, s43 rows 0–2, s44 rows 0–1; TEBU s42 rows 0 and 2,
s43 rows 0–2, s44 rows 0–2). The other 28 cells had none. This is allowed by the gate ("finite and within [1, 4]").

## 4. Fulfilment — three separate statements

### 4.1 Execution: complete
36 of 36 training cells and 90 of 90 SR entries finished with rc 0; every gate of the chain passed. This says nothing about the
scientific result.

### 4.2 Sparsity intent (layer 1): the k direction was met everywhere; the joint direction mostly

| reading (4 arms × 3 datasets × 2 endpoints × 3 seeds = 72 per route) | validation route | train route |
|---|---|---|
| effective k moved in the expected direction | 72 of 72 | 72 of 72 |
| k AND one-slot share both moved in the expected direction ("met") | 65 of 72 | 71 of 72 |
| k moved, one-slot share did not ("partial") | 7 of 72 | 1 of 72 |
| "not met" | 0 | 0 |

The 7 partial validation readings: TEBD NUS P s44; TEBU COCO P s43; TEBU Flickr P s43; TEBU COCO L s42, s43; TEBU Flickr L s42, s43.
The 1 partial train reading: TEBD Flickr L s44. Six of the seven validation partials are the clipped COCO / Flickr b-up arm
(+.04 instead of +.05): k went up, but the one-slot share did not go down (seed mean at L: COCO .0517 → .0542, Flickr .0771 → .0776;
Flickr at P .0325 → .0343).

Size of the move, validation mean effective k (seed mean):

| dataset, endpoint | AD | BD | BU0 | AU | BU |
|---|---|---|---|---|---|
| COCO P (e044) | 2.8082 | 2.7738 | 2.9662 | 3.0269 | 3.0743 |
| COCO L (e059) | 2.8004 | 2.7766 | 2.9707 | 3.0248 | 3.0536 |
| NUS P (e009) | 1.8520 | 1.8753 | 1.9791 | 2.0741 | 2.1190 |
| NUS L (e059) | 1.7386 | 1.7496 | 1.8175 | 1.9267 | 1.9474 |
| Flickr P (e009) | 2.9370 | 2.8744 | 3.1142 | 3.1898 | 3.1893 |
| Flickr L (e059) | 2.5666 | 2.5535 | 2.6777 | 2.8144 | 2.7812 |

So each end works as a sparsity knob in the intended direction, with a smaller effect than the two-end move of stage TF.

### 4.3 Retrieval guard (layer 1): 20 of 24 arm × dataset × endpoint cells "no harm", 4 fail

| arm | dataset, endpoint | failed | ΔmAP@R per seed (42 / 43 / 44) | mean |
|---|---|---|---|---|
| TEAD | Flickr P | D1, D2 | −.0071 / −.0110 / −.0090 | −.0090 |
| TEBD | Flickr P | D1 | +.0065 / −.0201 / −.0113 | −.0083 |
| TEBU | Flickr P | D2 | −.0062 / −.0099 / −.0068 | −.0076 |
| TEBU | NUS L | D2 | −.0005 / −.0080 / −.0084 | −.0056 |

"No harm" is the operational D1–D4 label. It is not a statistical non-inferiority result and it does not mean that nothing fell.

### 4.4 Semantic rule (layer 2): 1 of 12 neighbours admissible

| dataset | neighbour | fails at P | fails at L | admissible |
|---|---|---|---|---|
| COCO | AD (.55, .95) | R2 (O own AP ▼ 2/3); R3 (O 2/3) | R2 (A own AP ▼ 2/3); R3 (O 3/3, L axis 2/3) | no |
| COCO | AU (.65, .95) | R3 (O 3/3); R5 no gain | R3 (L axis 2/3) | no |
| COCO | BD (.60, .90) | R2 (O ▼ 2/3) | R2 (A ▼ 2/3); R3 (O 2/3) | no |
| COCO | BU (.60, .99) | R2 (O ▼ 2/3) | R2 (O ▼ 2/3) | no |
| NUS | AD (.35, .80) | — | — | **yes** |
| NUS | AU (.45, .80) | R2 (scene ▼ 3/3); R3 (object 2/3); R5 no gain | — | no |
| NUS | BD (.40, .75) | — | R3 (scene 2/3) | no |
| NUS | BU (.40, .85) | R3 (object 2/3, scene 2/3); R5 no gain | R3 (scene 2/3); R4 (guard, D2) | no |
| Flickr | AD (.55, .95) | R3 (scene 3/3); R4 (guard, D1 + D2) | R2 (scene ▼ 2/3); R3 (object 3/3, scene 3/3) | no |
| Flickr | AU (.65, .95) | R2 (scene ▼ 2/3); R3 (condition 2/3, scene 3/3); R5 no gain | R3 (object 2/3, scene 3/3); R5 no gain | no |
| Flickr | BD (.60, .90) | R1 (scene own − other > 0 in 2/3 only); R2 (condition ▼ 2/3, scene ▼ 2/3); R3 (object 2/3, scene 3/3); R4 (guard, D1); R5 no gain | R1 (scene 2/3 only); R2 (scene ▼ 2/3); R3 (scene 2/3) | no |
| Flickr | BU (.60, .99) | R1 (scene 2/3 only); R2 (object ▼ 2/3); R3 (object 2/3); R4 (guard, D2); R5 no gain | R1 (scene 2/3 only); R2 (scene ▼ 2/3); R3 (scene 3/3) | no |

R2 "▼ k/3" = own-slot AP marked down by the paired query bootstrap in k of 3 seeds. R3 "axis k/3" = precision down AND U1 up in the
same seed, in k of 3 seeds. All 12 candidates had complete inputs (0 NOT ESTABLISHED).

## 5. Downstream result per dataset

- **COCO: the proposed window (.60, .95) is retained.** No neighbour passed the fixed rule. Most failures are on the object axis
  (own AP down, or precision down with U1 up); at L, AD and BD also fail on the action axis and AD and AU on the location axis.
  The location own AP moved up under BD and BU (at P .3746 → .3998 / .3995), so the neighbours trade one axis against another.
- **Flickr: the proposed window (.60, .95) is retained.** Every neighbour fails on the scene axis at both endpoints, and three of
  the four also fail the retrieval guard at P.
- **NUS: AD (.35, .80) is the only admissible neighbour, so it is rule-preferred among the four tested windows.** It is not adopted.

NUS AD against BU0 (seed means; Δ = AD − BU0, paired by seed):

| endpoint | axis | own-slot AP | marks (s42 / 43 / 44) | precision | E1 | U1 | whole-DNA (A-layer) AP | A marks |
|---|---|---|---|---|---|---|---|---|
| P | object | .3980 → .4060 (+.0080) | ▲ ▲ ○ | .6846 → .6883 (+.0037) | .1115 → .1097 (−.0017) | .0138 → .0134 | .4390 → .4394 (+.0004) | ▲ ▲ ▼ |
| P | scene | .5849 → .5847 (−.0003) | ○ ○ ○ | .8240 → .8268 (+.0027) | .0453 → .0465 (+.0012) | .0182 → .0182 | .6099 → .6106 (+.0006) | ▼ ▲ ▼ |
| L | object | .3801 → .3960 (+.0159) | ▲ ○ ▲ | .6766 → .7107 (+.0341) | .0948 → .0909 (−.0039) | .0122 → .0100 | .4203 → .4175 (−.0028) | ▼ ○ ▲ |
| L | scene | .5760 → .5816 (+.0056) | ▲ ○ ▲ | .8476 → .8331 (−.0144) | .0445 → .0401 (−.0043) | .0152 → .0151 | .6028 → .5949 (−.0078) | ▼ ○ ▼ |

| NUS AD, layer 1 | P | L |
|---|---|---|
| validation mean effective k | 1.9791 → 1.8520 | 1.8175 → 1.7386 |
| trainer validation mAP@R, mean Δ (seeds 42 / 43 / 44) | +.0004 (−.0025 / +.0132 / −.0095) | −.0075 (−.0096 / +.0004 / −.0132) |
| unique-code ratio, mean Δ | −.0019 | +.0086 |
| dead-code ratio, mean Δ | −.0010 | +.0010 |

Gains: the object own-slot AP rises at both endpoints (two of three seeds marked up at each), and object precision rises at L
with U1 down. Losses, to be read with the same weight: scene own-slot AP at P does not move (−.0003, no mark); at L the scene
precision falls (−.0144), the whole-DNA scene AP falls (−.0078, two of three seeds marked down) and the trainer validation mAP@R
falls by .0075 (inside the D1 tolerance of .008, so the guard passes, but the fall is real); object E1 is lower at both endpoints.
The object precision gain at P is +.0037 on the mean but only one of three seeds goes up (−.0304 / +.0678 / −.0264).

Sensitivity (reported, never used for the choice): NUS becomes BD if R3 is dropped (with or without R5) or if admission is read
from P alone; it stays AD if only R5 is dropped. COCO becomes AU only if R3 and R5 are both dropped. Flickr stays retained under
every variant. So the NUS preference depends on the rule as fixed.

## 6. What the result does and does not say

- It says: with the fixed R1–R5 rule on validation, among four predeclared single-end neighbours, none replaces the proposed
  window on COCO and Flickr, and one (lower end .40 → .35) is preferred on NUS.
- It does not say: that (.35, .80) is an optimum, that it generalizes to the test split, that it is better on every metric, that
  the COCO / Flickr neighbours are worse, or that any window is adopted. "Retained" means "no detected improvement at this step".
- No rule was changed after the results, and the losses of section 5 are not turned into a new rejection rule.
- Round 2 (one more .05 step of the NUS lower end, to .30) is outside this package; it needs its own order, release and disk plan.

## 7. Limits (as in the generated report)

n = 3 seeds; P and L are two epochs of the same runs, not independent replications; bootstrap marks are uncorrected; precision,
E1 and U1 are point values without intervals; four neighbours per dataset, multiplicity not corrected; selection used validation
labels; NUS support is 637 object and 844 scene valid queries of 1,050 (coverage .607 / .804, chance AP .1835 / .5078); COCO action
and location axes are caption-word proxies; Flickr condition and scene rest on 4 and 5 labels; own-slot metrics and whole-DNA
metrics are separate readings. No official or sealed data was read.

## 8. Identities (sha256, first 8 hex)

| file | sha256 |
|---|---|
| PREREGISTRATION_TE.md / PREREGISTRATION_TE_AMEND1.md | 1ab67f6a / ffdc8472 |
| PINS_TE.txt (972 paths) | 2a07044f |
| chain_te.sh / run_te.sh / launch_te.sh | 6ff7668e / 014d99de / 2bc5b95b |
| check_te.py / gen_te.py / table_te.py | 77140f3a / a610732e / 9384b301 |
| out/smoke/SMOKE_OK.json / smoke_check.json | 07e07e98 / e2ff7508 |
| out/cells/CELLS_OK.json / cells_check.json / timings.tsv / sizes.tsv | 3343d73f / f173cceb / eab8f11e / 516afa67 |
| out/table/TABLE_TE.md / TABLE_TE.json | 195a53bf / 1ecbe510 |
| sr/te_sr_manifest.json | 58989a92 |
| sr/PINS_TESR.txt / PINS_TESR.json | e8c3b68d / 42354a7f |
| sr/run_te_sr.sh / run_te_sr.log / te_results.py | ad813f17 / d201b92a / 1525dce2 |
| sr/TE_RESULTS_20261212.md / .json | 0e3e24b3 / 057e2a14 |
| tmux/te_chain_20261212.log / .status | 1055234e / 8429014f |

## 9. Supervision review (read at the source, 2026-12-12 07:16–07:20 KST)

- `docs/research_supervision_20261113/audit_TE_terminal_20261212.txt` (3bb3c42e) and record `TE_terminal_supervision_20261212.json`
  (148687d6): execution and the fixed-rule result accepted; owner close-out pending (this document, MODI, mirror, STATE, reply).
- Control review `TE_SR_terminal_control_review_20261212.json` (c41187f4): terminal execution accepted.
- Scientific review `TE_final_scientific_review_20261212_CORRECTION1.json` (3150af16): 4,920 stored-scalar checks, 0 mismatches;
  24 endpoint verdicts, 12 candidate statuses and the sensitivities agree. It supersedes the first file (028a2175), whose six
  "summary_identity" flags on COCO were reviewer false positives: the COCO pair summaries list the report-only axis O-p next to
  the three rule axes O / A / L and mark it `report_only`. I checked this independently before the correction arrived: all 18 TE
  pair summaries pass their gates, their score and sidecar hashes match the files, `te_results.py` reads only O / A / L for COCO,
  and the accepted stage-TF pair summaries have the same shape.
- Reporting review `TE_final_reporting_review_20261212.json` (38188f9a): the generated report is appropriately qualified; 0 material
  defects. Layer-1 review `TE_layer1_completed_review_20261212.json` (e536a7d7).
- The supervision's NUS AD figures (+.007971 / +.015892 object own AP; −.000250 scene own AP at P; −.007486 mAP@R, −.014416 scene
  precision and −.007838 whole-DNA scene AP at L) equal my own recomputation from `TE_RESULTS_20261212.json`.
- Not authorized by any of these: a retry, round 2, official or sealed access, adoption of NUS AD.
