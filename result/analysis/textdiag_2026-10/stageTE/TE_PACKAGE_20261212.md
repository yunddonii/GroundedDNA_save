# Stage TE package — one-end moves of the confidence-adaptive top-p window (round 1), submitted for a technical check

Written 2026-12-12 ~00:2x KST by the text-path agent; wording corrected 2026-12-12 ~00:4x KST by PREREGISTRATION_TE_AMEND1.md (A1–A7;
original kept in v1_preserved/TE_PACKAGE_20261212_pre_amend1_0c83c94a.md). Status: before TE production (no TE smoke, cell, code
extraction or scoring of TE runs); the preparation replays and pair-recount checks on stored TF / TW data are complete. The package asks
for ONE launch of `chain_te.sh` under a one-time key.

## 1. Order, intent, measure
- User order (2026-12-11 ~23:5x KST, verbatim): "그러면 window 한쪽 끝만 움직이는 실험도 해보자" (after my explanation of stage TF,
  which said a one-end move was outside the TF plan and needed a new order).
- Intent (with direction): per dataset, find whether moving ONLY the lower end a, or ONLY the upper end b, of the BU0 window by one .05
  step shows the contribution pattern better than BU0. Four neighbours per dataset; the direction is not fixed in advance.
- Measure: the stage-TF rule R1–R5 (AMEND1 wording), admissible iff R1–R5 hold at P AND at L; choice between ≥ 2 admissible neighbours
  pre-fixed (§3 of the prereg). The result per dataset is a neighbour preferred under the fixed rule among the compared settings, or the
  proposed window retained; no optimality guarantee (AMEND1 A1); not an adoption, not a paper table.
  CURRENT-BU0 stays final. Validation labels only; no official or sealed test.

| dataset | BU0 (a, b) | AD (a − .05) | AU (a + .05) | BD (b − .05) | BU (b + .05) |
|---|---|---|---|---|---|
| MS-COCO | (.60, .95) | (.55, .95) | (.65, .95) | (.60, .90) | (.60, .99)* |
| NUS-WIDE | (.40, .80) | (.35, .80) | (.45, .80) | (.40, .75) | (.40, .85) |
| Flickr25K | (.60, .95) | (.55, .95) | (.65, .95) | (.60, .90) | (.60, .99)* |

\* +.04, because the mask applies only when 0 < a ≤ b < 1 (models/semantic_router.py:538); equals the TF D upper end.
Expected layer-1 direction at fixed s (implementation reading, not a gain; the observed direction after training is measured and
reported separately): AD / BD sparser (val k down, one-slot share up), AU / BU denser. Tau shift at fixed s = 1 − q_max ∈ [0, .75]:
a-move ±.05 (1 − s) (equal to the TF shift at s = 0), b-move ±.05 s (COCO / Flickr BU +.04 s; none at s = 0); TF S −.05, TF D +.05
on NUS and +.05 − .01 s on COCO / Flickr (AMEND1 A3). No claim on the size of the learned effect.

## 2. Files (stageTE/, sha256 first 8)
| file | sha | derived from (diff kept) |
|---|---|---|
| PREREGISTRATION_TE.md | 1ab67f6a | — |
| gen_te.py (+ cmds/, 40 = 36 cells + 4 smokes) | a610732e | stageTF/gen_tf.py (gen_te_vs_tf.diff) |
| check_te.py | 77140f3a | check_tf.py v2 / AMEND2 (check_te_vs_tf.diff) |
| table_te.py | 9384b301 | table_tf.py (table_te_vs_tf.diff) |
| run_te.sh | 014d99de | run_tf.sh v2 (run_te_vs_tf.diff) |
| chain_te.sh | 6ff7668e | chain_tf.sh (chain_te_vs_tf.diff) |
| make_pins_te.sh | 8e82bba7 | make_pins_tf.sh v3 (make_pins_te_vs_tf.diff) |
| sr/te_results.py | 0120d8d5 | tf_results.py v2 (te_results_vs_tf.diff) |
| sr/te_sr_manifest.py | 99622cf6 | tf_sr_manifest.py (te_sr_manifest_vs_tf.diff) |
| sr/make_te_sr_pins.py | 0a3be248 | make_tf_sr_pins.py (make_te_sr_pins_vs_tf.diff) |
| sr/run_te_sr.sh | ad813f17 | run_tf_sr.sh (run_te_sr_vs_tf.diff) |
| PINS_TE.txt | 78305581 | 965 paths = 893 of PINS_TF (verified first, rc 0) + 72 TE inputs / TF result references; verify rc 0 at 00:16:05 |

Reused byte-identically (pinned in PINS_TF and PINS_TE): stageTF/sr/tf_sr_check.py 85273201, stageTF/sr/tf_pairs.py 63338d0b, the SR
v2.2 files and run_sandboxed.sh. No source file of the model / trainer / scorer is changed. Every stored diff body equals a fresh
`diff -u` of the current files (checked 00:15).

Changes to the TF logic (all before any TE result):
- te_results.choose(): N neighbours; P → L narrowing within 1e-4 (an arm dropped at P cannot win later), then the lower seed-mean val k
  at P, then the fixed order AD, BD, AU, BU. A missing tie-break input at any step → retained (TF convention; the k step was added to the
  prereg §3 at 00:0x on 12-12, before submission).
- check_te: the arm's change is exactly ONE window end (the other end must equal BU0's); the TF AMEND2 mechanism predicate from the start
  (val k finite within [1, 4] inclusive, rows at 4 report-only; train k ≥ 1 and < 4; epoch-0 train k ≠ BU0's).
- SR: one v2.2 scoring call per (dataset, endpoint, seed) with five codes (four arms + BU0, baseline BU0); 90 manifest entries
  (72 arm + 18 BU0 bridge to the stage-TW stored codes).

## 3. Prechecks (CPU, inside run_sandboxed.sh where scoring code ran; scratch outputs only)
- `precheck/precheck_te_stage.out` (89d1eea3): **53/53, rc 0**. gen_te check on the real cmds and a refused tampered scratch copy;
  one-end property and tau arithmetic; check_te on the REAL stage-TF runs (args offered as each TE arm fail exactly the predicted
  items; scratch args with the TE window pass; a max-1.0 window fails exactly the arm-end and mask items; real TF logs pass; six scratch
  log mutations fail exactly their one item, val k 4.0 passes and is listed in rows_at_4); entry() on two REAL TF cells (checkpoints
  hashed, 38 items) fails exactly the shared-keys args item; table_te replay on the TF runs == TABLE_TF.json (4/4); the SMOKE_OK gate
  admits a positive scratch record and refuses 9 mutants; lane mapping; bash -n on every shell script; downstream outputs absent.
- `sr/precheck/precheck_te_sr.out` (ef591028): **49/49, rc 0**. Source identity (only choose / score_p / md / main changed; new
  sparseness_key, tf_curve); te_results replayed on the REAL stage-TF SR outputs reproduces TF_RESULTS_20261211.json exactly
  (evidence, problems, decision with reasons and sensitivity, sparsity, TW curve, BU0 cross-check, D-a) and the comparison detects a
  1e-12 change; four aliased neighbours on the real evidence give the aliased TF rule records and statuses, and md() renders the full
  four-neighbour report; 15 synthetic choose() cases + decide() wiring; mutation battery 6/6 detected (no narrowing, sparser reversed,
  order reversed, TIE 0, missing-k fall-through, worst = max); te_sr_manifest.build() with the TF arms on the real TF runs == the 54
  entries of tf_sr_manifest.json, a TF run offered as a TE arm is refused on the window, the real TE build refuses now; the SR pin
  builder on a scratch B writes PINS_TESR (76 sources, 299 data, 48 fixed cache paths, no source changed since PINS_TWSR), verifies,
  and tf_sr_check static passes all 54 entries; a wrong manifest sha is refused.
- `sr/precheck/precheck_tf_pairs_rerun_te.out` (ba8a70cb): the stage-TF pair-recount bridge precheck re-run unchanged: B1–B4 ALL OK, rc 0.

## 4. Launch requested (one attempt)
```
nvidia-smi; df /home   (must show the six GPUs idle and > 51,200 MiB free)
GDNA_TMUX_STATE_DIR=TD/stageTE/tmux TD/stageT2CT/tmux_local_run.sh te_chain_20261212 \
  bash TD/stageTE/chain_te.sh "<4 idle GPUs>" "<6 idle GPUs>"
```
Steps (each starts only on rc 0 of the previous one; chain rc 30 + step on a stop; nothing retried, deleted or overwritten):
1 smoke (4 arms, Flickr s42, stop 1, 1200 s each; outer 3600) → 2 cells (36; six lanes, lane g = queue g then g + 6; COCO 7200 / NUS 7200 /
Flickr 3600 s per cell; outer 39,600) → 3 SR manifest (90) → 4 SR pins → 5 SR run (static identity first; BU0 bridge bitwise; sandboxed
v2.2 scoring; contract checks; pair recount; outer 36,000) → 6 report (TE_RESULTS_<date>.json / .md).

- Time: cells ≈ 5.1 h (measured TF queue 8,862–9,177 s × 2 per lane); smoke ≈ 1 min per arm (TF smoke 59–60 s); SR not measured for 90
  entries / five codes — TF took 46 min for 54 entries / three codes, so roughly 1.3–1.5 h (an estimate). Total ≈ 6.5–7 h.
- Disk: 36 × 778 MiB = 28,008 MiB + SR < 2 GiB; /home free 87,6xx MiB now → about 57 GiB after; floor 51,200 MiB at the cells start.
- GPUs 0–5 idle at 00:06 (11 MiB each).

## 5. Limits stated before results
n = 3 seeds; uncorrected intervals; pair statistics without intervals; P and L correlated; four neighbours raise the chance of a
pass by chance (not corrected); validation-label selection; COCO A / L are caption-word proxies;
Flickr condition / scene rest on 4 / 5 labels. Round 2 (one more step of a round-1 winner's end) is not part of this package.
