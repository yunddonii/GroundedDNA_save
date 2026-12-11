# TE pre-registration: one-end moves of the confidence-adaptive top-p window around the 12-11 proposal (round 1, one end ±.05)
(2026-12-11 23:59:31 KST; written before any TE command file, cell, code extraction or score exists.)

## 0. Order, scope, intent
- User order (2026-12-11 ~23:5x KST, verbatim): "그러면 window 한쪽 끝만 움직이는 실험도 해보자". It follows my explanation of stage TF,
  which said that moving only one end of the window lies outside the TF plan and needs a new order.
- Base: the proposed windows BU0 = COCO (.60, .95), NUS (.40, .80), Flickr (.60, .95). Stage TF round 1 (both ends moved by .05) kept them
  on all three datasets: neither TF neighbour was admissible (TF_RESULTS_20261211, supervision closure TF_round1_final_closure_20261211).
- **Intent (with direction).** Per dataset, find whether moving ONLY the lower end a, or ONLY the upper end b, by one .05 step shows the
  contribution pattern better than BU0. The direction is not fixed in advance: four neighbours per dataset (a down, a up, b down, b up).
  Measure: the same rule R1–R5 as stage TF (AMEND1 wording), admissible iff R1–R5 hold at P AND at L, with a pre-fixed choice between
  admissible neighbours (§3). "Optimum" here means **the best tested window among single-end .05 steps around BU0**; it is not a global
  optimum, not an adoption and not a paper table.
- Why one end at a time. Block 4e (`models/semantic_router.py`, `SemanticSinkhornRouter.forward`, full_range False) uses
  tau = a + s (b − a) = a (1 − s) + b s with s = 1 − q_max in [0, .75]. The lower end a mostly sets the threshold of confident patches
  (s small); the upper end b mostly sets it for uncertain patches (s large). Stage TF moved both together; TE separates them.
- Selection uses validation labels (SR human ground truth on the validation split), declared in every report. No official or sealed test.
  CURRENT-BU0 stays the final recipe until the user decides.

## 1. Arms, values, endpoints (round 1)
- Every arm = the BU0 command of the same dataset / seed (stageLRM, pinned) with ONLY `--tag` and ONE window end
  (`--routing_adaptive_topp_min` OR `--routing_adaptive_topp_max`) replaced. The generator refuses any other token difference, and refuses
  an arm whose two ends both differ from BU0. No flag added or removed (TR full-range flag absent = off, entropy signal off,
  text_code_kl cosine).

  | dataset | BU0 (a, b) | BU0TEAD (a − .05) | BU0TEAU (a + .05) | BU0TEBD (b − .05) | BU0TEBU (b + .05) |
  |---|---|---|---|---|---|
  | MS-COCO | (.60, .95) | (.55, .95) | (.65, .95) | (.60, .90) | (.60, .99) |
  | NUS-WIDE | (.40, .80) | (.35, .80) | (.45, .80) | (.40, .75) | (.40, .85) |
  | Flickr25K | (.60, .95) | (.55, .95) | (.65, .95) | (.60, .90) | (.60, .99) |

  | dataset | one slot iff q1 ≥ b / (1 + b − a): BU0 / AD / AU / BD / BU | reachable tau [a, a + .75 (b − a)]: BU0 / AD / AU / BD / BU |
  |---|---|---|
  | COCO, Flickr | .704 / .679 / .731 / .692 / .712 | [.60, .8625] / [.55, .85] / [.65, .875] / [.60, .825] / [.60, .8925] |
  | NUS | .571 / .552 / .593 / .556 / .586 | [.40, .70] / [.35, .6875] / [.45, .7125] / [.40, .6625] / [.40, .7375] |

  Exception, written before any run: the COCO / Flickr "b up" end is .99 (a step of +.04), because the mask is applied only when
  `0 < tau_min <= tau_max < 1` (models/semantic_router.py:538). It equals the upper end of the TF D arm.
- Expected sparsity direction (an implementation reading, not a gain): AD and BD lower tau at every s → val mean effective k down AND val
  one-slot share up; AU and BU raise tau → k up AND one-slot share down. The shift of tau is .05 (1 − s) ∈ [.0125, .05] for an a-move and
  .05 s ∈ [0, .0375] for a b-move (.04 s for the capped COCO / Flickr b-up), so every TE move is smaller than the TF move (.05 at every s).
- Seeds 42 / 43 / 44. Endpoints P = COCO e044 / NUS e009 / Flickr e009 and L = e059 (standing longer-length order), two epochs of the same
  runs, never pooled; no best-epoch selection.
- Incumbent for every comparison = the stored BU0 runs of the same dataset / seed (12-04/05), paired by seed. The stage-TF S / D arms and
  the stage-TW window are shown only as stored reference points of the response curve (§4); they are not re-run and not re-judged.

## 2. Readings
### 2.1 Layer 1 — implementation, sparsity and the retrieval guard (from log.csv; no forward)
- Implementation check (every arm; smoke and cells share one check_log; the TF AMEND2 predicate is used from the start):
  - val_routing_mean_effective_k finite and within [1, 4] inclusive in every row; strict "< 4" and the list of rows at 4 are report only
    (a uniform 4-slot row keeps 4 slots under every COCO / Flickr TE window, uniform tau .825–.8925 > .75; and 3 slots under every NUS
    TE window, .6625–.7375 < .75);
  - train_routing_mean_effective_k finite, ≥ 1 and < 4 in every row (an empirical campaign gate, not a property of every enabled mask);
  - epoch-0 train k finite, within [1, 4] and different from BU0's;
  - every args / identity / header / row / finite / checkpoint-sidecar item as in stage TF; args window = the arm's window; the other
    end = BU0's.
- Sparsity per arm (direction of §1): per seed met / partial / not met; val route primary, train route secondary.
- Retrieval harm guard per arm vs BU0 (identical to TF): D1 mean ΔmAP@R ≥ −.008; D2 not all three ΔmAP < 0; D3 mean Δunique ≥ −.05;
  D4 mean Δdead ≤ +.05 (trainer RAW-code validation). "no harm" iff D1–D4.
- Report only: free_plan_agree, base entropy, duplicate rate, val codon_joint, train losses, EMA codeword usage.

### 2.2 Layer 3 — interpretability on validation (SR contract v2.2, all three datasets)
- Same path as stage TF: final BIOG DNA through `stageRA/postbio_score.py --mode BIOG -- stageSR/sr_codes.py`, CPU, current tree. Bridge:
  every BU0 re-extraction must equal the stage-TW BU0 code array bitwise; a failed bridge stops that (dataset, endpoint) stream.
- Identity per entry as in TF (checkpoint bytes = runtime sidecar = manifest = PIN; epoch; args window = the arm's window; full_range
  False). Verify gate: wrapper BIOG, cpu, n_query / n_gallery, legacy mAP@R = compat within 1e-9.
- Scoring: `stageSR/sr_score_v22.py` v2 (c53d586f) only, inside `stageSR/v22_check/run_sandboxed.sh`, one call per (dataset, endpoint,
  seed) with the four arm codes and BU0 (`--baseline BU0`); each `.contract.json` sidecar checked. Own-axis pair recount (`tf_pairs.py`
  logic, sandboxed): exact own-slot E1, U1, precision with supports.
- Population = SR attempt-2 (COCO 1000 / 9000, NUS 1050 / 9450, Flickr 500 / 4500). Own axes (contract v2.2): COCO O → slot 1,
  A → slot 3, L → slot 4; NUS object → slot 1, scene → slot 4; Flickr object → slot 1, condition → slot 2, scene → slot 4.
- D-a (BIOG U/N, label-disjoint collision, codeword usage) per arm / seed: report only.

## 3. Decision rule (fixed now; the stage-TF rule, AMEND1 wording)
- For each dataset and each neighbour c ∈ {AD, AU, BD, BU}, paired by seed with BU0, at P and at L:
  - R1 own − other > 0 in 3/3 seeds for every own axis under c (own-slot B-layer AP minus the mean of the other three local slots).
  - R2 no own axis with own-slot AP ▼ (paired query bootstrap 1,000, seed 0, uncorrected) in ≥ 2/3 seeds.
  - R3 no own axis where, in ≥ 2/3 seeds, exact own-slot precision falls AND U1 rises in the same seed.
  - R4 layer-1 retrieval guard "no harm" (D1–D4).
  - R5 a gain exists: some own axis with ▲ in ≥ 2/3 seeds, or with precision up AND U1 down in ≥ 2/3 seeds.
  - c is **admissible** iff R1–R5 all hold at P AND at L. Any NOT ESTABLISHED input → c not admissible (reported as such).
- Choice per dataset:
  - no admissible neighbour → **no neighbour satisfied the fixed acceptance rule on this round; the proposed window is retained.** This does
    not establish a local optimum, the absence of harm, or that the neighbours are worse.
  - one admissible neighbour → it is **rule-preferred among the tested windows** (the round-1 winner), not an optimized or certified
    optimum.
  - two or more → the larger worst-own-axis mean (over seeds) Δ own-slot AP at P; within 1e-4 the same at L; then the lower seed-mean val
    mean effective k at P (the sparser); then the fixed order AD, BD, AU, BU. A missing tie-break input at any step → retained (as in
    stage TF).
- Round 2 (conditional; not part of this package): only for a dataset with a round-1 winner, ONE more .05 step of the same end in the same
  direction, judged with the same rule against the winner as incumbent; it needs its own release and disk plan. A COCO / Flickr BU winner
  is already at .99 and has no further step. Round 1 is never re-run and the rule is never changed after results.
- Sensitivity (reported, not used): R3 dropped, R5 dropped, both dropped, and "P admission, P/L tie-break" (admissibility from P alone,
  ties broken as in the main choice).
- Known properties, stated before the results:
  - The rule is conservative and asymmetric: R3 and R5 read point estimates without intervals; with no true effect a neighbour can fail
    R3 by chance, and the incumbent is kept by default. "Retained" means "no detected improvement at this step".
  - TE moves are smaller than TF moves (§1), so a true effect, if any, is smaller relative to seed noise.
  - Four neighbours instead of two raise the chance that at least one passes by chance; this multiplicity is not corrected.

## 4. Report (order: intent → measure + direction → fulfilment per dataset / endpoint / seed → guards)
- Per dataset: layer-1 implementation and sparsity; R1–R5 per neighbour and endpoint with the failing axes; the choice of §3; the
  sensitivity variants; the claim form and the rule limits of TF AMEND1 A3; support context and A-layer AP per own axis and endpoint.
- Response curve (descriptive, no rule): per own axis, mean own AP, own − other, precision, E1, U1 and mean effective k along the a-line
  (AD → BU0 → AU) and the b-line (BD → BU0 → BU), with the stored stage-TF S / D and stage-TW points beside them.
- Limits: n = 3 seeds; uncorrected intervals; pair statistics without intervals; P and L correlated; COCO A / L axes are caption-word
  proxies; Flickr condition / scene rest on 4 / 5 labels; own-slot metrics and the whole 15-nt code metrics are separate;
  validation-label selection; multiplicity of four neighbours.

## 5. Execution (one chain, one attempt)
- Tree: the current text-path tree; PINS_TF verified rc 0 before the package; no source edit until the chain ends. `PINS_TE.txt` =
  every PINS_TF path re-hashed + the stage-TE inputs.
- Smoke: the four arms, Flickr s42, stop after epoch 1, in parallel on four idle GPUs (1200 s each) → `check_te.py smoke` → SMOKE_OK.json.
- Cells: 36 = 4 arms × 3 datasets × 3 seeds. Twelve queues = (arm, seed), each COCO (7200 s) → NUS (7200 s) → Flickr (3600 s), kill-after
  60. Six GPU lanes: lane g runs queue g, then queue g + 6; a lane stops at its first failure (its later cells are "not started").
  Measured stage-TF queue wall time 8,862–9,177 s (out/cells/timings.tsv) → about 5.1 h for two queues per lane; outer timeout 39,600 s. Then `check_te.py cells` →
  size cap 2 GiB per run → PIN re-verify → CELLS_OK.json → layer-1 table.
- SR: manifest of 90 entries (72 arm + 18 BU0 bridge) → SR pins → SR run (static identity of every entry first; six CPU streams × 8
  threads; caps SR 1 GiB / D-a 200 MiB / overall 2 GiB; outer timeout 36,000 s) → results (evidence + §3 rule + sensitivity + curves).
- Each step starts only on rc 0 of the previous one; nothing is retried, deleted or overwritten.
- Disk: 36 runs × 778 MiB (measured in stage TF) = 28,008 MiB + SR outputs < 2 GiB. /home free floor at the cells start 51,200 MiB
  (keeps ≥ 20 GiB after the budget). 87,629 MiB were free at 23:5x on 12-11.
- Environment: `GDNA_NUM_SEMANTIC_PARTS=5`, `-u PYTHONPATH`, python `-I`; unsupervised siglip_cos, Gumbel off (args checked).

## 6. Checks before submission
- `gen_te.py --check` (40 command files = 36 cells + 4 smoke, byte-equal to the generator; token diff vs BU0 = tag + exactly one window
  end; 0 < a ≤ b < 1).
- `check_te.py` on real artifacts: the stage-TF cells (both ends moved) fail exactly on the window items; a scratch copy of a TF run with a
  TE window written into args passes the args items.
- The TE results code replayed on the stored stage-TF evidence (S and D as two neighbours) reproduces the TF_RESULTS_20261211 rule table
  exactly; a replay with four synthetic neighbours exercises the ≥ 2-admissible tie-break.
- The pair recount bridge on stored stage-TW codes as in TF; `bash -n` on every shell script.
- Package → supervision technical check → one launch under a one-time key.

## 7. Recording
- MODI entry after completion; plan row + `mirror_main_bundles_20261209.sh stageTE`; STATE.md; reply-file entry; Korean report to the user
  (intent → measure → fulfilment → guards; layers separate; "optimum" wording as in §0).
