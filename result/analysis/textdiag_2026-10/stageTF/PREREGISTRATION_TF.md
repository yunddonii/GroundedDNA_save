# TF pre-registration: fine adjustment of the confidence-adaptive top-p window around the 12-11 proposal (round 1, ±.05)
(2026-12-11 17:47 KST; written before any TF command file, cell, code extraction or score exists.)

## 0. Order, scope, intent
- User order (2026-12-11 ~17:3x KST, verbatim): "그러면 다시 지금 (a)에서 제안한 window를 기준으로 미세 조정을 통해 최적값을 찾아볼 수
  있겠다. 진행해줘."
- Base: the 12-11 proposal (stageTW/proposal_20261211, AMEND1; supervision-verified): keep the current windows COCO (.60, .95), NUS
  (.40, .80), Flickr (.60, .95). That proposal compared only two trained windows per dataset and did not find an optimum.
- **Intent (with direction).** Find, per dataset, whether a window one small step from the proposed window shows the contribution
  pattern better than the proposed window. Direction is not fixed in advance: one step sparser and one step denser are tested.
  Measure: the same contribution rule R1–R5 that the supervision verified for (a), applied prospectively here, with a pre-fixed
  choice between admissible neighbours (§3). "Optimum" here means **the best tested window on a one-dimensional line search with
  step .05**; it is not a global optimum, not an adoption and not a paper table.
- Selection uses validation labels (SR human ground truth on the validation split), as the protocol already does for N with
  validation mAP@R. This is declared in every report. No official or sealed test. CURRENT-BU0 stays the final recipe until the user
  decides. Flickr is evaluated like the other two (SR contract v2.2, user decision 12-11 (b)).

## 1. Arms, values, endpoints (round 1)
- Every arm = the BU0 command of the same dataset / seed (stageLRM, pinned) with ONLY `--tag` and the window
  `--routing_adaptive_topp_min / _max` replaced (gen_tf.py refuses any other token difference). No flag added or removed (TR full-range
  flag absent = off, entropy signal off, text_code_kl cosine).

  | dataset | BU0 = proposed (a, b) | BU0TFS sparser | BU0TFD denser | one slot iff q1 ≥ b/(1+b−a): S / BU0 / D | reachable tau (s = 1 − q1 ≤ .75): S / BU0 / D |
  |---|---|---|---|---|---|
  | MS-COCO | (.60, .95) | (.55, .90) | (.65, .99) | .667 / .704 / .739 | [.55, .8125] / [.60, .8625] / [.65, .905] |
  | NUS-WIDE | (.40, .80) | (.35, .75) | (.45, .85) | .536 / .571 / .607 | [.35, .65] / [.40, .70] / [.45, .75] |
  | Flickr25K | (.60, .95) | (.55, .90) | (.65, .99) | .667 / .704 / .739 | [.55, .8125] / [.60, .8625] / [.65, .905] |

  The step is a shift of both ends by .05. Exception, written before any run: the COCO / Flickr denser upper end is .99, not 1.00,
  because the mask is applied only when `0 < tau_min <= tau_max < 1` (models/semantic_router.py:538); at 1.00 it would switch off
  silently. The denser COCO / Flickr window is therefore also .01 narrower.
- Seeds 42 / 43 / 44. Endpoints P = COCO e044 / NUS e009 / Flickr e009 and L = e059 (standing longer-length order), two epochs of the
  same runs, never pooled; no best-epoch selection.
- Incumbent for every comparison = the stored BU0 runs of the same dataset / seed (12-04/05), paired by seed. The stage-TW window
  (one further, larger step on the sparse side) is shown only as a stored reference point of the response curve (§4); it is not
  re-run and not re-judged.

## 2. Readings
### 2.1 Layer 1 — implementation, sparsity and the retrieval guard (`table_tf.py`, from log.csv; no forward)
- Implementation check (both arms): val and train mean effective k finite and < 4 in every row (the mask is active), epoch-0 train mean
  effective k differs from BU0's.
- Sparsity, expected direction per arm (an implementation reading, not a gain): S → val mean effective k down AND val one-slot share up;
  D → val mean effective k up AND val one-slot share down; per seed met / partial / not met; train route secondary.
- Retrieval harm guard per arm vs BU0 (identical to TW): D1 mean ΔmAP@R ≥ −.008; D2 not all three ΔmAP < 0; D3 mean Δunique ≥ −.05;
  D4 mean Δdead ≤ +.05 (trainer RAW-code validation). "no harm" iff D1–D4.
- Report only: free_plan_agree, base entropy, duplicate rate, val codon_joint, train losses, EMA codeword usage.

### 2.2 Layer 3 — interpretability on validation (SR contract v2.2, all three datasets)
- Codes: final BIOG DNA through `stageRA/postbio_score.py --mode BIOG -- stageSR/sr_codes.py`, CPU, on the current tree (PINS_TW
  verified rc 0 at 17:4x today: no pinned source changed since stage TW). **Bridge:** every BU0 re-extraction must equal the stage-TW
  BU0 code array (stageTW/sr/out/codes, itself bridged to stageBI) array by array, bitwise; a failed bridge stops that (dataset,
  endpoint) stream.
- Identity per entry as in TW (checkpoint bytes = runtime sidecar = manifest = PIN; epoch; args window = the arm's window; full_range
  False). Verify gate: wrapper BIOG, cpu, n_query / n_gallery, legacy mAP@R = compat within 1e-9.
- Scoring: `stageSR/sr_score_v22.py` v2 (c53d586f) only, inside `stageSR/v22_check/run_sandboxed.sh` (official test / database files
  unreadable), one call per (dataset, endpoint, seed) with `--codes BU0TFS --codes BU0TFD --codes BU0 --baseline BU0`; each output's
  `.contract.json` sidecar checked (rc 0, dataset, v2.2 state, train admission). Compat runs use the same entry with `--compat`.
- Own-axis pair recount (`sr/tf_pairs.py`, inside the sandbox, the v2.2 train-only axes): exact own-slot E1 = P(same codon | share),
  U1 = P(same codon | judged, no shared label), precision = P(share | same codon, judged), with supports. Pre-run bridge: on the stored
  stage-TW codes it must reproduce the stage-TW exact E1 / U1 / precision (COCO / NUS, TW_SR_RESULTS) and the Q2 own-pair recount
  (Flickr) to 1e-12.
- Population = SR attempt-2: validation query vs opt_train gallery (COCO 1000 / 9000, NUS 1050 / 9450, Flickr 500 / 4500).
- Own axes (contract v2.2): COCO O → slot 1, A → slot 3, L → slot 4 (O-p sensitivity only); NUS object → slot 1, scene → slot 4;
  Flickr object → slot 1, condition → slot 2, scene → slot 4 (portrait, plant_life: report only).
- D-a (BIOG U/N, label-disjoint collision, codeword usage) per arm / seed: report only.
- Not run: the layer-2 probe (q1 → k relation) and near-share (Hamming ≤ 1) records; layer 1 carries the sparsity reading.

## 3. Decision rule (fixed now; one rule for every dataset and axis)
- For each dataset and each neighbour c ∈ {S, D}, paired by seed with BU0, at P and at L (unchanged from the verified 12-11 rule,
  AMEND1 wording):
  - R1 own − other > 0 in 3/3 seeds for every own axis under c (own-slot B-layer AP minus the mean of the other three local slots).
  - R2 no own axis with own-slot AP ▼ (paired query bootstrap 1,000, seed 0, uncorrected) in ≥ 2/3 seeds.
  - R3 no own axis where, in ≥ 2/3 seeds, exact own-slot precision falls AND U1 rises in the same seed.
  - R4 layer-1 retrieval guard "no harm" (D1–D4).
  - R5 a gain exists: some own axis with ▲ in ≥ 2/3 seeds, or with precision up AND U1 down in ≥ 2/3 seeds.
  - c is **admissible** iff R1–R5 all hold at P AND at L. Any NOT ESTABLISHED input → c not admissible (reported as such).
- Choice per dataset:
  - no admissible neighbour → **the proposed window is retained**: no ±.05 neighbour improves the contribution pattern without a
    detected harm (local optimum on the shift line at this step and n = 3). The search for that dataset ends.
  - one admissible neighbour → it is the **round-1 winner**.
  - both admissible → the one with the larger worst-own-axis mean (over seeds) Δ own-slot AP at P; if equal within 1e-4, the larger at
    L; if still equal, the sparser one (the mask's stated purpose).
- Round 2 (conditional; not part of this package): only for a dataset with a round-1 winner, ONE more .05 step in the same direction
  (COCO / Flickr denser end capped at tau_max .99), judged with the same rule against the winner as incumbent; it needs its own release
  and disk plan. Round 1 is never re-run and the rule is never changed after results.
- Sensitivity (reported, not used): the same evidence with R3 dropped, R5 dropped, both dropped, and P only.
- Known property of the rule, stated before the results: R3 and R5 read point estimates without intervals; with no true effect a
  neighbour can fail R3 by chance, and the rule keeps the incumbent by default (asymmetric, conservative). A "retained" outcome
  therefore means "no detected improvement at this step", not "the neighbours are worse".

## 4. Report (order: intent → measure + direction → fulfilment per dataset / endpoint / seed → guards)
- Per dataset: layer-1 implementation and sparsity; R1–R5 per neighbour and endpoint with the failing axes; the choice of §3; the
  sensitivity variants.
- Response curve (descriptive, no rule): per own axis, mean own-slot AP, own − other, E1 / U1 / precision and mean effective k for the
  windows TW (stored, stage TW; COCO / NUS SR v2.1 = v2.2 on these axes, Flickr Q2 = v2.2 grouping) → S → BU0 → D.
- Limits: n = 3 seeds; uncorrected intervals; pair statistics without intervals; P and L correlated; A / L axes of COCO are caption-word
  proxies; Flickr evidence is conditional on its label subsets (condition 4 labels, scene 5 labels); validation-label selection.

## 5. Execution (one chain, one attempt)
- Tree: the TR tree, PINS_TW verified rc 0; no source edit until the chain ends. `PINS_TF.txt` (make_pins_tf.sh) = every PINS_TW path
  re-hashed + the stage-TF inputs + the SR v2.2 entry files (sr_score_v22.py v2, sr_axes_v22.py, sr_contract_v22.py, run_sandboxed.sh)
  + the stage-TW BU0 / BU0TW code files used by the bridge and the reference curve.
- Disk: 18 runs × about 0.78 GB = 14 GB + SR outputs < 0.5 GB; /home free floor at the cells start 37,500 MiB (keeps ≥ 20 GB after the
  budget). 33 GB were free at 17:40; the floor needs the user's permission to prune best-mid-eval copies of finished runs (10.0 GB,
  153 runs, list + hash ledger in stageTF/disk/) — an automatic deletion was refused by the permission check and is NOT done.
- Command: `GDNA_TMUX_STATE_DIR=<TD>/stageTF/tmux <TD>/stageT2CT/tmux_local_run.sh tf_chain_<date> bash <TD>/stageTF/chain_tf.sh
  "<Ga Gb>" "<G0 .. G5>"` (GPU indices chosen from nvidia-smi at launch).
  1. smoke — `run_tf.sh smoke "Ga Gb"`: BU0TFS and BU0TFD Flickr s42 stop 1 in parallel (1200 s each) → `check_tf.py smoke` →
     SMOKE_OK.json.
  2. cells — `run_tf.sh cells "G0 .. G5"`: 18 cells, GPU queue i = one (arm, seed): COCO (7200 s) → NUS (7200 s) → Flickr (3600 s);
     kill-after 60; a queue stops at its first failure → `check_tf.py cells` → size cap 2 GiB per run → PIN re-verify → CELLS_OK.json →
     `table_tf.py` (layer 1).
  3–6. SR — `sr/tf_sr_manifest.py` (54 entries) → `sr/make_tf_sr_pins.py` → `sr/run_tf_sr.sh` (static identity of all entries before
     any extraction; 6 CPU streams × 8 threads; caps SR 1 GiB / D-a 200 MiB / overall 2 GiB) → `sr/tf_results.py` (evidence + §3 rule +
     sensitivity + response curve).
  Each step starts only on rc 0 of the previous one; nothing is retried, deleted or overwritten.
- Environment: `GDNA_NUM_SEMANTIC_PARTS=5`, `-u PYTHONPATH`, python `-I`; unsupervised siglip_cos, Gumbel off (args checked).

## 6. Checks before submission
- `gen_tf.py --check` (20 command files = 18 cells + 2 smoke, byte-equal to the generator; token diff vs BU0 = tag + window only; tau_max < 1).
- `check_tf.py` on real artifacts: the stage-TW cells fail exactly on the window items (negative); a scratch copy of a TW run with the TF
  window written into args passes the args items (positive).
- `sr/tf_pairs.py` bridge on stored stage-TW codes (inside the sandbox) = TW exact pairs and Q2 recount.
- `sr/tf_results.py` replay on the stored stage-TW evidence (TW as if it were a neighbour) reproduces the verified 12-11 rule table
  (window_rule_check_20261211.json) exactly.
- `bash -n` on every shell script.

## 7. Recording
- MODI entry after completion; plan row in mirror_plan_20261209.tsv + `mirror_main_bundles_20261209.sh stageTF`; STATE.md; reply-file
  entry; Korean report to the user (intent → measure → fulfilment → guards; layers separate; "optimum" wording as in §0).
