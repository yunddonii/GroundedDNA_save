# Stage TF package (round 1): fine adjustment of the confidence-adaptive top-p window, ±.05 around the 12-11 proposal
Written 2026-12-11 18:08:28 KST. Nothing has run: no cell, no extraction, no scoring. Requesting ONE release of the chain below.

## User order (2026-12-11 ~17:3x KST, verbatim)
"그러면 다시 지금 (a)에서 제안한 window를 기준으로 미세 조정을 통해 최적값을 찾아볼 수 있겠다. 진행해줘."

## Intent, measure, direction
- Intent: per dataset, is a window one .05 step sparser (S) or denser (D) than the proposed window better at the contribution pattern?
  Direction not fixed; both tested. "Optimum" = best tested window on a 1-D .05 line; no adoption, no paper table.
- Measure: the verified 12-11 rule R1-R5 (AMEND1 wording), now prospective; admissible = R1-R5 at P AND L; pre-fixed choice
  (none -> proposed window retained; one -> winner; both -> larger worst-own-axis mean Δ own AP at P, then L, then sparser).
- Prereg: stageTF/PREREGISTRATION_TF.md sha256 0e366641f080 (17:47, before any command file).

## Arms (BU0 command + tag + window only; gen_tf.py --check: 20 files, token diff = tag + window, tau_max < 1)
| ds | BU0 | BU0TFS | BU0TFD |
|---|---|---|---|
| COCO | (.60,.95) | (.55,.90) | (.65,.99) |
| NUS | (.40,.80) | (.35,.75) | (.45,.85) |
| Flickr | (.60,.95) | (.55,.90) | (.65,.99) |
(.99 not 1.00: the mask applies only if 0 < tau_min <= tau_max < 1, semantic_router.py:538.) Seeds 42/43/44; P = e044/e009/e009, L = e059.

## Tools (sha256 prefix) and what each was checked against
- gen_tf.py dc44e0c1, check_tf.py 84f515d2, table_tf.py 5893eb07, run_tf.sh c25f0e8e, chain_tf.sh 4284040f, make_pins_tf.sh d274afb7
  (diffs vs the stage-TW tools kept). precheck_check_tf: 6/6 (real TW run fails exactly the window / mechanism items; scratch copy with
  the TF window passes). precheck_table_tf: replay on TW, 48 items, 0 mismatches.
- sr/tf_sr_manifest.py 17fa7844 (54 entries; BU0 = stored_code_gate vs stage-TW BU0 codes). precheck: 18 real BU0 entries build; TW run
  offered as TF arm refused on the window 6/6; passes with the TW window 6/6.
- sr/tf_sr_check.py 852732016 (TW checker + window / full_range entry items + new "contract" command for the v2.2 sidecar). precheck 9/9:
  real BU0 entries pass; shifted window / missing full_range refused; the one real v2.2 entry output passes; wrong dataset / pinned entry
  hash / swapped input / wrong baseline / compat mode each fail exactly their items.
- sr/tf_pairs.py 63338d0b (own-axis E1 / U1 / precision under contract v2.2, in the sandbox; gated against the scorer's own pair block).
  Bridge on stored TW codes: COCO 48 + NUS 24 recounts = TW exact (counts exact, values 1e-12) and = the v2.1 scorer blocks; Flickr 36 =
  Q2 recount and Q2 v2.2 blocks; CLI on the real v2.2 entry output = Q2; swapped codes -> rc 1, no pair block.
- v2.2 compat through run_sandboxed.sh + sr_score_v22.py --compat on stored BU0 Flickr e009 s42: compat block = TW compat block, sidecar
  contract check 15/15.
- sr/run_tf_sr.sh b45e292f (TW runner; v2.2 scorer in the sandbox for compat + scoring, contract check per output, one scoring per
  (ds, ep, seed) with 3 codes and --baseline BU0_s<seed>, tf_pairs, D-a; caps SR 1 GiB / D-a 200 MiB / overall 2 GiB; sandbox probe in
  preflight). sr/make_tf_sr_pins.py faaac14e (sources = PINS_TWSR re-hashed, any change refused, + v2.2 files and tools).
- sr/tf_results.py 67080323. precheck: rule replay on the stored TW evidence = window_rule_check_20261211 exactly (3 ds, P/L, 4 variants);
  choice logic 7 synthetic cases; WHOLE PATH on Flickr (6 real v2.2 scorings of stored TW codes in the sandbox -> contract -> tf_pairs ->
  evidence()) = stored TW Flickr evidence exactly and the same rule records; BU0 cross-check 0 mismatches; absent ds -> NOT ESTABLISHED.
- bash -n on every shell script: ok.

## Pins
- PINS_TW re-verified rc 0 at 18:07:16 (tree unchanged since stage TW). PINS_TF.txt 5bba9a8f4d68 (878 paths = 740 PINS_TW + 138 TF inputs,
  SR v2.2 files, stage-TW codes and reference JSONs). PINS_TFSR is built in the chain after the cells (needs the new checkpoints).

## Requested release (one attempt, no retry)
`GDNA_TMUX_STATE_DIR=<TD>/stageTF/tmux <TD>/stageT2CT/tmux_local_run.sh tf_chain_<date> bash <TD>/stageTF/chain_tf.sh "Ga Gb" "G0 .. G5"`
smoke (2 GPUs) -> 18 cells (6 GPUs; queue COCO 7200 s -> NUS 7200 s -> Flickr 3600 s) -> manifest -> PINS_TFSR -> SR run (CPU) -> tf_results.
GPUs from nvidia-smi at launch (all 6 idle at 17:54). Expected walltime: cells about 2.5 h, SR about 1 h (TW: 30 min for 36 entries).

## Blocker: disk (not resolved; no launch until it is)
/home free 33,654 MiB now; run_tf.sh cells floor 37,500 MiB (18 runs x ~0.78 GB = 14 GB, keeps >= 20 GB after the budget). A prune of the
best-mid-eval copies of 153 finished runs (306 files, 10.01 GB, list + sha256 ledger in stageTF/disk/) was refused by the permission check
and was NOT done; I am asking the user. The chain will not be launched while the floor would fail (it would stop at step 2 and spend the
attempt).

## Not in scope
Round 2, any other window, layer-2 probe, near records, official / sealed test, adoption, source edits.
