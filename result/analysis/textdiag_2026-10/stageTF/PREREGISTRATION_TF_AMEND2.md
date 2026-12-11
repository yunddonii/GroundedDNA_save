# Stage TF — pre-registration AMEND2 (2026-12-11 19:58 KST; AFTER the two smoke epochs were seen, BEFORE any of the 18 cells)

Amends the implementation check of `PREREGISTRATION_TF.md` §2.1 (sha256 0e366641f080…, unchanged and kept) and of `check_tf.py`. It changes
nothing else. `PREREGISTRATION_TF_AMEND1.md` (cc634b2961e8…) stands as written.

**Timing:** this amendment is written after the smoke result was seen. It is an after-smoke correction of one implementation check. It is
not a pre-registered rule.

Authority: supervision review `TF_smoke_recovery_conditional_review_20261211.json` (d9d1c27c…), audit
`audit_TF_smoke_recovery_20261211.txt` (10b9019d…). Key `TF_preserved_smoke_recheck_and_steps2_6_once_20261211`. Scope:
- one recheck of the two preserved smokes, with no new smoke training;
- chain steps 2–6 once;
- no retry, no round 2, no official or sealed data, no adoption.

## B1. The original attempt stays FAILED
- Chain `tf_chain_20261211` stopped at step 1 (smoke check) with chain rc 31 at 19:46:13 KST. The smoke check is
  `out/smoke/smoke_check.json` (7d3010f4…, pass false). The key TF_chain_round1_once_after_reporting_pins_and_disk_20261211 is spent.
- Both smoke trainings returned rc 0 (59 / 60 s). No cell ran. `out/smoke/SMOKE_OK.json` was never written.
- All of these stay as they are and are not relabelled: `out/smoke/`, both smoke run dirs, chain_tf.sh (4284040f), the pre-AMEND2
  checker / runner / PIN builder (kept in `v1_preserved/`), and the original PIN copy `out/smoke/PINS_at_start.txt` (2ab7e622).

## B2. Facts from the smoke (log.csv of the preserved run dirs)

| arm | window (min / max) | train k e0 / e1 | val k e0 / e1 |
|---|---|---|---|
| BU0TFS | .55 / .90 | 3.886 / 3.805 | 3.986 / 3.975 |
| BU0TFD | .65 / .99 | 3.982 / 3.979 | **4.000 / 4.000** |

- The only failed item: BU0TFD "val_routing_mean_effective_k finite, >= 1 and < 4 in every row (mask active)". BU0TFS passed every item.
- The inherited gate "val k < 4" was copied from stage TW (`stageTW/check_tw.py`, which even capped k ≤ 3). The TW windows were
  .4 / .8 for COCO / Flickr and .3 / .7 for NUS (`stageTW/gen_tw.py`). A uniform row has tau .7 and .6 under those windows, so it keeps
  3 slots.
- Block 4e (`models/semantic_router.py`, `routing_adaptive_topp_full_range False`) works as follows:
  - tau = min + (1 − q_max)(max − min).
  - The slots are sorted by q. Each slot is kept while the cumulative mass before it (prev_cum) is still below tau. The first slot is
    always kept.
- On a uniform 4-slot row (q_max .25), tau is .905 under window D and .8125 under window S. In both cases the 4th slot's prev_cum is
  .75, which is below tau, so the row keeps all 4 slots.
- So with the mask enabled and working, val k = 4 is possible early in training, when the validation plans are near uniform. The gate
  "val k < 4" therefore tested how far training had sparsified the plans, not whether the mask was active.
- I did not replay this gate against the early-epoch value for max .99 before launch. That is the defect. It is mine, not the model's.

**What this does not show:**
- That val k = 4 is acceptable does **not** mean the sparsity or interpretability goal is met.
- In the D smoke, sparsification was not observed at val (k = 4.000 at both epochs).
- The direction readings of §2.1 (S: k down / one-slot share up; D: k up / one-slot share down) are unchanged and are read at the
  endpoints as pre-registered.

## B3. The amended implementation check (smoke and cells, one shared `check_log`)
- **Changed:** val_routing_mean_effective_k must be finite and within [1, 4] **inclusive** in every row (was: < 4).
- **Report only:** strict val k < 4 per row, and the list of rows with val k = 4 (`info.val_routing_mean_effective_k_report`).
- **Kept:**
  - train_routing_mean_effective_k finite, ≥ 1 and < 4 in every row. This is now labelled an empirical campaign gate, not a property of
    every enabled mask.
  - Epoch-0 train k finite, within [1, 4] and different from BU0's.
  - Every args / identity / header / row / finite / checkpoint-sidecar item.
- check_tf.py 84f515d2 → 20b4e79a (`check_tf_amend2_vs_pre.diff`).
- The cells checker uses the same `check_log`, so the 18 cells are judged by the same predicate.

## B4. Unchanged
The following are all unchanged:
- R1–R5;
- the admissibility condition and the main choice (§3 and AMEND1);
- axes, population, seeds, P / L endpoints;
- the 20 commands, gen_tf.py and the model source;
- timeouts, stop-on-failure and the 2 GiB per-run cap.

`smoke_recheck_v2.sh` checks the declared original-PIN differences: only check_tf.py, run_tf.sh and make_pins_tf.sh may differ.

## B5. Re-admission path (control files only)
1. `precheck/precheck_amend2.py` (+ `.out`). CPU only, no full suite, no training. It runs:
   - the production block-4e source, executed on fixed rows;
   - a real router forward on uniform rows;
   - scalar checker cases on scratch copies;
   - a replay of the preserved smokes with the v2 checker (expect PASS) and the v1 checker (expect the original FAIL);
   - a read-only replay of the fixed inputs that SR step 4 re-hashes.
2. `make_pins_tf.sh` v3 adds AMEND2, the new scripts and the diffs. The previous PIN is kept as `PINS_TF_v5_2ab7e622.txt`.
   `out/` stays excluded, so the gate record is not inside the PIN.
3. `smoke_recheck_v2.sh` runs once and writes `out/smoke_recheck_v2/SMOKE_OK_v2.json`. That record binds:
   - the old and new PIN;
   - the checker and the recheck JSON;
   - the original FAIL JSON;
   - the original cells / timings / logs;
   - the run-dir args and log.csv;
   - the size caps.
4. `run_tf.sh` (c25f0e8e → 673ada8d, `run_tf_amend2_vs_pre.diff`) admits cells only with that identity-checked record. A failure exits 8.
5. `chain_tf_cont.sh` (`chain_tf_cont_vs_chain_tf.diff`) runs steps 2–6 once. It uses the same commands, timeouts and rc codes as
   chain_tf.sh. It writes a one-shot key marker and checks that every downstream output is absent before step 2.
6. Before the launch, STATE and the supervision reply record the exact sources, PIN, check results, gate sha, command, free disk
   (≥ 37,500 MiB) and the 6 idle GPUs.
