# Stage V7 U2 — seed-42 screen of rigid text-anchored local codebooks (pre-registration)

Written 2026-11-13 before any U2 training number exists. Authority: the user's message "1. U2 구현 2. 실제 실행" (2026-11-13). Design:
U2_DESIGN_20261113_r2.md + R2_AMEND1_20261113.md (supervision closure f33d1db4). Not an adoption run; one seed; no official split.

## 1. Arms (each = the frozen CURRENT seed-42 command + flags only; `gen_u2.py` checks every other token is identical)
| arm | flags added to CURRENT |
|---|---|
| U2T | `--u2_local_codebook_npz stageV7/u2_E/<ds>.npz` (local banks 1–4 = E_m Q_m^T, Q orthonormal, s = 1, b = 0; bank 0 EMA) |
| U2TP | U2T + `--text_code_kl_target caption_centroid` (τ = CURRENT's text_code_kl_tau_t .07, not tuned) |
Datasets / recipes: COCO T10W15 N44 (e044), NUS base N9 (e009), Flickr base N9 (e009); seed 42; route /data/yschoi/gdna_fixedh_route/u2.
E files (u2_E/*.npz, sha in u2_E/*.json): opt_train captions only, K 64 per local axis, centred, unit rows (build_u2_E.py).
Comparator: CURRENT seeds 42 / 43 / 44, RE-SCORED in this run with the same scorers and scorer versions (seed 42 = the paired comparator; 43 / 44
only for the seed range). Positive control (before any U2 reading is interpreted): the re-scored CURRENT must reproduce the stored values —
(i) decoding D matrix and coverage of all 9 CURRENT runs equal to the stored hash-0 files (stageV1/out/hs0/CURRENT, stagePCR/out/hs0/CURRENT,
stageV6/fixed_sgp_lr05/out/hs0/B0) to 1e-9; (ii) COCO near tables of seeds 42–44 equal to stageRA/rcd/out/curnear (pair and share counts);
(iii) seed-42 values recorded in MODI (PCM entry, 2026-11-05) at their printed precision: mAP@R .6260 / .6929 / .7425, BIOG U/N .464 / .548 / .536,
pair 1.47e-3 / 1.33e-3 / 1.96e-3, P(collision | no shared label) 9.94e-5 / 1.99e-4 / 1.50e-4 (COCO / NUS / Flickr). If any fails, stop and report.

## 2. Gates before the cells (real execution)
- G1 default-off identity: the CURRENT Flickr command, unchanged except tag and stop epoch 2, through the same entry and route; every train_*
  column of log.csv epochs 0–1 equals the stored CURRENT Flickr seed-42 log.csv (string equality).
- Smoke per arm (Flickr, two epochs): rc 0; args.txt carries the arm's flags; u2_codebook.json sha256 = the npz's; log.csv two rows with every
  train_* finite; train_loss_text_code_kl > 0 in both epochs.
- Index usage (u2_usage.py, deployment forward over the first 1,000 opt_train rows): reported at initialisation; at the end of each smoke every
  local slot must use ≥ 32 of 64 codewords. If not: stop and report (the running-mean fallback is a separate reviewed change, never automatic).
- Cells start only if all of the above pass.

## 3. Readings (final global-first BIOG; validation rows; existing scorers; decoding at PYTHONHASHSEED 0)
- From stageRA/codon_distance_sharing.py (global_stratified pair rules and lexical element definitions as implemented; 1,000 held-out rows; all
  pairs), per local axis: E1 = share(d = 0) / share_pairs; N1 = (share(d = 0) + share(d = 1)) / share_pairs; U1 = (n(d = 0) − share(d = 0)) /
  (pairs − share_pairs). U1 is the "observed lexical non-overlap collision proxy": the scorer counts every pair without a shared element,
  including rows whose element set is empty; known-only filtering is not available in this scorer (deviation from r2, declared here).
- From stagePD/codon_word_decoding.py at BIOG: decoding AP = D[m, m] (codon level) per local axis, and its coverage (held-out images whose codon
  has ≥ 10 opt_train images; α 1). This replaces r2's "decoder precision with a confidence threshold": the existing scorer's fixed support
  threshold is the train-fitted gate.
- From stageRA/collision_decomp.py (BIOG): U/N, total pair collision, P(collision | no shared label) and its pair count.
- From stagePD/offline_mideval.py via postbio BIOG: mAP@R (R 5000).
- Usage: u2_usage.py on the final checkpoint.
- Reported, not gating: S4 / own lift (global_stratified output), largest bucket, mean of the four axes.

## 4. Decision rules (R2_AMEND1 section 1; fixed now)
Δ_gain(reading, axis, dataset) = max(.02, range over CURRENT seeds 42–44 of that reading), from the re-scored CURRENT outputs.
Each arm vs CURRENT seed 42:
  (a) E1 up by ≥ Δ_gain on ≥ 3 of 4 axes in ≥ 2 of 3 datasets;
  (b) N1 not down by more than Δ_gain on any axis of any dataset;
  (c) decoding AP not down by more than .02 and decoding coverage not down by more than .05 on any axis of any dataset;
  (d) harm: U1 arm / CURRENT ≤ 1.10 per axis per dataset, and P(collision | no shared label) arm / CURRENT ≤ 1.10 per dataset, each applied
      only when the CURRENT count is ≥ 50 pairs (otherwise reported only); absolute values and counts always reported;
  (e) floors: mAP@R ≥ CURRENT − .02 on each dataset; ≥ 32 of 64 codewords used on every local slot.
Contribution pass = (a)–(e) all hold. Candidate selection: one arm passes → that arm; both → U2TP (design preference, not an empirical claim),
unless U2T exceeds U2TP on E1 by ≥ Δ_gain on ≥ 3 of 4 axes in ≥ 2 of 3 datasets or U2TP fails (d) relative to U2T → U2T; neither → stop the U2
line. Added effect U2TP − U2T: reported; "the fixed target adds" only under the same E1 / tolerance conditions; never removes a passing arm.
A passing arm goes to seeds 43 / 44 only by a new user decision.

## 5. Execution limits
6 cells (COCO 14,400 s, NUS / Flickr 3,600 s timeouts), 1 G1 + 2 smokes (1,800 s), one pass, no retry; scorers: 4 per run for 6 U2 runs and
9 CURRENT runs; tmux; /home ≥ 4,100 MiB and /data ≥ 8,000 MiB at every stage; no source edit while anything runs; nothing deleted.
