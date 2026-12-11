# Stage V7 U2 — semantic supplement S1 / S2 / S3 (amendment; fixed before any U2 v2 reading exists)

Written 2026-11-13 while the v2 gates run (tmux v7u2v2_all, started 21:31:32 KST); no U2 v2 smoke-end, cell or scorer output has been read.
Requested by the supervision (audit_u2_live_20261113 §4, audit_u2_gate_followup_20261113 §4) and within the user's v2 authorization
(authorization_u2_v2_20261113.json). PREREGISTRATION_U2.md and PREREGISTRATION_U2_V2.md are unchanged; their screen is reported as before.
This supplement answers a different question: do the arms meet the ORIGINAL r2 contribution criteria (U2_DESIGN_20261113_r2.md §6 +
R2_AMEND1 §1), which the screen replaced by proxies (empty-inclusive U1, AP + support coverage, report-only rare harm). It is reported
apart from the screen, under its own name, and never relabels a screen result.

## S1 — known-only U1 (r2: "rows with no caption or an empty element set are unknown and leave numerator and denominator")
- Scorer: `stageV7/near_supp.py` = `stageRA/codon_distance_sharing.py` unchanged except: the per-row element sets a3_v2.main builds are
  recorded, the df filter (max_df .20, the a3_v2 default; colour need 2, else 1) is re-applied with `u2_supp_lib.known_and_share`, the rebuilt
  share matrix must equal the scorer's lexical rule exactly (assert), and a stratum `known_pairs` (both rows known) is added.
- U1k(axis) = (n(d = 0) − share(d = 0)) / (pairs − share_pairs) on known pairs; count = n(d = 0) − share(d = 0). E1 / N1 are unchanged
  (sharing pairs are always known pairs). Rows: the same held-out rows as the screen's near reading.
- Positive control: every near_supp `all_pairs` block equals the pre-registered near output of the same run.

## S2 — decoder precision and confidence coverage (r2 §6 "Decoding")
- Scorer: `stageV7/dec_supp.py` runs the unchanged decoding reading (postbio BIOG → codon_word_decoding, PYTHONHASHSEED 0) and, on every
  `heldout_codon_decoding.decode_slot` call, also computes `u2_supp_lib.r2_decoder` on exactly the same units and word sets.
- Decoder (fitted on opt_train known images only = ≥ 1 vocabulary word on that axis; vocabulary = the decoding reading's distinctive
  vocabulary): per (slot, codon) the word with the highest training precision (first index on ties), its precision = confidence,
  support = known training images with the codon. Read: codon level, slot m on its own axis, held-out known images.
- Fixed values: support ≥ 5 (r2), confidence threshold θ = .5 (primary; "the codon names a word that most of its training images have");
  θ .3 and .7 reported only. Coverage = covered / known held-out images; precision = share of covered images whose decoded word is in
  their own word set.
- Positive control: dec_supp's scorer output equals the pre-registered decoding output of the same run (D and coverage, 1e-9).

## S3 — rare items are NOT ESTABLISHED, never passed
- Harm items (S1 U1k per axis; P(collision | no shared label) per dataset, opt_train DB): ratio arm / CURRENT s42 ≤ 1.10 applied only when the
  CURRENT count ≥ 50; otherwise the item is untestable. r2's image-bootstrap upper bound for counts below 50 is not implemented.
- Decoder precision: compared (arm − CURRENT ≥ −.02) only when both arms cover ≥ 50 held-out images; coverage (arm − CURRENT ≥ −.05) only
  when both arms have ≥ 50 known held-out images; otherwise untestable.

## Verdict (per arm vs CURRENT seed 42; `stageV7/summarize_u2_supp.py`)
(a) E1 up ≥ Δ_gain on ≥ 3 / 4 axes in ≥ 2 / 3 datasets; (b) N1 not down by more than Δ_gain on any axis; (c) S2 precision and coverage
as above on every axis of every dataset; (d) S1 / no-label harm as above; (e) floors (mAP@R ≥ CURRENT − .02; ≥ 32 of 64 codewords per local
slot). Δ_gain as in the screen (max(.02, CURRENT seeds 42–44 range)). State: any failed item → FAIL; else any untestable item →
NOT ESTABLISHED; else PASS. Candidate under the original criteria: PASS arms only; both → U2TP unless U2T beats U2TP on E1 (screen rule) or
U2TP's harm relative to U2T is not shown ok (FAIL or untestable) → U2T. Reported as "original-criteria verdict", next to the screen.

## Validation before use
`synth/u2_supp_synth.py` (no data): hand-computed decoder example, rebuilt share vs a literal a3_v2 replica on 20 random cases, the call
index used by dec_supp, eight in-memory verdict cases, and two mutants that must be caught — SUPP SYNTH PASS on 2026-11-13. A real-code smoke
(`run_u2_supp.sh smoke`) on stored CURRENT checkpoints must reproduce the stored readings (COCO s42 curnear; Flickr s42 hash-0 decoding)
before the full supplement runs. The full supplement (`run_u2_supp.sh full`, CPU, 30 scorer calls) runs only after the v2 chain completes,
under PINS_U2_SUPP.txt.

## Correction (2026-11-13 21:51 KST; supervision supplement audit relayed 2026-11-13 ~21:48 KST; body above kept as written)
- Name: this is an **r2-aligned semantic supplement with declared deviations**, not the original r2 criteria. Its outputs store
  original_r2_verified = false (not evaluated) apart from its PASS / FAIL / NOT ESTABLISHED, and no PASS is called a verified original-r2
  contribution PASS. Declared deviations: (1) S1's df filter (max_df .20) is the legacy a3_v2 filter estimated on the evaluated held-out rows,
  not an opt_train-fixed vocabulary as r2 §6 asks (kept for comparability with the screen; an exact opt_train-vocabulary variant would need its
  own prospective definition); (2) S2's vocabulary is the decoding reading's distinctive vocabulary (opt_train captions), and its confidence is a
  training frequency, not a calibrated probability; precision / coverage are conditional on that vocabulary and on known rows (known / total
  rows are reported), with no all-image or all-concept claim; (3) S3 replaces r2's bootstrap upper bound by "untestable → NOT ESTABLISHED";
  (4) the code's colour rule (need 2) differs from the prose "non-empty means known" and is inactive for the v6 axes.
- Preflight (fail-closed, before any supplement scorer): main chain status rc=0; valid out_v2/gates_ok.json; the nine main runs rc 0 in
  cells.txt; complete main summary (positive controls pass, no INCOMPLETE); a passed smoke record whose scorer hashes equal the current files
  (stageV7/out_supp_smoke/smoke_record.json, recorded from the finished smoke, not rerun). A main screen FAIL is not a process failure. If the main
  gates fail, the full supplement does not run.
- No vocabulary or threshold was changed.
