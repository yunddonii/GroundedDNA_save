# Stage V7 U2 v3 (U2S) — semantic supplement S1 / S2 / S3, v3 adaptation (armwise)

Written 2026-11-14 17:17 KST, while the v3 gates run (tmux v7u2v3_all, started 17:10:17 KST): G1 has finished, both smokes are still training; no v3 smoke-end
usage, gate report, cell or scorer output exists or has been read. PREREGISTRATION_U2_SUPP.md and its correction stay the definition of
S1 / S2 / S3; nothing in them changes: same scorers (near_supp.py, dec_supp.py, u2_supp_lib.py), same vocabulary rules, support ≥ 5,
θ = .5 (.3 / .7 reported), counts below 50 → untestable → NOT ESTABLISHED, the same verdict items (a)–(e), the same four declared
deviations, original_r2_verified = false. The label stays "r2-aligned semantic supplement with declared deviations".

What is new (new files only; no pinned main-chain file is edited)
- Namespace: route /data/yschoi/gdna_fixedh_route/u2v3/result, outputs `stageV7/out_v3/<arm>/{near_supp,dec_supp}/`, tags with `v3`,
  main chain status `v7u2v3_all.status`. Runner `run_u2_suppv3.sh`, summariser `summarize_u2_suppv3.py` (it calls the unchanged functions
  of summarize_u2_supp.py for every metric and state).
- Arms: the arms admitted by the v3 usage gate (`summarize_u2v3.admitted()` on `out_v3/gates_ok.json`). A non-admitted arm is
  NOT ADMITTED: no scorer and no reader runs for it, it is never PASS, never a candidate, never a zero gain. With one admitted arm the
  candidate can only be that arm with a PASS; the comparison between the arms is not evaluated.
- Preflight (fail-closed, before any supplement scorer): main chain status rc=0; a valid armwise gate file; G1, both smokes and the
  three cells of every admitted arm rc 0 in cells.txt, and no cell of a non-admitted arm; a complete v3 main summary whose admitted list
  equals the gate's (positive controls pass, no INCOMPLETE); a passed supplement smoke record whose scorer and model-file hashes equal
  the current files. A main screen FAIL is not a process failure. If the common gate fails or no arm is admitted, the supplement does
  not run.
- INCOMPLETE (no reading interpreted): a missing reading or a failed positive control of an admitted arm; supplement or main reading
  outputs that exist for a non-admitted arm; no valid gate file.
- Smoke: the v2 smoke record no longer applies (it pins the v2 model file). The same smoke was rerun under the v3 source on stored
  CURRENT checkpoints (COCO s42 near, Flickr s42 hash-0 decoding): both stored readings reproduced; record
  `out_supp_smoke_v3/smoke_record.json`.

Validation before use (no model, data or real output in the tests): `synth/u2_suppv3_test.py` — summary cases A–J through the real
`summarize_u2_suppv3.main()` and 20 preflight / full cases through the real runner on fixture directories, all pass; 11 / 11 mutated copies
(5 summariser, 6 runner) are detected. Pins `PINS_U2_SUPP_v3.txt`. The supplement runs once, after the main chain ends with rc 0, by
`run_u2_suppv3.sh full`; its results are submitted for review before any contribution interpretation.
