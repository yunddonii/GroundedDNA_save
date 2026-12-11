# G1V16 package — AMEND1 (supervision b7320b4a §3: the reference args.txt as a manifest input)

Nothing has trained. The only owner check that ran was `g1v16.sh --gates-only` against the real files, which stops before training.

**v1 kept.** The v1 files are in `v1_preserved/`, with their hashes unchanged: manifest tool `21b878f1`, manifest `c61c3834`, PIN `1f191aaa`, PIN builder `14a88c33`, tests `515690ac`.

**The change.**
- `g1v16_manifest.py` `RUN_FILES` gains `args.txt`. This is the one comparison input that `check_g1v16.py` Part B reads and that v1 did not record. Diff: `g1v16_manifest_v1_to_v2.diff` `cb6865b4`.
- `make` now records the reference run's args.txt and refuses a reference that lacks it.
- `verify` re-hashes it. The runner's existing verify calls (before training, after the comparison, at the end) therefore cover it, so `g1v16.sh` (`64a7384f`) and `check_g1v16.py` (`0c3b1d42`) are unchanged.
- The PIN builder gains the new test file (`make_g1v16_pins_v1_to_v2.diff` `b5e7f9cf`).

**New fixed files.**
- Manifest v2 `G1V16_MANIFEST.json` `97f4a6be`: 9 reference files — log.csv, config.pt, model and criterion state, sidecar, **args.txt**, the training log, the command, and PINS_BB_VB2 — plus 8 tools and POST_APPLY.
- PIN v2 `PINS_G1V16.txt` `b8b1e1ad`, 210 entries.

**Checks.**
- `tests/test_g1v16_manifest.py` (`27e3a3a2`), 6 tests:
  - args.txt is a run file;
  - make records it and verify passes;
  - verify refuses it changed;
  - verify refuses it missing;
  - make refuses a reference without it;
  - the real manifest v2 records the reference args.txt with its current hash.
- All tests: 24 passed (18 + 6).
- Positive control on a scratch copy: with args.txt removed from `RUN_FILES`, 5 named tests fail.
- Real `--gates-only` with v2 (`gates_only_real_v2_20261127.log`): manifest OK; reference-pin 138 the same / 5 = POST_APPLY / 1 named document / 0 refused; 1 token replaced; GPU 2 free; stopped before training.
- No broad battery was re-run (as instructed). The earlier run 2 (10/10) still applies to the unchanged checker.

**Request.** Technical clearance for ONE run: `tmux_run.sh g1v16_vb2 bash …/stageBB/g1v16/g1v16.sh`, on GPU 2, about 2 GPU-minutes.
- Scope as in the package: one Flickr 2-epoch run.
- If it fails, the historical comparisons are "Not shown" and nothing is retrained automatically.
