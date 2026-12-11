# Native-DNA run — Amendment 2 (prospective; written before the recovery launch and before any recovery result)

Decision: supervision groundeddna-31 (2026-12-03), within the existing 4-method x 3-dataset user order; a bounded operational amendment, not a
general retry permission.

- Original attempt (preserved, reported): cell bee2018:MSCOCO in /home/yschoi/gdna_native_runs/full/lane5 ended rc=124 at 02:04:54 KST, exactly
  its 40-minute NATIVE_CELL_TIMEOUT; training logged epochs 0..60 (last scheduled validation e059), no traceback / OOM; lane_selection record has
  selection_json, selection_audit and best_epoch null; the fixed 65-epoch selection grid was not completed. Not scored; not a performance result.
- Recovery (once, from scratch): old root /home/yschoi/gdna_native_runs/full/lane5 -> new root
  /home/yschoi/gdna_native_runs/recovery/bee2018_mscoco_once_20261203, cell bee2018:MSCOCO only. The only change is the timeout:
  NATIVE_CELL_TIMEOUT 40m -> 70m, outer timeout 100m. Unchanged: seed 42, all 65 epochs, the 5-epoch evaluation grid and earliest-maximum E*,
  caches, model / loss / optimizer, EXEC_MANIFEST ebe7e12a. No resume from a partial checkpoint, no horizon change, no setting search, no other
  cell rerun. A further failure stops the recovery and is reported; it does not authorise another attempt. This does not address the preserved
  S1 historical-reproduction failure (Amendment 1).
- Scoring: a fixed exact mapping exception (old lane5 record with rc 124 and null selection -> exactly one replacement in the new root passing
  every existing check) is pinned with a new scoring manifest before recovery results are used; report 12 unique cells, 13 attempts, one
  preserved timeout.
