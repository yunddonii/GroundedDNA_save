# VB2D0 — request for the three seed-42 cells (2026-11-27; after the recovery and G1V16)

Nothing has run for this request. The gates below were checked statically just now (read-only).

## Preconditions

1. **Recovery re-check passed** (v8bb_VB2D0_recover, rc 0, 35/35; reviewed). `smoke_ok_v2.json` (e807596c) is accepted by `--resolve-smoke-ok-v2`, which checks the exact 35-label set, the manifest, the PIN, the inputs and the failure identity. The original smoke stays FAILED.
2. **G1V16 passed** (g1v16_ok.json bd76fdd0, 18/18). The 11-25 VB2 / FZ cells are usable as comparators, with the stated scope: one Flickr 2-epoch path, not COCO / NUS or the full horizon.
3. **Scoring contract fixed before results:** `VB2D0_SCORING_PRENOTE_20261127.md` (144c1653, accepted, in PIN v3).

## The run (`run_vb2d0_v3.sh cells VB2D0 "3 4 5"`, PIN v3 49c99630)

**Cells.** `cmds/` holds the generator output; `gen_vb2d0.py --check` passes. Each command is the pinned VB2 command, with the tag changed and `--weight_decay 0.0` added.

| cell | command sha | stop epoch | GPU (the same one the 11-25 VB2 cell used) | guard (from smoke_ok_v2) | VB2 wall time (11-25) |
|---|---|---|---|---|---|
| COCO `td1_coco_V6c1fK64apG0PSLT10W15VB2D0_N44_s42` | 0dbbcd7f | 44 | 3 | 10,800 s | 53 min |
| NUS `td1_nus_V6fK64apG0PSVB2D0_N9_s42` | e74b11df | 9 | 4 | 3,600 s | 12.6 min |
| Flickr `td1_flickr_V6fK64apG0PSVB2D0_N9_s42` | 2a533378 | 9 | 5 | 3,600 s | 6.2 min |

**Order inside the runner.**
1. Three distinct real GPU indices.
2. PIN v3.
3. Disk floor (22.5 GB; 142 GB free).
4. All three GPUs free.
5. `--resolve-smoke-ok-v2` and the guards.
6. `out/VB2D0` must be absent.
7. The 3 cells run in parallel, each with a timeout of its guard + 60 s.
8. `--check-cells-v2`: args under F1; csv; the vision optimizer-group line with wd 0.0; the per-epoch lr / wd lines; finite suffix tensors that differ from pretrained, for the final and endpoint checkpoints.
9. Disk floor.
10. The 15 D-a scorers.
11. `--check-scoring`.

The runner stops at the first failure and is never retried.

**Expected cost.** About 1 h of wall time; COCO is the long cell. About 2.1 GB of run directories plus scorer outputs, under 3 GB.

**Static gate check now:** PIN v3 OK; generator check PASS; resolve v2 OK; `out/VB2D0` absent; GPUs 3 / 4 / 5 free; no VB2D0 cell run directory exists.

**After the cells.**
- Report the rc and times, the check-cells and check-scoring results, PIN v3 after the run, and the optimizer group and per-epoch wd 0.0 as actually applied.
- Then a separate scoring package: SR + D3 per the pre-note, with a manifest, PIN, static identity and the CTRL gate. It is reviewed before it runs.
- No other arm, seed or epoch follows.

## Request

Technical clearance for ONE run:

```
GDNA_TMUX_STATE_DIR=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageV8/r7_checks/tmux \
  /data/yschoi/gdna_p3exec_authority/bin/tmux_run.sh v8bb_VB2D0_cells \
  bash /home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/d0/run_vb2d0_v3.sh cells VB2D0 "3 4 5"
```
