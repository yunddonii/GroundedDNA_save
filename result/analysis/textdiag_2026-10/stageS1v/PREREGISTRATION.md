# Stage S1v pre-registration — dense slot VALUES as well as dense routing keys (2026-10-09)

Written 2026-10-09 (KST) before any S1v cell. Branch `text-diag-2026-09`, worktree `/home/yschoi/gdna_textdiag`.
Approval: user, 2026-10-09 ("진행해보자", after the S1 result). Records: `result/analysis/textdiag_2026-10/stageS1v/` and the
main-tree bundle `/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1v_dense_values_20261009/`. Descriptive, n = 3
seeds; no significance test.

## Why
Stage S1 (dense routing keys, residual values) made the four local slot tokens more alike (COCO cos .80 → .91, NUS N9
.71 → .84 with LOWER routing overlap .24 → .20), raised slot-code NMI and cut unique codes. Reading recorded in MODI: the
pooled values are residual-stream tokens that carry image-wide content (S0: anti-grounded); once keys differ from values
the routing no longer separates value content, so every slot averages similar tokens. S1v puts keys AND values in the
dense, grounded space, restoring "the router reads what the slot pools" as in B1.

## Change (base + one delta)
- Base **S1b** (Stage S1 cells): B1 on the S1 compact cache, `--routing_key_source packed_residual`.
- Arm **S1v** = S1b with `--routing_key_source packed_dense --patch_value_source dense`: keys = values = the ClearCLIP-style
  dense half of the packed cache; the global slot keeps the CLS-based global feature (`c_global_source siglip2_global`).
- Reference: **S1d** (dense keys, residual values; Stage S1 cells).
- Code: `--patch_value_source {residual, dense}` (default residual = the S1 model bit for bit); `tests/test_patch_value_source.py`
  8 pass with the 23 S1 tests; sandboxed mutants 7/7 killed by the expected tests (the "always separate keys" variant is
  an equivalent mutant by construction and is not counted). Not committed (permission); `stageS1v/SOURCE_DIGESTS.txt`
  pins the sources at launch and is re-checked after the batch.

## Gates (before the batch)
- G1 exact B1 command (original cache) → `log.csv` byte-identical to `td1_flickr_H2_s42`.
- G2 S1b Flickr seed-42 command → `log.csv` byte-identical to `td1_flickr_S1b_N4_s42` (the base of every comparison is unchanged).
- G3 S1d Flickr seed-42 command → `log.csv` byte-identical to `td1_flickr_S1d_N4_s42`.
- Smoke: S1v Flickr seed 42, N4 (first cell of the batch).

## Cells (18)
Flickr/NUS N4 and N9 (Sinkhorn horizon N+1), COCO N39 and N44, seeds 42–44; tags `td1_<flickr|nus|coco>_S1v_N<len>_s<seed>`;
`stageL/run_queue_main.sh`, per-cell timeouts 2,400 s / 7,200 s (COCO); at most two experiments per GPU.

## Endpoints (as Stage S1)
- P-DELTA_obj: S_obj codon (COCO primary + secondary; NUS primary; Flickr reported) S1v − S1b ≥ T (COCO .18, NUS .15) on
  3/3 seeds at N and N+5.
- P-RET: mean validation mAP@R(S1v) − S1b ≥ −.008 pass; −.008 to −.03 user decision; < −.03 stop.
- P-HEALTH: dead ≤ max(.30, S1b + .05) and unique ≥ S1b − .08 on every seed.
- Mechanism (reported, the reason for the arm): deployed slot-token cosine of S1v below S1d's on 3/3 seeds per dataset and
  length, and its relation to S1b; slot NMI and unique 4-slot tuples; D7c slot-1 grounding on COCO against S1b and S1d.

## Verdicts
- Pass → adoption decision goes to the user.
- Slot tokens separate (mechanism holds) but P-DELTA_obj fails → the remaining cause is R1 (no cross-image element
  term); K1 is the user's last resort and is not opened by this result alone.
- Slot tokens do not separate → the value-level reading of S1 is wrong; reported as such.
- After scoring, the best-mid-eval checkpoint copies of these runs are deleted (user order 2026-10-09); final
  checkpoints and logs stay.
