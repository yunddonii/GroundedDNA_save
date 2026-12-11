# PDS smoke gate repair (2026-11-07)

Written after the four smokes and before any full cell. No full-cell result exists at this time. PREREGISTRATION.md is unchanged; this file adds to it.

## What failed
The chain stopped at the smoke gate (rc 1, tmux pds_cells, 14:33:29 KST); no full cell started. One check failed on STPD and SBPD: "soft branches ran on every batch". Every other check passed on all four smokes, including the plan-gradient check on all four (flag on, plan and tokens keep gradient, pooled local tokens read no plan gradient).
Counts: SVPD 140 caption-centring calls for 140 visual calls, as expected. STPD 156, expected 140. SBPD 296, expected 280. Both are 16 above.

## Cause: my expectation was wrong
The text-DNA branch also runs in the validation-loss pass that the trainer makes every epoch: log.csv has a val_loss_text_hash_ntxent_add value on every row. Flickr has 500 validation rows, so ceil(500 / 64) = 8 batches, times 2 epochs = 16. The visual path does not run there (140 calls exactly). So the smoke behaved as the source says, and the gate's count was too strict. The verdict now expects n x (paths) + 16 when the text path is soft, and check_pds.py refuses a count off by one.
The smokes are not rerun: their commands are byte-identical (digests compared), and the repair changes only the verdict on the same records. The 140 training calls on the text path are inferred from 156 = 140 + 16 and 296 = 280 + 16; the probe did not count training and validation calls separately.

## What this exposed: validation captions reach the training target, very weakly
Stated here because it was not in the pre-registration. `_centred_axis_text` updates its EMA mean on every call, so in STPD and SBPD each validation-loss batch moves the centre used by the next training targets (weight .01 per batch). This is existing source behaviour on the soft text path. SVPD does not have it. CURRENT and PPD do not use this mean.
- Share of EMA updates from validation batches: about 10 % (COCO 16 of 156 per epoch, NUS 17 of 164, Flickr 8 of 78).
- Largest effect, CPU scratch on captions: one full validation pass moves the EMA by .149 / .157 / .077 towards the validation mean. Compared with the opt-row mean, softmax(cos / .1) on opt batches of 64 changes by total variation at most .0005 per row (COCO .0001 / .0000 / .0000 / .0003; NUS .0001 / .0005 / .0001 / .0004; Flickr .0000 / .0004 / .0000 / .0002). Scratch script: ema_val_check.py in the session scratchpad.
Only a mean of validation captions enters, no label and no per-row value. I treat this as negligible and do not edit the source for it; it stays disclosed with any STPD or SBPD result.

## Run mechanics changed by the repair
The first chain's status file (runs/pds_cells.status) exists and the first monitor exited on it. Nothing is moved or deleted. The full cells run under a new session: runner tmux pds_full, status runs/pds_full.status, monitor tmux monitor_pdsf watching that status. run_pds.sh all still refuses without out/smoke_ok.json and rechecks pins, GPUs and the disk floor. Preflight is not repeated: it passed at 14:28:12 and its one-time checks (no earlier run dir, no earlier status) no longer apply after the smokes.
