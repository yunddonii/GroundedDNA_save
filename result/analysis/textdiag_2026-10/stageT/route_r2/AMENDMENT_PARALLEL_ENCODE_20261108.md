# Terminal evaluation amendment r3 — parallel execution only (2026-11-08 KST)

Status: PREPARED, NOT RUN. Revision 2 (2026-11-08, after the supervision's r3_fix_request_20261108: preflight order, score timeout, output refusal, /home reserve; see the last section). Not active until the supervision reviews it and writes the approval lines. Nothing official has been read.

Reason: the user's instruction of 2026-11-08 (forwarded verbatim in experiment_reply.txt): "R1+R2를 진행하되, 6개의 GPU를 적극적으로 활용해서 빠르고 효율적이게 test 결과를 확인할 수 있도록 해줘."

## What does not change
- Plan r1 (terminal_evaluation_plan_20261102.txt) and amendment r2 (AMENDMENT_TERMINAL_STORAGE_20261105.md), their pins, and the r2 runner `run_terminal_coco_r2.sh` (all unchanged; `pins` passes at 2026-11-08 21:0x KST).
- Inputs: the six COCO refit e044 dirs and the R2 argv, both from official_evaluation_ready_inputs_20261106.json.
- Encoder: `stageT/dense_test_codes.py --mode encode --workers 16` (batch 64 by default), same env (`env -u PYTHONPATH`, `OMP_NUM_THREADS=4`, `GDNA_NUM_SEMANTIC_PARTS=5`), same timeouts (limit-64 1800 s, full 28800 s), each now with a 120 s kill-after grace (`timeout -k 120`).
- Final code layout: `/data/yschoi/gdna_terminal_route/codes_terminal_coco/<run>__e044/extract_{query,db}.npz`, as r2 would write it.
- Scoring: the r2 runner's own `score` phase, called unchanged (score_test_codes_gf.py once on the six runs, then terminal_compare.py with ON and OFF). One read; no epoch, recipe or setting is chosen from the result.
- R2: the two terminal_compare.py commands, argv read verbatim from the inputs JSON.

## What changes (execution only)
1. **Page-cache warm.** Each encoded item reads four 34.3 / 22.4 GB memmaps from the source cache on the /data HDD (`dataloaders.py` `get`: visual tokens, both augmented views, text tokens). The 10-31 OFF encode spent 10,443 s on the COCO DB with three runs in one process, consistent with seek-bound reads (images are on the SSD). Before encoding, the runner reads those files once, sequentially, with `dd ... of=/dev/null` (about 126 GB; bytes only, nothing parsed, nothing written).
2. **One run per process, six processes, one per idle GPU**, for the limit-64 path check and then the full encode. Each process gets its own out_dir under `codes_terminal_coco_r3_parts/<arm>_s<seed>/`, so each `encode_report.json` survives (in r2 the OFF call overwrote the ON report). After all six succeed, each run's code dir is renamed (same filesystem) into `codes_terminal_coco/`. Limit-64 codes go to `codes_terminal_coco_limit64_r3/<arm>_s<seed>/`.
3. **R2 concurrently.** The two R2 comparisons (CPU only; terminal_compare.py does not import torch) run at the same time as the COCO encode.

## Guards (all before any official read)
- Approval lines in APPROVAL_FILE, written by the supervision only:
  - `approve official_access plan=<plan sha256> amendment=<r2 amendment sha256>` (the r2 line; its score phase checks it again)
  - `approve parallel_encode plan=<plan sha256> amendment=<this file's sha256>`
  - `approve r2 inputs=<official_evaluation_ready_inputs_20261106.json sha256>`
  `run_terminal_parallel_r3.sh plan` prints the exact three lines.
- Pins: the r2 set (amend21, terminal, r2) and TERMINAL_PINS_r3.txt.
- Six idle GPUs; exactly one run dir per arm and seed, and the six e044 paths equal `coco_e044_inputs` of the inputs JSON in order; no existing output (no overwrite): the three COCO code dirs, the two COCO score JSONs (`stageT/out/test_terminal_coco_gf.json`, `stageT/out/terminal_compare_coco.json`) and both R2 outputs; MemAvailable ≥ 200 GiB; ≥ 50 GiB free on /data; ≥ 4100 MiB on /home (the r2 reserve).
- Order: every phase finishes the approval check, pins and its whole preflight before its first official child. `all` finishes the COCO preflight, the R2 preflight (both outputs) and the score-output check before it forks R2. Preflight opens no official data: it uses paths, existence tests, the inputs JSON, nvidia-smi, /proc/meminfo and df.
- Every child under `timeout -k 120`; the score phase (the r2 runner's `score`, unchanged) runs under `timeout -k 120 10800`, and its two outputs are checked again just before it starts. The runner exits non-zero if any child fails. Nothing is retried or overwritten: if R2 succeeds and COCO fails, the R2 outputs stay and COCO needs a new decision. The runner never writes an approval file.

## Expected time (estimate, not measured on official data)
Warm about 10 min at HDD sequential speed. With the cache in memory, the encode should be bound by image decoding and the backbone rather than by seeks; I have not measured the warm-cache rate on COCO, so I give no figure beyond "well under the 10-31 three-hour rate". Scoring and the COCO comparison run after the encode on CPU; R2 (supervision estimate CPU ~30 min) runs during the encode.

## Gate tests (scratch copy only; the real runner was never given an approval file)
See `gate_tests_r3/` next to this file: refusals without lines, with a wrong line, with only the r2 line; and a full simulated pass in a copy whose `x` only prints, creates fake outputs in scratch, and never calls Python, dd or the scorer.

## Revision 2 (2026-11-08, supervision r3_fix_request_20261108)
1. Preflight before any official child. Revision 1 forked R2 in `all` before the COCO pins and preflight ran, so an R2 official read could start before a pin failure; standalone `r2` ran without pins and checked the second R2 output only after the first comparison had started. Now `pins` plus the preflight run first in every phase (above).
2. Score bound and output refusal. Revision 1 called the r2 `score` phase with no timeout. It now runs under `timeout -k 120 10800`. 10800 s rather than the 7200 s example: the COCO GF scorer and comparison have no measured duration (33 code sets, mAP@R at R = 5000 on CPU; the supervision's R2 estimate for two datasets is about 30 min), and a kill part-way through would spend the single read. The two COCO score outputs are refused if they exist.
3. /home reserve back to the r2 value, 4100 MiB (revision 1 had lowered it to 2 GiB without approval). /data 50 GiB and MemAvailable 200 GiB unchanged.
