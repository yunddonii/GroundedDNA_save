# Stage V7 U2 v2 — corrected-source rerun of the U2 screen (amendment to PREREGISTRATION_U2.md)

Written 2026-11-13 before any v2 run exists. PREREGISTRATION_U2.md (a80ac508…) is unchanged and still governs everything not stated here.

## Why a v2 exists
The v1 gates (2026-11-13 20:31–20:48, tmux v7u2_gates, rc 1) ran on a source with an implementation defect found by the supervision
(audit_u2_live_20261113): `enable_rigid_local` seeded Q with `torch.manual_seed`, which also re-seeded the CUDA RNG. The v1 index-usage gate
failed on both arms; the supervision (audit_u2_gate_followup_20261113) holds that these smoke-end values do not speak for the corrected
source. The v1 runs, logs, usage files and source copies are kept (`/data/yschoi/gdna_fixedh_route/u2/result`, `stageV7/out/`,
`stageV7/out/u2/snap_gates_v1/`, PINS_U2.txt). v2 is the first execution of the corrected implementation, not a retry of v1 for a better result.

Authority: the user's "1. U2 구현 2. 실제 실행" in this session (2026-11-13), and the user's "실험을 진행해줘." relayed by the supervision
(authorization_u2_v2_20261113.json, d92d0ec0…; supervision decisions.jsonl 2026-11-13T21:27:25 KST). The supervision record is a relay, not a
transcript I could open.

## What changes (source only; nothing in the design)
- model_siglip2.py: Q drawn with `torch.default_generator.manual_seed` inside the CPU fork (no accelerator seeding; Q bit-identical to v1).
- summarize_u2.py: candidate selection with relative harm (R2_AMEND1 1.2); harm states ok / FAIL / untestable; screen state per arm FAIL /
  NOT ESTABLISHED / PASS, only PASS can be a candidate (stricter than PREREGISTRATION_U2 §4 "(otherwise reported only)"); rows named per
  reading; added effect U2TP − U2T reported with the same tolerances; `U2_VERSION=v2` selects the v2 namespace.
- Namespace: route `/data/yschoi/gdna_fixedh_route/u2v2`, commands `cmds_v2/` (gen_u2.py v2: identical to v1 except route and tags),
  tags with `v2` after the arm (e.g. `td1_flickr_V6fK64apG0PSU2Tv2SMK_s42`, `td1_coco_V6c1fK64apG0PSLT10W15U2TPv2_N44_s42`),
  outputs `stageV7/out_v2/`, runner `run_u2v2.sh`, pins `PINS_U2_v2.txt`.

## What does not change
Arms, E files, hyperparameters, CURRENT commands, gate thresholds (usage ≥ 32 of 64 on every local slot at the smoke end, read from the final
smoke checkpoint over the first 1,000 opt_train rows), readings, decision rules (a)–(e), timeouts, one pass, no retry, no fallback, no threshold
relaxation, no structural change. Record correction: `--stop_after_epoch 2` trains epochs 0, 1 and 2 (three epochs; v1 G1 logged epochs 0–2);
the G1 identity compares epochs 0–1; the run length is unchanged from v1.

## Execution
`run_u2v2.sh all "<6 gpus>"` in one tmux session: gates (G1 + two Flickr smokes, usage at initialisation and at the smoke end,
`summarize_u2.py --check-gates`) on the first three GPUs; only if `out_v2/gates_ok.json` is written, the six seed-42 cells on all six GPUs,
CURRENT seeds 42–44 re-scored on CPU meanwhile, the U2 scorers, and the summary. Any gate failure stops the chain and is reported. No source
pinned in PINS_U2_v2.txt is edited while the chain runs.

## Semantic supplement
The supplementary semantic evaluation (S1 known-only U1, S2 opt_train-fitted decoder with confidence .5 and held-out precision / coverage,
S3 rare items not established) is fixed in a separate amendment before any U2 reading is interpreted and reported apart from this screen.
Not included: official / sealed test, Tier A execution, seeds 43 / 44 for U2, moving or deleting existing artifacts.
