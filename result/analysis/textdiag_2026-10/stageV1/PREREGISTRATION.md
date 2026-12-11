# T2-V1 (clean, aug1), seed-42 screen — written before any V1 run (2026-11-05 14:02 KST)

Authority: decision_d1_completed_v1_conditional_20261105.txt (091a0257). Execution holds until /home free >= 4120 MiB (4100 reserve + 20 expected writes). This file grants nothing by itself.

**Change.** CURRENT + one input change: the first training forward reads the clean cache (`cached_visual_tokens_raw`, `cached_visual_global`) instead of aug0, applied in memory by `v1_entry.py`. The second forward stays aug1. Reader, codebook, loss forms and weights, sampler, batch, EMA forward count, horizon and eval path are unchanged. Changed with it, and not separable here: the first-forward router and plan, the text losses that read it, half of the EMA writes, agreement with the deployment input.

**Order and budget (one pass, no repeat, no rescue).**
1. Preflight: pins, no earlier status or run dir, monitor alive, GPUs idle, /home >= 4120 MiB, /data >= 5000 MiB, start no later than 2026-11-06 12:30 KST.
2. Same GPU, sequential: V1 Flickr two-epoch smoke (epochs 0, 1), then control two-epoch smoke with the unchanged `storage_entry.py`. Both also take `--eval_every 1`, because the default 5 never evaluates in two epochs (`train_siglip2.py:2187`). Both run under `smoke_probe.py`.
3. COCO T10W15 N44, NUS N9, Flickr N9, seed 42; the CURRENT command with only --tag changed. At most 3 cells.
4. 12 scorer calls + NUS and COCO CURRENT decoder at PYTHONHASHSEED 0 = at most 14. Flickr's CURRENT hash-0 decoder is reused from `stageV6/fixed_sgp_lr05/out/hs0/B0`.
5. Summary, then records.

**Smoke gate.** Existing path, args, finite and compact checks on both runs, plus the actual model inputs on the first train batch: V1 forward 1 tokens and global equal the batch's clean tensors; control forward 1 equals aug0; both forward 2 equal aug1; clean differs from aug0 in at least one row; same first-batch input fingerprints in both runs (no row IDs exist, so this is fingerprint consistency only); exactly 2 train forwards per batch and 280 in total; the probe leaves the RNG states unchanged; the EMA forward counter advances once per forward. Log-row differences are not used as evidence of the swap.

**Screen (existing; no added gate).** Final BIOG, each dataset vs CURRENT seed 42: mAP >= -.008, U/N >= -.05, S4 >= 0, own and near rel >= -5 % each axis, codon AP (hash 0) >= -.005 each axis, validity 1.0, length 15. Advance additionally needs U/N >= +.010 and pair down. All absolute values, differences, bucket and pair figures are reported. Identity, finiteness or completeness failures are INCOMPLETE, not performance FAIL.

**Reading.** One seed is a screen, not adoption; any pass stays provisional. A miss means this input setting missed the guards and does not reject the augmentation hypothesis; aug1 positives and the EMA path may still matter. A pass does not isolate a cause. No result starts a new seed, V2, V3, FNE, combination or grid.

**Stop.** Smoke or control failure, non-finite values, path or pin mismatch, monitor pause, or cell timeout: report the exact failure and do not widen anything. No cleanup; nothing is deleted. Terminal and official test stay closed; this is not an APPROVAL_FILE.

**Limits.** Full cells carry no probe; their link to the smoke is the pinned entry and commands. Today's replay is transform-level only. Smoke control vs CURRENT is compared on epoch-0 train columns as information only.
