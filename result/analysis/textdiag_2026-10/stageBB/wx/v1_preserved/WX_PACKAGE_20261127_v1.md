# WX package v1 — fixed diagnostic of the per-slot text whitening on the existing VTB2 checkpoints (2026-11-27)

**User order** (logged 16:00:39 KST, verbatim): "1과 2 진행." Item 2 of the owner's proposal is a diagnostic on existing VTB2 checkpoints, with no training. It measures:
- (a) how far the trained text blocks' output mean has moved from the fixed μ;
- (b) how similar the slot anchors become compared with the cache;
- (c) the gradient gain through W in one batch.

**Supervision.** The 11-27 16:2x directive, §3. Nothing has run on a model yet: no forward, no load beyond hashing.

## 1. What is measured, on what

**Entries** (`wx_manifest.json` 6e2cdb6b; every checkpoint sha is computed from the bytes and equals its runtime sidecar).

| entry | checkpoint | epoch | role |
|---|---|---|---|
| CTRL_coco / nus / flickr | VB2 final, with the text suffix FROZEN at its pretrained init (built as E-T2 side B, on the `_pfx10t` cache) | 44 / 9 / 9 | positive control: live = cache to fp16 level by construction (E-T1 min cos .99999964) |
| VTB2_coco / nus / flickr | VTB2 final (vision and text blocks 10–11 trained) | 44 / 9 / 9 | the diagnostic |

- There is no new checkpoint and no epoch chosen from results; the endpoints are fixed.

**Fixed statistics.** μ_m and W_m are the run's own per-slot whitening, loaded by the model from `args.text_whiten_npz`.
- They are fit on the opt_train cache rows of the frozen CLIP caption features.
- W_m = U diag((S+eps)^−γ) Uᵀ, with γ .25 and eps 1e-5.
- Local slots m = 1–4 only.
- CTRL and VTB2 read byte-identical npz files per dataset.

**Rows.** Every opt_train cache row, which is the fit population:
- COCO 9,000, NUS 9,450, Flickr 4,500; every row has text.
- The same rows, captions and slots are used for live and cache.
- Zero-norm slot vectors are counted and excluded. Any non-finite value fails the entry.

## 2. Part A (no gradient; `model.eval()`)

**Inputs, on the same rows.**
- x_c = the cached caption feature (`text_part.f16.npy`, frozen CLIP).
- x_l = the model's own `_clip_text_suffix_features` on the cached layer-10 input (`text_prefix_l10` / mask / eos), which is the training input site.

**A1, fit check.** |mean(x_c) − μ_m|∞. It should be about 0 if the population and features are the fit's. This guards against reading a sample-versus-fit difference as drift.

**A2, mean shift.**
- Raw space: |mean(x_l) − μ_m| / s_m, |mean(x_c) − μ_m| / s_m and |mean(x_l) − mean(x_c)| / s_m, where s_m is the RMS spread of x_c.
- Whitened space, y = (x − μ_m) W_m: the same quantities with y and its own spread.
- The share of the live-minus-cache mean shift that lies in the low-variance half of the fit's eigenbasis (S below its median).

**A3, per row.** cos(x_l, x_c) median and 1st percentile; |x_l| / |x_c| median.

**A4, anchors.**
- The model's caption-anchor path for local slots (`_local_raw_to_anchor_tokens`: whitening → prompts → per-slot text adapter), applied to x_l and to x_c with the same checkpoint.
- Reported: the per-slot median cos(anchor_l, anchor_c), and the mean pairwise cosine between the 4 slot anchors, live against cache.
- The pairwise cosine is also given in raw and whitened space. Each space is labelled, and cosines are never compared across spaces.

## 3. Part B (gradient only; no update, no optimizer, no running-state write)

**Rows.** 8 batches × 64 opt_train rows (permutation seed 20261127).

**Forward.** E-T2's procedure:
- a fresh deep copy per batch;
- the trainer's epoch setters;
- quantizer `update_mode = frozen_for_diag`;
- the view-1 forward with the text prefix, and the view-2 forward with the detached live override (the trainer's rule);
- the trainer's criterion.

**What is captured.** The model's `_whiten_slots` is wrapped to keep (x, y) of the call whose input requires grad, which is the live caption input.
- g_x = ∂total/∂x and g_y = ∂total/∂y, by `torch.autograd.grad`; there is no `.backward()` and no optimizer.
- Checks:
  - exactly one such call per batch, with 5 columns at offset 0;
  - g_x = g_y W_mᵀ per local slot (the VJP of y = (x − μ)W), within 1e-4 relative; otherwise the entry fails;
  - finite gradients.

**Reported per slot.**
- gain = |g_x| / |g_y| (Frobenius over the batch rows). It is NA, with the reason, when |g_y| = 0.
- The share of |g|² in the low-variance half, for g_y and for g_x.
- W's (S+eps)^−γ range, as context only.

**Scope of the gain.** g_y already contains everything downstream of the whitening (adapter, anchors and plan, codebook coefficients, losses including Wasserstein). The gain isolates only the fixed W. W's singular values alone are not used as a statement about the task gradient.

## 4. Controls

**CTRL gate** (fixed; the three CTRL entries run first, and the VTB2 entries run only if it passes). For each slot:
- cos(live, cache) p01 ≥ .999;
- |mean(live) − mean(cache)| / spread ≤ .01;
- no zero-norm vectors;
- anchor median cos ≥ .999;
- one live whitening call per batch.

**Synthetic controls** (`wx_diag.py selftest`, 13/13; plus `tests/test_wx.py` 20 passed):
- live = cache gives zero shift; W = I gives whitened shift = raw shift; a known shift is recovered; a shift along a high-variance axis gives low-variance share 0; a shift along a low-variance axis is amplified about 2.3×;
- a slot swap is detected; identical slots give pairwise cos 1;
- the VJP equals g_yWᵀ, and a 1% wrong VJP is rejected; W = I gives gain 1; a known diagonal W gives gain 3;
- a zero upstream gradient gives NA;
- μ ≠ the cache mean keeps the terms distinct;
- a static identity failure is detected for each of these: checkpoint bytes, sidecar sha, epoch, an array, an existing output.

**Mutation.** 15/15 (`mutants_wx_run2.json`). Run 1 missed X13 and X14, which exposed a test that compared with a bare `>` and could pass on a one-ulp difference; it was tightened and a μ-offset test added.

**Fake runner.** 21/21 checks:
- pins, manifest, an existing output or a static refusal → 0 entries run;
- a CTRL entry or gate failure → no VTB2 entry runs;
- a VTB2 entry failure → stop;
- pins changed during the run → rc 12.

## 5. Run

**Command.** `run_wx.sh`, in tmux `wx_whiten_20261127`, with `GDNA_TMUX_STATE_DIR` set to `…/stageV8/r7_checks/tmux`.

**Order and gates.**
1. Preflight: `PINS_WX.txt` (202 entries, 360a46f4), the manifest sha, `out/` absent, and the static identity check of all 6 entries.
2. CTRL ×3, then the CTRL gate, then VTB2 ×3.
3. Post-run pins.

**Limits.** CPU only, 8 threads, timeout 3,600 s per entry, with no retry and no overwrite.

**Estimate.** Part A takes a few minutes per entry. Part B is 8 training forwards, comparable to E-T2. About 30–60 min in total. Output is small JSON files.

**Exit codes.**

| rc | meaning |
|---|---|
| 2 | preflight |
| 3 | pins |
| 4 | output exists |
| 5 | static identity |
| 10 | entry failed |
| 11 | CTRL gate |
| 12 | post-run pins |

**Static identity, already run** (no forward): 6/6 ok.

## 6. Reading (fixed before any value)

- This is descriptive evidence of distribution shift, conditioning and directional gain only.
- It is NOT a basis for removing or refitting the whitening, NOT a causal text-unfreeze effect, and NOT a retrieval or relation claim.
- E-T2's NUS failure stands.
- Any follow-up (refit, γ, text-block lr) is a separate proposal.

## 7. Request

Technical clearance for ONE run of `run_wx.sh` as pinned. The manifest is 6e2cdb6b and the runner is bef68a43.
