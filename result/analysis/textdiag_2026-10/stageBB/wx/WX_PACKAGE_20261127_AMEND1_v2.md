# WX package — AMEND1 (v2; supervision audit_VB2D0_smoke_clearance_WX_v1_corrections_20261127, 78e8d221 §3)

**Preserved v1.** All v1 files are kept in `wx/v1_preserved/`: the package e.g. 5a…, `wx_diag_v1`, `wx_manifest_v1` (+ the in-place JSON 6e2cdb6b), `run_wx_v1`, `PINS_WX_v1` (360a46f4), the tests and the fake runner.

**Diffs.** `wx_diag_v1_to_v2.diff`, `wx_manifest_v1_to_v2.diff`, and `run_wx_v1_to_v2.diff` (MAN_SHA only).

**Dated correction.** The v1 package's "16:2x directive" means `directive_BB_decay0_whitening_preparation_20261127.txt` (16:05 file; owner ACK 16:07).

## X1 — gradient capture works for the frozen CTRL and the trainable VTB2

**Change.** `install_capture(m)` wraps the model's `_clip_text_live_features`.
- The view-1 call (no override) returns a diagnostic LEAF, `out.detach().requires_grad_(True)`, with the same values.
- The wrapped `_whiten_slots` captures the one call whose input IS that leaf.
- `check_capture` requires one live call, one capture, and 5 columns at offset 0 with y of the same shape.

**Why this is the same measurement.** d total / d x and d total / d y do not depend on anything upstream of x, so a frozen suffix (CTRL) and a trainable one (VTB2) are measured the same way.
- Forward values are unchanged; tested bitwise.
- The cache target and the view-2 detached override are unchanged.
- No optimizer step runs and no checkpoint changes.

**Tests.** A small fake model with the real call order (live → whiten → downstream; cache transform detached; view 2 override):
- frozen and trainable suffix: one capture, and g_x = g_yWᵀ;
- forward value unchanged by the capture;
- negative: the v1 rule "x.requires_grad" fails on the frozen suffix;
- negative: a wrong capture that also takes the cache call is rejected;
- direct `check_capture` rejections: 2 or 0 live calls, no capture, offset 1, 4 columns, wrong y shape.

## X2 — the verified files are the files actually read

**Manifest v2** (`wx_manifest.json` 601b8b98).
- `config.pt` is hashed per run. `WD.load_args` restores signs from it, so a missing or changed config now fails the static check.
- `read_set` holds the sha of every regular file of the entry's cache directory (23–24 files). This includes `visual_prefix_l10{,_aug0,_aug1}`, `visual_global*`, meta, ids, rows, `SLOT_MAP`, captions and text arrays — everything the Part B training forward and the dataset read — plus the args' caption-cache path.
- `n_opt_rows` is recorded.
- Everything is hashed from current bytes; recorded hashes inside metadata are not trusted. Every entry is checked before the first forward.

**At run time, before Part A.**
- The opt rows equal `n_opt_rows`, and `has_text` is true on every opt row. This is the whitening fit mask: `rows_used` 9,000 / 9,450 / 4,500, the intersection of has_text and opt rows.
- The effective args (cache, whitening npz, γ, eps, per-slot, transform, suffix flags, seed, val ratio) are recorded. They must name the manifest's cache and npz, or the entry fails.

**Part B rows.** `WD.build_trainset`'s opt split, mapped through `_feat_cache_rows`, must be the same population as Part A's `opt_train_rows`, with the expected count. Otherwise the entry fails. This is tested, including a wrong-membership case and a wrong-count case.

**Real static check v2.** 6/6 ok (`static_real_v2_20261127.log`). No forward was run.

## X3 — state policy and reporting

**State policy.**
- There is a fresh deep copy per batch (E-T2 policy).
- The copy's disposable buffers may change in the train-mode forward and criterion; their names are reported (`per_batch_copy_buffers_changed`).
- A digest of every parameter and buffer of the MASTER model is taken before and after Part B and must be equal, or the entry fails. `state_digest` is tested.
- There is no optimizer step, no statistics refit, and no saved-state change.

**W bounds.** `W_eigen_gain_bounds` reports min, max and max/min of (S+eps)^−γ, with the run's γ and eps. It is labelled as eigen-direction bounds, not a measured task-gradient gain. The measured gain is |g_x|/|g_y|.

**Counts.**
- Part B: rows per slot.
- Anchors: skipped rows (any zero-norm slot).
- A5: zero-norm live and cache vectors.
- A `masks` section states every mask.
- NA cases carry reasons.

**Budget.** Each entry has a 3,600 s timeout, so the worst case for 6 entries is 6 h. The estimate is 30–60 min. Output is a few small JSON files plus logs, under 10 MB. CPU only, outputs exclusive, stop at the first failure.

## Checks (v2)

- `selftest` 13/13.
- Tests 38 passed.
- Mutation 23/24 (`mutants_wx_v2_run2.json` b71e943f).
  - X16 (capture keyed on `requires_grad` instead of the leaf) is a documented equivalent in this call graph: no other `_whiten_slots` input requires grad.
  - Run 1 is kept: X01 was not applied (pattern), and X18 / X20 were missed, so direct tests were added.
- Fake runner 21/21.

## Fixed files (v2)

| file | sha256 (first 8) |
|---|---|
| `PINS_WX.txt` (202) | 22660360 |
| `wx_diag.py` | 17c2bf2f |
| `wx_manifest.py` | d48a0723 |
| `wx_manifest.json` | 601b8b98 |
| `run_wx.sh` | f79ea0d2 |
| `run_wx_mutants.py` | 784f9728 |
| `tests/test_wx.py` | d4395504 |
| `tests/fake_runner_check.sh` | 7fff3a93 |

## Request

Technical clearance for ONE run of `run_wx.sh` (tmux `wx_whiten_20261127`) as pinned. The reading limits of the v1 package §6 stand.
