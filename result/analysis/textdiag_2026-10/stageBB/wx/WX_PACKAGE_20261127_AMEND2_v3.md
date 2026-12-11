# WX package — AMEND2 (v3; supervision fa18c088 §3: W2a, W2b, W3 only)

Nothing has run on a model. The owner checks that ran were:
- the all-entry static check: hashing, plus a `torch.load` of each `config.pt` pickle dict;
- the derived config summary.

There was no forward and no model build.

**Files and diffs.**
- The v2 fixed files are preserved in `v2_preserved/` (each `*_v2.*`; hashes equal the reviewed values, e.g. wx_diag `17c2bf2f`, manifest `601b8b98`, PIN `22660360`).
- Diffs against v2: `wx_diag_v2_to_v3.diff` (`09140114`), `wx_manifest_v2_to_v3.diff` (`20def8c9`), `run_wx_v2_to_v3.diff` (`3d4802ab`; MAN_SHA only), `test_wx_v2_to_v3.diff` (`645fd719`), `run_wx_mutants_v2_to_v3.diff` (`effa5806`).

## W2a — config.pt is actually read, and the restored args are tied to it

**Why it matters, measured.** All six entries hold `codebook_freeze_after_epoch = -1` in config.pt. Their args.txt shows `1`, because the dash padding swallows the minus sign. The loader restores the sign only through `args_txt_sign.negative_values`, and that function swallows any `torch.load` failure. So with an unreadable config the loader would have silently used `1`. A test reproduces this with the real parser.

**`config_link(entry, ns)`**, where `ns` = the loader's own `WD.load_args(run_dir)`, taken before any CTRL override. It checks, in order:
1. The bytes equal the manifest sha.
2. `torch.load` succeeds, with **no swallowed exception**. Any failure is reported as `config.pt unreadable: <type>: <message>`.
3. The result is a non-empty dict with str keys.
4. config keys = the args.txt keys + only the 4 training-end keys (`_best_mid_epoch`, `_best_mid_mAP`, `_best_mid_metric`, `_val_protocol`).
5. Every args.txt value = `str(config value)` without the padding.
6. The loader's keys = the args.txt keys.
7. Every loader value equals the config value, compared by kind:
   - numbers by value, including the sign;
   - bools and None by identity;
   - everything else by `str`.

   The one exception is the documented loader override `device → cpu`.

**Summary recorded in each result.** The config sha, the key counts, the negative values restored, the overrides, and the sha of the restored args.

**Where it runs.**
- `config_preflight(man)` runs it for **every entry inside `static`** (the runner's preflight, before any forward). Any problem refuses the run.
- `real` runs it again for its entry before the model is built.
- `run_entry` records the summary.
- A loader exception refuses the entry.

**Real all-entry owner check v3** (`static_real_v3_20261127.log` `e4a8909a`): `[wx-static]` 6/6 ok and `[wx-config]` 6/6 ok, rc 0, 27 s.

**Derived summary** (`config_summary_v3_20261127.json` `2862b841`):

| entry | config sha | keys (config / args) | negative restored | training-end keys | restored args sha |
|---|---|---|---|---|---|
| CTRL_coco | d307a151 | 455 / 451 | codebook_freeze_after_epoch −1 | the 4 | 828e358e |
| CTRL_nus | 783d4a33 | 455 / 451 | same | the 4 | af57f766 |
| CTRL_flickr | 10f5c243 | 455 / 451 | same | the 4 | b8f726c5 |
| VTB2_coco | 5b1423bd | 458 / 454 | same | the 4 | 9d1ca31d |
| VTB2_nus | caf0d7b4 | 458 / 454 | same | the 4 | 5f1cda28 |
| VTB2_flickr | 3a411521 | 458 / 454 | same | the 4 | 09f53cc7 |

No problems. The only loader override is `device: cpu`.

## W2b — the train list is bound, including its order

**Manifest v3** (`wx_manifest.json` `532b0648`). Each entry gains `train_list` = `dataset_dir/<dataset>/<setting>/train.txt`, the file `WD.build_trainset → load_dataset` reads line by line, plus its sha. The same path is added to `read_set`.

| dataset | train list sha |
|---|---|
| COCO | 23654f54 |
| NUS | 91bbb6c8 |
| Flickr | 16320e1b |

Every v2 field and every v2 read-set entry is unchanged. A comparison script confirmed this entry by entry.

**static** refuses a changed train list, a reordered one (the same lines in a different order give a different sha), a missing field, or a list that is not in the read set.

**real**, before Part A: `train_list_check` refuses effective args whose `dataset_dir / dataset / setting` name a different list, or whose list bytes differ.

**Part B** records `selected_rows`: the sha of the 512 dataset rows in batch order, and of their cache rows. A test shows the digest changes when the order changes. Test and database lists are not read or added.

## W3 — state digest scope and wording

**`state_digest`** now covers `named_parameters` and `named_buffers` (persistent and non-persistent), with dtype and shape.
- `text_whiten_mu` and `text_whiten_W` are registered with `persistent=False` (model_siglip2.py 2697–2705), so the v2 `state_dict` digest did not see them.
- Tests: a non-persistent buffer change is detected by v3 and missed by the preserved v2 function. A parameter change and a dtype-only change (the same zero bytes) are also detected.

**Wording in the result.**
- `master_digest_scope` = every named parameter and buffer of the master model, before and after Part B.
- `per_batch_copy_buffers_changed` lists only the per-batch **model copy's** own buffers. The per-batch criterion (a fresh `DNACodonHashLoss`, discarded after the batch) is not covered.
- The computation itself is unchanged.

## Checks

- **Tests:** 69 passed (38 v2 + 31 new). The new ones cover:
  - W2a: pass with sign restore; unreadable; not a dict ×4; missing or changed; extra key; missing key; printed value; loader value; 5 mismatch kinds; loader keys; all-entry preflight plus loader failure;
  - W2b: 4 static cases; `train_list_check`; row digest order; the real-manifest wiring;
  - W3: 2 digest tests;
  - `main` gates: static and real refuse a bad config before `run_entry`, and accept a good one.
- **Static failure cases** now assert each case's own message.
- **Mutation:**
  - Run 2 (`mutants_wx_v3_run2.json` `8b7bce61`): 43/44.
  - Run 1 is kept (`mutants_wx_v3_run1_X23_missed.json`). It missed X23, because the new train-list check also fired on an empty read set; the per-case message assertions fixed this.
  - The one miss in run 2 is X16, the documented equivalent from v2.
  - Y01–Y20 (the W2a, W2b, W3 conditions and the main gates) were all detected.
- **Fake runner:** 21/21 (`tests/fake_runner_v3_20261127.log`).

## Fixed files (v3)

| file | sha256 (first 8) |
|---|---|
| `PINS_WX.txt` (202) | 9935897b |
| `wx_diag.py` | d2ff2210 |
| `wx_manifest.py` | 261c2d77 |
| `wx_manifest.json` | 532b0648 |
| `run_wx.sh` | 56f9a683 |
| `run_wx_mutants.py` | 84670f1c |
| `tests/test_wx.py` | ae71bc43 |
| `tests/fake_runner_check.sh` | 7fff3a93 (unchanged) |

Everything else in v2 is kept unchanged: the CTRL gate, CPU only, the 3600 s per-entry timeout, the fresh-copy policy, no overwrite and no retry, no optimizer, refit or checkpoint write, and the reading limits. The measured quantity stays dL/dx and dL/dy at the whitening; it is not an upstream suffix parameter gradient.

## Request

Technical clearance for ONE run of `run_wx.sh` (tmux `wx_whiten_20261127`) as pinned.
