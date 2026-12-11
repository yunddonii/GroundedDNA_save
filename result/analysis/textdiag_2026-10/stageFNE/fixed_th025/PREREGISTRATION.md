# FIXED-FNE x lambda_text_hash_ntxent .025 (Flickr25K seed 42 pilot) — pre-registration (written 2026-11-04 18:43:15 KST, before any command of this pilot)

Authority: decision_fixed_w05_completed_fne_next_20261104 section 2-4 (priority 2 of the user-ordered audit list; conditional on this preflight).
User question: keep the improvement fixed (FNE-LEO full exclusion), vary ONE different existing hyperparameter.

Held fixed:
- FNE-LEO full exclusion in the local pre-VQ visual NT-Xent only: relation stageFNE/relation/rel_flickr25k.npz (b693a2b2), max_df .20,
  positive definition, both-view symmetry, local / global treatment, mask logic.
- Code: fne_core.py 74131768, fne_entry.py 1f2c0e16, overlay/train_siglip2.py df22d611, stageCK/compact_save.py d40a2b85.
- The CURRENT Flickr N9 recipe: every other flag, cache, sampler, seed 42, horizon 60, temperatures and weight.
Varied: --lambda_text_hash_ntxent 0.05 -> 0.025 (text_hash_ntxent_mode per_codebook and text_hash_ntxent_skip_global kept).
Active path: loss_siglip2.py:2881 onward (per_codebook / skip_global at 2930 onward), coefficient at 3815.

Cells (2 new):
- B1 = BASE at .025 = the CURRENT Flickr command via fne_entry.py --fne off --relation none (flag-off path; the P4 parity of 11-03 showed
  it equals the pinned compact-save path on log.csv). Tag td1_flickr_V6fK64apG0PSTH025_N9_s42.
- A1 = FNE at .025 = the A0 FNE command. Tag td1_flickr_V6fK64apG0PSFNELEOTH025_N9_s42.
Reused: B0 = CURRENT Flickr s42 (lambda .05) readouts; A0 = FNE-LEO Flickr s42 (lambda .05) readouts.
Command checks (make_cmds_th025.py, asserted): A1 vs A0 token diff = {tag, lambda_text_hash_ntxent}; B1 vs the CURRENT parent command =
{fne_entry --fne off prefix, tag, lambda_text_hash_ntxent}; A1 vs B1 = {--fne on/off, relation, tag}. args.txt after training must show
lambda_text_hash_ntxent 0.025, text_hash_ntxent_mode per_codebook, text_hash_ntxent_skip_global True, seed 42, stop_after_epoch 9,
siglip_cos, Gumbel off, 5 slots.

Scoring: 8 calls = 2 cells x {mideval BIOG, decoding BIOG, near, collision}, default path, e009 (as run_fne.sh). Before summary: both cells
rc 0, e009 checkpoints, A1 fne_stats epochs 0..9 at 70 calls per axis, fne_entry mode / bound, finite outputs, result_dir identity.

Readings (single seed, selection-informed, no significance claim). Final global-first BIOG endpoints; per decision section 4:
- Guards, each for A1 - B1 AND for A1 - B0 (original CURRENT):
  - mAP >= -.008; U/N >= -.05; S4 >= 0
  - own lift rel >= -5 % on EACH axis; codon decoding AP >= -.005 on EACH axis
  - near P(share | d = 1) rel >= -5 % on EACH axis (action near protected; S4 or exact-codon gains cannot substitute)
  - A1 validity 1.0, length 15
- Advance eligibility: both guard sets pass AND A1 - B0 U/N >= +.010 AND pair(A1) < pair(B0) AND U/N(A1) > U/N(B1) AND pair(A1) < pair(B1).
Reported: B0, A0, B1, A1; A1 - B1, B1 - B0, A1 - B0, and the interaction (A1 - B1) - (A0 - B0) per endpoint; tuple / RAW / BIOG U/N and
colliding-pair counts.
A pass = eligibility for a next design review only, not adoption and not a three-dataset rescue. A fail stops the .025 value; no other value,
seed or dataset follows automatically.

Resources (decision section 3):
- New outputs in this directory, the bundle result/analysis/textdiag_stageFNE_th025_20261104 and the two run dirs only. No checkpoint or
  cache copy, no deletion.
- Measured: the A0 Flickr FNE run dir is 223 MB. Estimated new footprint is about 0.5 GB including scoring; free at preflight 5,867 MiB.
- Monitor (monitor_th025.sh, status th025_cells only):
  - alert at free <= 4,500 MiB or new footprint >= 1,800 MiB
  - reversible SIGSTOP of this pilot's own processes (command line containing TH025_N9_s42) at free <= 4,100 MiB or footprint >= 2,000 MiB
- No terminal preparation runs in parallel.
