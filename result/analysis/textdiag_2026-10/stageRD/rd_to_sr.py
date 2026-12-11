"""(2026-12-01, supervision 1f item 1) write the harness S / T final BIOG codes in the SR npz layout (rows / paths / labels copied from
the stored SR attempt-2 file of the same run family; only q_dna, g_dna, q_slot, g_slot replaced) so the canonical sr_score.py contract
(judged gallery, tie-aware AP@R, its denominators) scores them. Usage: rd_to_sr.py DS SEED"""
import os, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; ds, s = sys.argv[1], int(sys.argv[2])
h = np.load(f"{TD}/stageRD/out/{ds}_s{s}.npz"); z = np.load(f"{TD}/stageSR/out/codes_attempt2_20261125/CURRENT_{ds}_s{s}.npz")
nv = int((h["split"] == 0).sum()); assert (h["rows"][:nv] == z["q_rows"]).all() and (h["rows"][nv:] == z["g_rows"]).all()
os.makedirs(f"{TD}/stageRD/out/sr_codes", exist_ok=True)
for c in "ST":
    d = {k: z[k] for k in z.files}; b = h[f"{c}_bio"].astype(np.int8)
    d.update(q_dna=b[:nv], g_dna=b[nv:], q_slot=b[:nv].reshape(-1, 5, 3), g_slot=b[nv:].reshape(-1, 5, 3))
    p = f"{TD}/stageRD/out/sr_codes/{c}_{ds}_s{s}.npz"; assert not os.path.exists(p); np.savez(p, **d); print(p)
