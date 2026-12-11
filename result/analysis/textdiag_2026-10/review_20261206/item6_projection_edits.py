"""Item 6 supplement: how often the global-first projection (stageRA/slot_aware_projection.py, the paper's final DNA) changes each
slot's codon on the BU0 deployment codes (saved arrays stageSI/out/codes_*_P/codes_n20.npz; no forward, no labels)."""
import sys, os, numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stageRA"))
from slot_aware_projection import gf_batch_project_to_valid, GLOBAL_FIRST_POLICY
print("policy:", GLOBAL_FIRST_POLICY)
for ds in ("coco", "nus", "flickr"):
    for s in (42, 43, 44):
        z = np.load(os.path.join(TD, f"stageSI/out/codes_{ds}_s{s}_P/codes_n20.npz"))
        raw = np.concatenate([z["val_base"], z["db_base"]]).astype(np.int64)
        res = gf_batch_project_to_valid(raw.copy(), gc_min_frac=0.40, gc_max_frac=0.60, max_run=3)
        gf = np.asarray(res["projected_codes"]).astype(np.int64); assert gf.shape == raw.shape and res["n_failed"] == 0
        assert ((gf != raw).any(1) == ~np.asarray(res["was_valid"], bool)).all() and res["compliance_rate"] == 1.0
        ch = (gf != raw).reshape(len(raw), 5, 3).any(2)
        print(f"{ds} s{s} P: images edited {ch.any(1).mean():.3f}; slot codon edited per slot {np.round(ch.mean(0), 3).tolist()}; "
              f"bases changed per edited image {(gf != raw).sum(1)[ch.any(1)].mean():.2f}")
