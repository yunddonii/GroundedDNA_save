"""(2026-12-01, supervision 1f item 2) validation label-disjoint collision on the VALIDATION RETRIEVAL population: ordered pairs
(validation query q, opt_train gallery g); query and gallery IDs are disjoint (checked), so no self pair; the same pair universe for
every code of a dataset. Collision = identical final 15-nt DNA.
  total_collision         = #[equal] / #[all Q x G pairs]
  C_disjoint              = #[equal, both labelled, no shared label] / #[both labelled, no shared label]
  C_shared                = #[equal, share >= 1 label] / #[share >= 1 label]
  contamination_all       = #[equal and disjoint] / #[equal]                (denominator includes pairs with an unlabelled image)
  contamination_labelled  = #[equal and disjoint] / #[equal and both labelled]
  unlabelled_share        = #[equal, an image unlabelled] / #[equal]
Codes and baseline transform as ldc.py (ours final BIOG; baselines seed-42 E* packbio = default DP projection, a different tie
policy from our global-first BIOG). Usage: ldc_qg.py OUT.json"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ldc import OURS, BASE, METHODS, pack, key, sha  # noqa: E402
from dna_utils.bio_constraints import batch_project_to_valid  # noqa: E402


def qg(kq, kg, lq, lg):
    eq = kq[:, None] == kg[None, :]; lab_q, lab_g = lq.any(1), lg.any(1); both = lab_q[:, None] & lab_g[None, :]
    sh = (lq.astype(np.int32) @ lg.T.astype(np.int32)) > 0; shared, disj = both & sh, both & ~sh
    n = eq.size; ne = int(eq.sum()); nd = int((eq & disj).sum()); nl = int((eq & both).sum())
    return {"Q": len(kq), "G": len(kg), "pairs": n, "pairs_disjoint": int(disj.sum()), "pairs_shared": int(shared.sum()), "pairs_unlabelled": int((~both).sum()),
            "coll": ne, "coll_disjoint": nd, "coll_shared": int((eq & shared).sum()), "coll_unlabelled": ne - nl,
            "total_collision": ne / n if n else None, "C_disjoint": (nd / int(disj.sum())) if disj.sum() else None, "C_shared": (int((eq & shared).sum()) / int(shared.sum())) if shared.sum() else None,
            "contamination_all": (nd / ne) if ne else None, "contamination_labelled": (nd / nl) if nl else None,
            "unlabelled_share": ((ne - nl) / ne) if ne else None, "U_over_N_gallery": len(np.unique(kg)) / len(kg)}


out = {}
for ds in ("coco", "nus", "flickr"):
    res = {}; ref = None
    for arm, seeds in (("CURRENT", (42, 43, 44)), ("CPD", (42,)), ("OFF", (42, 43, 44))):
        for s in seeds:
            p = os.path.join(OURS, f"{arm}_{ds}_s{s}.npz"); z = np.load(p)
            if ref is None:
                ref = z; assert not (set(map(str, z["q_paths"])) & set(map(str, z["g_paths"]))), "query in gallery"
            assert (z["q_paths"] == ref["q_paths"]).all() and (z["g_paths"] == ref["g_paths"]).all()
            assert (z["q_labels"] == ref["q_labels"]).all() and (z["g_labels"] == ref["g_labels"]).all(), (p, "labels differ")
            res[f"{arm}_s{s}"] = qg(key(z["q_dna"]), key(z["g_dna"]), z["q_labels"], z["g_labels"])
    for m in METHODS:
        p = os.path.join(BASE[ds], f"{m}_estar.npz"); z = np.load(p)
        cid = lambda x: [str(t).split("/images/", 1)[1] for t in x]          # canonical ID = path relative to images/ (not the basename)
        assert cid(z["q_paths"]) == cid(ref["q_paths"]) and cid(z["g_paths"]) == cid(ref["g_paths"])
        assert (z["q_labels"] == ref["q_labels"]).all() and (z["g_labels"] == ref["g_labels"]).all(), (p, "labels differ")
        pq = batch_project_to_valid(pack(z["q_bits"]), progress=False)["projected_codes"].astype(np.int8)
        pg = batch_project_to_valid(pack(z["g_bits"]), progress=False)["projected_codes"].astype(np.int8)
        res[m] = qg(key(pq), key(pg), z["q_labels"], z["g_labels"])
    out[ds] = res; print(ds, "done", flush=True)
json.dump(out, open(sys.argv[1], "x"), indent=1)
