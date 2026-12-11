"""Addendum BP-REPROJ (2026-10-30): re-score the 30-bit baseline matrix under the adopted global-first projection, read-only on the matrix.
For one cell (a *_dnaeval directory): raw mAP@R and old-DP mAP@R with the original scripts/apply_bio_projection.py functions (controls against
the cell's bio_projection.json), then the global-first projection (stageRA/slot_aware_projection.py r1) of DB and query, same mAP@R function.
Usage: reproject_baselines.py --cell <dnaeval dir> --out <json>     (one cell; the runner fans out)
"""
import argparse, json, os, sys, time

import numpy as np

WT = "/home/yschoi/gdna_textdiag"
sys.path.insert(0, WT); sys.path.insert(0, os.path.join(WT, "scripts")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import apply_bio_projection as ABP                                              # noqa: E402
from slot_aware_projection import gf_batch_project_to_valid, GLOBAL_FIRST_POLICY  # noqa: E402
assert ABP.__file__.startswith(WT + "/"), ABP.__file__


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    t0 = time.time(); d = a.cell.rstrip("/")
    rec = json.load(open(os.path.join(d, "bio_projection.json"))); cfg = rec["config"]; c = rec["cells"][0]
    assert len(rec["cells"]) == 1 and os.path.realpath(c["dir"]) == os.path.realpath(d), (c["dir"], d)
    lo, hi, mr = cfg["gc_min_frac"], cfg["gc_max_frac"], cfg["max_homopolymer_run"]
    db, qy = np.load(os.path.join(d, "extract_db.npz")), np.load(os.path.join(d, "extract_query.npz"))
    dbb, qb = ABP.get_base(db), ABP.get_base(qy); dl, ql = np.asarray(db["multi_hot_labels"]), np.asarray(qy["multi_hot_labels"])
    R = int(c["R"]); assert R == ABP.CUTOFF[c["dataset"]], (R, c["dataset"])
    pre = ABP.map_at_r(qb, dbb, ql, dl, R, device="cpu")
    pdb = ABP.project_batch_memoized(dbb, lo, hi, mr); pqy = ABP.project_batch_memoized(qb, lo, hi, mr)
    dp = ABP.map_at_r(pqy["projected_codes"], pdb["projected_codes"], ql, dl, R, device="cpu")
    gdb, gqy = gf_batch_project_to_valid(dbb, lo, hi, mr), gf_batch_project_to_valid(qb, lo, hi, mr)
    assert gdb["compliance_rate"] == 1.0 and gqy["compliance_rate"] == 1.0
    assert (gdb["edit_distances"] == pdb["edit_distances"]).all() and (gqy["edit_distances"] == pqy["edit_distances"]).all()
    gf = ABP.map_at_r(gqy["projected_codes"], gdb["projected_codes"], ql, dl, R, device="cpu")
    uq = lambda x: len(np.unique(x, axis=0)) / len(x)
    o = {"cell": d, "name": c["name"], "dataset": c["dataset"], "R": R,
         "raw_mAP_at_R": pre, "recorded_pre": c["map_at_R_pre"], "control_pre": abs(pre - c["map_at_R_pre"]) < 1e-12,
         "dp_mAP_at_R": dp, "recorded_post": c["map_at_R_post"], "control_post": abs(dp - c["map_at_R_post"]) < 1e-12,
         "gf_mAP_at_R": gf, "gf_minus_dp": gf - dp, "unique_db_dp": uq(pdb["projected_codes"]), "unique_db_gf": uq(gdb["projected_codes"]),
         "mean_edit_db": float(pdb["mean_edit_distance"]), "first3_edited_db_dp": float((pdb["projected_codes"][:, :3] != dbb[:, :3]).any(1).mean()),
         "first3_edited_db_gf": float((gdb["projected_codes"][:, :3] != dbb[:, :3]).any(1).mean()),
         "projection_policy_dp": ABP.PROJECTION_TIE_POLICY, "projection_policy_gf": GLOBAL_FIRST_POLICY, "seconds": time.time() - t0}
    json.dump(o, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in o.items() if not k.startswith("projection_policy")}), flush=True)
    sys.exit(0 if (o["control_pre"] and o["control_post"]) else 4)


if __name__ == "__main__":
    main()
