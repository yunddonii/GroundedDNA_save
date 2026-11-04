"""GR evaluation (2026-11-03; directive_global_residual_20261103.txt section 5). CPU. CURRENT = the parent (patch off); G / GR = the same parent
with the gr.install deployment patch on for that arm. Same validation queries -> DB = opt_train half B (out-of-fit for R and both heads; the
parent saw both halves), same mAP@R function, R and stable ties; DB = all opt_train as reference. Readings on the final 15-nt DNA; the parent's
5-codeword tuple is a diagnostic only. Per arm vs CURRENT: separated parent same-tuple / same-DNA pairs, new collision pairs; G vs GR directly.
  eval_gr.py --parent PARENT_EPOCH_DIR --H_dir DIR --ids_json RCP_OUT.json --out OUT.json [--which final|init]"""
import argparse, json, os, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch                                   # noqa: E402
import gr as GRM                                            # noqa: E402
GD = GRM.GD; EX = GD.EX
from evaluation_siglip2 import evaluate_retrieval, resolve_map_at_r   # noqa: E402
from dna_utils.bio_constraints import is_valid_batch        # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stageGD"))
from eval_gd import stats, sub                              # noqa: E402
LABS = ("CURRENT",) + GRM.ARMS


def pairs_same(*keys):
    """Number of unordered pairs that agree on every key array (rows as bytes)."""
    k = [b"|".join(t) for t in zip(*[[r.tobytes() for r in np.ascontiguousarray(x)] for x in keys])]
    n = np.array(list(Counter(k).values()), dtype=np.int64)
    return int((n * (n - 1) // 2).sum())


def sep(base, new):
    """Pairs equal under `base`: count and the fraction that `new` separates; pairs equal under `new` but not under `base`."""
    b = pairs_same(base); kept = pairs_same(base, new)
    return {"base_pairs": b, "separated_frac": (1 - kept / b) if b else None, "new_pairs": pairs_same(new) - kept}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--parent", required=True); ap.add_argument("--H_dir", required=True)
    ap.add_argument("--ids_json", required=True); ap.add_argument("--out", required=True); ap.add_argument("--which", default="final", choices=["final", "init"])
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    args, model, _, _, miss = GD.build(a.parent, "cpu")
    assert all("backbone." in k for k in miss.missing_keys)
    GRM.install(a.H_dir, a.which)
    trainset, opt, A, B, val_idx, rowsA, rowsB, ids = GD.dataset_and_split(args, a.ids_json)
    mk = lambda idx: torch.utils.data.DataLoader(torch.utils.data.Subset(trainset, [int(i) for i in idx]), batch_size=args.batch_size, shuffle=False, num_workers=0)
    dm = str(getattr(args, "dna_distance_mode", "base")); R = resolve_map_at_r(args.dataset)
    ev = lambda q, db: float(evaluate_retrieval(q, db, distance_mode=dm, precision_at_k_list=(1,), map_at_r=R)["mAP_at_R"])
    res, codes = {"patch_calls": {}}, {}
    for lab in LABS:
        GRM.STATE["arm"] = None if lab == "CURRENT" else lab; c0 = sum(GRM.STATE["calls"].values())
        q = EX.encode_split(model, mk(val_idx.tolist()), "cpu", split_name=f"gr-{lab}-q"); db = EX.encode_split(model, mk(opt), "cpu", split_name=f"gr-{lab}-db")
        res["patch_calls"][lab] = sum(GRM.STATE["calls"].values()) - c0
        raw_q, raw_db = q["base_indices"].copy(), db["base_indices"].copy()
        bq = GD.batch_global_first(raw_q.astype(np.int8)).astype(np.int64); bdb = GD.batch_global_first(raw_db.astype(np.int8)).astype(np.int64)
        if lab != "CURRENT":                                  # the arm output is already final: BIOG must be the identity
            res.setdefault("biog_reapply_identity", {})[lab] = bool((bq == raw_q).all() and (bdb == raw_db).all())
        q["base_indices"] = bq; db["base_indices"] = bdb
        codes[lab] = {"biog_db": bdb, "cbi_db": db["codebook_indices"], "biog_q": bq}
        r = {"mAP_DB_half_B": ev(q, sub(db, B)), "mAP_DB_all": ev(q, db)}
        for sp, rows in (("half_B", B), ("all", np.arange(len(opt)))):
            r[sp] = {"K_parent_diagnostic": stats(db["codebook_indices"][rows]), "BIOG": stats(bdb[rows]),
                     "BIOG_valid_fraction": float(is_valid_batch(bdb[rows].astype(np.int8)).mean()), "BIOG_length": int(bdb.shape[1])}
        res[lab] = r
    GRM.STATE["arm"] = None
    C = codes["CURRENT"]
    res["local_equal_parent_final"] = {lab: {"db": bool((C["biog_db"][:, 3:] == codes[lab]["biog_db"][:, 3:]).all()),
                                             "q": bool((C["biog_q"][:, 3:] == codes[lab]["biog_q"][:, 3:]).all())} for lab in GRM.ARMS}
    res["parent_codebook_indices_identical"] = bool(all((C["cbi_db"] == codes[lab]["cbi_db"]).all() for lab in GRM.ARMS))
    for sp, rows in (("half_B", B), ("all", np.arange(len(opt)))):
        k, c = C["cbi_db"][rows], C["biog_db"][rows]
        res.setdefault("split", {})[sp] = {lab: {"global_changed_rows": float((c[:, :3] != codes[lab]["biog_db"][rows][:, :3]).any(1).mean()),
                                                 "vs_parent_same_tuple": sep(k, codes[lab]["biog_db"][rows]),
                                                 "vs_current_same_dna": sep(c, codes[lab]["biog_db"][rows]),
                                                 "collision_pairs": pairs_same(codes[lab]["biog_db"][rows])} for lab in GRM.ARMS}
        g_, r_ = codes["G"]["biog_db"][rows], codes["GR"]["biog_db"][rows]
        res["split"][sp]["G_vs_GR"] = {"global_differs_rows": float((g_[:, :3] != r_[:, :3]).any(1).mean()),
                                       "G_collisions_separated_by_GR": sep(g_, r_), "GR_collisions_separated_by_G": sep(r_, g_)}
    rcp = json.load(open(a.ids_json))["retrieval_BIOG"]["CURRENT"]
    res["control"] = {"CURRENT_half_B_mAP_equals_rcp": res["CURRENT"]["mAP_DB_half_B"] == rcp["mAP_DB_half_B"],
                      "CURRENT_half_B_U_equals_rcp": res["CURRENT"]["half_B"]["BIOG"]["U_over_N"] == rcp["half_B_U_over_N"],
                      "CURRENT_half_B_pair_equals_rcp": res["CURRENT"]["half_B"]["BIOG"]["pair_collision"] == rcp["half_B_pair_collision"],
                      "CURRENT_DB_all_mAP_equals_rcp": res["CURRENT"]["mAP_DB_all"] == rcp["mAP_DB_all"],
                      "patch_off_for_CURRENT": res["patch_calls"]["CURRENT"] == 0,
                      **{f"patch_on_for_{lab}": res["patch_calls"][lab] > 0 for lab in GRM.ARMS},
                      **{f"{lab}_local_equals_parent_final": all(res["local_equal_parent_final"][lab].values()) for lab in GRM.ARMS},
                      **{f"{lab}_biog_identity": res["biog_reapply_identity"][lab] for lab in GRM.ARMS},
                      "patch_local_mismatch_0": GRM.STATE["local_mismatch"] == 0, "patch_biog_reapply_changed_0": GRM.STATE["biog_reapply_changed"] == 0}
    res.update({"parent": a.parent, "H_dir": a.H_dir, "which": a.which, "ids": ids, "map_at_r": {"configured_R": R, "DB_half_B": int(len(B)), "DB_all": int(len(opt))},
                "distance_mode": dm, "n_queries": int(len(val_idx)), "gr_state": {k: v for k, v in GRM.STATE.items() if k not in ("H", "R")}})
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print("[eval_gr]", json.dumps(res["control"]), json.dumps({k: res[k]["mAP_DB_half_B"] for k in LABS}),
          json.dumps({k: res[k]["half_B"]["BIOG"] for k in LABS}), json.dumps(res["split"]["half_B"], default=float), flush=True)


if __name__ == "__main__":
    main()
