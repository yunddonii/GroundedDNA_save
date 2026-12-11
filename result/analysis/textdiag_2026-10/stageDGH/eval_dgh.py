"""DGH evaluation (2026-11-02; directive_dgh_20261102.txt section 6). CPU. CURRENT = the parent (patch off); DGH = the same parent with the
DGH deployment patch (dgh.install) on. Same validation queries -> DB = opt_train half B (out-of-fit for the new head; the parent saw both
halves), same mAP@R function, R and stable ties; DB = all opt_train as reference. Main readings are on the final DNA. The parent's 5-codeword
tuple is reported as a DIAGNOSTIC only (it no longer determines the DGH code), with the fraction of parent same-tuple pairs that the DGH final
DNA separates, and the fraction of CURRENT exact-DNA collisions it separates / new collisions it creates.
  eval_dgh.py --parent PARENT_EPOCH_DIR --H DGH_H.pt --ids_json RCP_OUT.json --out OUT.json"""
import argparse, json, os, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch                                   # noqa: E402
import dgh as D                                             # noqa: E402
GD = D.GD; EX = GD.EX
from evaluation_siglip2 import evaluate_retrieval, resolve_map_at_r   # noqa: E402
from dna_utils.bio_constraints import is_valid_batch        # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stageGD"))
from eval_gd import stats, sub                              # noqa: E402


def pairs_same(*keys):
    """Number of unordered pairs that agree on every key array (rows as bytes)."""
    k = [b"|".join(t) for t in zip(*[[r.tobytes() for r in np.ascontiguousarray(x)] for x in keys])]
    n = np.array(list(Counter(k).values()), dtype=np.int64)
    return int((n * (n - 1) // 2).sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--parent", required=True); ap.add_argument("--H", required=True)
    ap.add_argument("--ids_json", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    torch.set_grad_enabled(False)
    args, model, _, _, miss = GD.build(a.parent, "cpu")
    assert all("backbone." in k for k in miss.missing_keys)
    hk = D.install(a.H)
    trainset, opt, A, B, val_idx, rowsA, rowsB, ids = GD.dataset_and_split(args, a.ids_json)
    mk = lambda idx: torch.utils.data.DataLoader(torch.utils.data.Subset(trainset, [int(i) for i in idx]), batch_size=args.batch_size, shuffle=False, num_workers=0)
    dm = str(getattr(args, "dna_distance_mode", "base")); R = resolve_map_at_r(args.dataset)
    ev = lambda q, db: float(evaluate_retrieval(q, db, distance_mode=dm, precision_at_k_list=(1,), map_at_r=R)["mAP_at_R"])
    res, codes = {}, {}
    for lab, on in (("CURRENT", False), ("DGH", True)):
        D.STATE["on"] = on; c0 = D.STATE["calls"]
        q = EX.encode_split(model, mk(val_idx.tolist()), "cpu", split_name=f"dgh-{lab}-q"); db = EX.encode_split(model, mk(opt), "cpu", split_name=f"dgh-{lab}-db")
        res.setdefault("patch_calls", {})[lab] = D.STATE["calls"] - c0
        raw_q, raw_db = q["base_indices"].copy(), db["base_indices"].copy()
        bq = GD.batch_global_first(raw_q.astype(np.int8)).astype(np.int64); bdb = GD.batch_global_first(raw_db.astype(np.int8)).astype(np.int64)
        if on:                                                # the DGH output is already final: BIOG must be the identity
            res["DGH_biog_reapply_identity"] = bool((bq == raw_q).all() and (bdb == raw_db).all())
        q["base_indices"] = bq; db["base_indices"] = bdb
        codes[lab] = {"biog_db": bdb, "cbi_db": db["codebook_indices"], "biog_q": bq}
        r = {"mAP_DB_half_B": ev(q, sub(db, B)), "mAP_DB_all": ev(q, db)}
        for sp, rows in (("half_B", B), ("all", np.arange(len(opt)))):
            r[sp] = {"K_parent_diagnostic": stats(db["codebook_indices"][rows]), "BIOG": stats(bdb[rows]),
                     "BIOG_valid_fraction": float(is_valid_batch(bdb[rows].astype(np.int8)).mean()), "BIOG_length": int(bdb.shape[1])}
        res[lab] = r
    C, G = codes["CURRENT"], codes["DGH"]
    res["local_equal_parent_final"] = {"db": bool((C["biog_db"][:, 3:] == G["biog_db"][:, 3:]).all()), "q": bool((C["biog_q"][:, 3:] == G["biog_q"][:, 3:]).all())}
    res["parent_codebook_indices_identical"] = bool((C["cbi_db"] == G["cbi_db"]).all())
    for sp, rows in (("half_B", B), ("all", np.arange(len(opt)))):
        k, c, g = C["cbi_db"][rows], C["biog_db"][rows], G["biog_db"][rows]
        tup = pairs_same(k); tup_kept = pairs_same(k, g); col = pairs_same(c); col_kept = pairs_same(c, g); new = pairs_same(g) - pairs_same(c, g)
        res.setdefault("split", {})[sp] = {
            "global_changed_rows": float((c[:, :3] != g[:, :3]).any(1).mean()),
            "parent_same_tuple_pairs": tup, "parent_same_tuple_pairs_separated_frac": (1 - tup_kept / tup) if tup else None,
            "current_collision_pairs": col, "current_collision_pairs_separated_frac": (1 - col_kept / col) if col else None,
            "dgh_collision_pairs": pairs_same(g), "new_collision_pairs_not_in_current": new}
    rcp = json.load(open(a.ids_json))["retrieval_BIOG"]["CURRENT"]
    res["control"] = {"CURRENT_half_B_mAP_equals_rcp": res["CURRENT"]["mAP_DB_half_B"] == rcp["mAP_DB_half_B"],
                      "CURRENT_half_B_U_equals_rcp": res["CURRENT"]["half_B"]["BIOG"]["U_over_N"] == rcp["half_B_U_over_N"],
                      "CURRENT_half_B_pair_equals_rcp": res["CURRENT"]["half_B"]["BIOG"]["pair_collision"] == rcp["half_B_pair_collision"],
                      "CURRENT_DB_all_mAP_equals_rcp": res["CURRENT"]["mAP_DB_all"] == rcp["mAP_DB_all"],
                      "patch_off_for_CURRENT": res["patch_calls"]["CURRENT"] == 0, "patch_on_for_DGH": res["patch_calls"]["DGH"] > 0,
                      "DGH_local_equals_parent_final": all(res["local_equal_parent_final"].values()), "DGH_biog_identity": res["DGH_biog_reapply_identity"]}
    res.update({"parent": a.parent, "H": a.H, "ids": ids, "map_at_r": {"configured_R": R, "DB_half_B": int(len(B)), "DB_all": int(len(opt))},
                "distance_mode": dm, "n_queries": int(len(val_idx)), "dgh_state": {k: v for k, v in D.STATE.items() if k != "H"}})
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print("[eval_dgh]", json.dumps(res["control"]), json.dumps({k: res[k]["mAP_DB_half_B"] for k in ("CURRENT", "DGH")}),
          json.dumps({k: res[k]["half_B"]["BIOG"] for k in ("CURRENT", "DGH")}), json.dumps(res["split"]["half_B"]), flush=True)


if __name__ == "__main__":
    main()
