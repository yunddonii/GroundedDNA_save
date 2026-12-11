"""GLOBAL-DNA evaluation (2026-11-02; decision_global_dna_stage_20261102.txt section 5). CPU. CURRENT (parent) and the GLOBAL-DNA candidate on the
same validation queries -> DB = opt_train half B (out-of-fit for the new stage; the parent saw both halves in training), same global-first BIOG,
same mAP@R function (evaluation_siglip2.evaluate_retrieval, stable ties) and R. Also DB = all opt_train rows (includes the fit half A; reference only).
  eval_gd.py --parent PARENT_EPOCH_DIR --cand CAND_EPOCH_DIR --ids_json RCP_OUT.json --out OUT.json
Controls: CURRENT half-B mAP@R / U / pair == the existing RC-P output (rcp.py, same split) and CURRENT DB_all mAP@R == that output's value."""
import argparse, json, os, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch                                   # noqa: E402
import global_dna as GD                                     # noqa: E402  (worktree modules asserted there)
from evaluation_siglip2 import evaluate_retrieval, resolve_map_at_r   # noqa: E402
from dna_utils.bio_constraints import is_valid_batch        # noqa: E402
EX = GD.EX


def stats(codes):
    keys = [r.tobytes() for r in np.ascontiguousarray(codes)]
    n = np.array(list(Counter(keys).values()), dtype=np.int64); N = len(keys)
    return {"N": N, "U_over_N": len(n) / N, "pair_collision": float((n * (n - 1)).sum()) / (N * (N - 1)),
            "singleton_fraction": float(n[n == 1].sum()) / N, "largest_bucket": int(n.max())}


def sub(ext, rows):
    n = len(ext["base_indices"])
    return {k: (v[rows] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in ext.items()}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--parent", required=True); ap.add_argument("--cand", required=True)
    ap.add_argument("--ids_json", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    torch.set_grad_enabled(False)
    args, mp, _, _, miss = GD.build(a.parent, "cpu"); _, mc, ckc, _, missc = GD.build(a.cand, "cpu")
    nonbb = [k for k in miss.missing_keys if "backbone." not in k]
    nonbb_c = [k for k in missc.missing_keys if "backbone." not in k]
    assert not nonbb and not nonbb_c, (nonbb, nonbb_c)                 # only the frozen CLIP backbone is absent from the slim checkpoints
    trainset, opt, A, B, val_idx, rowsA, rowsB, ids = GD.dataset_and_split(args, a.ids_json)
    mk = lambda idx: torch.utils.data.DataLoader(torch.utils.data.Subset(trainset, [int(i) for i in idx]), batch_size=args.batch_size, shuffle=False, num_workers=0)
    dm = str(getattr(args, "dna_distance_mode", "base")); R = resolve_map_at_r(args.dataset)
    ev = lambda q, db: float(evaluate_retrieval(q, db, distance_mode=dm, precision_at_k_list=(1,), map_at_r=R)["mAP_at_R"])
    res, codes = {}, {}
    for lab, m in (("CURRENT", mp), ("GD", mc)):
        q = EX.encode_split(m, mk(val_idx.tolist()), "cpu", split_name=f"gd-{lab}-q"); db = EX.encode_split(m, mk(opt), "cpu", split_name=f"gd-{lab}-db")
        raw_q, raw_db = q["base_indices"].copy(), db["base_indices"].copy()
        q["base_indices"] = GD.batch_global_first(raw_q.astype(np.int8)).astype(np.int64)
        db["base_indices"] = GD.batch_global_first(raw_db.astype(np.int8)).astype(np.int64)
        codes[lab] = {"raw_db": raw_db, "biog_db": db["base_indices"], "cbi_db": db["codebook_indices"], "biog_q": q["base_indices"]}
        dbB = sub(db, B)
        r = {"mAP_DB_half_B": ev(q, dbB), "mAP_DB_all": ev(q, db)}
        for sp, rows in (("half_B", B), ("all", np.arange(len(opt)))):
            r[sp] = {"K": stats(db["codebook_indices"][rows]), "RAW": stats(raw_db[rows]), "BIOG": stats(db["base_indices"][rows]),
                     "BIOG_valid_fraction": float(is_valid_batch(db["base_indices"][rows].astype(np.int8)).mean()),
                     "BIOG_length": int(db["base_indices"].shape[1])}
        res[lab] = r
    C, G = codes["CURRENT"], codes["GD"]
    for sp, rows in (("half_B", B), ("all", np.arange(len(opt)))):
        res.setdefault("change", {})[sp] = {
            "local_raw_changed_rows": float((C["raw_db"][rows][:, 3:] != G["raw_db"][rows][:, 3:]).any(1).mean()),
            "local_codeword_changed_rows": float((C["cbi_db"][rows][:, 1:] != G["cbi_db"][rows][:, 1:]).any(1).mean()),
            "global_codeword_changed_rows": float((C["cbi_db"][rows][:, 0] != G["cbi_db"][rows][:, 0]).mean()),
            "global_raw_codon_changed_rows": float((C["raw_db"][rows][:, :3] != G["raw_db"][rows][:, :3]).any(1).mean()),
            "local_biog_changed_rows": float((C["biog_db"][rows][:, 3:] != G["biog_db"][rows][:, 3:]).any(1).mean()),
            "local_biog_codons_changed_per_slot": [float((C["biog_db"][rows][:, 3 * m:3 * m + 3] != G["biog_db"][rows][:, 3 * m:3 * m + 3]).any(1).mean()) for m in range(1, 5)]}
    res["change"]["query_local_biog_changed_rows"] = float((C["biog_q"][:, 3:] != G["biog_q"][:, 3:]).any(1).mean())
    rcp = json.load(open(a.ids_json))["retrieval_BIOG"]["CURRENT"]
    res["control"] = {"CURRENT_half_B_mAP_equals_rcp": res["CURRENT"]["mAP_DB_half_B"] == rcp["mAP_DB_half_B"],
                      "CURRENT_half_B_U_equals_rcp": res["CURRENT"]["half_B"]["BIOG"]["U_over_N"] == rcp["half_B_U_over_N"],
                      "CURRENT_half_B_pair_equals_rcp": res["CURRENT"]["half_B"]["BIOG"]["pair_collision"] == rcp["half_B_pair_collision"],
                      "CURRENT_DB_all_mAP_equals_rcp": res["CURRENT"]["mAP_DB_all"] == rcp["mAP_DB_all"],
                      "rcp_values": {k: rcp[k] for k in ("mAP_DB_half_B", "half_B_U_over_N", "half_B_pair_collision", "mAP_DB_all")}}
    res.update({"parent": a.parent, "cand": a.cand, "cand_checkpoint": ckc, "ids": ids, "map_at_r": {"configured_R": R, "DB_half_B": int(len(B)),
                "DB_all": int(len(opt))}, "distance_mode": dm, "n_queries": int(len(val_idx))})
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print("[eval_gd]", json.dumps(res["control"]), json.dumps({k: res[k]["mAP_DB_half_B"] for k in ("CURRENT", "GD")}),
          json.dumps({k: res[k]["half_B"]["BIOG"] for k in ("CURRENT", "GD")}), json.dumps(res["change"]["half_B"]), flush=True)


if __name__ == "__main__":
    main()
