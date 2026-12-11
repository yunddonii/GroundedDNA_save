"""(2026-12-02 user item 2, review only) Descriptive exact-tie statistics of STORED validation codes (no model, no training).
Validation queries vs opt_train gallery per dataset; ours = stored final 15-nt codes (no re-projection); baselines = E* seed-42
bits -> pack -> the same global-first projection once. Label sharing (>= 1 common label) splits exact ties into label-shared and
label-unshared; base rate = over all (query, gallery) pairs. Usage: col_ties.py OUT.json"""
import hashlib, json, os, sys
import numpy as np
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stageRA"))
from slot_aware_projection import gf_batch_project_to_valid  # noqa: E402
A2 = f"{TD}/stageSR/out/codes_attempt2_20261125"; EP = {"coco": "e044", "nus": "e009", "flickr": "e009"}
BLD = {"coco": f"{TD}/stageSR/baseline/out_s42/extract14", "nus": f"{TD}/stageSR/baseline/dna_nf/out_20261129/extract/nus",
       "flickr": f"{TD}/stageSR/baseline/dna_nf/out_20261129/extract/flickr"}
BL = ["bihalf", "cibhash", "cimon", "crovca", "greedyhash", "hhch", "mls3rduh", "oh", "sdc_paper"]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def rel(p):
    return p[p.index("images/"):] if "images/" in p else p


def pack(b):
    p = np.asarray(b).astype(np.int8).reshape(len(b), 15, 2); return (2 * p[..., 0] + p[..., 1]).astype(np.int8)


def stats(qc, gc, ql, gl):
    D = np.zeros((len(qc), len(gc)), np.int16)
    for j in range(15):
        D += qc[:, j][:, None] != gc[:, j][None, :]
    share = (ql.astype(np.int32) @ gl.T.astype(np.int32)) > 0
    lab_q = ql.any(1); Dl, Sl = D[lab_q], share[lab_q]
    d0 = (D == 0).sum(1); d10 = np.sort(D, 1)[:, 9]
    _, cnt = np.unique(gc, axis=0, return_counts=True)
    e = Dl == 0; near = (Dl >= 1) & (Dl <= 3)
    return {"share_q_ge10_at_d0": float((d0 >= 10).mean()), "share_q_any_d0": float((d0 >= 1).mean()),
            "median_d0": float(np.median(d0)), "mean_d0": float(d0.mean()), "p90_d0": float(np.percentile(d0, 90)),
            "median_d_rank10": float(np.median(d10)), "distinct_gallery_codes_rate": float(len(cnt) / len(gc)),
            "largest_gallery_code_group": int(cnt.max()),
            "exact_tie_pairs_per_query": float(e.sum() / len(Dl)),
            "P_label_shared_given_d0": float(Sl[e].mean()) if e.any() else None,
            "label_unshared_d0_pairs_per_query": float((e & ~Sl).sum() / len(Dl)),
            "P_label_shared_given_d1to3": float(Sl[near].mean()) if near.any() else None,
            "P_label_shared_base": float(Sl.mean()), "n_labelled_queries": int(lab_q.sum())}


def main(out):
    assert not os.path.exists(out); rec = {"sources": {}, "datasets": {}}
    for ds in ("coco", "nus", "flickr"):
        R = {}
        for s in (42, 43, 44):
            for nm, p in (("CURRENT", f"{A2}/CURRENT_{ds}_s{s}.npz"), ("CPD", f"{TD}/stageTCX/score/out/codes/{ds}/{EP[ds]}/BASE_{ds}_s{s}.npz"), ("OFF", f"{A2}/OFF_{ds}_s{s}.npz")):
                z = np.load(p); R[f"{nm}_s{s}"] = (z, z["q_dna"].astype(np.int8), z["g_dna"].astype(np.int8)); rec["sources"][f"{ds}/{nm}_s{s}"] = [p, sha(p)[:16]]
        c = np.load(f"{A2}/CPD_{ds}_s42.npz"); rec.setdefault("gate_cpd_s42_equal_attempt2", {})[ds] = bool((c["q_dna"] == R["CPD_s42"][1]).all() and (c["g_dna"] == R["CPD_s42"][2]).all())
        for b in BL:
            p = f"{BLD[ds]}/{b}_estar.npz"; z = np.load(p)
            rq, rg = [gf_batch_project_to_valid(pack(z[k]), progress=False) for k in ("q_bits", "g_bits")]
            assert rq["n_failed"] == 0 and rg["n_failed"] == 0
            R[f"{b}_s42"] = (z, rq["projected_codes"].astype(np.int8), rg["projected_codes"].astype(np.int8)); rec["sources"][f"{ds}/{b}"] = [p, sha(p)[:16]]
        ref = R["CURRENT_s42"][0]; qp = [rel(x) for x in ref["q_paths"]]; gp = [rel(x) for x in ref["g_paths"]]
        for nm, (z, _, _) in R.items():
            assert [rel(x) for x in z["q_paths"]] == qp and [rel(x) for x in z["g_paths"]] == gp, (ds, nm)
            assert (z["q_labels"] == ref["q_labels"]).all() and (z["g_labels"] == ref["g_labels"]).all(), (ds, nm)
        rec["datasets"][ds] = {"n_q": len(qp), "n_g": len(gp), "rows": {nm: stats(qc, gc, ref["q_labels"], ref["g_labels"]) for nm, (z, qc, gc) in R.items()}}
        print(ds, "done", flush=True)
    rec["script_sha256"] = sha(os.path.abspath(__file__)); json.dump(rec, open(out, "x"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
