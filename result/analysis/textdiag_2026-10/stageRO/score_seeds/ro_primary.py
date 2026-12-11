"""RO / TSOT primary endpoint and code-based guards for ONE pair (arm vs its own base, same dataset / endpoint, seed 42). CPU, no model.
Contract: stageRO/DESIGN_RO_TSOT.md (v1 + Amendment 1), section "Endpoints". Reads the two final GF 15-nt code files (sr_codes.py layout)
and, for COCO, the Stage CS caption embeddings. Every evaluator is imported unchanged from its reviewed stage:
  population      stageSR/sr_score.check_internal / check_same_population (rows <-> paths, same rows in the same order)
  Hamming         stageSR/sr_metrics.hamming (nucleotide Hamming over the 15 positions)
  GF tie-aware    stageNUS/nus_diag.tie_only = the stageNDB ndb_score.score_codes loop: sr_metrics.tie_ap_at_r, R 5000, relevance =
  mAP@R           sr_metrics.legacy_label_relevance (>= 1 shared label), queries without a relevant gallery item excluded
  tie statistics  stageCOL/col_ties.stats (P(>= 1 shared label | d = 0), P(d10 = 0) = share_q_ge10_at_d0, distinct gallery code rate)
  caption s@10    stageCS/cs_score.s_at_k (tie-aware) and cs_score.boot_diff with cs_score's B 2000 / seed 20261202 index draw
  paired bootstrap sr_metrics.paired_bootstrap(n_boot 1000, seed 0) = the convention sr_score.py uses for its paired bootstrap
PRIMARY (per query; arm - base; met iff the 95 % upper bound < 0):
  coco         #gallery items at exact final-code Hamming d = 0 whose human-caption similarity to the query (all-mpnet-base-v2, mean of the
               pairwise caption cosines = m_q . m_g, Stage CS) is below that query's median similarity over the whole 9000 gallery; all
               1000 queries
  nus / flickr #gallery items at d = 0 that are paired-label-valid and label-disjoint: query and item both carry >= 1 label and share
               none (the D5 label-disjoint d = 0 count of stageNUS/nus_diag.py restricted to label-valid pairs); queries with >= 1 label
Gates (all must hold, else exit 1 with pass false and no metric block): both inputs are integer [n, 15] codes in 0..3 (nus_diag.int_codes);
rows <-> paths consistent and the same population in the same order (sr_score); labels in the code files = the train.txt labels of the
same rows, binary, with the dataset's column count (and for NUS the nus_diag convention check: 'sky' is the most prevalent query
concept); COCO: the caption embedding file has its recorded sha and its row order is exactly query paths + gallery paths of both inputs.
Usage: ro_primary.py --dataset DS --arm NAME=CODES.npz --base NAME=CODES.npz [--emb EMB.npz] --out OUT.json   (refuses to overwrite)"""
import sys
sys.dont_write_bytecode = True     # the runner starts this tool with -I, which ignores PYTHONDONTWRITEBYTECODE
import argparse
import hashlib
import json
import os

import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
EMB = os.path.join(TD, "stageCS", "out", "caption_emb_mpnet.npz")
EMB_SHA = "4a0f1353a3c8560d93168d00c9c4eb613b23ea64fc02f32344ce9ee7a123cacb"
N_COLS = {"coco": 80, "nus": 21, "flickr": 24}
N_POP = {"coco": (1000, 9000), "nus": (1050, 9450), "flickr": (500, 4500)}
BOOT_N, BOOT_SEED = 1000, 0            # sr_score.py: SM.paired_bootstrap(..., n_boot=1000, seed=0)
GUARD = {"gf_tie_map": 0.008, "p_shared_d0": 0.01}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mods():
    for d in ("stageSR", "stageCOL", "stageCS", "stageNUS"):
        p = os.path.join(TD, d)
        if p not in sys.path:
            sys.path.insert(0, p)
    import sr_metrics as SM
    import sr_data as D
    import sr_score as SS
    import col_ties as CT
    import cs_score as CS
    import nus_diag as ND
    return SM, D, SS, CT, CS, ND


def rel(p):
    p = str(p)
    return p[p.index("images/"):] if "images/" in p else p


def coco_low_mask(S):
    """[Q, G] bool: gallery items whose similarity to the query is strictly below the query's median over the whole gallery."""
    med = np.median(S, axis=1, keepdims=True)
    return S < med


def label_disjoint_valid(ql, gl):
    """[Q, G] bool: both sides carry >= 1 label and share none."""
    ql, gl = np.asarray(ql, dtype=np.int32), np.asarray(gl, dtype=np.int32)
    share = (ql @ gl.T) > 0
    return ql.any(1)[:, None] & gl.any(1)[None, :] & ~share


def per_query_counts(D0, inapp):
    """per query: #gallery items with d = 0 AND inappropriate; plus #d = 0 items (the denominator of the share)."""
    e = np.asarray(D0, dtype=bool)
    return (e & inapp).sum(1).astype(np.int64), e.sum(1).astype(np.int64)


def primary_met(b):
    return bool(b.get("n", 0) > 0 and b.get("hi") is not None and b["hi"] < 0)


def describe(cnt, d0):
    n = int(cnt.size)
    return {"n_query": n, "mean_count_per_query": float(cnt.mean()) if n else None, "total_count": int(cnt.sum()),
            "share_queries_with_any": float((cnt > 0).mean()) if n else None, "total_d0_pairs": int(d0.sum()),
            "share_of_d0_pairs_inappropriate": float(cnt.sum() / d0.sum()) if d0.sum() else None}


def guard_point(a, b, tol):
    if a is None or b is None:
        return {"arm": a, "base": b, "diff": None, "threshold": None, "met": "NA"}
    return {"arm": a, "base": b, "diff": a - b, "threshold": b - tol, "met": bool(a >= b - tol)}


def load_codes(ND, z, n, name, key):
    return ND.int_codes(z[key], n, f"{name}:{key}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=tuple(N_COLS))
    ap.add_argument("--arm", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--emb", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"[ro-primary] {a.out} exists; refusing", file=sys.stderr)
        return 2
    SM, D, SS, CT, CS, ND = mods()
    ds = a.dataset
    (an, apath), (bn, bpath) = a.arm.split("=", 1), a.base.split("=", 1)
    out = {"schema": "ro_primary/1", "dataset": ds, "arm": an, "base": bn,
           "inputs": {an: [os.path.abspath(apath), sha(apath)], bn: [os.path.abspath(bpath), sha(bpath)]},
           "conventions": {"bootstrap": f"sr_metrics.paired_bootstrap n_boot {BOOT_N} seed {BOOT_SEED} (sr_score.py), percentile 95 %",
                           "s10_bootstrap": "cs_score.boot_diff, B 2000, default_rng(20261202) index draw (cs_score.py)",
                           "gf_tie_map": "nus_diag.tie_only (= ndb_score.score_codes loop), R 5000",
                           "primary_rule": "met iff the 95 % upper bound of mean(arm - base) < 0"}, "pass": False}
    gates = {}
    Z = {an: dict(np.load(apath, allow_pickle=False)), bn: dict(np.load(bpath, allow_pickle=False))}
    nq, ng = N_POP[ds]
    C = {}
    for n in (an, bn):
        C[n] = (load_codes(ND, Z[n], nq, n, "q_dna"), load_codes(ND, Z[n], ng, n, "g_dna"))     # exits on a bad array
    gates["integer [n, 15] codes in 0..3 (nus_diag.int_codes)"] = True
    paths, lab = D.train_split(ds)
    root = D.DS_ROOT[ds]
    SS.check_same_population({n: {k: Z[n][k] for k in SS.POP_KEYS} for n in (an, bn)}, paths, root)    # raises on any difference
    q, g = SS.check_internal(Z[an], paths, root, an)
    gates["same population and order (sr_score.check_same_population)"] = True
    ql, gl = np.asarray(Z[an]["q_labels"]), np.asarray(Z[an]["g_labels"])
    gates["labels = train.txt labels of the same rows (both inputs)"] = all(
        np.array_equal(np.asarray(Z[n]["q_labels"]).astype(np.int8), lab[q]) and
        np.array_equal(np.asarray(Z[n]["g_labels"]).astype(np.int8), lab[g]) for n in (an, bn))
    gates["labels binary with the dataset's column count"] = bool(
        ql.shape[1] == N_COLS[ds] == gl.shape[1] and set(np.unique(ql)) <= {0, 1} and set(np.unique(gl)) <= {0, 1})
    if ds == "nus":
        prev = ql.astype(np.int64).sum(0)
        gates["nus_diag convention: 'sky' is the most prevalent query concept"] = bool(int(prev.argmax()) == D.NUS_COLUMNS.index("sky"))
    out["label_support"] = {"queries_with_label": int(ql.any(1).sum()), "queries_without_label": int((~ql.any(1)).sum()),
                            "gallery_with_label": int(gl.any(1).sum()), "gallery_without_label": int((~gl.any(1)).sum())}
    S = None
    if ds == "coco":
        emb = a.emb or EMB
        gates["caption embedding file = recorded sha"] = sha(emb) == EMB_SHA
        E = np.load(emb, allow_pickle=False)
        order = [str(x) for x in E["paths"]]
        gates["caption embedding row order = query + gallery paths of both inputs"] = all(
            order == [rel(x) for x in Z[n]["q_paths"]] + [rel(x) for x in Z[n]["g_paths"]] for n in (an, bn))
        out["emb"] = [os.path.abspath(emb), sha(emb)]
        M = E["mean_emb"].astype(np.float64)
        gates["caption embedding shape"] = M.shape[0] == nq + ng
        if all(v is True for v in gates.values()):
            S = M[:nq] @ M[nq:].T                                       # s(q, g) = m_q . m_g (cs_score.py)
    out["gates"] = gates
    if not (gates and all(v is True for v in gates.values())):
        with open(a.out, "x") as f:
            json.dump(out, f, indent=1, allow_nan=False)
        print(json.dumps({"pass": False, "failed": [k for k, v in gates.items() if v is not True]}))
        return 1
    if ds == "coco":
        inapp = coco_low_mask(S)
        qmask = np.ones(nq, dtype=bool)
        rule = "d = 0 AND caption similarity < the query's median over the gallery; all queries"
    else:
        inapp = label_disjoint_valid(ql, gl)
        qmask = ql.any(1)
        rule = "d = 0 AND both labelled AND no shared label; queries with >= 1 label"
    rows, desc, Dm = {}, {}, {}
    for n in (an, bn):
        Dm[n] = SM.hamming(*C[n])
        cnt, d0 = per_query_counts(Dm[n] == 0, inapp)
        rows[n] = cnt[qmask]
        desc[n] = describe(cnt[qmask], d0[qmask])
    bt = SM.paired_bootstrap([float(x) for x in rows[an]], [float(x) for x in rows[bn]], n_boot=BOOT_N, seed=BOOT_SEED)
    out["primary"] = {"rule": rule, "n_query_used": int(qmask.sum()), "n_query_excluded": int((~qmask).sum()),
                      "bootstrap_arm_minus_base": bt, "met": primary_met(bt), "descriptive": desc}
    relm = SM.legacy_label_relevance(ql, gl)
    gm, st = {}, {}
    for n in (an, bn):
        ap_ = ND.tie_only(C[n][0], C[n][1], relm)
        gm[n] = {"value": float(np.nanmean(ap_)), "n_query": int(np.isfinite(ap_).sum())}
        st[n] = CT.stats(C[n][0], C[n][1], ql, gl)
    guards = {"gf_tie_map": {**guard_point(gm[an]["value"], gm[bn]["value"], GUARD["gf_tie_map"]),
                             "n_query": {an: gm[an]["n_query"], bn: gm[bn]["n_query"]}, "rule": "arm >= base - .008"},
              "p_shared_d0": {**guard_point(st[an]["P_label_shared_given_d0"], st[bn]["P_label_shared_given_d0"], GUARD["p_shared_d0"]),
                              "rule": "arm >= base - .01 (NA when either side has no d = 0 pair)",
                              "support": {n: {"exact_tie_pairs_per_query": st[n]["exact_tie_pairs_per_query"],
                                              "n_labelled_queries": st[n]["n_labelled_queries"]} for n in (an, bn)}}}
    if ds == "coco":
        s10 = {n: CS.s_at_k(Dm[n], S, 10) for n in (an, bn)}
        idx = np.random.default_rng(CS.BOOT_SEED).integers(0, nq, (CS.B, nq))
        mean, (lo, hi) = CS.boot_diff(s10[an], s10[bn], idx)
        guards["s10"] = {"applicable": True, "arm": float(s10[an].mean()), "base": float(s10[bn].mean()), "diff": mean, "lo": lo, "hi": hi,
                         "met": bool(not hi < 0), "rule": "the paired 95 % interval of s@10 (arm - base) is not entirely < 0"}
    else:
        guards["s10"] = {"applicable": False, "met": "n/a", "rule": "COCO only"}
    out["guards_from_codes"] = guards
    out["descriptive"] = {n: {"P_d10_eq_0": st[n]["share_q_ge10_at_d0"], "distinct_gallery_code_rate": st[n]["distinct_gallery_codes_rate"],
                              "col_ties_stats": st[n]} for n in (an, bn)}
    out["pass"] = True
    with open(a.out, "x") as f:
        json.dump(out, f, indent=1, allow_nan=False)
    print(json.dumps({"pass": True, "dataset": ds, "arm": an, "base": bn}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
