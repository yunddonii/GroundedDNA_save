"""MAQ scoring (PREREGISTRATION_MAQ.md sections 3-5). CPU, no model. Reads the maq_extract npz, the attempt-2 SR codes npz (gallery +
population) and the attempt-2 SR score json (K = 1 regression), builds the rule candidates and their matched random controls, projects
every executed raw sequence with BIOG (batch_global_first, de-duplicated, parallel), and scores the B layer (expanded slot-codon hits,
pooled counts, query-row bootstrap) and the A layer (min-Hamming AP@R).
Usage: maq_score.py --dataset coco|nus|flickr --maq X.npz --sr_codes CPD_<ds>_s42.npz --sr_score <ds>_all_vs_CURRENT_s42.json
                    --out OUT.json [--workers 8]          exit 0 ok, 1 a gate failed (nothing but the gate record is written)
"""
import argparse
import hashlib
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
SR = os.path.join(TD, "stageSR")
RA = os.path.join(TD, "stageRA")
RULES = ("k1", "k2", "k3", "a105", "a110", "a120")
RULEID = {"k2": 1, "k3": 2, "a105": 3, "a110": 4, "a120": 5}
ALPHA = {"a105": 1.05, "a110": 1.1, "a120": 1.2}
ALPHA_MAX = 3
DSID = {"coco": 1, "nus": 2, "flickr": 3}
DRAWS = 3
SLOT_AXES = {"coco": {1: "O", 3: "A", 4: "L"}, "nus": {1: "object", 4: "scene"}, "flickr": {1: "object", 4: "scene"}}
A_AXES = {"coco": ["O", "A", "L"], "nus": ["object", "scene"], "flickr": ["object", "scene"]}
PRIMARY = {"dataset": "coco", "rule": "k2", "slot": 1, "axis": "O", "stats": ("E", "precision")}
N_BOOT, BOOT_SEED = 1000, 0
SHIFT = np.array([2 * (14 - i) for i in range(15)], dtype=np.int64)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pack(seqs):
    return (np.asarray(seqs, dtype=np.int64) << SHIFT).sum(-1)


def unpack(codes):
    c = np.asarray(codes, dtype=np.int64)
    return ((c[..., None] >> SHIFT) & 3).astype(np.int8)


def slot_codon(codes, m):
    return (np.asarray(codes, dtype=np.int64) >> (2 * (12 - 3 * m))) & 63


def nearest_sets(dist_q, rule):
    """dist_q [4, K] squared L2 (+inf inactive) -> 4 arrays of codeword indices, nearest first (ties by index)."""
    out = []
    for j in range(dist_q.shape[0]):
        d = dist_q[j].astype(np.float64)
        order = np.argsort(d, kind="stable")
        order = order[np.isfinite(d[order])]
        if rule == "k1":
            sel = order[:1]
        elif rule in ("k2", "k3"):
            sel = order[:int(rule[1])]
        else:
            thr = (ALPHA[rule] ** 2) * d[order[0]]
            sel = np.asarray([k for k in order if d[k] <= thr][:ALPHA_MAX], dtype=np.int64)
        out.append(np.asarray(sel, dtype=np.int64))
    return out


def random_sets(near, dist_q, ds, rule, draw, q_row):
    out = []
    for j in range(len(near)):
        n, orig = len(near[j]), int(near[j][0])
        act = np.where(np.isfinite(dist_q[j]))[0]
        pool = act[act != orig]
        rng = np.random.default_rng([DSID[ds], RULEID[rule], int(draw), int(q_row), int(j)])
        pick = rng.choice(pool, size=n - 1, replace=False) if n > 1 else np.empty(0, dtype=np.int64)
        out.append(np.concatenate([[orig], pick]).astype(np.int64))
    return out


def raw_candidates(table_q, global_raw_q, sets):
    """Executed raw 15-nt sequences (packed, unique) of the Cartesian product; plus the codeword-tuple count."""
    combos = np.array(list(itertools.product(*sets)), dtype=np.int64)          # [n, 4]
    loc = np.stack([table_q[j, combos[:, j]] for j in range(4)], axis=1)       # [n, 4, 3]
    if (loc < 0).any():
        raise RuntimeError("an inactive codeword reached a candidate")
    raw = np.concatenate([np.broadcast_to(global_raw_q, (len(combos), 3)), loc.reshape(len(combos), 12)], axis=1)
    return np.unique(pack(raw)), len(combos)


def _proj(chunk):
    sys.path.insert(0, "/home/yschoi/gdna_textdiag")
    sys.path.insert(0, RA)
    from slot_aware_projection import batch_global_first
    return pack(batch_global_first(unpack(chunk)))


def project_all(packed, workers):
    u = np.unique(packed)
    chunks = np.array_split(u, max(1, min(len(u), workers * 8)))
    if workers <= 1:
        res = [_proj(c) for c in chunks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_proj, chunks))
    return u, np.concatenate(res)


def stats_from(c):
    """c: dict of summed counts tp, hu, sh, un, j -> pooled stats (None on zero denominators)."""
    E = c["tp"] / c["sh"] if c["sh"] > 0 else None
    U = c["hu"] / c["un"] if c["un"] > 0 else None
    h = c["tp"] + c["hu"]
    P = c["tp"] / h if h > 0 else None
    base = c["sh"] / c["j"] if c["j"] > 0 else None
    L = (P / base) if (P is not None and base not in (None, 0.0)) else None
    return {"E": E, "U": U, "precision": P, "lift": L}


def main():
    ap = argparse.ArgumentParser()
    for k in ("--dataset", "--maq", "--sr_codes", "--sr_score", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    assert a.dataset in DSID and not os.path.exists(a.out)
    sys.path.insert(0, SR)
    import sr_axes as AX
    import sr_data as D
    import sr_metrics as SM
    import sr_score as SS
    mq, sr = dict(np.load(a.maq)), dict(np.load(a.sr_codes))
    side = json.load(open(os.path.splitext(a.maq)[0] + ".json"))
    ref = json.load(open(a.sr_score))["models"]["CPD_s42"]
    gates = {"maq sidecar gates all True": all(side["gates"].values()),
             "maq built from this SR codes file": side["sr_codes_sha256"] == sha(a.sr_codes),
             "same query rows": np.array_equal(mq["q_rows"], sr["q_rows"]),
             "final codes = SR q_dna": np.array_equal(mq["final15"], sr["q_dna"].astype(np.int8))}
    axes = AX.build_axes(a.dataset)
    q, g = SS.check_internal(sr, axes["_paths"], D.DS_ROOT[a.dataset])
    Nq, Ng = len(q), len(g)
    masks = {n: AX.share_judged(axes[n], q, g) for n in set(SLOT_AXES[a.dataset].values()) | set(A_AXES[a.dataset])}
    g_packed = pack(sr["g_dna"].astype(np.int64))
    dist, table, graw, qrows = mq["dist"], mq["table"].astype(np.int64), mq["raw15"][:, :3].astype(np.int64), mq["q_rows"]
    variants = [("k1", "near", None)] + [(r, v, d) for r in RULES[1:] for v, d in [("near", None)] + [("rand", k) for k in range(DRAWS)]]
    raw_sets, counts = {}, {}
    for (r, v, d) in variants:
        rs, cw = [], []
        for i in range(Nq):
            near = nearest_sets(dist[i], r)
            sets = near if v == "near" else random_sets(near, dist[i], a.dataset, r, d, qrows[i])
            u, n = raw_candidates(table[i], graw[i], sets)
            rs.append(u)
            cw.append(n)
        raw_sets[(r, v, d)] = rs
        counts[(r, v, d)] = {"codeword_tuples": cw}
    allraw = np.concatenate([x for rs in raw_sets.values() for x in rs])
    u, pu = project_all(allraw, a.workers)
    finals = {}
    for key, rs in raw_sets.items():
        f = [np.unique(pu[np.searchsorted(u, x)]) for x in rs]
        finals[key] = f
        counts[key]["raw_sequences"] = [len(x) for x in rs]
        counts[key]["final_sequences"] = [len(x) for x in f]
    # K = 1: the executed final is the stored final code
    k1 = finals[("k1", "near", None)]
    gates["K=1 final = SR q_dna (packed)"] = all(len(x) == 1 for x in k1) and bool(np.array_equal(np.concatenate(k1), pack(sr["q_dna"].astype(np.int64))))
    # ---- B layer ----
    B = {}
    for m, axn in SLOT_AXES[a.dataset].items():
        share, judged = masks[axn]
        gc = slot_codon(g_packed, m)
        per = {}
        for key, f in finals.items():
            memb = np.zeros((Nq, 64), dtype=bool)
            for i, x in enumerate(f):
                memb[i, slot_codon(x, m)] = True
            hit = memb[:, gc]
            per[key] = {"tp": (hit & share).sum(1), "hu": (hit & judged & ~share).sum(1), "sh": share.sum(1),
                        "un": (judged & ~share).sum(1), "j": judged.sum(1),
                        "slot_codons": memb.sum(1)}
        B[f"slot{m}/{axn}"] = per
    rng = np.random.default_rng(BOOT_SEED)
    boot_idx = rng.integers(0, Nq, size=(N_BOOT, Nq))
    out_B = {}
    for key_ax, per in B.items():
        res = {}
        p1 = per[("k1", "near", None)]
        sums = {k: int(p1[k].sum()) for k in ("tp", "hu", "sh", "un", "j")}
        res["k1"] = {**stats_from(sums), "counts": sums}
        for r in RULES[1:]:
            pn = per[(r, "near", None)]
            pr = [per[(r, "rand", d)] for d in range(DRAWS)]
            sn = {k: int(pn[k].sum()) for k in ("tp", "hu", "sh", "un", "j")}
            sr_ = {k: float(np.mean([p[k].sum() for p in pr])) for k in ("tp", "hu", "sh", "un", "j")}
            stn, strd = stats_from(sn), stats_from(sr_)
            bt = {k: [] for k in ("E", "U", "precision", "lift")}
            for b in range(N_BOOT):
                ix = boot_idx[b]
                cn = {k: float(pn[k][ix].sum()) for k in ("tp", "hu", "sh", "un", "j")}
                cr = {k: float(np.mean([p[k][ix].sum() for p in pr])) for k in ("tp", "hu", "sh", "un", "j")}
                xn, xr = stats_from(cn), stats_from(cr)
                for k in bt:
                    if xn[k] is not None and xr[k] is not None:
                        bt[k].append(xn[k] - xr[k])
            delta = {}
            for k in bt:
                d0 = (stn[k] - strd[k]) if (stn[k] is not None and strd[k] is not None) else None
                v = np.asarray(bt[k])
                delta[k] = {"diff": d0, "lo": float(np.quantile(v, .025)) if len(v) else None,
                            "hi": float(np.quantile(v, .975)) if len(v) else None, "n_boot_valid": int(len(v))}
            res[r] = {"nearest": {**stn, "counts": sn}, "random_mean_of_draws": {**strd, "counts": sr_},
                      "delta_nearest_minus_random": delta,
                      "mean_distinct_slot_codons": {"nearest": float(pn["slot_codons"].mean()),
                                                    "random": float(np.mean([p["slot_codons"].mean() for p in pr]))}}
        out_B[key_ax] = res
        rp = ref["pairs"][key_ax]
        gates[f"K=1 {key_ax} counts = SR attempt-2 pairs"] = (sums["sh"] == rp["recall_support"] and sums["tp"] + sums["hu"] == rp["precision_support"]
                                                               and sums["tp"] == int(round(rp["recall"] * rp["recall_support"])) and sums["j"] == rp["base_support"])
    # ---- A layer ----
    G1 = np.eye(4, dtype=np.float32)[sr["g_dna"].astype(np.int64)].reshape(Ng, 60)
    out_A, perq_A = {}, {}
    for key, f in finals.items():
        dmat = np.empty((Nq, Ng), dtype=np.int32)
        for i, x in enumerate(f):
            F1 = np.eye(4, dtype=np.float32)[unpack(x).astype(np.int64)].reshape(len(x), 60)
            dmat[i] = 15 - (F1 @ G1.T).max(0).astype(np.int32)
        for axn in A_AXES[a.dataset]:
            share, judged = masks[axn]
            pq = SS.per_query_binary(dmat, share, judged)["ap"]
            perq_A[(key, axn)] = pq
    for axn in A_AXES[a.dataset]:
        base = perq_A[(("k1", "near", None), axn)]
        mk1 = SM.macro(base)[0]
        out_A[axn] = {"k1": mk1}
        gates[f"K=1 A {axn} AP = SR attempt-2"] = abs(mk1 - ref["A"][axn]["ap"]) <= 1e-12
        for r in RULES[1:]:
            pn = perq_A[((r, "near", None), axn)]
            pr = [perq_A[((r, "rand", d), axn)] for d in range(DRAWS)]
            pm = [None if any(p[i] is None for p in pr) else float(np.mean([p[i] for p in pr])) for i in range(Nq)]
            out_A[axn][r] = {"nearest": SM.macro(pn)[0], "random_mean_of_draws": SM.macro(pm)[0],
                             "delta_nearest_minus_random": SM.paired_bootstrap(pn, pm, n_boot=N_BOOT, seed=BOOT_SEED)}
    budget = {f"{r}/{v}" + ("" if d is None else f"/d{d}"): {k: float(np.mean(vv)) for k, vv in c.items()} for (r, v, d), c in counts.items()}
    ok = all(gates.values())
    prim = None
    if a.dataset == PRIMARY["dataset"]:
        dd = out_B[f"slot{PRIMARY['slot']}/{PRIMARY['axis']}"][PRIMARY["rule"]]["delta_nearest_minus_random"]
        prim = {"E": dd["E"], "precision": dd["precision"],
                "positive": bool(dd["E"]["lo"] is not None and dd["E"]["lo"] > 0 and dd["precision"]["lo"] is not None and dd["precision"]["lo"] > 0)}
    res = {"dataset": a.dataset, "gates": gates, "pass": ok, "n_query": Nq, "n_gallery": Ng, "rules": RULES, "draws": DRAWS,
           "alpha_max_per_slot": ALPHA_MAX, "bootstrap": {"n": N_BOOT, "seed": BOOT_SEED}, "budget_mean_per_query": budget,
           "B": out_B if ok else None, "A": out_A if ok else None, "primary": prim if ok else None, "n_unique_raw_projected": int(len(u)),
           "inputs": {"maq": [os.path.abspath(a.maq), sha(a.maq)], "sr_codes": [os.path.abspath(a.sr_codes), sha(a.sr_codes)],
                      "sr_score": [os.path.abspath(a.sr_score), sha(a.sr_score)]},
           "maq_score_sha256": sha(os.path.abspath(__file__)), "descriptive": "exploratory; uncorrected intervals; not an adoption gate"}
    json.dump(res, open(a.out, "w"), indent=1, default=lambda o: None if o is None else float(o))
    print(json.dumps({"gates": gates, "primary": res["primary"]}, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
