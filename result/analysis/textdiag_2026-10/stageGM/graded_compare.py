"""Stage GM (2026-11-21, PREREGISTRATION_GM.md): graded-relevance retrieval metrics beside the binary mAP@R, for our final codes and the nine
pinned 30-bit baselines, on the SAME code sets the 2026-11-09 comparison scored (read from its stored output: `dir` / `cell`, seed, mAP).

Same code path as stageT/terminal_compare.py for every code set: RAW 15-nt codes -> global-first projection (GC .40-.60, max run 3,
compliance 1.0) -> base-Hamming distance -> stable database-order ranking -> top R = 5000. Only the relevance value differs:
  r = number of labels the query and the database image share (DSRH, Zhao et al. CVPR 2015, Sec. 3.2), j = Jaccard of the two label sets.
Per query, over the top-R list (positions i = 1..R):
  mAP@R   binary AP, relevant = r > 0, normalised by the relevant hits within the top R        (control: equals the stored value)
  ACG@R   (1 / R) sum r_i                                                                       (DSRH eq. 12)
  NDCG@R  [sum (2^r_i - 1) / log2(1 + i)] / [the same sum for the R database images with the largest r]   (DSRH eq. 2; base cancels)
  WAP@R   mean of ACG@p over the positions p <= R with r_p > 0 (0 when there is none)           (DSRH eq. 13-14, M = R)
  ACG_J / NDCG_J / WAP_J: the same three with the linear gain j in place of r (and of 2^r - 1).
A query whose ideal list has no gain scores 0 on that metric (as the binary AP does). Dataset value = mean over all queries.

Controls, each per code set: (C1) binary mAP@R equals the stored 2026-11-09 value, |diff| <= 1e-9; (C2) same images and labels as our
first ON run, row by row (re-ordered by canonical id when the order differs); (C3) 15-nt RAW and projected codes, compliance 1.0.
Any failure -> that code set is UNESTABLISHED and the dataset summary is not written as complete.

WAP here is the retrieved-hit-normalised, top-R-truncated adaptation of DSRH eq. 13-14 (the same normalisation as the project's binary
mAP@R); dropping a weaker positive from the list can raise it ({3, 1, 0}: top-2 [3, 1] -> 2.5, [3, 0] -> 3), so it is read beside NDCG and ACG.
First-cell smoke (--only_first): exit 0 and status first_only ONLY when the single record is our ON seed 42 with C1-C3 passing; else
status first_failed, exit 1. --check_first FIRST.json is the gate the full run needs (passed artifact, same prereg / scorer / reference).

  graded_compare.py --ref REF.json --prereg_sha SHA --out OUT.json [--only_first]
  graded_compare.py --ref REF.json --prereg_sha SHA --check_first FIRST.json
  graded_compare.py selftest
"""
import argparse, json, os, sys, tempfile, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); WT = "/home/yschoi/gdna_textdiag"
for p in (WT, os.path.join(WT, "scripts"), os.path.join(TD, "stageRA"), os.path.join(TD, "stageT")):
    sys.path.insert(0, p)
GC_LO, GC_HI, RUN, R, L_NT = 0.40, 0.60, 3, 5000, 15
SEEDS = (42, 43, 44)
METHODS = ("bihalf", "cibhash", "cimon", "crovca", "greedyhash", "hhch", "mls3rduh", "oh", "sdc-paper")
METRICS = ("mAP", "ACG", "NDCG", "WAP", "ACG_J", "NDCG_J", "WAP_J")
C1_TOL = 1e-9


def relevance(ql, dl):
    """Shared-label count r [q, Nd] (int16) and Jaccard j [q, Nd] (float32) from multi-hot labels."""
    a, b = ql.astype(np.float32), dl.astype(np.float32)
    inter = a @ b.T
    union = a.sum(1, keepdims=True) + b.sum(1, keepdims=True).T - inter
    return np.rint(inter).astype(np.int16), np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0).astype(np.float32)


def discount(n):
    return 1.0 / np.log2(np.arange(2, n + 2, dtype=np.float64))          # position i = 1..n -> 1 / log2(1 + i)


def ideal(S, J, r_cut):
    """Ideal DCG per query for both gains: the r_cut database images with the largest gain."""
    k = min(r_cut, S.shape[1]); w = discount(k)
    s_top = -np.sort(-S, axis=1)[:, :k].astype(np.float64); j_top = -np.sort(-J, axis=1)[:, :k].astype(np.float64)
    return ((np.exp2(s_top) - 1.0) * w).sum(1), (j_top * w).sum(1)


def onehot(codes):
    c = np.asarray(codes, dtype=np.int64); o = np.zeros((c.shape[0], c.shape[1] * 4), dtype=np.float32)
    o[np.arange(c.shape[0])[:, None], np.arange(c.shape[1])[None, :] * 4 + c] = 1.0
    return o


def ranked_top(q_oh, d_oh, L, r_cut):
    """Indices of the top-r_cut database rows per query: base-Hamming distance, ties in database order (numpy stable sort)."""
    dist = (L - np.rint(q_oh @ d_oh.T)).astype(np.int16)                 # exact: integer counts <= L in float32
    return np.argsort(dist, axis=1, kind="stable")[:, :r_cut]


def per_query(s, j, idcg_s, idcg_j):
    """s [q, k] int shared counts and j [q, k] Jaccard along each ranked top list -> dict of [q] arrays."""
    q, k = s.shape; pos = np.arange(1, k + 1, dtype=np.float64); w = discount(k)
    s = s.astype(np.float64); j = j.astype(np.float64); rel = s > 0; n_rel = rel.sum(1)
    safe = np.maximum(n_rel, 1)
    prec = np.cumsum(rel, axis=1) / pos
    out = {"mAP": np.where(n_rel > 0, (prec * rel).sum(1) / safe, 0.0)}
    for name, g, gain, idcg in (("", s, np.exp2(s) - 1.0, idcg_s), ("_J", j, j, idcg_j)):
        acg_p = np.cumsum(g, axis=1) / pos
        out["ACG" + name] = g.mean(1)
        out["WAP" + name] = np.where(n_rel > 0, (acg_p * rel).sum(1) / safe, 0.0)
        out["NDCG" + name] = np.where(idcg > 0, (gain * w).sum(1) / np.maximum(idcg, 1e-300), 0.0)
    return out


def score_sets(sets, ql, dl, r_cut=R, qchunk=64, log=None):
    """sets: {name: (query_codes [Nq, L], db_codes [Nd, L])} already projected. Returns {name: {metric: dataset mean}} plus query stats."""
    names = list(sets); L = next(iter(sets.values()))[0].shape[1]
    d_oh = {n: onehot(sets[n][1]) for n in names}; q_oh = {n: onehot(sets[n][0]) for n in names}
    acc = {n: {m: 0.0 for m in METRICS} for n in names}; nq = ql.shape[0]; no_rel = 0; t0 = time.time()
    for a in range(0, nq, qchunk):
        S, J = relevance(ql[a:a + qchunk], dl); ids, idj = ideal(S, J, r_cut); no_rel += int((ids <= 0).sum())
        for n in names:
            top = ranked_top(q_oh[n][a:a + qchunk], d_oh[n], L, r_cut)
            m = per_query(np.take_along_axis(S, top, 1), np.take_along_axis(J, top, 1), ids, idj)
            for k in METRICS:
                acc[n][k] += float(m[k].sum())
        if log and (a // qchunk) % 10 == 0:
            log(f"  queries {min(a + qchunk, nq)} of {nq}, {time.time() - t0:.0f} s")
    return {n: {k: acc[n][k] / nq for k in METRICS} for n in names}, {"n_query": int(nq), "n_query_without_relevant_db": no_rel}


def aligned(x, ref_ids, ref_lab, canon):
    """terminal_compare.score's same-image check: ids as a set, re-order to our order, labels equal row by row. Returns (x, note) or (None, why)."""
    note = {}
    for s in ("query", "db"):
        if "image_paths" not in x[s] or "multi_hot_labels" not in x[s]:
            return None, f"UNESTABLISHED: {s} lacks image_paths / labels"
        ids, rule = canon(x[s]["image_paths"])
        if ids is None or len(ids) != len(ref_ids[s]) or set(ids) != set(ref_ids[s]):
            return None, f"UNESTABLISHED: {s} ids differ ({rule})"
        if ids != ref_ids[s]:
            pos = {k: i for i, k in enumerate(ids)}; perm = np.array([pos[k] for k in ref_ids[s]])
            x[s] = {k: v[perm] if hasattr(v, "shape") and v.shape[:1] == (len(ids),) else v for k, v in x[s].items()}; note[f"{s}_reordered"] = True
        if not np.array_equal(np.asarray(x[s]["multi_hot_labels"]).astype(np.int64), ref_lab[s]):
            return None, f"UNESTABLISHED: {s} labels differ row by row after the id match"
    return x, note


def projected(x, get_base, gf):
    raw = {s: get_base(type("Z", (), {"files": list(x[s]), "__getitem__": lambda self, k, d=x[s]: d[k]})()) for s in ("query", "db")}
    if any(raw[s].ndim != 2 or raw[s].shape[1] != L_NT for s in raw):
        return None, f"UNESTABLISHED: RAW code length {[tuple(raw[s].shape) for s in raw]} is not {L_NT} nt"
    z = {s: gf(raw[s], GC_LO, GC_HI, RUN) for s in ("query", "db")}
    if any(z[s]["compliance_rate"] != 1.0 or z[s]["projected_codes"].shape[1] != L_NT for s in z):
        return None, "UNESTABLISHED: projected codes not fully compliant or not 15 nt"
    return (np.asarray(z["query"]["projected_codes"]), np.asarray(z["db"]["projected_codes"])), "ok"


def run(ref, load, canon, get_base, gf, only_first=False, r_cut=R, methods=METHODS, log=print):
    """ref = the stored terminal_compare output. Scores ours_on (+ ours_off) and every baseline cell listed there."""
    entries = [("ours_on", "ours_on", r["dir"], r) for r in ref["ours_on"]] + [("ours_off", "ours_off", r["dir"], r) for r in ref.get("ours_off", [])]
    for m in methods:
        entries += [("baseline", m, r["cell"], r) for r in ref["baselines"].get(m, [])]
    if only_first:
        entries = entries[:1]
    first = load(entries[0][2]); ref_ids, ref_lab = {}, {}
    for s in ("query", "db"):
        if "image_paths" not in first[s] or "multi_hot_labels" not in first[s]:
            return {"status": f"UNESTABLISHED: our first run's {s} lacks image_paths / labels", "records": []}
        ref_ids[s], rule = canon(first[s]["image_paths"]); ref_lab[s] = np.asarray(first[s]["multi_hot_labels"]).astype(np.int64)
        if ref_ids[s] is None:
            return {"status": f"UNESTABLISHED: our ids not unique ({rule})", "records": []}
    sets, recs = {}, []
    for i, (kind, meth, d, r0) in enumerate(entries):
        rec = {"kind": kind, "method": meth, "path": d, "seed": r0.get("seed"), "stored_mAP_at_R": r0.get("mAP_at_R"), "stored_status": r0.get("status")}
        x, note = aligned(load(d), ref_ids, ref_lab, canon)
        if x is None:
            rec["status"] = note
        else:
            z, st = projected(x, get_base, gf); rec["status"] = st; rec.update(note if st == "ok" else {})
            if st == "ok":
                sets[f"{i}"] = z
        recs.append(rec); log(f"[gm] loaded {i + 1} of {len(entries)}: {meth} s{rec['seed']} {rec['status']}")
    vals, qstat = score_sets(sets, ref_lab["query"], ref_lab["db"], r_cut=r_cut, log=log) if sets else ({}, {})
    for i, rec in enumerate(recs):
        if f"{i}" in vals:
            rec.update(vals[f"{i}"]); d = abs(rec["mAP"] - float(rec["stored_mAP_at_R"])) if rec["stored_mAP_at_R"] is not None else None
            rec["c1_abs_diff_mAP"] = d; rec["c1_ok"] = bool(d is not None and d <= C1_TOL)
            if not rec["c1_ok"]:
                rec["status"] = "UNESTABLISHED: binary mAP@R does not reproduce the stored value"
    res = {"R": r_cut, "policy": "global_first", "tie_policy": "stable database order", "records": recs, "query_stats": qstat,
           "db_N": int(ref_lab["db"].shape[0]), "n_labels": int(ref_lab["db"].shape[1]),
           "label_count_query_mean": float(ref_lab["query"].sum(1).mean()), "label_count_db_mean": float(ref_lab["db"].sum(1).mean())}
    res["summary"] = summarize(recs, methods) if not only_first else None
    if only_first:
        res["status"] = "first_only" if first_record_ok(recs) else "first_failed"
    else:
        res["status"] = "complete" if res["summary"] and res["summary"]["complete"] else "incomplete"
    return res


def first_record_ok(recs):
    """The first-cell smoke passes only for exactly one record: our ON seed 42, status ok (C2, C3), C1 reproduced."""
    return len(recs) == 1 and recs[0].get("kind") == "ours_on" and recs[0].get("seed") == 42 and recs[0].get("status") == "ok" and recs[0].get("c1_ok") is True


def sha_of(path):
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def check_first(first_path, ref_path, prereg_sha, scorer_path=None):
    """Gate for the full run: the stored first-cell artifact passed and belongs to this pre-registration, scorer and reference."""
    if not os.path.isfile(first_path):
        return False, "first artifact missing"
    try:
        f = json.load(open(first_path))
    except Exception as e:
        return False, f"first artifact unreadable ({type(e).__name__})"
    if f.get("status") != "first_only" or not first_record_ok(f.get("records") or []):
        return False, f"first artifact did not pass (status {f.get('status')})"
    want = {"prereg_sha256": prereg_sha, "scorer_sha256": sha_of(scorer_path or os.path.abspath(__file__)), "ref_sha256": sha_of(ref_path)}
    for k, v in want.items():
        if not v or f.get(k) != v:
            return False, f"first artifact is stale: {k} differs"
    return True, "ok"


def summarize(recs, methods=METHODS):
    """Method means / SDs over seeds 42-44 per metric, rank of ours among ours + baselines, ours minus the best baseline mean."""
    by = {}
    for r in recs:
        by.setdefault(r["method"], []).append(r)
    ok = lambda L: len(L) == 3 and sorted(x.get("seed") for x in L) == list(SEEDS) and all(x["status"] == "ok" and x.get("c1_ok") for x in L)
    need = ("ours_on",) + tuple(methods); complete = all(m in by and ok(by[m]) for m in need) and ("ours_off" not in by or ok(by["ours_off"]))
    out = {"complete": bool(complete), "methods": {}, "ours_vs_best": {}}
    if not complete:
        out["reason"] = {m: (len(by.get(m, [])), [x["status"] for x in by.get(m, [])]) for m in need if m not in by or not ok(by[m])}
        return out
    for m, L in by.items():
        L = sorted(L, key=lambda x: x["seed"])
        out["methods"][m] = {k: {"mean": float(np.mean([x[k] for x in L])), "sd": float(np.std([x[k] for x in L], ddof=1)), "per_seed": [x[k] for x in L]} for k in METRICS}
    for k in METRICS:
        bm = {m: out["methods"][m][k]["mean"] for m in methods}; best = max(bm, key=bm.get); o = out["methods"]["ours_on"][k]["mean"]
        out["ours_vs_best"][k] = {"best_method": best, "best_mean": bm[best], "ours_mean": o, "ours_minus_best": o - bm[best],
                                  "rank_of_ours_among_10": 1 + sum(v > o for v in bm.values()), "behind": bool(o < bm[best])}
    return out


def selftest():
    """Synthetic only. Hand example; agreement of the binary column with scripts/apply_bio_projection.map_at_r through the real projection;
    single-label identities; ideal ranking -> NDCG 1; re-ordered DB; missing method / seed, a mismatching stored value and 12-nt codes hold the summary."""
    import apply_bio_projection as ABP
    import terminal_compare as TC
    from slot_aware_projection import gf_batch_project_to_valid as GF
    ok = {}; rng = np.random.default_rng(0)
    # hand example: query {a, b}; DB d0 {a, b}, d1 {a}, d2 {}, d3 {b, c}; ranking d1, d2, d0 (R = 3)
    ql = np.array([[1, 1, 0]]); dl = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 0], [0, 1, 1]])
    qc = np.zeros((1, 4), dtype=np.int64); dc = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]])
    v, qs = score_sets({"a": (qc, dc)}, ql, dl, r_cut=3)
    exp = {"mAP": (1 + 2 / 3) / 2, "ACG": 1.0, "WAP": 1.0, "NDCG": 2.5 / (3 + 1 / np.log2(3) + .5), "ACG_J": .5, "WAP_J": .5,
           "NDCG_J": 1.0 / (1 + .5 / np.log2(3) + (1 / 3) / 2)}
    ok["hand"] = all(abs(v["a"][k] - exp[k]) < 1e-6 for k in METRICS) and qs == {"n_query": 1, "n_query_without_relevant_db": 0}
    # ideal ranking: DB ordered by r descending with distance = rank -> NDCG 1; a query without any relevant DB row -> every metric 0
    dl2 = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 0], [0, 0, 0]]); ql2 = np.array([[1, 1, 1]])
    dc2 = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0]])
    v2, _ = score_sets({"a": (qc, dc2)}, ql2, dl2, r_cut=4); v3, q3 = score_sets({"a": (qc, dc2)}, np.array([[0, 0, 0]]), dl2, r_cut=4)
    ok["ideal_and_empty"] = abs(v2["a"]["NDCG"] - 1) < 1e-12 and abs(v2["a"]["NDCG_J"] - 1) < 1e-12 and all(v3["a"][k] == 0 for k in METRICS) \
        and q3["n_query_without_relevant_db"] == 1
    # random multi-label data with many ties: binary column == ABP.map_at_r; single-label: WAP == mAP, ACG == precision, ACG_J == ACG
    qn, dn, nl = 40, 300, 6
    qlab, dlab = rng.integers(0, 2, (qn, nl)), rng.integers(0, 2, (dn, nl))
    qcod, dcod = rng.integers(0, 2, (qn, 15)), rng.integers(0, 2, (dn, 15))
    vr, _ = score_sets({"a": (qcod, dcod)}, qlab, dlab, r_cut=50, qchunk=7)
    ok["mAP_equals_canonical"] = abs(vr["a"]["mAP"] - ABP.map_at_r(qcod, dcod, qlab, dlab, 50, device="cpu")) < 1e-12
    one = lambda n: np.eye(nl, dtype=np.int64)[rng.integers(0, nl, n)]
    q1, d1 = one(qn), one(dn); v1, _ = score_sets({"a": (qcod, dcod)}, q1, d1, r_cut=50)
    ok["single_label"] = abs(v1["a"]["WAP"] - v1["a"]["mAP"]) < 1e-12 and abs(v1["a"]["ACG_J"] - v1["a"]["ACG"]) < 1e-12 and abs(v1["a"]["WAP_J"] - v1["a"]["mAP"]) < 1e-12
    # a code that ranks label-richer matches first must beat a random code on NDCG and ACG
    good = (qlab @ dlab.T); gc_q = np.zeros((1, 15), dtype=np.int64); order = np.argsort(-good[0], kind="stable"); gd = np.zeros((dn, 15), dtype=np.int64)
    for rank, idx in enumerate(order):
        gd[idx, :min(15, rank // 20)] = 1
    vg, _ = score_sets({"g": (gc_q, gd), "r": (qcod[:1], dcod)}, qlab[:1], dlab, r_cut=50)
    ok["graded_orders_methods"] = vg["g"]["NDCG"] > vg["r"]["NDCG"] and vg["g"]["ACG"] > vg["r"]["ACG"]
    # full path on synthetic dirs through the real loader, projection and the stored-value control
    tmp = tempfile.mkdtemp(); paths = {"query": [f"/x/q{i}.jpg" for i in range(qn)], "db": [f"/x/d{i}.jpg" for i in range(dn)]}; lab = {"query": qlab, "db": dlab}

    def mk(name, perm=None, L=15):
        d = os.path.join(tmp, name); os.makedirs(d)
        for s in ("query", "db"):
            idx = np.arange(len(paths[s])) if (perm is None or s == "query") else perm
            np.savez(os.path.join(d, f"extract_{s}.npz"), base_indices=rng.integers(0, 4, (len(paths[s]), L))[idx], multi_hot_labels=lab[s][idx], image_paths=np.asarray(paths[s])[idx])
        return d

    def stored(d):
        o, st = TC.score(TC.load(d), {s: TC.canon(paths[s])[0] for s in paths}, {s: lab[s].astype(np.int64) for s in lab}, ABP.get_base, ABP.map_at_r, GF)
        return {"seed": None, "status": st, **(o or {})}

    M2 = ("m1", "m2")
    def ref_of(on, base, bump=None):
        ref = {"ours_on": [{**stored(d), "dir": d, "seed": s} for d, s in zip(on, SEEDS)], "ours_off": [], "baselines": {}}
        for m, ds in base.items():
            ref["baselines"][m] = [{**stored(d), "cell": d, "seed": s} for d, s in zip(ds, SEEDS)]
        if bump:
            ref["baselines"][bump][1]["mAP_at_R"] += 1e-6
        return ref

    quiet = lambda *_: None; G = (TC.load, TC.canon, ABP.get_base, GF)
    on = [mk(f"on{s}") for s in SEEDS]; b1 = [mk(f"b1_{s}") for s in SEEDS]; perm = rng.permutation(dn); b2 = [mk(f"b2_{s}", perm=perm) for s in SEEDS]
    r = run(ref_of(on, {"m1": b1, "m2": b2}), *G, methods=M2, log=quiet)
    ok["full_path_complete"] = r["status"] == "complete" and all(x["c1_ok"] for x in r["records"]) and any(x.get("db_reordered") for x in r["records"]) \
        and set(r["summary"]["ours_vs_best"]) == set(METRICS)
    r = run(ref_of(on, {"m1": b1}), *G, methods=M2, log=quiet); ok["missing_method_holds"] = r["status"] == "incomplete"
    r = run(ref_of(on, {"m1": b1, "m2": b2}, bump="m2"), *G, methods=M2, log=quiet)
    ok["stored_mismatch_holds"] = r["status"] == "incomplete" and sum(not x.get("c1_ok", False) for x in r["records"]) == 1
    sh = [mk("sh0", L=12)] + b1[1:]
    ref = ref_of(on, {"m1": b1, "m2": b2}); ref["baselines"]["m1"][0]["cell"] = sh[0]
    r = run(ref, *G, methods=M2, log=quiet); ok["short_code_holds"] = r["status"] == "incomplete" and any("RAW code length" in x["status"] for x in r["records"])
    ref = ref_of(on, {"m1": b1, "m2": b2}); ref["baselines"]["m2"][2]["seed"] = 43
    r = run(ref, *G, methods=M2, log=quiet); ok["duplicate_seed_holds"] = r["status"] == "incomplete"
    good_ref = ref_of(on, {"m1": b1, "m2": b2})
    r = run(good_ref, *G, only_first=True, methods=M2, log=quiet)
    ok["first_only"] = r["status"] == "first_only" and len(r["records"]) == 1 and r["records"][0]["c1_ok"] and r["summary"] is None
    # first-cell failures must not read as success: C1 (stored value off), C3 (12-nt codes), C2 (labels missing), a first cell that is not ON seed 42
    ref = ref_of(on, {"m1": b1, "m2": b2}); ref["ours_on"][0]["mAP_at_R"] += 1e-6
    r = run(ref, *G, only_first=True, methods=M2, log=quiet); ok["first_c1_fails"] = r["status"] == "first_failed" and r["records"][0]["c1_ok"] is False
    ref = ref_of(on, {"m1": b1, "m2": b2}); ref["ours_on"][0]["dir"] = sh[0]
    r = run(ref, *G, only_first=True, methods=M2, log=quiet); ok["first_c3_fails"] = r["status"] == "first_failed" and "RAW code length" in r["records"][0]["status"]
    nol = os.path.join(tmp, "nolab"); os.makedirs(nol)
    for s in ("query", "db"):
        np.savez(os.path.join(nol, f"extract_{s}.npz"), base_indices=rng.integers(0, 4, (len(paths[s]), 15)), image_paths=np.asarray(paths[s]))
    ref = ref_of(on, {"m1": b1, "m2": b2}); ref["ours_on"][0]["dir"] = nol
    r = run(ref, *G, only_first=True, methods=M2, log=quiet); ok["first_c2_fails"] = r["status"].startswith("UNESTABLISHED") and r["status"] != "first_only"
    ref = ref_of(on, {"m1": b1, "m2": b2}); ref["ours_on"][0]["seed"] = 43
    r = run(ref, *G, only_first=True, methods=M2, log=quiet); ok["first_wrong_cell_fails"] = r["status"] == "first_failed"
    # the gate of the full run: passed artifact bound to prereg / scorer / reference digests; failed, missing or stale artifacts refuse
    refp = os.path.join(tmp, "ref.json"); json.dump(good_ref, open(refp, "w")); scp = os.path.join(tmp, "scorer.txt"); open(scp, "w").write("scorer v1")
    def art(name, res, **over):
        p = os.path.join(tmp, name); d = dict(res, prereg_sha256="P1", scorer_sha256=sha_of(scp), ref_sha256=sha_of(refp)); d.update(over)
        json.dump(d, open(p, "w"), default=float); return p
    passed = run(good_ref, *G, only_first=True, methods=M2, log=quiet); bad = dict(passed, status="first_failed")
    forged = dict(passed, records=[dict(passed["records"][0], c1_ok=False)])
    forged2 = dict(passed, records=[dict(passed["records"][0], status="UNESTABLISHED: forged")])     # c1_ok true but the record is not ok
    ck = lambda p, pre="P1": check_first(p, refp, pre, scorer_path=scp)[0]
    ok["gate"] = ck(art("f_ok.json", passed)) is True and ck(art("f_bad.json", bad)) is False and ck(art("f_forged.json", forged)) is False and ck(art("f_forged2.json", forged2)) is False \
        and ck(os.path.join(tmp, "absent.json")) is False and ck(art("f_ok2.json", passed), pre="P2") is False \
        and ck(art("f_sc.json", passed, scorer_sha256="0" * 64)) is False and ck(art("f_ref.json", passed, ref_sha256="0" * 64)) is False \
        and ck(art("f_nopre.json", passed, prereg_sha256=None), pre=None) is False
    return ok


def main():
    if sys.argv[1:2] == ["selftest"]:
        r = selftest(); print(f"[graded_compare selftest] {sum(r.values())} of {len(r)}: {r}"); return 0 if all(r.values()) else 1
    import apply_bio_projection as ABP
    import terminal_compare as TC
    from slot_aware_projection import gf_batch_project_to_valid as GF
    ap = argparse.ArgumentParser(); ap.add_argument("--ref", required=True); ap.add_argument("--out"); ap.add_argument("--only_first", action="store_true")
    ap.add_argument("--prereg_sha", required=True); ap.add_argument("--check_first")
    a = ap.parse_args()
    if a.check_first:
        ok, why = check_first(a.check_first, a.ref, a.prereg_sha); print(f"[gm] first-cell gate: {why}"); return 0 if ok else 4
    if not a.out:
        print("--out is required"); return 64
    if os.path.exists(a.out):
        print(f"refused: {a.out} exists (written once)"); return 2
    ref = json.load(open(a.ref))
    if ref.get("status") != "complete" or ref.get("R") != R:
        print("refused: the reference comparison is not complete at R 5000"); return 2
    t0 = time.time(); res = run(ref, TC.load, TC.canon, ABP.get_base, GF, only_first=a.only_first)
    res.update({"dataset": ref.get("dataset"), "ref": os.path.abspath(a.ref), "seconds": time.time() - t0, "prereg_sha256": a.prereg_sha,
                "scorer_sha256": sha_of(os.path.abspath(__file__)), "ref_sha256": sha_of(a.ref)})
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(json.dumps({"status": res["status"], "query_stats": res.get("query_stats"), "seconds": round(res["seconds"])}))
    return 0 if res["status"] in ("complete", "first_only") else 1


if __name__ == "__main__":
    sys.exit(main())
