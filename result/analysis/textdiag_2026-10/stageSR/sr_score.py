"""SR contract v2 sections 5-8: score code npz files (from sr_codes.py) against the train-split annotations.

Modes
  default : A layer (full 15-nt DNA) per-axis tie-aware AP@R / P@10 / P@100 with exact chance, coverage and
            effective-query counts; graded nDCG@10/100/1000 over the observed axes (+ observed-axis-count distribution);
            B layer (slot codon only, 0-3) slot x axis matrices of AP@R / P@K, the 'hybrid' ordering (slot m first,
            then the other 12 nt), pair recall / precision / base rate / lift, equality-only slot readings, NUS
            selectivity S_m(a|b); optional CLIP k-means-64 equality reference (--clip_kmeans npz with q_cluster /
            g_cluster). Flickr rows carry provisional = true. Per-query arrays are saved for paired bootstrap.
  --compat: V4 compatibility -- the legacy metric (full label Jaccard > 0 relevance, all gallery items, stable sort,
            denominator = hits found in the top R, 0 when none) must reproduce --expect (e.g. offline_mideval
            eval_mAP_at_R) within 1e-9. A different metric from SR AP@R; nothing existing is overwritten.
Usage:
  sr_score.py --dataset coco|nus|flickr --codes NAME=PATH.npz [--codes ...] --out OUT.json [--baseline NAME]
  sr_score.py --dataset ... --codes NAME=PATH.npz --compat --expect 0.7482097352210001 --out OUT.json
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sr_axes as AX  # noqa: E402
import sr_data as D  # noqa: E402
import sr_metrics as SM  # noqa: E402

R_CUT = 5000
P_KS = (10, 100)
NDCG_KS = (10, 100, 1000)
SLOTS = 5


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class PopulationError(ValueError):
    pass


def canon_path(p, root):
    """The ONE path form used whenever npz image paths meet annotation (train.txt) paths. A relative path is kept. An
    absolute path must start exactly with the dataset's fixed root + "/" and is returned relative to it; an absolute
    path under any other root, the root itself, or a path that escapes the root ("..", ".", empty segments) raises
    PopulationError. Incident 2026-11-25: the loader stores absolute paths, train.txt holds relative ones."""
    p = str(p)
    if not os.path.isabs(p):
        return p
    if not p.startswith(root + "/"):
        raise PopulationError(f"absolute path outside the dataset root {root}: {p}")
    rel = p[len(root) + 1:]
    if not rel or any(part in ("", ".", "..") for part in rel.split("/")):
        raise PopulationError(f"path escapes the dataset root {root}: {p}")
    return rel


def canonical_paths(paths, root):
    return [canon_path(p, root) for p in paths]


def split_query_gallery(paths_q, paths_g, axis_paths, root):
    """Map code rows to annotation rows (canonical paths); the query set must not appear in the gallery."""
    pos = {p: i for i, p in enumerate(axis_paths)}
    try:
        q = np.asarray([pos[p] for p in canonical_paths(paths_q, root)], dtype=np.int64)
        g = np.asarray([pos[p] for p in canonical_paths(paths_g, root)], dtype=np.int64)
    except KeyError as e:
        raise PopulationError(f"path not in the train split: {e}") from None
    assert not (set(q.tolist()) & set(g.tolist())), "query rows appear in the gallery"
    return q, g


POP_KEYS = ("q_paths", "g_paths", "q_rows", "g_rows")


def check_internal(npz, axis_paths, root, name="model"):
    """One input's own consistency: no duplicate path / row on either side, and row i <-> path i agree with the
    annotation order (train.txt), comparing canonical paths (canon_path). Returns (q, g) annotation rows."""
    for k in POP_KEYS:
        if k not in npz:
            raise PopulationError(f"{name}: missing {k}")
    for side in ("q", "g"):
        paths = canonical_paths(npz[f"{side}_paths"], root)
        rows = np.asarray(npz[f"{side}_rows"], dtype=np.int64)
        if len(paths) != len(rows):
            raise PopulationError(f"{name}: {side}_paths and {side}_rows differ in length")
        if len(set(paths)) != len(paths):
            raise PopulationError(f"{name}: duplicate {side}_paths")
        if len(set(rows.tolist())) != len(rows):
            raise PopulationError(f"{name}: duplicate {side}_rows")
        if rows.min() < 0 or rows.max() >= len(axis_paths):
            raise PopulationError(f"{name}: {side}_rows outside the train split")
        bad = [i for i, (r, p) in enumerate(zip(rows.tolist(), paths)) if axis_paths[r] != p]
        if bad:
            raise PopulationError(f"{name}: {side}_rows / {side}_paths disagree at {len(bad)} positions (first {bad[0]})")
    return split_query_gallery(npz["q_paths"], npz["g_paths"], axis_paths, root)


def check_same_population(named, axis_paths, root):
    """Every input (models and an optional reference) must hold the SAME query and gallery rows in the SAME order, so
    per-query arrays can be paired position by position (paths compared in canonical form)."""
    names = list(named)
    for n in names:
        check_internal(named[n], axis_paths, root, n)

    def norm(z, k):
        return canonical_paths(z[k], root) if k.endswith("_paths") else [str(x) for x in z[k]]
    ref = names[0]
    for n in names[1:]:
        for k in POP_KEYS:
            a = norm(named[ref], k)
            b = norm(named[n], k)
            if a != b:
                if sorted(a) == sorted(b):
                    raise PopulationError(f"{n} vs {ref}: {k} hold the same items in a different order")
                raise PopulationError(f"{n} vs {ref}: {k} differ (population mismatch)")
    return True


def codon_id(slot_codes):
    s = np.asarray(slot_codes, dtype=np.int64)
    return s[..., 0] * 16 + s[..., 1] * 4 + s[..., 2]


def per_query_binary(dist, share, judged):
    """Per query: AP@R, chance AP@R, P@K, chance P@K (None where excluded) for one binary axis."""
    out = {"ap": [], "ap_chance": [], **{f"p{k}": [] for k in P_KS}, **{f"p{k}_chance": [] for k in P_KS}}
    for i in range(dist.shape[0]):
        ap, nrel, nj = SM.tie_ap_at_r(dist[i], share[i], judged[i], R=R_CUT)
        out["ap"].append(ap)
        out["ap_chance"].append(SM.chance_ap_at_r(nj, nrel, R=R_CUT))
        for k in P_KS:
            p, _ = SM.tie_precision_at_k(dist[i], share[i], judged[i], K=k)
            out[f"p{k}"].append(p)
            out[f"p{k}_chance"].append((nrel / nj) if nj > 0 else None)
    return out


def summarise(perq):
    res = {}
    for k, v in perq.items():
        m, n = SM.macro(v)
        res[k] = m
        res[k + "_n"] = n
    return res


def score_model(ds, axes, npz, clip_km=None):
    root = D.DS_ROOT[ds]
    q, g = check_internal(npz, axes["_paths"], root)
    if clip_km is not None:
        check_same_population({"model": npz, "clip_kmeans": clip_km}, axes["_paths"], root)
    assert np.array_equal(npz["q_labels"].astype(np.int8), axes["_labels"][q]), "query labels misaligned"
    assert np.array_equal(npz["g_labels"].astype(np.int8), axes["_labels"][g]), "gallery labels misaligned"
    names = [n for n in axes if not n.startswith("_")]
    prov = ds in AX.PROVISIONAL
    d_full = SM.hamming(npz["q_dna"], npz["g_dna"])
    out = {"n_query": int(len(q)), "n_gallery": int(len(g)), "provisional": prov, "A": {}, "B": {}, "pairs": {},
           "equality": {}, "coverage": {}}
    perq_store = {}
    masks = {n: AX.share_judged(axes[n], q, g) for n in names}
    for n in names:
        out["coverage"][n] = AX.coverage(axes[n], q)
        share, judged = masks[n]
        # annotation-only judged mask of this binary axis: share of (query, gallery) pairs that cannot be judged
        out["coverage"][n]["judged_exclusion_rate_mean"] = float(1.0 - judged.mean())
        out["coverage"][n]["queries_without_judged_gallery"] = int((judged.sum(1) == 0).sum())
        pq = per_query_binary(d_full, share, judged)
        out["A"][n] = summarise(pq)
        out["A"][n]["provisional"] = bool(axes[n].get("provisional", False))
        perq_store[f"A/{n}/ap"] = pq["ap"]
    gnames = AX.GRADED_AXES[ds]
    gain, gj, cnt = AX.graded_gain(axes, gnames, q, g)
    nd = {k: [] for k in NDCG_KS}
    ndc = {k: [] for k in NDCG_KS}
    for i in range(len(q)):
        for k in NDCG_KS:
            nd[k].append(SM.tie_ndcg_at_k(d_full[i], gain[i], gj[i], K=k)[0])
            ndc[k].append(SM.chance_ndcg_at_k(gain[i], gj[i], K=k)[0])
    out["A"]["graded"] = {**{f"ndcg{k}": SM.macro(nd[k])[0] for k in NDCG_KS},
                          **{f"ndcg{k}_n": SM.macro(nd[k])[1] for k in NDCG_KS},
                          **{f"ndcg{k}_chance": SM.macro(ndc[k])[0] for k in NDCG_KS},
                          "axes": gnames, "name": "mean similarity of the observed axes",
                          "judged_exclusion_rate_mean": float(1.0 - gj.mean()),
                          "observed_axis_count_distribution": {int(c): int((cnt == c).sum()) for c in np.unique(cnt)}}
    for k in NDCG_KS:
        perq_store[f"A/graded/ndcg{k}"] = nd[k]
    qs, gs = npz["q_slot"], npz["g_slot"]
    qc, gc = codon_id(qs), codon_id(gs)
    for m in range(SLOTS):
        d_slot = SM.hamming(qs[:, m, :], gs[:, m, :])
        rest = [j for j in range(SLOTS) if j != m]
        d_rest = SM.hamming(qs[:, rest, :].reshape(len(q), -1), gs[:, rest, :].reshape(len(g), -1))
        d_hyb = d_slot.astype(np.int32) * 16 + d_rest
        d_eq = SM.equality_distance(qc[:, m], gc[:, m])
        equal = d_eq == 0
        for n in names:
            share, judged = masks[n]
            key = f"slot{m}/{n}"
            pq = per_query_binary(d_slot, share, judged)
            out["B"][key] = summarise(pq)
            perq_store[f"B/{key}/ap"] = pq["ap"]
            out["B"][key + "/hybrid"] = summarise(per_query_binary(d_hyb, share, judged))
            out["equality"][key] = summarise(per_query_binary(d_eq, share, judged))
            out["pairs"][key] = SM.pair_metrics(equal, share, judged)
        if ds in ("nus", "flickr"):
            sa, ja = masks["object"]
            sb, jb = masks["scene"]
            eq = equal
            out["pairs"][f"slot{m}/selectivity(object|scene)"] = {
                **SM.selectivity(eq, sa, ja & ~sa, sb, jb & ~sb), "provisional": prov}
            out["pairs"][f"slot{m}/selectivity(scene|object)"] = {
                **SM.selectivity(eq, sb, jb & ~sb, sa, ja & ~sa), "provisional": prov}
    if clip_km is not None:
        d_km = SM.equality_distance(clip_km["q_cluster"], clip_km["g_cluster"])
        out["clip_kmeans64"] = {}
        for n in names:
            share, judged = masks[n]
            out["clip_kmeans64"][n] = {**summarise(per_query_binary(d_km, share, judged)),
                                       **SM.pair_metrics(d_km == 0, share, judged)}
    return out, perq_store


def compat(npz, expect):
    """V4: legacy label relevance + legacy AP@R over the whole gallery (no axis split, no judged mask)."""
    d = SM.hamming(npz["q_dna"], npz["g_dna"])
    rel = SM.legacy_label_relevance(npz["q_labels"], npz["g_labels"])
    aps = [SM.legacy_ap_at_r(d[i], rel[i], R_CUT) for i in range(d.shape[0])]
    val = float(np.mean(aps))
    res = {"legacy_mAP_at_R": val, "R": R_CUT, "n_query": int(d.shape[0])}
    if expect is not None:
        res.update({"expect": float(expect), "abs_diff": abs(val - float(expect)), "pass": abs(val - float(expect)) <= 1e-9})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=("coco", "nus", "flickr"))
    ap.add_argument("--codes", action="append", required=True, help="NAME=PATH.npz (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compat", action="store_true")
    ap.add_argument("--expect", type=float, default=None)
    ap.add_argument("--baseline", default=None, help="NAME of the model the paired bootstrap compares against")
    ap.add_argument("--clip_kmeans", default=None)
    a = ap.parse_args()
    models = dict(c.split("=", 1) for c in a.codes)
    result = {"dataset": a.dataset, "inputs": {k: {"path": v, "sha256": sha(v)} for k, v in models.items()},
              "sr_score_sha256": sha(os.path.abspath(__file__)), "sr_metrics_sha256": sha(SM.__file__),
              "sr_axes_sha256": sha(AX.__file__)}
    if a.compat:
        assert len(models) == 1
        (name, path), = models.items()
        z = dict(np.load(path))
        check_internal(z, D.train_split(a.dataset)[0], D.DS_ROOT[a.dataset], name)   # rows <-> paths, no dup, disjoint
        result["compat"] = compat(z, a.expect)
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)
        print(json.dumps(result["compat"]))
        sys.exit(0 if result["compat"].get("pass", True) else 1)
    axes = AX.build_axes(a.dataset)
    km = dict(np.load(a.clip_kmeans)) if a.clip_kmeans else None
    loaded = {name: dict(np.load(path)) for name, path in models.items()}
    check_same_population({**loaded, **({"clip_kmeans": km} if km is not None else {})}, axes["_paths"],
                          D.DS_ROOT[a.dataset])
    result["population_check"] = {"same_rows_same_order": True, "inputs": list(loaded) + (["clip_kmeans"] if km else [])}
    perq_all = {}
    result["models"] = {}
    for name in models:
        res, perq = score_model(a.dataset, axes, loaded[name], km)
        result["models"][name] = res
        perq_all[name] = perq
    if a.baseline:
        result["bootstrap_vs_" + a.baseline] = {
            name: {k: SM.paired_bootstrap(perq_all[name][k], perq_all[a.baseline][k], n_boot=1000, seed=0)
                   for k in perq_all[name]}
            for name in perq_all if name != a.baseline}
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)
    np.savez(os.path.splitext(a.out)[0] + "_perquery.npz",
             **{f"{m}::{k}": np.asarray([np.nan if x is None else x for x in v], dtype=np.float64)
                for m, d in perq_all.items() for k, v in d.items()})
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
