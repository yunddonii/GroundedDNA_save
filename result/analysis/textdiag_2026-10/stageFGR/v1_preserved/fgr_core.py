"""Stage FGR (2026-12-01; user request relayed by supervision 77 / 1f, B1-B4 of audit_detail_retrieval_and_latest_orders_20261130):
detail-condition retrieval evaluator. Does the EXISTING deployed ranking of the final 15-nt code keep a detail condition such as
"object AND action" or "object AND scene"? Two endpoints, never mixed:
  E1  original gallery: for each query and its pre-fixed condition, the top-K of the deployed ranking (whole gallery, nucleotide
      Hamming, fixed model-independent tie permutation) is judged per item yes / no / unknown; reported as counts and
      lower = yes / K, upper = (yes + unknown) / K, coverage = judged / K (denominator fixed at K; unknown is never dropped).
  E2  conditional gallery: the gallery restricted to items sharing the query's coarse object label (the same rule for every
      model), same distance; AP over that restricted gallery ONLY when every item in it is judged (no unknown); otherwise NA. A
      pre-fixed small random gallery may be declared instead as a SEPARATE population.
Truth = independent annotations (annotations.schema.json), never the VLM captions or CLIP similarity used in training. A
condition is a conjunction of atoms; an atom with an actor role needs the binding to be judged, else unknown. AND rule: yes if
every atom yes; no if any atom no; else unknown."""
import hashlib
import json
import numpy as np

YES, NO, UNK = "yes", "no", "unknown"


def id_hash(ids):
    return hashlib.sha256("\n".join(map(str, ids)).encode()).hexdigest()


def tie_permutation(n_gallery, seed):
    """rank position of every gallery item in ONE fixed random order (model-independent tie break)."""
    r = np.random.default_rng(seed); pr = np.empty(n_gallery, np.int64); pr[r.permutation(n_gallery)] = np.arange(n_gallery)
    return pr


def hamming_rank(qcode, gcodes, perm_rank, exclude=None):
    """gallery indices sorted by nucleotide Hamming, ties by perm_rank; `exclude` (gallery indices, e.g. the query itself) removed."""
    d = (np.asarray(gcodes) != np.asarray(qcode)[None, :]).sum(1)
    o = np.lexsort((perm_rank, d))
    if exclude is not None and len(exclude):
        o = o[~np.isin(o, np.asarray(list(exclude)))]
    return o, d


def and_judgement(atom_values):
    """atom_values: list of 'yes' / 'no' / 'unknown' -> AND judgement."""
    vals = list(atom_values)
    if not vals:
        return UNK
    if any(v == NO for v in vals):
        return NO
    if all(v == YES for v in vals):
        return YES
    return UNK


def atom_value(ann_item, atom):
    """ann_item: {atom_id: {'value': yes/no/unknown, 'binding_ok': bool|None}}; an atom with role binding is yes only when the
    binding is judged correct (binding_ok True); binding_ok False -> no; None -> unknown."""
    a = ann_item.get(atom["id"])
    if a is None:
        return UNK
    v = a.get("value", UNK)
    if v not in (YES, NO, UNK):
        raise ValueError(f"bad value {v!r}")
    if atom.get("needs_binding") and v == YES:
        b = a.get("binding_ok")
        return YES if b is True else (NO if b is False else UNK)
    return v


def item_judgement(ann, gid, cond):
    return and_judgement(atom_value(ann.get(gid, {}), at) for at in cond["atoms"])


def e1_topk(order, gallery_ids, ann, cond, K):
    vals = [item_judgement(ann, gallery_ids[i], cond) for i in order[:K]]
    y, n, u = vals.count(YES), vals.count(NO), vals.count(UNK)
    return {"yes": y, "no": n, "unknown": u, "K": K, "lower": y / K, "upper": (y + u) / K, "coverage": (y + n) / K, "values": vals}


def e1_expected_tie(dist, order, gallery_ids, ann, cond, K):
    """Expected yes / K over all orderings inside the boundary tie group, valid only when every item of that group (and of the
    groups above it) is judged; else None (then the fixed-permutation value + its resampling spread are reported instead)."""
    ds = dist[order]; kth = ds[K - 1]; above = order[ds < kth]; group = order[ds == kth]
    need = K - len(above)
    va = [item_judgement(ann, gallery_ids[i], cond) for i in above]; vg = [item_judgement(ann, gallery_ids[i], cond) for i in group]
    if UNK in va or UNK in vg:
        return None
    return (va.count(YES) + need * vg.count(YES) / len(group)) / K


def ap_restricted(order, gallery_ids, ann, cond, restrict):
    """AP over the gallery restricted to `restrict` (bool per gallery index); NA when any restricted item is unknown or none is relevant."""
    o = [i for i in order if restrict[i]]
    vals = [item_judgement(ann, gallery_ids[i], cond) for i in o]
    if not o or UNK in vals:
        return None
    rel = np.array([v == YES for v in vals])
    if not rel.any():
        return None
    cs = np.cumsum(rel); return float((cs[rel] / (np.flatnonzero(rel) + 1)).mean())


def paired_bootstrap(a, b, clusters, B=1000, seed=0):
    """mean(a - b) with a cluster (query image) bootstrap; a, b aligned per (query, condition) row; None rows dropped pairwise."""
    a = np.asarray(a, dtype=object); b = np.asarray(b, dtype=object); cl = np.asarray(clusters)
    keep = np.array([x is not None and y is not None for x, y in zip(a, b)])
    if not keep.any():
        return None
    d = np.array([float(x) - float(y) for x, y in zip(a[keep], b[keep])]); c = cl[keep]; uc = np.unique(c)
    idx = {u: np.flatnonzero(c == u) for u in uc}; r = np.random.default_rng(seed); ms = []
    for _ in range(B):
        pick = r.choice(uc, len(uc), replace=True); ms.append(np.concatenate([d[idx[u]] for u in pick]).mean())
    return {"mean": float(d.mean()), "lo": float(np.percentile(ms, 2.5)), "hi": float(np.percentile(ms, 97.5)), "n_rows": int(len(d)), "n_clusters": int(len(uc))}


def validate_annotations(records, schema_conditions):
    """minimal schema check (annotations.schema.json): required keys, value domain, known condition / atom ids; returns
    ann[cond_id][gallery_id][atom_id] = {...}."""
    out = {}
    for r in records:
        for k in ("image_id", "condition_id", "atom_id", "value", "evidence_source", "annotator", "adjudication"):
            if k not in r:
                raise ValueError(f"annotation lacks {k}: {r}")
        if r["value"] not in (YES, NO, UNK):
            raise ValueError(f"bad value {r['value']!r}")
        if r["condition_id"] not in schema_conditions:
            raise ValueError(f"unknown condition {r['condition_id']}")
        atoms = {a["id"] for a in schema_conditions[r["condition_id"]]["atoms"]}
        if r["atom_id"] not in atoms:
            raise ValueError(f"unknown atom {r['atom_id']} for {r['condition_id']}")
        if r["evidence_source"] in ("vlm_training_caption", "clip_similarity"):
            raise ValueError("training captions / CLIP similarity are not independent truth")
        out.setdefault(r["condition_id"], {}).setdefault(r["image_id"], {})[r["atom_id"]] = {"value": r["value"], "binding_ok": r.get("binding_ok")}
    return out


def blind_export(query_rows, models_topk, seed=0):
    """annotation export without model names or ranks: the union of every model's top-K per query, shuffled with a fixed seed;
    returns (items, key) where key maps the blinded item back (kept by the evaluator, not given to the annotator)."""
    r = np.random.default_rng(seed); items = []; key = []
    for q in query_rows:
        union = sorted({g for m in models_topk for g in models_topk[m][q["query_id"]]})
        for g in r.permutation(union).tolist():
            items.append({"query_image": q["query_image"], "condition_id": q["condition_id"], "image_id": g})
            key.append({"query_id": q["query_id"], "image_id": g})
    return items, key
