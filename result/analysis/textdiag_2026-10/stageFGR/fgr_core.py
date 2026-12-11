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
import os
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


EVIDENCE = {   # evidence type -> (evidence class, atom kinds it may judge)
    "human_visual_judgement": ("human_visual", {"object", "action", "scene"}),
    "model_visual_judgement": ("model_visual", {"object", "action", "scene"}),   # e.g. Claude; never reported as human-verified
    "coco_instances": ("annotation_object", {"object"}),
    "vcoco_roles": ("annotation_action_role", {"action"}),
    "coco_human_captions_mention": ("caption_mention", {"object", "scene"}),     # a text mention, never visual truth for an action
}
FINAL_ADJ = {"single", "agreed", "adjudicated"}                                   # "disputed" is never a final yes / no


TRUTH_MODES = {"visual_detail": {"human_visual", "model_visual", "annotation_object", "annotation_action_role"},   # primary: no text-only truth
               "mention_proxy": set(c for c, _ in EVIDENCE.values())}                                          # separate, labelled proxy mode


def validate_annotations(records, schema_conditions, truth_mode="visual_detail"):
    """strict validator matching annotations.schema.json: required keys, value domain, known condition / atom, evidence type
    allowed for the atom kind (caption mention never judges an action), blind == true for visual judgements, annotator_kind in
    {human, model} consistent with the evidence type, duplicates of (image, condition, atom) REFUSED (one final record each),
    adjudication 'disputed' -> the value is read as unknown. Returns ann[cond][image][atom] = {value, binding_ok, evidence_class}."""
    out = {}; seen = set()
    for r in records:
        for k in ("image_id", "condition_id", "atom_id", "value", "evidence_source", "annotator", "annotator_kind", "adjudication", "blind"):
            if k not in r:
                raise ValueError(f"annotation lacks {k}: {r}")
        if r["value"] not in (YES, NO, UNK):
            raise ValueError(f"bad value {r['value']!r}")
        if r["condition_id"] not in schema_conditions:
            raise ValueError(f"unknown condition {r['condition_id']}")
        atoms = {a["id"]: a for a in schema_conditions[r["condition_id"]]["atoms"]}
        if r["atom_id"] not in atoms:
            raise ValueError(f"unknown atom {r['atom_id']} for {r['condition_id']}")
        if r["evidence_source"] not in EVIDENCE:
            raise ValueError(f"evidence source {r['evidence_source']!r} not allowed (training captions / CLIP similarity are not truth)")
        cls, kinds = EVIDENCE[r["evidence_source"]]; kind = atoms[r["atom_id"]].get("kind")
        if truth_mode not in TRUTH_MODES:
            raise ValueError(f"unknown truth_mode {truth_mode!r}")
        if cls not in TRUTH_MODES[truth_mode]:
            raise ValueError(f"evidence {r['evidence_source']} is not truth in mode {truth_mode} (caption mention is text-only)")
        if kind not in kinds:
            raise ValueError(f"evidence {r['evidence_source']} cannot judge a {kind} atom")
        if cls in ("human_visual", "model_visual"):
            if r["blind"] is not True:
                raise ValueError("a visual judgement must be blind to model names and ranks")
            if (cls == "human_visual") != (r["annotator_kind"] == "human"):
                raise ValueError("annotator_kind does not match the evidence type")
        if r["adjudication"] not in FINAL_ADJ | {"disputed"}:
            raise ValueError(f"bad adjudication {r['adjudication']!r}")
        key = (r["condition_id"], r["image_id"], r["atom_id"])
        if key in seen:
            raise ValueError(f"duplicate annotation for {key}: give one final (adjudicated) record")
        seen.add(key)
        v = r["value"] if r["adjudication"] in FINAL_ADJ else UNK
        out.setdefault(r["condition_id"], {}).setdefault(r["image_id"], {})[r["atom_id"]] = {"value": v, "binding_ok": r.get("binding_ok"), "evidence_class": cls}
    return out


SUPPORTED = {"tie_kind": {"fixed model-independent permutation"}, "e2_mode": {"fixed_id_list", "reference_labels_any_shared", "reference_labels_target"}}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _rel(p):
    return str(p).split("/images/", 1)[1] if "/images/" in str(p) else str(p)


def load_inputs(man):
    """the ONE input loader of scorer and renderer: spec and every code file re-hashed against the frozen manifest; spec.models
    == manifest models; identical query / gallery IDs and order; 15-nt finite integers 0..3; 1 <= K <= gallery size; only
    supported policies (anything else refused); the E2 restricted gallery built ONCE per condition from the spec's reference
    (fixed ID list, or reference labels with a declared rule) and shared by every model. Returns (spec, codes, restrict)."""
    if sha256_file(man["spec"]) != man["spec_sha256"]:
        raise ValueError("spec changed after the manifest was frozen")
    spec = json.load(open(man["spec"]))
    if set(spec.get("models", {})) != set(man["models"]):
        raise ValueError(f"spec.models {sorted(spec.get('models', {}))} != manifest models {sorted(man['models'])}")
    tp = spec.get("tie_policy", {})
    if tp.get("kind") not in SUPPORTED["tie_kind"]:
        raise ValueError(f"unsupported tie policy {tp.get('kind')!r}")
    codes = {}; ref_q = ref_g = None; prov = {}
    for name, mm in man["models"].items():
        if sha256_file(mm["codes"]) != mm["sha256"]:
            raise ValueError(f"{name}: code file changed after the manifest was frozen")
        sd = spec["models"][name]
        if "codes_sha256" in sd:                                                # the spec and the manifest bound to the same bytes
            if sd["codes_sha256"] != mm["sha256"]:
                raise ValueError(f"{name}: spec codes_sha256 != manifest sha256")
        elif "codes" in sd:
            if os.path.realpath(sd["codes"]) != os.path.realpath(mm["codes"]):
                raise ValueError(f"{name}: spec codes path != manifest codes path")
        else:
            raise ValueError(f"{name}: spec.models entry declares neither codes nor codes_sha256")
        side = os.path.splitext(mm["codes"])[0] + ".json"; sc = json.load(open(side)) if os.path.isfile(side) else {}
        pv = {}
        for k, sk in (("epoch", "epoch"), ("checkpoint_sha256", "checkpoint_sha256"), ("projection", None), ("family", None), ("seed", None)):
            if k not in sd:
                continue
            if sk and sk in sc:
                if str(sc[sk]) != str(sd[k]):
                    raise ValueError(f"{name}: declared {k} {sd[k]!r} != extraction sidecar {sc[sk]!r}")
                pv[k] = "verified against the extraction sidecar"
            else:
                pv[k] = "declared only (no machine-readable source)"
        prov[name] = pv
        z = np.load(mm["codes"]); q = [_rel(x) for x in z["q_paths"]]; g = [_rel(x) for x in z["g_paths"]]
        if ref_q is None:
            ref_q, ref_g = q, g
        elif q != ref_q or g != ref_g:
            raise ValueError(f"{name}: query / gallery IDs or order differ")
        for k, n in (("q_dna", len(q)), ("g_dna", len(g))):
            a = np.asarray(z[k])
            if a.shape != (n, 15) or not np.issubdtype(a.dtype, np.integer) or a.min() < 0 or a.max() > 3:
                raise ValueError(f"{name}: {k} is not a [{n}, 15] integer code in 0..3")
        codes[name] = {"q": q, "g": g, "q_dna": np.asarray(z["q_dna"]), "g_dna": np.asarray(z["g_dna"])}
    K = int(spec["K"])
    if not 1 <= K <= len(ref_g):
        raise ValueError(f"K {K} outside 1..{len(ref_g)}")
    e2 = spec.get("E2", {}); mode = e2.get("mode")
    if mode not in SUPPORTED["e2_mode"]:
        raise ValueError(f"unsupported E2 mode {mode!r}")
    restrict = {}
    if mode == "fixed_id_list":
        for cid in spec["conditions"]:
            ids = set(e2["ids"][cid]); unknown = ids - set(ref_g)
            if unknown:
                raise ValueError(f"E2 ids of {cid} not in the gallery: {sorted(unknown)[:3]}")
            restrict[cid] = np.array([x in ids for x in ref_g])
    else:
        rl = np.load(e2["reference_labels"])
        if sha256_file(e2["reference_labels"]) != e2["reference_labels_sha256"]:
            raise ValueError("E2 reference labels changed")
        if [_rel(x) for x in rl["g_paths"]] != ref_g or [_rel(x) for x in rl["q_paths"]] != ref_q:
            raise ValueError("E2 reference labels are not aligned with the codes")
        G = rl["g_labels"].astype(bool); Qm = rl["q_labels"].astype(bool)
        for cid, cond in spec["conditions"].items():
            if mode == "reference_labels_target":                               # the condition's ONE target object column
                restrict[cid] = G[:, int(cond["target_label_index"])].copy()
            else:                                                                # any label shared with the query
                restrict[cid] = (G & Qm[ref_q.index(cond["query_image"])][None, :]).any(1)
    if spec.get("truth_mode", "visual_detail") not in TRUTH_MODES:
        raise ValueError(f"unsupported truth_mode {spec.get('truth_mode')!r}")
    spec["_provenance_status"] = prov
    return spec, codes, restrict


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
