"""D-1 main-object reference code and D-2 code dispersion / purity on the SR COCO population (validation queries,
opt_train gallery). PREPARED; the real run needs a supervision clearance. Read-only: SR axes, the COCO 2014 instance files,
one existing SR code file (final DNA / final slot codons). No model, no checkpoint.

D-1 (a REFERENCE code, not an upper bound; a low value does not confirm H-def)
  - Annotation: each population image's own original split file (images/train2014 -> instances_train2014.json,
    images/val2014 -> instances_val2014.json; "val2014" is the COCO release name, unrelated to the project's validation
    split). An image id missing from its split file, or a path that is not a COCO 2014 image path, is an INPUT ERROR
    (stop), never an exclusion.
  - Main object = category of the iscrowd = 0 instance with the largest annotation `area`; equal areas -> smaller
    category id. An image with no iscrowd = 0 instance is EXCLUDED (reason no_noncrowd_instance; counted per side).
  - Category id -> name (instance file) -> SR O column (alphabetical names); the name sets must match exactly.
  - R80: the main object's O column (80 cells; not budget-matched). R64: the 63 most frequent main objects among the
    eligible opt_train gallery rows keep their own cell (ties -> smaller category id), all others share cell 63; fixed on
    opt_train only.
  - Scored as pair sharing on the existing O relevance (share >= 1 category) under one eligibility: pairs whose two
    images are both eligible. CURRENT s42 slot-1 final codon equality is scored on the SAME eligible pairs; the existing
    full-population SR tables are kept as they are. Reported: E1 (= recall = P(equal | share)), U1 (= P(equal | judged,
    not share)), precision, base rate, lift, supports. Auxiliary only: O-main relevance (same main object).
D-2 (dispersion / purity; NOT causal evidence about the balance loss)
  - Top-10 main-object categories by count among eligible opt_train gallery rows (ties -> smaller category id).
  - Code = CURRENT s42 slot-1 FINAL codon (0..63). Codeword and raw-codon levels: NA (not stored in the attempt-2 code
    files).
  - Per category c (its eligible gallery images, n_c): k80 = fewest codes covering >= 80 % of n_c (codes ordered by count
    desc, ties by code id asc); entropy H = -sum p log2 p over c's code distribution, also H / log2(64);
    purity of code k = (# eligible gallery images in k whose main object is c) / (# ALL eligible gallery images in k,
    before any top-10 filtering); weighted purity = sum_k (n_ck / n_c) * purity_k. Aggregates: macro mean over the 10
    categories, and micro weighted purity over all their images.
Scope (v2, supervision 22:51): the production entry (main) is fixed to ONE previously validated code file -- the SR
attempt-2 CURRENT s42 COCO code (sha256 f44f7eb0..., its extraction sidecar and V4 record) -- and is not a general
validator of arbitrary --codes. It refuses SR modules imported from anywhere but the production stageSR directory
(the SR_SRC hook exists for synthetic tests only; the launcher also strips SR_SRC and PYTHONPATH). Axes are built with
with_captions=False (only O is used). Reads (traced 2026-11-25): setting1 train.txt / test.txt / database.txt (ID lists:
train rows and the official-row disjointness assert only, no label content of official rows), instances_val2014.json
(category names) and both instance files (D-1), plus the one code file.
Usage: diag_d1d2.py --codes CURRENT_s42=<the fixed path> --out OUT.json
"""
import argparse
import io
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SR_DIR = os.environ.get("SR_SRC", os.path.dirname(HERE))
if SR_DIR not in sys.path:
    sys.path.insert(0, SR_DIR)
import sr_axes as AX  # noqa: E402
import sr_data as D  # noqa: E402
import sr_metrics as SM  # noqa: E402
import sr_score as SC  # noqa: E402

PROD_SR = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR"
CODES_DIR = PROD_SR + "/out/codes_attempt2_20261125"
CURRENT_NAME = "CURRENT_s42"
CURRENT_PATH = CODES_DIR + "/CURRENT_coco_s42.npz"
CURRENT_SHA = "f44f7eb00acfeb600e9d68bce7c58fcba9f289e15dfa9c1f2db42bf4591cdd98"
CURRENT_SIDECAR = CODES_DIR + "/CURRENT_coco_s42.json"
CURRENT_V4 = CODES_DIR + "/CURRENT_coco_s42_v4.json"
NA_LEVELS = {"codeword": "NA (not stored in the attempt-2 code files)", "raw_codon": "NA (not stored in the attempt-2 code files)"}


class DiagError(RuntimeError):
    pass


def sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_coco_path(p):
    m = D.COCO_PATH_RE.search(p)
    if not m or not p.endswith(m.group(0)):
        raise DiagError(f"not a COCO 2014 image path: {p}")
    return m.group(1), int(m.group(2))


def load_instances(split):
    with open(D.INSTANCES[split]) as f:
        js = json.load(f)
    images = {im["id"] for im in js["images"]}
    anns = {}
    for a in js["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    cats = {c["id"]: c["name"] for c in js["categories"]}
    return images, anns, cats


def main_object(anns):
    """(category id or None) by the D-1 rule."""
    best = None
    for a in anns:
        if int(a.get("iscrowd", 0)) != 0:
            continue
        key = (-float(a["area"]), int(a["category_id"]))
        if best is None or key < best:
            best = key
    return None if best is None else best[1]


def main_objects(canon_paths, loader=load_instances):
    splits = {}
    for p in canon_paths:
        s, _ = parse_coco_path(p)
        splits.setdefault(s, None)
    data = {s: loader(s) for s in sorted(splits)}
    cats = None
    for s, (_, _, c) in data.items():
        if cats is None:
            cats = c
        elif c != cats:
            raise DiagError("category tables differ between the instance files")
    main, reason = [], []
    for p in canon_paths:
        s, iid = parse_coco_path(p)
        images, anns, _ = data[s]
        if iid not in images:
            raise DiagError(f"image id {iid} ({p}) missing from instances_{s}.json")
        c = main_object(anns.get(iid, []))
        main.append(-1 if c is None else c)
        reason.append("ok" if c is not None else "no_noncrowd_instance")
    return np.asarray(main, np.int64), reason, cats


def column_map(cats, o_vocab):
    names = sorted(cats.values())
    if names != sorted(o_vocab) or len(set(o_vocab)) != len(o_vocab):
        raise DiagError("instance category names != SR O vocabulary")
    col = {n: i for i, n in enumerate(o_vocab)}
    return {cid: col[name] for cid, name in cats.items()}


def r64_map(g_main, cid2col):
    """cell per category id, fixed on the eligible gallery (opt_train) rows only."""
    ids, cnt = np.unique(g_main[g_main >= 0], return_counts=True)
    order = sorted(zip(ids.tolist(), cnt.tolist()), key=lambda t: (-t[1], t[0]))
    keep = [cid for cid, _ in order[:63]]
    cell = {cid: 63 for cid in cid2col}
    for i, cid in enumerate(keep):
        cell[cid] = i
    return cell, [{"category_id": cid, "count": n, "cell": cell[cid]} for cid, n in order]


def pair_block(equal, share, judged):
    m = SM.pair_metrics(equal, share, judged)
    e = np.asarray(equal, bool) & np.asarray(judged, bool)
    neg = np.asarray(judged, bool) & ~np.asarray(share, bool)
    u1, sup = SM._ratio(int((e & neg).sum()), int(neg.sum()))
    return {"E1": m["recall"], "E1_support": m["recall_support"], "U1": u1, "U1_support": sup, **m}


def entropy_bits(counts):
    p = np.asarray(counts, np.float64)
    p = p[p > 0] / p.sum()
    return float(-(p * np.log2(p)).sum())


def d2(g_main, g_code, cid2name, top=10):
    elig = g_main >= 0
    gm, gc = g_main[elig], g_code[elig]
    ids, cnt = np.unique(gm, return_counts=True)
    order = sorted(zip(ids.tolist(), cnt.tolist()), key=lambda t: (-t[1], t[0]))[:top]
    code_total = {int(k): int(v) for k, v in zip(*np.unique(gc, return_counts=True))}
    rows = []
    for cid, n_c in order:
        codes, cc = np.unique(gc[gm == cid], return_counts=True)
        dist = sorted(zip(codes.tolist(), cc.tolist()), key=lambda t: (-t[1], t[0]))
        acc, k80 = 0, 0
        for _, n in dist:
            acc += n
            k80 += 1
            if acc >= 0.8 * n_c:
                break
        purity = {k: n / code_total[k] for k, n in dist}
        wp = sum(n / n_c * purity[k] for k, n in dist)
        H = entropy_bits([n for _, n in dist])
        rows.append({"category_id": cid, "name": cid2name[cid], "n": n_c, "n_codes": len(dist), "k80": k80,
                     "entropy_bits": H, "entropy_norm_log2_64": H / math.log2(64), "weighted_purity": wp,
                     "top_codes": [{"code": k, "n": n, "code_total": code_total[k], "purity": purity[k]} for k, n in dist[:5]]})
    n_all = sum(r["n"] for r in rows)
    agg = {"macro_k80": float(np.mean([r["k80"] for r in rows])) if rows else None,
           "macro_entropy_bits": float(np.mean([r["entropy_bits"] for r in rows])) if rows else None,
           "macro_weighted_purity": float(np.mean([r["weighted_purity"] for r in rows])) if rows else None,
           "micro_weighted_purity": (sum(r["weighted_purity"] * r["n"] for r in rows) / n_all) if n_all else None}
    return {"level": "final codon (slot 1)", **{f"{k}_level": v for k, v in NA_LEVELS.items()}, "categories": rows,
            "aggregate": agg, "note": "dispersion / purity description; not causal evidence about the balance loss"}


def production_modules():
    """The SR modules actually imported must be the production stageSR files (refuse a synthetic SR_SRC)."""
    mods = {"sr_axes": AX, "sr_data": D, "sr_metrics": SM, "sr_score": SC, "sr_text": AX.T}
    prod = os.path.realpath(PROD_SR)
    bad = {k: m.__file__ for k, m in mods.items() if os.path.dirname(os.path.realpath(m.__file__)) != prod}
    if bad:
        raise DiagError(f"SR modules not imported from the production directory {PROD_SR}: {bad}")
    return {k: {"path": os.path.realpath(m.__file__), "sha256": sha(m.__file__)} for k, m in mods.items()}


def load_fixed_codes(spec):
    """Only the one validated CURRENT s42 code file: exact name, path, sha256 of the bytes actually loaded, and the
    upstream extraction sidecar / V4 record that validated it."""
    name, _, path = spec.partition("=")
    if name != CURRENT_NAME or os.path.realpath(path) != os.path.realpath(CURRENT_PATH):
        raise DiagError(f"--codes must be {CURRENT_NAME}={CURRENT_PATH} (this entry is not a general validator)")
    with open(CURRENT_PATH, "rb") as f:
        raw = f.read()
    import hashlib
    got = hashlib.sha256(raw).hexdigest()
    if got != CURRENT_SHA:
        raise DiagError(f"code file sha256 {got} != {CURRENT_SHA}")
    with open(CURRENT_SIDECAR) as f:
        side = json.load(f)
    with open(CURRENT_V4) as f:
        v4 = json.load(f)
    if side.get("npz_sha256") != CURRENT_SHA:
        raise DiagError("extraction sidecar does not record this code file")
    if not (v4.get("pass") is True and v4.get("arm") == "CURRENT" and v4.get("dataset") == "coco" and int(v4.get("seed", -1)) == 42):
        raise DiagError("V4 record is not a PASS for CURRENT coco s42")
    z = dict(np.load(io.BytesIO(raw)))
    return z, {"name": name, "path": CURRENT_PATH, "sha256": got, "sidecar": CURRENT_SIDECAR, "sidecar_sha256": sha(CURRENT_SIDECAR),
               "v4": CURRENT_V4, "v4_sha256": sha(CURRENT_V4), "scope": "the one previously validated CURRENT s42 code file"}


def run(axes, z, loader=None):
    loader = loader or load_instances
    root = D.DS_ROOT["coco"]
    q, g = SC.check_internal(z, axes["_paths"], root, "codes")
    if not np.array_equal(np.asarray(z["q_labels"]).astype(np.int8), axes["_labels"][q]) or \
            not np.array_equal(np.asarray(z["g_labels"]).astype(np.int8), axes["_labels"][g]):
        raise DiagError("labels misaligned")
    qp = SC.canonical_paths(z["q_paths"], root)
    gp = SC.canonical_paths(z["g_paths"], root)
    main, reason, cats = main_objects(qp + gp, loader)
    cid2col = column_map(cats, axes["O"]["vocab"])
    qm, gm = main[:len(qp)], main[len(qp):]
    excl = {"query": {r: reason[:len(qp)].count(r) for r in set(reason[:len(qp)])},
            "gallery": {r: reason[len(qp):].count(r) for r in set(reason[len(qp):])}}
    eq, eg = qm >= 0, gm >= 0
    cell64, r64_table = r64_map(gm, cid2col)
    col = lambda m: np.asarray([cid2col[c] if c >= 0 else -1 for c in m])      # noqa: E731
    c64 = lambda m: np.asarray([cell64[c] if c >= 0 else -1 for c in m])       # noqa: E731
    share, judged = AX.share_judged(axes["O"], q, g)
    elig = eq[:, None] & eg[None, :]
    je = judged & elig
    cur_q = SC.codon_id(z["q_slot"])[:, 1]
    cur_g = SC.codon_id(z["g_slot"])[:, 1]
    codes = {"R80_main_object": (col(qm), col(gm)), "R64_main_object": (c64(qm), c64(gm)),
             "CURRENT_s42_slot1_final_codon": (cur_q, cur_g)}
    out = {"eligibility": {"rule": "both images have >= 1 iscrowd=0 instance", "n_query": int(len(q)),
                           "n_gallery": int(len(g)), "eligible_query": int(eq.sum()), "eligible_gallery": int(eg.sum()),
                           "excluded_by_reason": excl, "judged_pairs": int(judged.sum()),
                           "judged_pairs_eligible": int(je.sum()),
                           "pair_coverage": float(je.sum() / judged.sum()) if judged.sum() else None},
           "D1_O_relevance": {}, "D1_O_main_auxiliary": {}, "r64_table": r64_table}
    same_main = (qm[:, None] == gm[None, :]) & elig
    for name, (a, b) in codes.items():
        equal = a[:, None] == b[None, :]
        out["D1_O_relevance"][name] = pair_block(equal, share, je)
        out["D1_O_main_auxiliary"][name] = pair_block(equal, same_main, elig)
    out["D1_O_main_auxiliary"]["note"] = "auxiliary relevance (same main object); does not replace O; R80 is 1 by construction"
    out["D2"] = d2(gm, cur_g, cats)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    deps = production_modules()                      # before anything is read
    if os.path.exists(a.out):
        raise DiagError(f"{a.out} exists")
    z, codes = load_fixed_codes(a.codes)
    axes = AX.build_axes("coco", with_captions=False)
    out = run(axes, z)
    out.update({"codes": codes, "dependencies": deps,
                "instances": {s: {"path": D.INSTANCES[s], "sha256": sha(D.INSTANCES[s])} for s in D.INSTANCES},
                "tool_sha256": {"diag_d1d2": sha(os.path.abspath(__file__))},
                "status": "reference values; not an upper bound; not causal evidence", "seconds": round(time.time() - t0, 1)})
    with open(a.out + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
