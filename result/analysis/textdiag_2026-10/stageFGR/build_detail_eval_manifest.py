"""FGR manifest builder: binds a FROZEN spec (sha256), the query / gallery ID lists and each model's code npz (SR layout) and checks:
same gallery and query IDs in the same order for every model (ID alignment), no duplicate IDs, no query inside the gallery (no
self pair), every ID in the TRAIN split (validated against sr_data.train_split paths only; the official / sealed lists are never
opened), 15-nt codes in 0..3. Usage: build_detail_eval_manifest.py --spec SPEC.json --codes NAME=NPZ [...] --out MANIFEST.json"""
import argparse, hashlib, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fgr_core as C  # noqa: E402


def rel(p):
    return str(p).split("/images/", 1)[1] if "/images/" in str(p) else str(p)


def build(spec_path, codes, train_paths):
    spec_raw = open(spec_path, "rb").read(); spec = json.loads(spec_raw); out = {"spec": spec_path, "spec_sha256": hashlib.sha256(spec_raw).hexdigest(), "models": {}}
    ref_q = ref_g = None; tp = set(train_paths)
    for name, p in codes.items():
        z = np.load(p); q = [rel(x) for x in z["q_paths"]]; g = [rel(x) for x in z["g_paths"]]
        if len(set(q)) != len(q) or len(set(g)) != len(g):
            raise ValueError(f"{name}: duplicate IDs")
        if set(q) & set(g):
            raise ValueError(f"{name}: a query is in the gallery (self pair)")
        bad = [x for x in q + g if ("images/" + x if not x.startswith("images/") else x) not in tp and x not in tp]
        if bad:
            raise ValueError(f"{name}: {len(bad)} IDs outside the train split, e.g. {bad[:2]}")
        if ref_q is None:
            ref_q, ref_g = q, g
        elif q != ref_q or g != ref_g:
            raise ValueError(f"{name}: query / gallery IDs or order differ from the first model")
        for k in ("q_dna", "g_dna"):
            a = z[k]
            if a.shape[1] != 15 or a.min() < 0 or a.max() > 3:
                raise ValueError(f"{name}: {k} is not a 15-nt code")
        out["models"][name] = {"codes": p, "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
    out["query_ids_sha256"] = C.id_hash(ref_q); out["gallery_ids_sha256"] = C.id_hash(ref_g); out["n_query"] = len(ref_q); out["n_gallery"] = len(ref_g)
    for k in ("query_ids_sha256", "gallery_ids_sha256"):
        if not str(spec.get(k, "")).startswith("<") and spec.get(k) != out[k]:
            raise ValueError(f"spec {k} differs from the codes")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--spec", required=True); ap.add_argument("--codes", action="append", required=True)
    ap.add_argument("--dataset", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    sys.path.insert(0, "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR"); import sr_data as D
    paths, _ = D.train_split(a.dataset)
    m = build(a.spec, dict(x.split("=", 1) for x in a.codes), paths)
    json.dump(m, open(a.out, "x"), indent=1); print(json.dumps({k: v for k, v in m.items() if k != "models"}))
