"""Q1 (2026-12-10, user order): why the COCO object axis (slot 1, O) fell under BU0TW -- readings R1-R3 of
PRENOTE_TW_ANALYSIS_20261210.md. CPU only, stored stage-TW outputs only (score JSON, per-query npz, codes npz) plus the local COCO
instance annotations for the area bins. Post hoc, descriptive, validation split only. Usage: q1_coco_tables.py OUT_DIR
"""
import hashlib, json, os, sys
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stageSR"))
import sr_data as D   # noqa: E402

SC = os.path.join(TD, "stageTW/sr/out/score/F3/coco")
CODES = os.path.join(TD, "stageTW/sr/out/codes/coco")
EPS = ("e044", "e059")
SEEDS = (42, 43, 44)
ARMS = ("BU0", "BU0TW")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def r4(x):
    return None if x is None else round(float(x), 4)


def codon_id(s):
    s = np.asarray(s, dtype=np.int64)
    return s[..., 0] * 16 + s[..., 1] * 4 + s[..., 2]


def partition(codes, lab):
    """Gallery-only partition readings of one slot's codons: distinct codons, perplexity, largest share, and object purity =
    P(two gallery images in the same codon share >= 1 O label) over all within-codon pairs."""
    ids, cnt = np.unique(codes, return_counts=True)
    p = cnt / cnt.sum()
    same = share = 0
    L = lab.astype(np.float32)
    for c in ids:
        ix = np.flatnonzero(codes == c)
        n = len(ix)
        if n < 2:
            continue
        S = (L[ix] @ L[ix].T) > 0
        same += n * (n - 1) // 2
        share += int((S.sum() - np.trace(S)) // 2)
    return {"codons": int(len(ids)), "perplexity": r4(np.exp(-(p * np.log(p)).sum())), "largest_share": r4(cnt.max() / cnt.sum()),
            "within_codon_pairs": int(same), "object_purity": r4(share / same if same else None)}


def area_fraction(paths):
    """Largest non-crowd annotation area / image area per path (all annotations if none is non-crowd); NaN if no annotation."""
    need = {}
    for i, p in enumerate(paths):
        split, iid = D.coco_key(p)
        need.setdefault(split, {})[iid] = i
    out = np.full(len(paths), np.nan)
    for split, ids in need.items():
        js = json.load(open(D.INSTANCES[split]))
        size = {im["id"]: im["width"] * im["height"] for im in js["images"] if im["id"] in ids}
        best, best_any = {}, {}
        for a in js["annotations"]:
            if a["image_id"] in ids:
                best_any[a["image_id"]] = max(best_any.get(a["image_id"], 0.0), a["area"])
                if not a.get("iscrowd", 0):
                    best[a["image_id"]] = max(best.get(a["image_id"], 0.0), a["area"])
        for iid, i in ids.items():
            v = best.get(iid, best_any.get(iid))
            if v is not None and size.get(iid):
                out[i] = v / size[iid]
    return out


def bin_means(d, keys, bins):
    res = {}
    for name, mask in bins.items():
        v = d[mask]
        v = v[np.isfinite(v)]
        res[name] = {"n": int(len(v)), "mean_dAP": r4(v.mean()) if len(v) else None,
                     "share_negative": r4((v < 0).mean()) if len(v) else None}
    return res


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    names = D.coco_category_names_alphabetical()
    person = names.index("person")
    rec = {"inputs": {}, "R1": {}, "R2": {}, "R3": {}}
    area = None
    for ep in EPS:
        for s in SEEDS:
            key = f"{ep}_s{s}"
            jp = os.path.join(SC, ep, f"coco_BU0TW_vs_BU0_s{s}.json")
            pp = os.path.join(SC, ep, f"coco_BU0TW_vs_BU0_s{s}_perquery.npz")
            J = json.load(open(jp))
            P = np.load(pp)
            rec["inputs"][key] = {"score_json": jp, "score_sha256": sha(jp), "perquery": pp, "perquery_sha256": sha(pp)}
            mB, mT = J["models"][f"BU0_s{s}"], J["models"][f"BU0TW_s{s}"]
            bt = J[f"bootstrap_vs_BU0_s{s}"][f"BU0TW_s{s}"]
            # ---- R1: object reading per slot ----
            r1 = {}
            for ax in ("O", "O-p"):
                rows = {}
                for m in range(5):
                    k = f"slot{m}/{ax}"
                    b = bt[f"B/{k}/ap"]
                    rows[f"slot{m}"] = {"BU0": r4(mB["B"][k]["ap"]), "BU0TW": r4(mT["B"][k]["ap"]), "chance": r4(mB["B"][k]["ap_chance"]),
                                        "d": r4(b["diff"]), "lo": r4(b["lo"]), "hi": r4(b["hi"]),
                                        "E1_BU0": r4(mB["pairs"][k]["recall"]), "E1_BU0TW": r4(mT["pairs"][k]["recall"]),
                                        "prec_BU0": r4(mB["pairs"][k]["precision"]), "prec_BU0TW": r4(mT["pairs"][k]["precision"]),
                                        "lift_BU0": r4(mB["pairs"][k]["lift"]), "lift_BU0TW": r4(mT["pairs"][k]["lift"])}
                for arm in ARMS:
                    ap = [rows[f"slot{m}"][arm] for m in range(5)]
                    rows[f"own_minus_mean234_{arm}"] = r4(ap[1] - np.mean(ap[2:]))
                    rows[f"own_minus_slot0_{arm}"] = r4(ap[1] - ap[0])
                a = bt[f"A/{ax}/ap"]
                rows["A_whole_dna"] = {"BU0": r4(mB["A"][ax]["ap"]), "BU0TW": r4(mT["A"][ax]["ap"]), "d": r4(a["diff"]),
                                       "lo": r4(a["lo"]), "hi": r4(a["hi"])}
                r1[ax] = rows
            rec["R1"][key] = r1
            # ---- R2: slot partition of the gallery codes ----
            r2 = {}
            for arm in ARMS:
                cp = os.path.join(CODES, ep, f"{arm}_coco_s{s}.npz")
                z = np.load(cp)
                rec["inputs"][key][f"codes_{arm}"] = {"path": cp, "sha256": sha(cp)}
                gl = z["g_labels"].astype(bool)
                gc = codon_id(z["g_slot"])
                r2[arm] = {f"slot{m}": partition(gc[:, m], gl) for m in range(5)}
                if arm == "BU0":
                    ql = z["q_labels"].astype(bool)
                    qpaths = [str(p) for p in z["q_paths"]]
                else:
                    assert [str(p) for p in z["q_paths"]] == qpaths, "query order differs between arms"
            rec["R2"][key] = r2
            # ---- R3: which queries lose slot1/O AP ----
            d = P[f"BU0TW_s{s}::B/slot1/O/ap"] - P[f"BU0_s{s}::B/slot1/O/ap"]
            assert len(d) == len(qpaths) == 1000
            if area is None:
                area = area_fraction(qpaths)
                area_paths = qpaths
            assert qpaths == area_paths, "query order differs between seeds / endpoints"
            ncat = ql.sum(1)
            bins_cnt = {"1": ncat == 1, "2": ncat == 2, "3": ncat == 3, ">=4": ncat >= 4}
            bins_person = {"person": ql[:, person], "no person": ~ql[:, person]}
            bins_area = {"<.10": area < .10, ".10-.30": (area >= .10) & (area < .30), ">=.30": area >= .30}
            rec["R3"][key] = {"mean_dAP_all": r4(np.nanmean(d)), "n_categories": bin_means(d, None, bins_cnt),
                              "person": bin_means(d, None, bins_person), "largest_object_area": bin_means(d, None, bins_area),
                              "area_nan": int(np.isnan(area).sum())}
            print(f"[q1] {key} done", flush=True)
    rec["this_sha256"] = sha(os.path.abspath(__file__))
    with open(os.path.join(out_dir, "q1_coco_tables.json"), "x") as f:
        json.dump(rec, f, indent=1)
    print("wrote", os.path.join(out_dir, "q1_coco_tables.json"))


if __name__ == "__main__":
    main()
