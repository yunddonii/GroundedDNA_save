"""Candidate axes that the image itself determines (2026-10-19, user request; no training; COCO labels evaluation-only).

Premise from the 2026-10-17 diagnosis: the caption-free student keeps what the image predicts (primary object, scene: 56-64 % of the
teacher's specificity) and loses what it does not (the VLM's choice of a secondary object: 0 %). So a replacement axis must be predictable
from the image. For each axis label, a multinomial logistic probe from frozen-CLIP image features (cache visual_global, and the patch-token
mean) is fitted on the cache's training rows and read on the held-out (A3 validation) rows.
Axes:
  caption axes (S2 captions): head noun of primary / secondary / scene, activity element (the scorer's verb rule, most frequent element);
  COCO ground-truth axes (simulating image-determined caption rules):
    gt_second_object = the largest-area COCO category other than the primary one (primary = the category named in the S2 primary
                       caption, else the largest); 'none' when the image has one category;
    gt_primary_count  = instances of the primary category: 1 / 2 / 3-5 / 6+;
    gt_primary_size   = area share of the primary category: <5 % / 5-20 % / 20-50 % / >50 %;
    gt_person_count   = 0 / 1 / 2 / 3+ persons;
    gt_n_categories   = 1 / 2 / 3 / 4+ distinct categories;
  caption colour of the primary object (first colour adjective in the primary phrase, 'none' if absent).
Per axis: classes (top 30 by training frequency + 'other'), probe balanced accuracy and its chance-normalised value
(bal_acc - 1/K) / (1 - 1/K), majority share, coverage (held-out rows not in 'other'), and the normalised mutual information with the
primary and scene caption labels (redundancy). Writes a JSON. Usage: axis_candidates.py --dataset coco|nus --out OUT.json
"""
import argparse, collections, json, os, re, sys
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, TD); sys.path.insert(0, os.path.join(TD, "stageS2")); sys.path.insert(0, os.path.join(TD, "stageS0"))
from validate_pilot import head_noun, COLOUR_ADJ, words  # noqa: E402

C = "/home/yschoi/gdna_cache_dense"
CACHE = {"coco": f"{C}/mscoco_clip_tokens_s1_s2cap", "nus": f"{C}/nuswide_clip_tokens_s1_s2cap"}
AX = ["C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_scene_type"]


def topk_labels(lab_tr, lab_te, k=30):
    cnt = collections.Counter(lab_tr); keep = {w for w, _ in cnt.most_common(k)}
    f = lambda x: x if x in keep else "other"
    return [f(x) for x in lab_tr], [f(x) for x in lab_te]


def probe(Xtr, ytr, Xte, yte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, C=0.5).fit(sc.transform(Xtr), ytr)
    p = clf.predict(sc.transform(Xte))
    K = len(set(ytr))
    ba = balanced_accuracy_score(yte, p)
    return {"K": K, "bal_acc": round(float(ba), 4), "norm": round(float((ba - 1 / K) / (1 - 1 / K)), 4), "acc": round(float((p == np.array(yte)).mean()), 4)}


def nmi(a, b):
    from sklearn.metrics import normalized_mutual_info_score
    return round(float(normalized_mutual_info_score(a, b)), 4)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=["coco", "nus"]); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cache = CACHE[a.dataset]; ids = json.load(open(os.path.join(cache, "image_ids.json")))
    opt = sorted(int(r) for r in np.load(os.path.join(cache, "opt_train_rows.npy")))
    val = sorted(set(int(r) for r in np.load(os.path.join(cache, "train_all_rows.npy"))) - set(opt))
    caps = {}
    for line in open(os.path.join(cache, "captions_s2v3.jsonl")):
        r = json.loads(line); caps[str(r["image_id"])] = r.get("codebook_texts") or {}
    vg = np.load(os.path.join(cache, "visual_global.f16.npy"), mmap_mode="r")
    vt = np.load(os.path.join(cache, "visual_tokens.f16.npy"), mmap_mode="r")
    feats = {"global": lambda rows: np.asarray(vg[rows], dtype=np.float32),
             "patch_mean": lambda rows: np.stack([np.asarray(vt[r], dtype=np.float32).mean(0) for r in rows])}
    F = {k: (f(opt), f(val)) for k, f in feats.items()}
    import a3_v2 as A
    import a3_v2_s2 as W

    def cap_label(r, ax):
        c = caps.get(str(ids[r])) or {}
        s = c.get(ax, "") or ""
        if ax == "C_activity_or_relation":
            e = sorted(A.elements(s, "verb"))
            return e[0] if e else "none"
        h = head_noun(s)
        return h or "none"

    labels = {}
    for ax in AX:
        labels["caption_" + ax.split("_", 1)[1]] = ([cap_label(r, ax) for r in opt], [cap_label(r, ax) for r in val])
    def colour(r):
        ws = words((caps.get(str(ids[r])) or {}).get("C_primary_object", "") or "")
        cs = [w for w in ws if w in COLOUR_ADJ]
        return cs[0] if cs else "none"
    labels["caption_primary_colour"] = ([colour(r) for r in opt], [colour(r) for r in val])
    if a.dataset == "coco":
        from d7_pointing import name_patterns, match_names
        inst = {sp: json.load(open(f"/home/yschoi/GroundedDNA/dataset/MSCOCO/annotations/instances_{sp}2014.json")) for sp in ("train", "val")}
        cat = {c["id"]: c["name"] for c in inst["train"]["categories"]}
        names = sorted(cat.values()); pats = name_patterns(names)
        fn2 = {}
        for sp in ("train", "val"):
            for im in inst[sp]["images"]:
                fn2[im["file_name"]] = (sp, im["id"], im["width"] * im["height"])
        anns = collections.defaultdict(list)
        for sp in ("train", "val"):
            for an in inst[sp]["annotations"]:
                anns[(sp, an["image_id"])].append(an)
        def gt(r):
            fn = os.path.basename(str(ids[r])); sp, iid, area_img = fn2[fn]
            per = collections.defaultdict(lambda: [0.0, 0])
            for an in anns[(sp, iid)]:
                per[cat[an["category_id"]]][0] += an["area"]; per[cat[an["category_id"]]][1] += 1
            cap_p = ((caps.get(str(ids[r])) or {}).get("C_primary_object", "") or "").lower()
            named = [n for n in match_names(cap_p, names, pats) if n in per]
            prim = named[0] if named else (max(per, key=lambda k: per[k][0]) if per else None)
            rest = {k: v for k, v in per.items() if k != prim}
            second = max(rest, key=lambda k: rest[k][0]) if rest else "none"
            cnt = per[prim][1] if prim else 0
            size = per[prim][0] / area_img if prim else 0.0
            pc = per["person"][1] if "person" in per else 0
            return {"second": second,
                    "count": "0" if cnt == 0 else ("1" if cnt == 1 else ("2" if cnt == 2 else ("3-5" if cnt <= 5 else "6+"))),
                    "size": "none" if prim is None else ("<5%" if size < .05 else ("5-20%" if size < .2 else ("20-50%" if size < .5 else ">50%"))),
                    "person": str(min(pc, 3)) if pc < 3 else "3+", "ncat": str(min(len(per), 4)) if len(per) < 4 else "4+"}
        G = {"train": [gt(r) for r in opt], "val": [gt(r) for r in val]}
        for key in ("second", "count", "size", "person", "ncat"):
            labels[f"gt_{ {'second': 'second_object', 'count': 'primary_count', 'size': 'primary_size', 'person': 'person_count', 'ncat': 'n_categories'}[key] }"] = (
                [g[key] for g in G["train"]], [g[key] for g in G["val"]])
    out = {"dataset": a.dataset, "n_train": len(opt), "n_val": len(val), "axes": {}}
    ref_p = topk_labels(*labels["caption_primary_object"]); ref_s = topk_labels(*labels["caption_scene_type"])
    for name, (ltr, lte) in labels.items():
        ytr, yte = topk_labels(ltr, lte)
        e = {"classes_top": collections.Counter(ltr).most_common(10), "share_none_val": round(sum(x == "none" for x in lte) / len(lte), 4),
             "coverage_val": round(sum(x != "other" for x in yte) / len(yte), 4), "majority_share_val": round(collections.Counter(yte).most_common(1)[0][1] / len(yte), 4)}
        for fk, (Xtr, Xte) in F.items():
            e[f"probe_{fk}"] = probe(Xtr, ytr, Xte, yte)
        e["nmi_with_primary_caption"] = nmi(yte, ref_p[1]); e["nmi_with_scene_caption"] = nmi(yte, ref_s[1])
        out["axes"][name] = e
        print(f"{name:28s} K {e['probe_global']['K']:2d}  probe norm global {e['probe_global']['norm']:.3f} patch {e['probe_patch_mean']['norm']:.3f}  "
              f"coverage {e['coverage_val']:.2f} none {e['share_none_val']:.2f}  NMI(prim) {e['nmi_with_primary_caption']:.2f} NMI(scene) {e['nmi_with_scene_caption']:.2f}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
