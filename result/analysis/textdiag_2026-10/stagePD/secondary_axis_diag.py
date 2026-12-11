"""Secondary-object axis diagnosis (2026-10-17, user request; no training, CPU).

(1) What the S2 secondary-object captions contain, per dataset (COCO, NUS), on the cache's training rows and on the A3 validation rows:
    SAME  = the secondary phrase's head noun equals the primary phrase's head noun (another instance of the main object),
    INPRI = the secondary head noun occurs in the primary phrase (e.g. "man holding stuffed dog" / "dog"),
    DIFF  = otherwise; head-noun diversity; the share of secondary head nouns that are frequent PRIMARY head nouns.
(2) COCO groundability (evaluation-only use of COCO labels): for head nouns that name a COCO category (exact, plural, or the last word
    of a two-word category), the share of images whose ground-truth categories contain it, primary vs secondary.
(3) Caption-space separability (raw CLIP text features of the reference cache): cosine of an image's primary vs secondary phrase,
    against primary vs scene / activity, overall and split SAME / DIFF.
(4) A3 secondary-axis pairs on the validation rows (noun rule as the scorer, a3_v2_s2.elements_s2): how many pairs share a secondary
    element, and how many of them also share a primary element (the scorer's axis-exclusive rule drops those).
(5) A filtered caption file in which the secondary phrase of SAME images is blanked (no secondary elements -> no secondary pairs), for
    re-scoring the secondary axis on DIFF images only (written next to the output).
Usage: secondary_axis_diag.py --dataset coco|nus --out OUT.json
"""
import argparse, collections, json, os, re, sys

import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, TD); sys.path.insert(0, os.path.join(TD, "stageS2"))
from validate_pilot import head_noun  # noqa: E402

C = "/home/yschoi/gdna_cache_dense"
CACHE = {"coco": f"{C}/mscoco_clip_tokens_s1_s2cap", "nus": f"{C}/nuswide_clip_tokens_s1_s2cap"}
AX = ["C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_scene_type"]
WORD = re.compile(r"[A-Za-z]+")


def kind(p, s):
    hp, hs = head_noun(p or ""), head_noun(s or "")
    if hs is None:
        return "NONE"
    if hp is not None and hs == hp:
        return "SAME"
    if hs in {w.lower().rstrip("s") for w in WORD.findall(p or "")} | {w.lower() for w in WORD.findall(p or "")}:
        return "INPRI"
    return "DIFF"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=["coco", "nus"]); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cache = CACHE[a.dataset]
    ids = json.load(open(os.path.join(cache, "image_ids.json")))
    opt = set(int(r) for r in np.load(os.path.join(cache, "opt_train_rows.npy")))
    allr = set(int(r) for r in np.load(os.path.join(cache, "train_all_rows.npy")))
    val = sorted(allr - opt)
    caps = {}
    for line in open(os.path.join(cache, "captions_s2v3.jsonl")):
        r = json.loads(line); caps[str(r["image_id"])] = r.get("codebook_texts") or r.get("descriptions") or {}
    out = {"dataset": a.dataset}
    for name, rows in (("train", sorted(opt)), ("validation", val)):
        cs = [caps.get(str(ids[r])) for r in rows]; cs = [c for c in cs if c]
        kinds = collections.Counter(kind(c.get(AX[0]), c.get(AX[1])) for c in cs)
        hp = collections.Counter(head_noun(c.get(AX[0]) or "") for c in cs); hs = collections.Counter(head_noun(c.get(AX[1]) or "") for c in cs)
        top_p = {w for w, _ in hp.most_common(30)}
        out[name] = {"n": len(cs), "kind_share": {k: round(v / len(cs), 4) for k, v in kinds.items()},
                     "distinct_head_primary": len(hp), "distinct_head_secondary": len(hs),
                     "top_head_primary": hp.most_common(12), "top_head_secondary": hs.most_common(12),
                     "share_secondary_head_in_top30_primary_heads": round(sum(v for w, v in hs.items() if w in top_p) / len(cs), 4),
                     "examples_same": [(c.get(AX[0]), c.get(AX[1])) for c in cs if kind(c.get(AX[0]), c.get(AX[1])) == "SAME"][:8],
                     "examples_diff": [(c.get(AX[0]), c.get(AX[1])) for c in cs if kind(c.get(AX[0]), c.get(AX[1])) == "DIFF"][:8]}
    # (3) caption-space separability on the validation rows
    tp = np.load(os.path.join(cache, "text_part.f16.npy"), mmap_mode="r")
    X = np.stack([np.asarray(tp[r][1:5], dtype=np.float32) for r in val]); X /= np.linalg.norm(X, axis=-1, keepdims=True).clip(1e-6)
    kv = [kind((caps.get(str(ids[r])) or {}).get(AX[0]), (caps.get(str(ids[r])) or {}).get(AX[1])) for r in val]
    cos = lambda i, j: (X[:, i] * X[:, j]).sum(-1)
    sep = {}
    for nm, (i, j) in {"primary_secondary": (0, 1), "primary_activity": (0, 2), "primary_scene": (0, 3), "secondary_scene": (1, 3), "secondary_activity": (1, 2)}.items():
        c = cos(i, j)
        sep[nm] = {"all": round(float(c.mean()), 4), "SAME": round(float(c[[k == "SAME" for k in kv]].mean()), 4) if "SAME" in kv else None,
                   "DIFF": round(float(c[[k == "DIFF" for k in kv]].mean()), 4) if "DIFF" in kv else None}
    out["caption_cosine_validation"] = sep
    # (4) A3 secondary-axis pairs on the validation rows (scorer's noun rule)
    import a3_v2 as A
    import a3_v2_s2 as W
    els = {ax: [W.elements_s2((caps.get(str(ids[r])) or {}).get(ax, "") or "", "noun") for r in val] for ax in AX[:2]}
    N = len(val); max_df = 0.20
    def share_mat(E):
        cnt = collections.Counter(w for s in E for w in s); ok = {w for w, c in cnt.items() if c / N <= max_df}
        El = [s & ok for s in E]; S = np.zeros((N, N), dtype=bool)
        for i in range(N):
            if El[i]:
                for j in range(i + 1, N):
                    if El[i] & El[j]:
                        S[i, j] = True
        return S
    Sp, Ss = share_mat(els[AX[0]]), share_mat(els[AX[1]])
    kvn = np.array(kv)
    both_diff = (kvn[:, None] == "DIFF") & (kvn[None, :] == "DIFF")
    out["pairs_validation"] = {"secondary_pairs": int(Ss.sum()), "primary_pairs": int(Sp.sum()),
                               "secondary_pairs_also_sharing_primary": int((Ss & Sp).sum()),
                               "share_secondary_pairs_also_primary": round(float((Ss & Sp).sum() / max(Ss.sum(), 1)), 4),
                               "secondary_pairs_both_DIFF": int((Ss & both_diff).sum())}
    # (5) filtered caption file: blank the secondary phrase of SAME images (all rows of the caption file)
    fout = os.path.join(os.path.dirname(os.path.abspath(a.out)), f"captions_s2v3_{a.dataset}_secondary_DIFF_only.jsonl")
    nb = 0
    with open(fout, "w") as f:
        for line in open(os.path.join(cache, "captions_s2v3.jsonl")):
            r = json.loads(line); key = "codebook_texts" if "codebook_texts" in r else "descriptions"
            c = dict(r.get(key) or {})
            if kind(c.get(AX[0]), c.get(AX[1])) != "DIFF":
                c[AX[1]] = ""; nb += 1
            r[key] = c; f.write(json.dumps(r) + "\n")
    out["filtered_caption_file"] = {"path": fout, "blanked_rows": nb}
    # (2) COCO groundability
    if a.dataset == "coco":
        inst = json.load(open("/home/yschoi/GroundedDNA/dataset/MSCOCO/annotations/instances_train2014.json"))
        cat = {c["id"]: c["name"] for c in inst["categories"]}
        names = {}
        for n in cat.values():
            names[n] = n; names[n + "s"] = n; names[n.split()[-1]] = n
        fn2id = {im["file_name"]: im["id"] for im in inst["images"]}
        gt = collections.defaultdict(set)
        for an in inst["annotations"]:
            gt[an["image_id"]].add(cat[an["category_id"]])
        res = {}
        for ax in AX[:2]:
            hit = tot = 0
            for r in val:
                c = caps.get(str(ids[r])) or {}; h = head_noun(c.get(ax, "") or "")
                n = names.get(h or "")
                if n is None:
                    continue
                tot += 1; hit += int(n in gt[fn2id.get(os.path.basename(str(ids[r])), -1)])
            res[ax] = {"head_is_coco_category": tot, "present_in_gt": hit, "share_present": round(hit / max(tot, 1), 4),
                       "share_rows_with_category_head": round(tot / len(val), 4)}
        out["coco_groundability_validation"] = res
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: out[k] for k in out if k not in ("train",)}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
