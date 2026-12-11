"""Router analysis (2026-10-22): COCO ground-truth target maps on the 14 x 14 patch grid for the held-out rows of a v6 COCO cache.

For every row in train_all_rows - opt_train_rows of the cache:
  primary  = union mask of the COCO categories named in the row's C_primary_object caption (d7_pointing.match_names; a person word of
             s2_person_checks.PERSON_RE counts as "person", needed because the r2 person rule writes "boy in yellow vest", not "person"),
  other    = same for C_other_object (slot-2 axis of the C1 prompt), with the primary categories removed (a separate object),
  fg       = union of all annotated instances,
  largest  = the largest annotated instance.
Coverage = fraction of each patch inside the mask (adaptive average pooling, CLIP row-major patch order).
Writes <out>.npz (rows, primary, other, fg, largest [n, 196] float32, NaN rows where undefined), <out>.json (counts) and <out>_names.json
(per row: the matched primary / other category names, used to pair images with disjoint primaries in the caption-swap control).
Usage: build_coco_targets.py --cache DIR --captions JSONL --out PREFIX
"""
import argparse, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TD, "stageS0")); sys.path.insert(0, os.path.join(TD, "stageV6"))
from d7_pointing import COCO_ANN, coverage, name_patterns, match_names  # noqa: E402
from s2_person_checks import PERSON_RE  # noqa: E402


def named_categories(text, names, pats):
    found = set(match_names(text or "", names, pats))
    if PERSON_RE.search((text or "").lower()):
        found.add("person")
    return sorted(found)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--captions", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    from pycocotools.coco import COCO
    ids = json.load(open(os.path.join(a.cache, "image_ids.json")))
    opt = set(np.load(os.path.join(a.cache, "opt_train_rows.npy")).tolist())
    rows = sorted(set(np.load(os.path.join(a.cache, "train_all_rows.npy")).tolist()) - opt)
    caps = {}
    for line in open(a.captions):
        r = json.loads(line); caps[r["image_id"]] = r.get("codebook_texts") or {}
    cocos = {sp: COCO(COCO_ANN.format(sp)) for sp in ("train", "val")}
    cat_name = {x["id"]: x["name"] for x in cocos["train"].loadCats(cocos["train"].getCatIds())}
    names = sorted(cat_name.values()); pats = name_patterns(names)
    n = len(rows); nan = np.full((n, 196), np.nan, np.float32)
    T = {k: nan.copy() for k in ("primary", "other", "fg", "largest")}
    names_out = []
    cnt = {"rows": n, "primary_named": 0, "primary_matched": 0, "other_named": 0, "other_matched": 0, "no_annotation": 0}
    for i, r in enumerate(rows):
        fn = os.path.basename(ids[r]); sp = "train" if "train2014" in fn else "val"
        iid = int(re.search(r"_(\d+)\.jpg$", fn).group(1)); coco = cocos[sp]
        anns = coco.loadAnns(coco.getAnnIds(imgIds=[iid], iscrowd=None))
        if not anns:
            cnt["no_annotation"] += 1; names_out.append({"row": int(r), "primary": [], "other": []}); continue
        by_cat, fg, big, big_area = {}, None, None, -1
        for an in anns:
            m = coco.annToMask(an)
            by_cat[cat_name[an["category_id"]]] = np.maximum(by_cat[cat_name[an["category_id"]]], m) if cat_name[an["category_id"]] in by_cat else m
            fg = m if fg is None else np.maximum(fg, m)
            if m.sum() > big_area:
                big, big_area = m, m.sum()
        T["fg"][i] = coverage(fg); T["largest"][i] = coverage(big)
        c = caps.get(ids[r], {})
        pn = named_categories(c.get("C_primary_object", ""), names, pats)
        on = [x for x in named_categories(c.get("C_other_object", ""), names, pats) if x not in pn]
        cnt["primary_named"] += bool(pn); cnt["other_named"] += bool(on)
        pm = [by_cat[x] for x in pn if x in by_cat]; om = [by_cat[x] for x in on if x in by_cat]
        if pm:
            cnt["primary_matched"] += 1; T["primary"][i] = coverage(np.max(np.stack(pm), axis=0))
        if om:
            cnt["other_matched"] += 1; T["other"][i] = coverage(np.max(np.stack(om), axis=0))
        names_out.append({"row": int(r), "primary": [x for x in pn if x in by_cat], "other": [x for x in on if x in by_cat]})
    np.savez_compressed(a.out + ".npz", rows=np.asarray(rows), **T)
    json.dump(cnt, open(a.out + ".json", "w"), indent=1); json.dump(names_out, open(a.out + "_names.json", "w")); print(json.dumps(cnt))


if __name__ == "__main__":
    main()
