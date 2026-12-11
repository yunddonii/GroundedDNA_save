"""COCO GT 'second object' targets (largest-area category other than the primary one; primary = the category named in the S2 primary caption,
else the largest). Rows = held-out rows of the S2 cache (source rows), coverage 1-80 %. Also writes per-row labels for the pair test.
Evaluation-only use of COCO labels."""
import collections, json, os, re, sys
import numpy as np
sys.path.insert(0, "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageS0")
from d7_pointing import coverage, name_patterns, match_names, COCO_ANN  # noqa: E402
from pycocotools.coco import COCO  # noqa: E402
C = "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_s2cap"; OUT = os.path.dirname(os.path.abspath(__file__))
ids = json.load(open(C + "/image_ids.json")); opt = set(np.load(C + "/opt_train_rows.npy").tolist())
rows = sorted(set(np.load(C + "/train_all_rows.npy").tolist()) - opt)
src = np.load(C + "/source_rows.npy") if os.path.exists(C + "/source_rows.npy") else None
cocos = {sp: COCO(COCO_ANN.format(sp)) for sp in ("train", "val")}
cat_name = {x["id"]: x["name"] for x in cocos["train"].loadCats(cocos["train"].getCatIds())}
names = sorted(cat_name.values()); pats = name_patterns(names)
caps = {}
for line in open(C + "/captions_s2v3.jsonl"):
    r = json.loads(line); caps[r["image_id"]] = r.get("codebook_texts") or {}
tr, tc, tn, lab = [], [], [], {}
for r in rows:
    fn = os.path.basename(ids[r]); sp = "train" if "train2014" in fn else "val"
    iid = int(re.search(r"_(\d+)\.jpg$", fn).group(1)); coco = cocos[sp]
    by_cat, area = {}, collections.Counter()
    for an in coco.loadAnns(coco.getAnnIds(imgIds=[iid], iscrowd=None)):
        m = coco.annToMask(an); k = cat_name[an["category_id"]]
        by_cat[k] = np.maximum(by_cat[k], m) if k in by_cat else m; area[k] += an["area"]
    named = [n for n in match_names(((caps.get(ids[r]) or {}).get("C_primary_object") or "").lower(), names, pats) if n in by_cat]
    prim = named[0] if named else (area.most_common(1)[0][0] if area else None)
    rest = [(k, v) for k, v in area.most_common() if k != prim]
    second = rest[0][0] if rest else None
    lab[int(r)] = {"primary": prim, "second": second}
    if second is not None:
        t = coverage(by_cat[second])
        if 0.01 <= t.mean() <= 0.80:
            tr.append(int(src[r]) if src is not None else int(r)); tc.append(t); tn.append(second)
np.savez(os.path.join(OUT, "targets_gt_second.npz"), rows=np.array(tr), cov=np.stack(tc), names=np.array(tn))
json.dump({str(k): v for k, v in lab.items()}, open(os.path.join(OUT, "gt_labels_val.json"), "w"))
print("gt second targets", len(tr), "rows with a second object", sum(v["second"] is not None for v in lab.values()), "of", len(lab))
