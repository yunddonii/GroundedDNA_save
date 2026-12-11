"""Targets for the router-mass reading on the S2 axes (2026-10-17 secondary-axis diagnosis; COCO labels evaluation-only).
For the held-out COCO rows of the S2 cache: target(primary) = union mask of the COCO categories named in the S2 C_primary_object
caption; target(secondary) = union mask of the categories named in C_secondary_object that are NOT named in C_primary_object.
Name matching and coverage pooling exactly as stageS0/d7_pointing.py (word match, +s/+es, phrases; 14x14 average pooling).
Rows kept when the target covers 1 %–80 % of the image. Writes targets_primary.npz and targets_secondary.npz (rows = SOURCE cache rows)."""
import json, os, re, sys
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
T = {"primary": ([], [], []), "secondary": ([], [], [])}
for r in rows:
    fn = os.path.basename(ids[r]); sp = "train" if "train2014" in fn else "val"
    iid = int(re.search(r"_(\d+)\.jpg$", fn).group(1)); coco = cocos[sp]
    by_cat = {}
    for an in coco.loadAnns(coco.getAnnIds(imgIds=[iid], iscrowd=None)):
        m = coco.annToMask(an); by_cat[an["category_id"]] = np.maximum(by_cat[an["category_id"]], m) if an["category_id"] in by_cat else m
    covs = {cat_name[k]: coverage(v) for k, v in by_cat.items()}
    c = caps.get(ids[r], {})
    n_p = [n for n in match_names((c.get("C_primary_object") or "").lower(), names, pats) if n in covs]
    n_s = [n for n in match_names((c.get("C_secondary_object") or "").lower(), names, pats) if n in covs and n not in n_p]
    for key, nm in (("primary", n_p), ("secondary", n_s)):
        if nm:
            t = np.max(np.stack([covs[n] for n in nm]), axis=0)
            if 0.01 <= t.mean() <= 0.80:
                T[key][0].append(int(src[r]) if src is not None else r); T[key][1].append(t); T[key][2].append("|".join(nm))
for key, (rr, cv, nm) in T.items():
    np.savez(os.path.join(OUT, f"targets_{key}.npz"), rows=np.array(rr), cov=np.stack(cv), names=np.array(nm))
    print(key, "rows", len(rr))
