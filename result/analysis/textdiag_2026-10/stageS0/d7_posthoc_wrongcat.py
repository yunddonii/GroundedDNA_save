"""D7a post-hoc control (NOT pre-registered; added 2026-10-09 after the shuffled-mask control showed a mild centre bias
for the dense features): category specificity within the same image.

For held-out COCO images with >= 2 eligible categories, the query of category c is scored against the mask of c
(right) and against the mask of another category c' of the SAME image (wrong). A feature that only finds "the salient
object" gives right ~ wrong; a category-specific feature gives right >> wrong. Mass ratio and AUC as in D7.
Usage: d7_posthoc_wrongcat.py --out d7_posthoc_wrongcat.json
"""
import argparse, json, os, re, sys
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dense_clip as DC  # noqa: E402
import d7_pointing as D7  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    from pycocotools.coco import COCO
    c = DC.CACHES["mscoco"]; ids = json.load(open(c + "/image_ids.json"))
    opt = set(np.load(c + "/opt_train_rows.npy").tolist()); rows = sorted(set(np.load(c + "/train_all_rows.npy").tolist()) - opt)
    cocos = {sp: COCO(D7.COCO_ANN.format(sp)) for sp in ("train", "val")}
    cat_name = {x["id"]: x["name"] for x in cocos["train"].loadCats(cocos["train"].getCatIds())}
    names = sorted(cat_name.values()); cat_ix = {n: i for i, n in enumerate(names)}
    items = []
    for r in rows:
        fn = os.path.basename(ids[r]); sp = "train" if "train2014" in fn else "val"; coco = cocos[sp]
        iid = int(re.search(r"_(\d+)\.jpg$", fn).group(1))
        by = {}
        for an in coco.loadAnns(coco.getAnnIds(imgIds=[iid], iscrowd=None)):
            m = coco.annToMask(an); k = cat_name[an["category_id"]]
            by[k] = np.maximum(by[k], m) if k in by else m
        covs = {k: D7.coverage(v) for k, v in by.items()}
        el = {k: cv for k, cv in covs.items() if 0.01 <= cv.mean() <= 0.80}
        if len(el) >= 2:
            items.append((r, el))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bb = DC.load_backbone(dev); tf = DC.transform()
    T = DC.text_features(bb, [f"a photo of a {n}." for n in names], dev).cpu().numpy()
    res = {"images": len(items), "note": "post-hoc control, not pre-registered"}
    per = {k: {"right": [], "wrong": [], "auc_right": [], "auc_wrong": []} for k in ("current", "clear", "value")}
    for s0 in range(0, len(items), 64):
        chunk = items[s0:s0 + 64]
        pix = torch.stack([tf(Image.open(DC.DATASET_ROOTS["mscoco"] + "/" + ids[r]).convert("RGB")) for r, _ in chunk]).to(dev)
        f = DC.patch_features(bb, pix)
        for k in per:
            Fk = F.normalize(f[k].float(), dim=-1).cpu().numpy()
            for i, (r, el) in enumerate(chunk):
                ks = sorted(el); rr, ww, ar, aw = [], [], [], []
                for cname in ks:
                    s = Fk[i] @ T[cat_ix[cname]]
                    _, _, ratio_r, auc_r = D7.metrics(s, el[cname])
                    others = [o for o in ks if o != cname]
                    vals = [D7.metrics(s, el[o]) for o in others]
                    rr.append(ratio_r); ww.append(float(np.mean([v[2] for v in vals])))
                    ar.append(auc_r); aw.append(float(np.nanmean([v[3] for v in vals])))
                per[k]["right"].append(rr); per[k]["wrong"].append(ww); per[k]["auc_right"].append(ar); per[k]["auc_wrong"].append(aw)
    for k, v in per.items():
        res[k] = {"ratio_right": D7.boot_ci(v["right"]), "ratio_wrong_same_image": D7.boot_ci(v["wrong"]),
                  "ratio_right_minus_wrong": D7.boot_ci([[x - y for x, y in zip(u, w)] for u, w in zip(v["right"], v["wrong"])]),
                  "auc_right": D7.boot_ci(v["auc_right"]), "auc_wrong_same_image": D7.boot_ci(v["auc_wrong"])}
        print(k, {m: res[k][m]["mean"] for m in res[k]}, "right-wrong CI", res[k]["ratio_right_minus_wrong"]["ci95"])
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
