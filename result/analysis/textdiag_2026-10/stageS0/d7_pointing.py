"""D7a / D7b — MS-COCO pointing game for frozen CLIP patch features (Stage S0; rules in PREREGISTRATION.md).

D7a: every annotated category of each held-out image, query "a photo of a {category}.".
D7b: query = the image's cached C_primary_object caption embedding (text_part[:, 1]); target = union mask of the
     categories named in that caption (lower-case word match, +s/+es for single words, phrases for multi-word
     names, no synonyms).
Features: current / clear / value (dense_clip.py). Metrics: pointing hit (argmax patch has cov >= .5) and its
chance, mass ratio (softmax(s/.01)-weighted coverage / mean coverage), AUC (cov >= .5 vs cov == 0).
Controls: oracle score (= coverage) and masks shuffled across images. Bootstrap 95 % CI over images.
Writes d7_pointing.json and d7_targets.npz (D7b target coverage per row, for d7c_router_mass.py).
Usage: d7_pointing.py --out_dir <dir> [--batch 64]
"""
import argparse, json, os, re, sys, time
import numpy as np, torch, torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dense_clip as DC  # noqa: E402

COCO_ANN = "/home/yschoi/GroundedDNA/dataset/MSCOCO/annotations/instances_{}2014.json"
CAPTIONS = "/data/yschoi/dataset/deephashing/cache/mscoco_qwen3_v5b_trainset.jsonl"
TAU = 0.01
FEATS = ("current", "clear", "value")


def coverage(mask_hw):
    m = torch.from_numpy(mask_hw.astype(np.float32))[None, None]
    return F.adaptive_avg_pool2d(m, (14, 14)).flatten().numpy()          # [196], row-major = CLIP patch order


def metrics(score, cov):
    """score, cov: [196] numpy. Returns hit, chance, mass ratio, auc (nan if undefined)."""
    pos = cov >= 0.5; neg = cov == 0
    hit = float(pos[int(np.argmax(score))]); chance = float(pos.mean())
    w = np.exp((score - score.max()) / TAU); w /= w.sum()
    ratio = float((w * cov).sum() / max(cov.mean(), 1e-9))
    if pos.any() and neg.any():
        sp, sn = score[pos], score[neg]
        auc = float(((sp[:, None] > sn[None, :]).mean() + 0.5 * (sp[:, None] == sn[None, :]).mean()))
    else:
        auc = float("nan")
    return hit, chance, ratio, auc


def name_patterns(names):
    pats = {}
    for n in names:
        pats[n] = re.compile(r"\b" + re.escape(n) + r"(s|es)?\b")
    return pats


def match_names(text, names, pats):
    """Category names occurring in `text`. Multi-word names are matched first (longest first) and their
    spans removed, so "hot dog" does not also count as "dog" and "teddy bear" not as "bear"."""
    t = text.lower(); found = []
    for n in sorted([x for x in names if " " in x], key=len, reverse=True):
        if pats[n].search(t):
            found.append(n); t = pats[n].sub(" ", t)
    for n in [x for x in names if " " not in x]:
        if pats[n].search(t):
            found.append(n)
    return sorted(found)


def boot_ci(per_image_values, B=1000, seed=1234):
    """per_image_values: list of lists (pairs of one image). Mean over pairs; resample images."""
    rng = np.random.default_rng(seed)
    flat = [np.asarray(v, dtype=float) for v in per_image_values if len(v)]
    if not flat:
        return None
    n = len(flat)
    sums = np.array([np.nansum(v) for v in flat]); cnts = np.array([np.sum(~np.isnan(v)) for v in flat])
    est = sums.sum() / max(cnts.sum(), 1)
    bs = []
    for _ in range(B):
        ix = rng.integers(0, n, n); bs.append(sums[ix].sum() / max(cnts[ix].sum(), 1))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"mean": round(float(est), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)], "n_images": int(n), "n_pairs": int(cnts.sum())}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", required=True); ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    from pycocotools.coco import COCO
    t0 = time.time()
    c = DC.CACHES["mscoco"]; ids = json.load(open(c + "/image_ids.json"))
    opt = set(np.load(c + "/opt_train_rows.npy").tolist()); allr = np.load(c + "/train_all_rows.npy").tolist()
    rows = sorted(set(allr) - opt)
    cocos = {sp: COCO(COCO_ANN.format(sp)) for sp in ("train", "val")}
    cats = cocos["train"].loadCats(cocos["train"].getCatIds()); cat_name = {x["id"]: x["name"] for x in cats}
    names = sorted(cat_name.values()); pats = name_patterns(names)
    caps = {}
    for line in open(CAPTIONS):
        r = json.loads(line); caps[r["image_id"]] = (r.get("codebook_texts") or {}).get("C_primary_object", "")
    # per-row masks
    per_row = []
    for r in rows:
        fn = os.path.basename(ids[r]); sp = "train" if "train2014" in fn else "val"
        iid = int(re.search(r"_(\d+)\.jpg$", fn).group(1)); coco = cocos[sp]
        anns = coco.loadAnns(coco.getAnnIds(imgIds=[iid], iscrowd=None))
        by_cat = {}
        for an in anns:
            m = coco.annToMask(an)
            by_cat[an["category_id"]] = np.maximum(by_cat.get(an["category_id"], 0), m) if an["category_id"] in by_cat else m
        covs = {cat_name[k]: coverage(v) for k, v in by_cat.items()}
        cap = caps.get(ids[r], "").lower()
        named = match_names(cap, names, pats)
        tgt_names = [n for n in named if n in covs]
        tgt = None
        if tgt_names:
            tgt = np.max(np.stack([covs[n] for n in tgt_names]), axis=0)
        per_row.append({"row": r, "covs": covs, "caption": cap, "named": named, "target_names": tgt_names, "target": tgt})
    print(f"masks ready: {len(rows)} rows, {time.time()-t0:.0f}s", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bb = DC.load_backbone(dev); tf = DC.transform()
    T_cat = DC.text_features(bb, [f"a photo of a {n}." for n in names], dev).cpu().numpy(); cat_ix = {n: i for i, n in enumerate(names)}
    tp = np.load(c + "/text_part.f16.npy", mmap_mode="r")
    feats = {k: np.zeros((len(rows), 196, 512), np.float32) for k in FEATS}
    for s0 in range(0, len(rows), a.batch):
        chunk = rows[s0:s0 + a.batch]
        pix = torch.stack([tf(Image.open(DC.DATASET_ROOTS["mscoco"] + "/" + ids[r]).convert("RGB")) for r in chunk]).to(dev)
        f = DC.patch_features(bb, pix)
        for k in FEATS:
            feats[k][s0:s0 + len(chunk)] = F.normalize(f[k].float(), dim=-1).cpu().numpy()
    print(f"features ready {time.time()-t0:.0f}s", flush=True)
    rng = np.random.default_rng(1234)
    res = {"rows": len(rows), "tau": TAU, "features": list(FEATS)}
    # eligible pairs
    def eligible(cov):
        return cov is not None and 0.01 <= cov.mean() <= 0.80
    pairs_a = [[(n, cv) for n, cv in pr["covs"].items() if eligible(cv)] for pr in per_row]
    pairs_b = [[("caption", pr["target"])] if eligible(pr["target"]) else [] for pr in per_row]
    res["D7a_pairs"] = int(sum(len(p) for p in pairs_a)); res["D7a_images"] = int(sum(1 for p in pairs_a if p))
    res["D7b_caption_named_any_category"] = int(sum(1 for pr in per_row if pr["named"]))
    res["D7b_matched_annotated"] = int(sum(1 for pr in per_row if pr["target_names"]))
    res["D7b_eligible_images"] = int(sum(1 for p in pairs_b if p))
    # shuffled-mask control: for each image pick another image's pair list (same category name if present, else any)
    perm = rng.permutation(len(rows))
    out = {}
    for test, pairs in (("D7a", pairs_a), ("D7b", pairs_b)):
        for k in list(FEATS) + ["oracle", "shuffled_current", "shuffled_clear"]:
            H, C, R, A, EXC = [], [], [], [], []
            for i, plist in enumerate(pairs):
                h_, c_, r_, a_, e_ = [], [], [], [], []
                for name, cov in plist:
                    if test == "D7a":
                        t = T_cat[cat_ix[name]]
                    else:
                        t = np.asarray(tp[rows[i]][1], dtype=np.float32); t = t / np.linalg.norm(t)
                    if k == "oracle":
                        score = cov.copy()
                    elif k.startswith("shuffled_"):
                        score = feats[k.split("_", 1)[1]][i] @ t
                        j = perm[i]; other = pairs[j]
                        if not other:
                            continue
                        cov = other[0][1]
                    else:
                        score = feats[k][i] @ t
                    hh, cc, rr, aa = metrics(score, cov)
                    h_.append(hh); c_.append(cc); r_.append(rr); a_.append(aa); e_.append(hh - cc)
                H.append(h_); C.append(c_); R.append(r_); A.append(a_); EXC.append(e_)
            out[f"{test}/{k}"] = {"hit": boot_ci(H), "chance": boot_ci(C), "hit_minus_chance": boot_ci(EXC),
                                  "mass_ratio": boot_ci(R), "auc": boot_ci(A)}
            # keep per-image lists for paired differences
            out[f"{test}/{k}"]["_per_image"] = {"exc": EXC, "ratio": R, "auc": A}
    # paired differences clear - current and value - current (same pairs)
    for test in ("D7a", "D7b"):
        for k in ("clear", "value"):
            for met in ("exc", "ratio", "auc"):
                d = [[x - y for x, y in zip(u, v)] for u, v in zip(out[f"{test}/{k}"]["_per_image"][met], out[f"{test}/current"]["_per_image"][met])]
                out[f"{test}/{k}_minus_current/{met}"] = boot_ci(d)
    for key in list(out):
        if isinstance(out[key], dict):
            out[key].pop("_per_image", None)
    res["results"] = out
    # S1 pass rule (pre-registered)
    def lo(key): v = out.get(key); return v["ci95"][0] if v else float("nan")
    rule = {"D7a ratio diff CI>0": lo("D7a/clear_minus_current/ratio") > 0, "D7a hit-excess diff CI>0": lo("D7a/clear_minus_current/exc") > 0,
            "D7b ratio diff CI>0": lo("D7b/clear_minus_current/ratio") > 0, "clear D7a ratio CI>1": out["D7a/clear"]["mass_ratio"]["ci95"][0] > 1}
    rule["S1_pass"] = all(rule.values()); res["S1_pass_rule"] = rule
    json.dump(res, open(os.path.join(a.out_dir, "d7_pointing.json"), "w"), indent=1)
    tg_rows = [pr["row"] for pr, p in zip(per_row, pairs_b) if p]
    tg_cov = np.stack([pr["target"] for pr, p in zip(per_row, pairs_b) if p]) if tg_rows else np.zeros((0, 196))
    np.savez(os.path.join(a.out_dir, "d7_targets.npz"), rows=np.array(tg_rows), cov=tg_cov,
             names=np.array(["|".join(pr["target_names"]) for pr, p in zip(per_row, pairs_b) if p]))
    print(json.dumps({k: res[k] for k in res if k != "results"}, indent=1))
    for key in ("D7a/current", "D7a/clear", "D7a/value", "D7a/oracle", "D7a/shuffled_current", "D7b/current", "D7b/clear", "D7b/value"):
        v = out[key]; print(key, "hit-chance", v["hit_minus_chance"], "ratio", v["mass_ratio"], "auc", v["auc"])
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
