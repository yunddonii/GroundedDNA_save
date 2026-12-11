"""Natural-language labels of the three datasets: categorisation and a search for a concept that could replace the secondary-object axis
(2026-10-19, user request; labels used for ANALYSIS only, never as a training input).

Per dataset (cache training rows = opt_train_rows, held-out rows = train_all - opt; labels from setting1/train.txt by image path):
  (1) taxonomy: every label is assigned one concept type — OBJECT (countable thing), PERSON_ATTR (who: gender / age / group),
      STUFF (amorphous surface or material: sky, cloud, water, grass, snow, rock, vegetation), PLACE (landform or setting: beach, lake,
      sea, river, mountain, road, indoor, built structures), TIME_LIGHT (night, sunset), PHOTO (reflection, portrait framing);
      frequency of each label and type, share of image pairs made relevant by each type;
  (2) caption coverage: for images carrying a label, the share whose S2 caption of each axis (primary / secondary / activity / scene)
      mentions the label's concept (word list below) and the share mentioned by NO axis;
  (3) image predictability: per label, AUC of a logistic probe from frozen-CLIP global features (train -> held-out);
  (4) deployed-code carriage (COCO, NUS; K64apG0 finals and the matched OFF, seeds 42-44): per label and slot, the normalised mutual
      information I(label; slot codon) / H(label) on the held-out rows minus its value for shuffled labels (plug-in bias); the best slot per label.
Usage: label_concepts.py --dataset coco|nus|flickr --out OUT.json [--codes]
"""
import argparse, collections, json, math, os, re, sys
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, os.path.join(TD, "stagePD")); sys.path.insert(0, os.path.join(TD, "stageS0"))
C = "/home/yschoi/gdna_cache_dense"; DS = "/home/yschoi/GroundedDNA/dataset"
CACHE = {"coco": f"{C}/mscoco_clip_tokens_s1_s2cap", "nus": f"{C}/nuswide_clip_tokens_s1_s2cap", "flickr": f"{C}/flickr25k_clip_tokens_s1_s2cap"}
SPLIT = {"coco": f"{DS}/MSCOCO/setting1/train.txt", "nus": f"{DS}/NUSWIDE/setting1/train.txt", "flickr": f"{DS}/Flickr25k/setting1/train.txt"}
AX = ["C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_scene_type"]
WORD = re.compile(r"[A-Za-z]+")
PEOPLE = "person people man men woman women boy boys girl girls child children kid kids crowd couple family group player players lady ladies guy guys baby babies toddler skier skiers surfer surfers rider riders skateboarder snowboarder pedestrian pedestrians audience spectators bride groom student students worker workers soldier soldiers".split()
ANIMALS = "animal animals dog dogs puppy cat cats kitten bird birds horse horses cow cows sheep elephant elephants bear bears zebra zebras giraffe giraffes duck ducks seagull deer squirrel fish insect butterfly lion tiger monkey goat goats pig pigs chicken".split()
VEHICLES = "car cars taxi bus buses train trains bicycle bicycles bike bikes motorcycle motorcycles motorbike boat boats ship ships airplane airplanes plane planes jet truck trucks vehicle vehicles van tram".split()
FLICKR = {  # label: (type, words) in the empirical column order
    "people": ("PERSON_ATTR", PEOPLE), "plant_life": ("STUFF", "plant plants tree trees flower flowers grass bush bushes leaves foliage vegetation garden forest".split()),
    "car": ("OBJECT", "car cars taxi".split()), "portrait": ("PHOTO", "portrait face closeup headshot selfie".split()),
    "female": ("PERSON_ATTR", "woman women girl girls lady ladies female mother bride".split()),
    "indoor": ("PLACE", "indoor indoors room kitchen bedroom office restaurant interior inside bathroom hall".split()),
    "night": ("TIME_LIGHT", "night nighttime dark evening".split()), "baby": ("PERSON_ATTR", "baby babies infant toddler".split()),
    "structures": ("PLACE", "building buildings bridge tower house houses architecture church structure castle monument wall cathedral".split()),
    "clouds": ("STUFF", "cloud clouds cloudy overcast".split()), "tree": ("STUFF", "tree trees".split()),
    "flower": ("OBJECT", "flower flowers blossom blossoms bloom".split()), "transport": ("OBJECT", VEHICLES),
    "animals": ("OBJECT", ANIMALS), "water": ("STUFF", "water sea ocean lake river pond waves wave".split()),
    "dog": ("OBJECT", "dog dogs puppy".split()), "sunset": ("TIME_LIGHT", "sunset sunrise dusk".split()),
    "male": ("PERSON_ATTR", "man men boy boys male father groom guy".split()),
    "food": ("OBJECT", "food meal plate dish cake fruit pizza sandwich bread dessert".split()),
    "sea": ("PLACE", "sea ocean beach waves coast shore".split()), "lake": ("PLACE", "lake pond".split()),
    "river": ("PLACE", "river stream creek canal".split()), "sky": ("STUFF", "sky".split()), "bird": ("OBJECT", "bird birds seagull duck ducks".split())}
NUS = {  # alphabetical
    "animal": ("OBJECT", ANIMALS), "beach": ("PLACE", "beach shore sand coast".split()),
    "buildings": ("PLACE", "building buildings house houses tower architecture city skyscraper skyscrapers".split()),
    "clouds": ("STUFF", "cloud clouds cloudy overcast".split()), "flowers": ("OBJECT", "flower flowers blossom blossoms bloom".split()),
    "grass": ("STUFF", "grass grassy lawn meadow".split()), "lake": ("PLACE", "lake pond".split()),
    "mountain": ("PLACE", "mountain mountains hill hills peak peaks".split()), "ocean": ("PLACE", "ocean sea".split()),
    "person": ("PERSON_ATTR", PEOPLE), "plants": ("STUFF", "plant plants bush bushes leaves foliage vegetation".split()),
    "reflection": ("PHOTO", "reflection reflections reflecting reflected mirror".split()), "road": ("PLACE", "road roads street streets highway".split()),
    "rocks": ("STUFF", "rock rocks boulder boulders stone stones cliff cliffs".split()), "sky": ("STUFF", "sky".split()),
    "snow": ("STUFF", "snow snowy ice icy".split()), "sunset": ("TIME_LIGHT", "sunset sunrise dusk".split()),
    "tree": ("STUFF", "tree trees".split()), "vehicle": ("OBJECT", VEHICLES), "water": ("STUFF", "water sea lake river ocean".split()),
    "window": ("OBJECT", "window windows".split())}


def coco_labels():
    inst = json.load(open(f"{DS}/MSCOCO/annotations/instances_train2014.json"))
    names = sorted(c["name"] for c in inst["categories"])
    return names


def mentions(text, words_):
    ws = {w.lower() for w in WORD.findall(text or "")}
    return any(w in ws for w in words_)


def auc_probe(Xtr, ytr, Xte, yte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    if ytr.sum() < 5 or yte.sum() < 2 or yte.sum() == len(yte):
        return None
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, C=0.5).fit(sc.transform(Xtr), ytr)
    return round(float(roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1])), 4)


def nmi_binary(y, codes):
    """I(y; code) / H(y), y binary."""
    n = len(y); py = y.mean()
    if py in (0, 1):
        return None
    hy = -(py * math.log(py) + (1 - py) * math.log(1 - py))
    I = 0.0
    for c in np.unique(codes):
        m = codes == c; pc = m.mean()
        for v in (0, 1):
            pj = ((y == v) & m).mean()
            if pj > 0:
                I += pj * math.log(pj / (pc * (py if v else 1 - py)))
    return I / hy


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=["coco", "nus", "flickr"]); ap.add_argument("--out", required=True)
    ap.add_argument("--codes", action="store_true"); a = ap.parse_args()
    cache = CACHE[a.dataset]; ids = json.load(open(os.path.join(cache, "image_ids.json")))
    opt = sorted(int(r) for r in np.load(os.path.join(cache, "opt_train_rows.npy")))
    val = sorted(set(int(r) for r in np.load(os.path.join(cache, "train_all_rows.npy"))) - set(opt))
    lab_by_path = {}
    for line in open(SPLIT[a.dataset]):
        p = line.split(); lab_by_path[p[0]] = np.array([int(x) for x in p[1:]], dtype=np.int64)
    if a.dataset == "coco":
        from d7_pointing import name_patterns, match_names
        names = coco_labels(); pats = name_patterns(names)
        tax = {n: ("OBJECT", None) for n in names}
        def mention(label, text):
            t = (text or "").lower()
            if label == "person":
                return mentions(t, PEOPLE)
            return label in match_names(t, names, pats)
    else:
        table = NUS if a.dataset == "nus" else FLICKR
        names = list(table.keys()); tax = table
        def mention(label, text):
            return mentions(text, table[label][1])
    caps = {}
    for line in open(os.path.join(cache, "captions_s2v3.jsonl")):
        r = json.loads(line); caps[str(r["image_id"])] = r.get("codebook_texts") or {}
    Ytr = np.stack([lab_by_path[str(ids[r])] for r in opt]); Yva = np.stack([lab_by_path[str(ids[r])] for r in val])
    assert Ytr.shape[1] == len(names), (Ytr.shape, len(names))
    vg = np.load(os.path.join(cache, "visual_global.f16.npy"), mmap_mode="r")
    Xtr, Xva = np.asarray(vg[opt], np.float32), np.asarray(vg[val], np.float32)
    out = {"dataset": a.dataset, "n_train": len(opt), "n_val": len(val), "labels": {}}
    for j, n in enumerate(names):
        has = np.where(Ytr[:, j] == 1)[0]
        cov = {}
        for ax in AX:
            cov[ax.split("_", 1)[1]] = round(float(np.mean([mention(n, (caps.get(str(ids[opt[i]])) or {}).get(ax, "")) for i in has])), 4) if len(has) else None
        none = round(float(np.mean([not any(mention(n, (caps.get(str(ids[opt[i]])) or {}).get(ax, "")) for ax in AX) for i in has])), 4) if len(has) else None
        out["labels"][n] = {"type": tax[n][0], "freq_train": round(float(Ytr[:, j].mean()), 4), "n_train": int(len(has)),
                            "axis_coverage": cov, "covered_by_no_axis": none, "probe_auc": auc_probe(Xtr, Ytr[:, j], Xva, Yva[:, j])}
    # type-level summary
    types = collections.defaultdict(list)
    for n, e in out["labels"].items():
        types[e["type"]].append(n)
    tsum = {}
    for t, ns in types.items():
        idx = [names.index(n) for n in ns]
        anyt = (Ytr[:, idx].sum(1) > 0)
        w = lambda key: float(np.average([out["labels"][n]["axis_coverage"][key] or 0 for n in ns], weights=[out["labels"][n]["n_train"] or 1 for n in ns]))
        tsum[t] = {"labels": ns, "share_images": round(float(anyt.mean()), 4),
                   "coverage_weighted": {k: round(w(k), 4) for k in ("primary_object", "secondary_object", "activity_or_relation", "scene_type")},
                   "covered_by_no_axis_weighted": round(float(np.average([out["labels"][n]["covered_by_no_axis"] or 0 for n in ns], weights=[out["labels"][n]["n_train"] or 1 for n in ns])), 4),
                   "probe_auc_mean": round(float(np.mean([out["labels"][n]["probe_auc"] for n in ns if out["labels"][n]["probe_auc"] is not None])), 4) if any(out["labels"][n]["probe_auc"] for n in ns) else None}
    out["types"] = tsum
    if a.codes and a.dataset in ("coco", "nus"):
        import seed_stability as SS, torch
        B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/eval_runs.txt"
        arms = {"coco": ("S2cK64apG0_N44", "S2cK64G0OFF_N44"), "nus": ("S2cK64apG0_N9", "S2cK64G0OFF_N9")}[a.dataset]
        dsn = {"coco": "coco", "nus": "nus"}[a.dataset]
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        out["code_nmi"] = {}
        for arm in arms:
            runs = sorted([(int(l.split()[2]), l.split()[3]) for l in open(B) if len(l.split()) == 4 and l.split()[0] == dsn and l.split()[1] == arm])
            per = []
            for s, rd in runs:
                rows, cw, cd, _ = SS.codes_for(rd, dev)
                assert rows == val, "held-out rows differ"
                codon = cd[:, :, 0] * 16 + cd[:, :, 1] * 4 + cd[:, :, 2]
                rng = np.random.default_rng(1234)
                perms = [rng.permutation(len(val)) for _ in range(5)]
                def corr(y, c):
                    v = nmi_binary(y, c)
                    if v is None:
                        return None
                    return v - float(np.mean([nmi_binary(y[pp], c) for pp in perms]))   # minus the shuffled-label value (plug-in bias)
                per.append([[corr(Yva[:, j], codon[:, m]) for m in range(5)] for j in range(len(names))])
            arr = np.array([[[np.nan if v is None else v for v in row] for row in p] for p in per], dtype=float)   # [seeds, labels, slots]
            mean = np.nanmean(arr, 0)
            out["code_nmi"][arm] = {n: {"per_slot_mean": [round(float(x), 4) for x in mean[j]], "best_slot": (int(np.nanargmax(mean[j])) if not np.all(np.isnan(mean[j])) else None)}
                                    for j, n in enumerate(names)}
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print(f"== {a.dataset}: types")
    for t, e in sorted(tsum.items(), key=lambda kv: -kv[1]["share_images"]):
        print(f"  {t:12s} images {e['share_images']:.2f}  coverage P/S/A/Sc {e['coverage_weighted']}  none {e['covered_by_no_axis_weighted']:.2f}  AUC {e['probe_auc_mean']}  labels {e['labels'][:8]}")


if __name__ == "__main__":
    main()
