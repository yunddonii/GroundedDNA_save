"""Slot-2 axis pilots (prereg addendum O, 2026-10-20; CPU; labels evaluation-only).

Inputs (one dataset): the 500-image pilot jsonl files in --dir (tools/qwen3_s2_axes.py: v5c greedy / sampled, v3 sampled; COCO also v5o
greedy / sampled) and the greedy v3 reference captions (captions_s2v3.jsonl of the s2cap cache).
Fields measured (greedy vs sampled): v3 secondary, v3 scene, v3 primary (reference), v5c condition, v5c scene; COCO also v5o other_things,
v5o people. Element rules as pre-registered: condition = a3_v2.content() minus colour words and "-ly" words; other_things = head noun of
each comma item; people = the whole normalised phrase; secondary / scene / primary = a3_v2_s2.elements_s2(noun).
M1 failures + median words, M2 top-phrase share / distinct elements / effective rank (Roy & Vetterli, singular values of the centred CLIP
text features), M3 same-image cosine and shared elements with the scene, M4 greedy-vs-sampled Jaccard and exact agreement, M5 5-fold CV
one-vs-rest AUC from cached visual_global (15 most frequent elements with >= 10 positives), M6 label coverage / precision.
Then the scene option (A/B) and gates G1-G5 for flickr / nus. Usage: pilot_slot2_eval.py --dataset flickr|nus|coco --dir DIR --out OUT.json
"""
import argparse, collections, json, os, re, sys

import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
for p in (TD, os.path.join(TD, "stageS2"), os.path.join(TD, "stageS0"), os.path.join(TD, "stagePD", "diag5")):
    sys.path.insert(0, p)
import a3_v2 as A                                    # noqa: E402
import a3_v2_s2 as W                                 # noqa: E402
from validate_pilot import head_noun                 # noqa: E402

C = "/home/yschoi/gdna_cache_dense"; DS = "/home/yschoi/GroundedDNA/dataset"
NAME = {"flickr": "flickr25k", "nus": "nuswide", "coco": "mscoco"}
S1 = {k: f"{C}/{v}_clip_tokens_s1" for k, v in NAME.items()}
S2CAP = {k: f"{C}/{v}_clip_tokens_s1_s2cap" for k, v in NAME.items()}
SPLIT = {"coco": f"{DS}/MSCOCO/setting1/train.txt", "nus": f"{DS}/NUSWIDE/setting1/train.txt", "flickr": f"{DS}/Flickr25k/setting1/train.txt"}
COND_RE = {"sky": r"\bsky|skies\b", "cloud": r"\bcloud", "sun/sunset": r"\bsun(set|rise|light|ny)?\b|\bdusk\b|\bdawn\b|\btwilight\b",
           "night": r"\bnight|nighttime|evening\b", "weather": r"\brain|rainy|snowfall|snowing|fog|foggy|mist|misty|storm|overcast|cloudy\b",
           "light": r"\blight(s|ing)?\b|\blamp|\blit\b|\bdark\b|\bshade\b"}   # the 2026-10-20 condition-word regex (scratch scene_words.py)
LABELS = {"flickr": ["sky", "clouds", "sunset", "night"], "nus": ["sky", "clouds", "sunset"]}


def el_cond(s):
    return set(w for w in A.content(s) if w not in A.COLOUR and not w.endswith("ly"))


def el_list(s):
    out = set()
    for it in str(s).split(","):
        it = it.strip()
        if not it:
            continue
        h = head_noun(it)
        if not h:
            ws = A.content(it); h = ws[-1] if ws else None
        if h:
            out.add(A.norm(h.lower()))
    return out


def el_people(s):
    return {" ".join(A.norm(w) for w in A.WORD.findall(str(s).lower()))}


def el_noun(s):
    return set(W.elements_s2(str(s), "noun"))


def load_jsonl(path):
    if not os.path.exists(path):
        return None
    out = {}
    for line in open(path):
        r = json.loads(line); out[str(r["image_id"])] = r
    return out


def erank(X):
    X = X - X.mean(0, keepdims=True); s = np.linalg.svd(X, compute_uv=False); p = s / s.sum(); p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def cv_auc(X, sets, k=15, min_pos=10, folds=5, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    cnt = collections.Counter(e for s in sets for e in s)
    cand = [e for e, c in cnt.most_common() if min_pos <= c <= len(sets) - min_pos][:k]
    res = {}
    for e in cand:
        y = np.array([e in s for s in sets], dtype=int); pr = np.zeros(len(y))
        for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
            sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(max_iter=2000, C=0.5).fit(sc.transform(X[tr]), y[tr])
            pr[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        res[e] = round(float(roc_auc_score(y, pr)), 4)
    return {"mean_auc": round(float(np.mean(list(res.values()))), 4) if res else None, "n_elements": len(res), "per_element": res}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=sorted(NAME)); ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cond_tag", default="v5c", help="condition prompt version (amendment O-1: v5d)")
    ap.add_argument("--list_tag", default="v5o", help="COCO list prompt version (amendment O-1: v5p, no C_people)")
    a = ap.parse_args(); ds = a.dataset; nm = NAME[ds]
    F = lambda tag: load_jsonl(os.path.join(a.dir, f"{nm}_s2{tag}.shard0of1.jsonl"))
    runs = {"v5c": F(f"{a.cond_tag}_pilot"), "v5c_s": F(f"{a.cond_tag}_pilot_samp1"), "v3_s": F("v3_pilot_samp1"),
            "v5o": F(f"{a.list_tag}_pilot"), "v5o_s": F(f"{a.list_tag}_pilot_samp1")}   # keys keep the round-0 names; versions in out["versions"]
    v3 = load_jsonl(os.path.join(S2CAP[ds], "captions_s2v3.jsonl"))
    for k in ("v5c", "v5c_s", "v3_s"):
        assert runs[k] is not None and len(runs[k]) == 500, (k, None if runs[k] is None else len(runs[k]))
    if ds == "coco":
        for k in ("v5o", "v5o_s"):
            assert runs[k] is not None and len(runs[k]) == 500, (k, None if runs[k] is None else len(runs[k]))
    img = sorted(runs["v5c"]); assert set(img) == set(runs["v5c_s"]) == set(runs["v3_s"]) and all(i in v3 for i in img)
    ids = json.load(open(os.path.join(S1[ds], "image_ids.json"))); row = {str(x): i for i, x in enumerate(ids)}
    vg = np.load(os.path.join(S1[ds], "visual_global.f16.npy"), mmap_mode="r"); X = np.asarray(vg[[row[i] for i in img]], dtype=np.float32)
    txt = lambda run, f: [((run[i].get("codebook_texts") or {}).get(f, "") or "") for i in img]
    fields = {  # name: (greedy texts, sampled texts, rule, run for failures)
        "v3_primary": (txt(v3, "C_primary_object"), txt(runs["v3_s"], "C_primary_object"), el_noun, None),
        "v3_secondary": (txt(v3, "C_secondary_object"), txt(runs["v3_s"], "C_secondary_object"), el_noun, None),
        "v3_scene": (txt(v3, "C_scene_type"), txt(runs["v3_s"], "C_scene_type"), el_noun, None),
        "v5c_condition": (txt(runs["v5c"], "C_condition"), txt(runs["v5c_s"], "C_condition"), el_cond, "v5c"),
        "v5c_scene": (txt(runs["v5c"], "C_scene_type"), txt(runs["v5c_s"], "C_scene_type"), el_noun, "v5c")}
    if ds == "coco":
        fields["v5o_other_things"] = (txt(runs["v5o"], "C_other_things"), txt(runs["v5o_s"], "C_other_things"), el_list, "v5o")
        has_people = any("C_people" in (r.get("codebook_texts") or {}) for r in runs["v5o"].values())
        if has_people:
            fields["v5o_people"] = (txt(runs["v5o"], "C_people"), txt(runs["v5o_s"], "C_people"), el_people, "v5o")
        fields["v5o_scene"] = (txt(runs["v5o"], "C_scene_type"), txt(runs["v5o_s"], "C_scene_type"), el_noun, "v5o")
    import dense_clip as DC
    bb = DC.load_backbone("cpu")
    feats = {k: DC.text_features(bb, [t if t else "." for t in g], "cpu").numpy() for k, (g, _, _, _) in fields.items()}
    out = {"dataset": ds, "versions": {"condition": a.cond_tag, "list": a.list_tag}, "n": len(img), "runs": {k: (len(v) if v else None) for k, v in runs.items()}, "fields": {}}
    for k, (g, s, rule, run) in fields.items():
        E, Es = [rule(t) for t in g], [rule(t) for t in s]
        e = {}
        if run:
            rr = runs[run]; e["rows_any_problem"] = round(sum("_problems" in rr[i] for i in img) / len(img), 4)
            e["rows_retried"] = round(sum("retry" in rr[i] for i in img) / len(img), 4)
            e["field_problem"] = round(sum(any(k.split("_", 1)[1] in str(k2).lower() for k2 in rr[i].get("_problems", [])) for i in img) / len(img), 4)
        e["median_words"] = float(np.median([len(t.split()) for t in g]))
        ph = collections.Counter(t.strip().lower() for t in g)
        e["top_phrases"] = ph.most_common(8); e["top_phrase_share"] = round(ph.most_common(1)[0][1] / len(g), 4)
        ec = collections.Counter(x for S in E for x in S); e["distinct_elements"] = len(ec); e["top_elements"] = ec.most_common(15)
        e["empty_element_share"] = round(sum(not S for S in E) / len(E), 4)
        e["erank"] = round(erank(feats[k].astype(np.float64)), 2)
        jac = [len(x & y) / len(x | y) if (x | y) else 1.0 for x, y in zip(E, Es)]
        e["selfcons_jaccard"] = round(float(np.mean(jac)), 4)
        e["selfcons_exact"] = round(float(np.mean([x.strip().lower() == y.strip().lower() for x, y in zip(g, s)])), 4)
        e["probe"] = cv_auc(X, E)
        e["condition_word_share"] = round(float(np.mean([any(re.search(p, t.lower()) for p in COND_RE.values()) for t in g])), 4)
        out["fields"][k] = e
    # M3: same-image relations with the scene fields
    def rel(fa, fb):
        ca = (feats[fa] * feats[fb]).sum(1)
        Ea = [fields[fa][2](t) for t in fields[fa][0]]; Eb = [fields[fb][2](t) for t in fields[fb][0]]
        return {"mean_cos": round(float(ca.mean()), 4), "shared_element_share": round(float(np.mean([bool(x & y) for x, y in zip(Ea, Eb)])), 4)}
    pairs = [("v3_secondary", "v3_scene"), ("v3_secondary", "v3_primary"), ("v5c_condition", "v3_scene"), ("v5c_condition", "v5c_scene"),
             ("v5c_condition", "v3_primary"), ("v5c_scene", "v3_scene")]
    if ds == "coco":
        pairs += [("v5o_other_things", "v3_primary"), ("v5o_other_things", "v5o_scene"), ("v5o_other_things", "v3_secondary"), ("v5o_other_things", "v3_scene")]
        if "v5o_people" in fields:
            pairs += [("v5o_people", "v3_primary")]
    out["relations"] = {f"{x}~{y}": rel(x, y) for x, y in pairs}
    hv5 = [head_noun(t) for t in fields["v5c_scene"][0]]; hv3 = [head_noun(t) for t in fields["v3_scene"][0]]
    out["v5c_scene_keeps_v3_head"] = round(float(np.mean([x is not None and x == y for x, y in zip(hv5, hv3)])), 4)
    # M6 labels (evaluation-only)
    lab_by_path = {}
    for line in open(SPLIT[ds]):
        p = line.split(); lab_by_path[p[0]] = np.array([int(x) for x in p[1:]], dtype=np.int64)
    Y = np.stack([lab_by_path[i] for i in img])
    if ds in LABELS:
        import label_concepts as LC
        table = LC.FLICKR if ds == "flickr" else LC.NUS; names = list(table.keys())
        v3_local = [" | ".join((v3[i].get("codebook_texts") or {}).get(f, "") or "" for f in ["C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_scene_type"]) for i in img]
        v3_all = [x + " | " + ((v3[i].get("codebook_texts") or {}).get("C_global", "") or "") for x, i in zip(v3_local, img)]
        cov = {}
        for lab in LABELS[ds]:
            j = names.index(lab); y = Y[:, j].astype(bool); ws = table[lab][1]
            def m(texts):
                hit = np.array([LC.mentions(t.lower(), ws) for t in texts])
                return {"coverage": round(float(hit[y].mean()), 4) if y.any() else None, "precision": round(float(y[hit].mean()), 4) if hit.any() else None}
            cov[lab] = {"n_labelled": int(y.sum()), "v5c_condition": m(fields["v5c_condition"][0]), "v5c_scene": m(fields["v5c_scene"][0]),
                        "v3_scene": m(fields["v3_scene"][0]), "v3_any_local": m(v3_local), "v3_any_incl_global": m(v3_all)}
        out["labels"] = cov
    if ds == "coco":
        from d7_pointing import name_patterns, match_names
        inst = {sp: json.load(open(f"{DS}/MSCOCO/annotations/instances_{sp}2014.json")) for sp in ("train", "val")}
        cat = {c["id"]: c["name"] for c in inst["train"]["categories"]}; names = sorted(cat.values()); pats = name_patterns(names)
        fn2 = {im["file_name"]: (sp, im["id"]) for sp in ("train", "val") for im in inst[sp]["images"]}
        anns = collections.defaultdict(list)
        for sp in ("train", "val"):
            for an in inst[sp]["annotations"]:
                anns[(sp, an["image_id"])].append(an)
        rec = {"v5o_other_things": [], "v3_secondary": []}; prec = {"v5o_other_things": [], "v3_secondary": []}; pc = []
        for n_, i in enumerate(img):
            per = collections.Counter(cat[an["category_id"]] for an in anns[fn2[os.path.basename(i)]])
            prim = [x for x in match_names(fields["v3_primary"][0][n_].lower(), names, pats) if x in per]
            others = set(per) - set(prim[:1])
            for f in rec:
                t = fields[f][0][n_].lower(); named = set(match_names(t, names, pats))
                if f == "v5o_other_things" and re.search(r"\bperson|people\b", t):
                    named.add("person")
                if others:
                    rec[f].append(len(named & others) / len(others))
                if named:
                    prec[f].append(len(named & set(per)) / len(named))
            if "v5o_people" not in fields:
                continue
            npers = per.get("person", 0); g = "0" if npers == 0 else ("1" if npers == 1 else ("2" if npers == 2 else "3+"))
            t = fields["v5o_people"][0][n_].lower()
            v = "0" if re.search(r"\bno\b", t) else ("1" if re.search(r"\b(one|single|a|an)\b", t) else ("2" if re.search(r"\b(two|pair|couple)\b", t) else "3+"))
            pc.append((g, v))
        out["coco_gt"] = {f: {"recall_of_other_gt_categories": round(float(np.mean(rec[f])), 4), "n_images_with_other": len(rec[f]),
                              "precision_named_categories": round(float(np.mean(prec[f])), 4) if prec[f] else None} for f in rec}
        if pc:
            out["coco_gt"]["people_count_agreement"] = round(float(np.mean([g == v for g, v in pc])), 4)
            out["coco_gt"]["people_no_person_agreement"] = round(float(np.mean([(g == "0") == (v == "0") for g, v in pc])), 4)
            out["coco_gt"]["gt_person_share"] = round(float(np.mean([g != "0" for g, _ in pc])), 4)
    # scene option and gates (flickr / nus)
    if ds in ("flickr", "nus"):
        fs = out["fields"]; v5s, v3s, cond, sec = fs["v5c_scene"], fs["v3_scene"], fs["v5c_condition"], fs["v3_secondary"]
        optB = out["v5c_scene_keeps_v3_head"] >= .50 and v5s["selfcons_jaccard"] >= v3s["selfcons_jaccard"] - .05 and v5s["condition_word_share"] <= .05
        sc = "v5c_scene" if optB else "v3_scene"; r_c = out["relations"][f"v5c_condition~{sc}"]; r_s = out["relations"]["v3_secondary~v3_scene"]
        G = {"G1": {"rows_any_problem": cond["rows_any_problem"], "median_words": cond["median_words"],
                    "pass": cond["rows_any_problem"] <= .01 and 2 <= cond["median_words"] <= 6},
             "G2": {"top_phrase_share": cond["top_phrase_share"], "distinct_elements": cond["distinct_elements"],
                    "pass": cond["top_phrase_share"] <= .30 and cond["distinct_elements"] >= 20},
             "G3": {"cos_condition_scene": r_c["mean_cos"], "cos_secondary_scene_v3": r_s["mean_cos"], "shared_element_share": r_c["shared_element_share"],
                    "pass": r_c["mean_cos"] <= r_s["mean_cos"] + .05 and r_c["shared_element_share"] <= .10},
             "G4": {"jaccard_condition": cond["selfcons_jaccard"], "jaccard_secondary": sec["selfcons_jaccard"],
                    "pass": cond["selfcons_jaccard"] >= sec["selfcons_jaccard"] + .10},
             "G5": {"auc_condition": cond["probe"]["mean_auc"], "auc_secondary": sec["probe"]["mean_auc"],
                    "pass": (cond["probe"]["mean_auc"] or 0) >= (sec["probe"]["mean_auc"] or 1)}}
        out["scene_option"] = {"option": "B" if optB else "A", "scene_used": sc, "keeps_head": out["v5c_scene_keeps_v3_head"],
                               "v5c_scene_jaccard": v5s["selfcons_jaccard"], "v3_scene_jaccard": v3s["selfcons_jaccard"],
                               "v5c_scene_condition_word_share": v5s["condition_word_share"]}
        out["gates"] = G; out["all_pass"] = all(x["pass"] for x in G.values())
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print(f"== {ds}  n={len(img)}")
    for k, e in out["fields"].items():
        print(f"  {k:18s} fail {e.get('rows_any_problem', '-')!s:6s} words {e['median_words']:.0f} top {e['top_phrase_share']:.3f} distinct {e['distinct_elements']:4d} "
              f"erank {e['erank']:6.1f} jac {e['selfcons_jaccard']:.3f} exact {e['selfcons_exact']:.3f} auc {e['probe']['mean_auc']} ({e['probe']['n_elements']}) "
              f"condw {e['condition_word_share']:.3f}")
    for k, r in out["relations"].items():
        print(f"  {k:36s} cos {r['mean_cos']:.3f} shared {r['shared_element_share']:.3f}")
    for k in ("labels", "coco_gt", "scene_option", "gates", "all_pass"):
        if k in out:
            print(f"  {k}: {json.dumps(out[k], default=str)}")


if __name__ == "__main__":
    main()
