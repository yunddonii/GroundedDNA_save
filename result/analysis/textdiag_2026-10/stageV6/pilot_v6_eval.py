"""axes_v6 pilot evaluation (prereg stageV6/PREREGISTRATION.md addendum S, 2026-10-21; CPU; labels evaluation-only).

Inputs (one dataset): the 500-image axes_v6 pilot files in --dir (tools/qwen3_axes_v6.py, greedy and --sample_seed 1), the greedy v3
reference captions (captions_s2v3.jsonl of the s2cap cache) and the v3 sampled rerun of the same images (stagePD/diag6/pilot).
Fields (axes_v6): primary, slot 2 (condition on Flickr25K / NUS-WIDE, other_things on MS-COCO), action, scene. References (v3): primary,
secondary, activity, scene. Element rules (fixed in addendum S): primary / scene / v3 secondary = a3_v2_s2.elements_s2(noun) (the scorer's
noun rule); condition and action (and the v3 activity, for the same comparison) = a3_v2.content() minus colour words and "-ly" words;
other_things = head noun of each comma item. Cross-field overlap (G3) uses the noun rule on every field (other_things: its head nouns).
Measures as addendum O (pilot_slot2_eval.py helpers): failures, median length, top-phrase share, distinct elements, effective rank,
greedy-vs-sampled Jaccard, 5-fold CV AUC from cached visual_global; plus G3 pair overlaps, G6 pose-only share and the reported checks.
Usage: pilot_v6_eval.py --dataset flickr|nus|coco --dir DIR --out OUT.json
"""
import argparse, collections, json, os, re, sys

import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
for p in (TD, os.path.join(TD, "stageS2"), os.path.join(TD, "stageS0"), os.path.join(TD, "stagePD", "diag5"), os.path.join(TD, "stagePD", "diag6")):
    sys.path.insert(0, p)
import a3_v2 as A                                    # noqa: E402
import a3_v2_s2 as W                                 # noqa: E402
from validate_pilot import head_noun                 # noqa: E402
from pilot_slot2_eval import el_cond, el_list, erank, cv_auc, load_jsonl   # noqa: E402

C = "/home/yschoi/gdna_cache_dense"; DS = "/home/yschoi/GroundedDNA/dataset"
NAME = {"flickr": "flickr25k", "nus": "nuswide", "coco": "mscoco"}
S1 = {k: f"{C}/{v}_clip_tokens_s1" for k, v in NAME.items()}
S2CAP = {k: f"{C}/{v}_clip_tokens_s1_s2cap" for k, v in NAME.items()}
V3PILOT = os.path.join(TD, "stagePD", "diag6", "pilot")
SPLIT = {"coco": f"{DS}/MSCOCO/setting1/train.txt", "nus": f"{DS}/NUSWIDE/setting1/train.txt", "flickr": f"{DS}/Flickr25k/setting1/train.txt"}
LABELS = {"flickr": ["sky", "clouds", "sunset", "night"], "nus": ["sky", "clouds", "sunset"]}
SLOT2 = {"flickr": "C_condition", "nus": "C_condition", "coco": "C_other_things"}
LEN = {"C_primary_object": (1, 4), "C_condition": (2, 6), "C_other_things": (1, 4), "C_action": (1, 4), "C_scene_type": (2, 6),
       "C_other_object": (1, 3), "C_used_object": (1, 3)}  # words; list = items (S-3 single-object fields: 1-3 words)
POSE = set("stand stands standing stood sit sits sitting seated lie lies lying pose poses posing rest rests resting".split())
POSE_MOD = set("still upright flat alone together quietly calmly idle idly motionless straight tall up down side by and on".split())
PREP = set("on in at near beside behind under over next with along across against between toward towards into onto above below around "
           "inside outside through by from".split())
BANNED = set("silhouette silhouetted blurred blurry glowing lighting warm dramatic atmosphere mood moody close-up framed background none".split())
HUE = set("red orange yellow green blue purple pink brown black white gray grey beige tan cream ivory gold golden silver bronze navy teal "
          "turquoise maroon olive violet magenta cyan amber crimson scarlet lavender khaki colorful colourful multicolored".split())  # colour words (R3)


def el_noun(s):
    return set(W.elements_s2(str(s), "noun"))


def el_state(s):                      # condition / action: content words minus colour and -ly words (addendum O condition rule)
    return el_cond(s)


def n_items(s):
    return len([x for x in str(s).split(",") if x.strip()])


def pose_only(s):
    ws = A.WORD.findall(str(s).lower())
    return bool(ws) and any(w in POSE for w in ws) and all(w in POSE or w in POSE_MOD for w in ws)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=sorted(NAME)); ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--tag", default="axes_v6")
    ap.add_argument("--slot2_field", default=None, help="S-3: C_other_object / C_used_object (one object; head-noun rule, as one list item)")
    a = ap.parse_args(); ds = a.dataset; nm = NAME[ds]; s2f = a.slot2_field or SLOT2[ds]
    g6 = load_jsonl(os.path.join(a.dir, f"{nm}_{a.tag}_pilot.shard0of1.jsonl"))
    s6 = load_jsonl(os.path.join(a.dir, f"{nm}_{a.tag}_pilot_samp1.shard0of1.jsonl"))
    v3s = load_jsonl(os.path.join(V3PILOT, f"{nm}_s2v3_pilot_samp1.shard0of1.jsonl"))
    v3 = load_jsonl(os.path.join(S2CAP[ds], "captions_s2v3.jsonl"))
    for k, r in (("greedy", g6), ("sampled", s6), ("v3_sampled", v3s)):
        assert r is not None and len(r) == 500, (k, None if r is None else len(r))
    img = sorted(g6); assert set(img) == set(s6) == set(v3s), "pilot images differ from the S2 pilot images"
    assert all(i in v3 for i in img)
    shas = {r.get("prompt_sha256") for r in list(g6.values()) + list(s6.values())}; assert len(shas) == 1, shas
    ids = json.load(open(os.path.join(S1[ds], "image_ids.json"))); row = {str(x): i for i, x in enumerate(ids)}
    vg = np.load(os.path.join(S1[ds], "visual_global.f16.npy"), mmap_mode="r"); X = np.asarray(vg[[row[i] for i in img]], dtype=np.float32)
    txt = lambda run, f: [((run[i].get("codebook_texts") or {}).get(f, "") or "") for i in img]
    rule2 = el_state if s2f == "C_condition" else el_list                   # list rule = head noun per comma item (one item for S-3 fields)
    fields = {  # name: (greedy, sampled, element rule, axes_v6 field or None)
        "v6_primary": (txt(g6, "C_primary_object"), txt(s6, "C_primary_object"), el_noun, "C_primary_object"),
        "v6_slot2": (txt(g6, s2f), txt(s6, s2f), rule2, s2f),
        "v6_action": (txt(g6, "C_action"), txt(s6, "C_action"), el_state, "C_action"),
        "v6_scene": (txt(g6, "C_scene_type"), txt(s6, "C_scene_type"), el_noun, "C_scene_type"),
        "v3_primary": (txt(v3, "C_primary_object"), txt(v3s, "C_primary_object"), el_noun, None),
        "v3_secondary": (txt(v3, "C_secondary_object"), txt(v3s, "C_secondary_object"), el_noun, None),
        "v3_activity": (txt(v3, "C_activity_or_relation"), txt(v3s, "C_activity_or_relation"), el_state, None),
        "v3_scene": (txt(v3, "C_scene_type"), txt(v3s, "C_scene_type"), el_noun, None)}
    import dense_clip as DC
    bb = DC.load_backbone("cpu")
    feats = {k: DC.text_features(bb, [t if t else "." for t in g], "cpu").numpy() for k, (g, _, _, _) in fields.items()}
    out = {"dataset": ds, "tag": a.tag, "prompt_sha256": shas.pop(), "n": len(img), "slot2_field": s2f, "fields": {}}
    for k, (g, s, rule, f6) in fields.items():
        E, Es = [rule(t) for t in g], [rule(t) for t in s]
        e = {}
        if f6:
            e["rows_any_problem"] = round(sum("_problems" in g6[i] for i in img) / len(img), 4)
            e["rows_retried"] = round(sum("retry" in g6[i] for i in img) / len(img), 4)
            e["field_problem"] = round(sum(any(f6.lower() in str(x).lower() for x in g6[i].get("_problems", [])) for i in img) / len(img), 4)
            lens = [n_items(t) for t in g] if f6 == "C_other_things" else [len(t.split()) for t in g]
            e["median_length"] = float(np.median(lens)); e["length_unit"] = "items" if f6 == "C_other_things" else "words"
            lo, hi = LEN[f6]; e["length_range"] = [lo, hi]; e["share_outside_range"] = round(float(np.mean([not (lo <= x <= hi) for x in lens])), 4)
        else:
            e["median_length"] = float(np.median([len(t.split()) for t in g]))
        ph = collections.Counter(t.strip().lower() for t in g)
        e["top_phrases"] = ph.most_common(8); e["top_phrase_share"] = round(ph.most_common(1)[0][1] / len(g), 4)
        ec = collections.Counter(x for S in E for x in S); e["distinct_elements"] = len(ec); e["top_elements"] = ec.most_common(15)
        e["empty_element_share"] = round(sum(not S for S in E) / len(E), 4)
        e["erank"] = round(erank(feats[k].astype(np.float64)), 2)
        e["selfcons_jaccard"] = round(float(np.mean([len(x & y) / len(x | y) if (x | y) else 1.0 for x, y in zip(E, Es)])), 4)
        e["selfcons_exact"] = round(float(np.mean([x.strip().lower() == y.strip().lower() for x, y in zip(g, s)])), 4)
        e["probe"] = cv_auc(X, E)
        out["fields"][k] = e
    # G3: cross-field overlap on the same image (noun rule; other_things = its head nouns), every pair of axes_v6 local fields
    v6 = ["v6_primary", "v6_slot2", "v6_action", "v6_scene"]
    NE = {k: [(el_list(t) if fields[k][3] in ("C_other_things", "C_other_object", "C_used_object") else el_noun(t)) for t in fields[k][0]] for k in v6}
    CW = {k: [set(w for w in A.content(t)) for t in fields[k][0]] for k in v6}
    pairs = {}
    for x in range(4):
        for y in range(x + 1, 4):
            fa, fb = v6[x], v6[y]
            sh = [bool(p & q) for p, q in zip(NE[fa], NE[fb])]; shc = [bool(p & q) for p, q in zip(CW[fa], CW[fb])]
            ex = [(img[n], fields[fa][0][n], fields[fb][0][n]) for n in range(len(img)) if sh[n]][:6]
            pairs[f"{fa}~{fb}"] = {"noun_shared_share": round(float(np.mean(sh)), 4), "content_word_shared_share": round(float(np.mean(shc)), 4),
                                   "mean_cos": round(float((feats[fa] * feats[fb]).sum(1).mean()), 4), "examples": ex}
    out["pairs"] = pairs
    out["v3_pairs_reference"] = {f"{fa}~{fb}": round(float(np.mean([bool(el_noun(p) & el_noun(q)) for p, q in zip(fields[fa][0], fields[fb][0])])), 4)
                                 for fa, fb in (("v3_primary", "v3_secondary"), ("v3_primary", "v3_activity"), ("v3_primary", "v3_scene"),
                                                ("v3_secondary", "v3_activity"), ("v3_secondary", "v3_scene"), ("v3_activity", "v3_scene"))}
    # G6 and reported checks
    act = fields["v6_action"][0]
    out["action"] = {"pose_only_share": round(float(np.mean([pose_only(t) for t in act])), 4),
                     "v3_activity_pose_only_share": round(float(np.mean([pose_only(t) for t in fields["v3_activity"][0]])), 4),
                     "preposition_share": round(float(np.mean([any(w in PREP for w in A.WORD.findall(t.lower())) for t in act])), 4),
                     "a3_verb_rule_coverage": round(float(np.mean([bool(A.elements(t, "verb")) for t in act])), 4),
                     "names_primary_head": round(float(np.mean([(h := head_noun(p)) is not None and h in A.WORD.findall(t.lower())
                                                                for p, t in zip(fields["v6_primary"][0], act)])), 4)}
    allw = {i: [A.WORD.findall(((g6[i].get("codebook_texts") or {}).get(f, "") or "").lower()) for f in ("C_primary_object", s2f, "C_action", "C_scene_type")] for i in img}
    col = {i: [sum(w in HUE for w in ws) for ws in allw[i]] for i in img}
    out["colour"] = {"rows_more_than_one_colour_word": round(float(np.mean([sum(c) > 1 for c in col.values()])), 4),
                     "rows_colour_outside_primary": round(float(np.mean([sum(c[1:]) > 0 for c in col.values()])), 4),
                     "rows_with_colour_in_primary": round(float(np.mean([c[0] > 0 for c in col.values()])), 4)}
    out["banned_word_rows"] = round(float(np.mean([any(w in BANNED for ws in allw[i] for w in ws) for i in img])), 4)
    hp = [head_noun(t) or "" for t in fields["v6_primary"][0]]
    last = [(A.WORD.findall(t.lower()) or [""])[-1] for t in fields["v6_primary"][0]]
    out["primary_plural_share"] = round(float(np.mean([len(w) > 3 and w.endswith("s") and not w.endswith("ss") for w in last])), 4)
    out["primary_top_heads"] = collections.Counter(hp).most_common(15)
    # labels (evaluation-only)
    lab_by_path = {}
    for line in open(SPLIT[ds]):
        p = line.split(); lab_by_path[p[0]] = np.array([int(x) for x in p[1:]], dtype=np.int64)
    Y = np.stack([lab_by_path[i] for i in img])
    if ds in LABELS:
        import label_concepts as LC
        table = LC.FLICKR if ds == "flickr" else LC.NUS; names = list(table.keys())
        cov = {}
        for lab in LABELS[ds]:
            j = names.index(lab); y = Y[:, j].astype(bool); ws = table[lab][1]
            def m(texts):
                hit = np.array([LC.mentions(t.lower(), ws) for t in texts])
                return {"coverage": round(float(hit[y].mean()), 4) if y.any() else None, "precision": round(float(y[hit].mean()), 4) if hit.any() else None}
            cov[lab] = {"n_labelled": int(y.sum()), "v6_condition": m(fields["v6_slot2"][0]), "v6_scene": m(fields["v6_scene"][0])}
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
        rec, prec = [], []
        for n_, i in enumerate(img):
            per = collections.Counter(cat[an["category_id"]] for an in anns[fn2[os.path.basename(i)]])
            prim = [x for x in match_names(fields["v6_primary"][0][n_].lower(), names, pats) if x in per]
            others = set(per) - set(prim[:1]); t = fields["v6_slot2"][0][n_].lower(); named = set(match_names(t, names, pats))
            if re.search(r"\bperson|people\b", t):
                named.add("person")
            if others:
                rec.append(len(named & others) / len(others))
            if named:
                prec.append(len(named & set(per)) / len(named))
        out["coco_gt"] = {"recall_of_other_gt_categories": round(float(np.mean(rec)), 4), "n_images_with_other": len(rec),
                          "precision_named_categories": round(float(np.mean(prec)), 4) if prec else None}
    # gates (addendum S)
    F = out["fields"]
    G = {"G1": {k: {"rows_any_problem": F[k]["rows_any_problem"], "median_length": F[k]["median_length"], "range": F[k]["length_range"],
                    "pass": F[k]["rows_any_problem"] <= .01 and F[k]["length_range"][0] <= F[k]["median_length"] <= F[k]["length_range"][1]} for k in v6},
         "G2": {k: {"top_phrase_share": F[k]["top_phrase_share"], "distinct_elements": F[k]["distinct_elements"],
                    "pass": F[k]["top_phrase_share"] <= .30 and F[k]["distinct_elements"] >= 20} for k in v6},
         "G3": {k: {"noun_shared_share": v["noun_shared_share"], "pass": v["noun_shared_share"] <= .10} for k, v in pairs.items()},
         "G4": {"v6_slot2_jaccard": F["v6_slot2"]["selfcons_jaccard"], "v3_secondary_jaccard": F["v3_secondary"]["selfcons_jaccard"],
                "pass": F["v6_slot2"]["selfcons_jaccard"] >= F["v3_secondary"]["selfcons_jaccard"] + .10},
         "G5": {"v6_slot2_auc": F["v6_slot2"]["probe"]["mean_auc"], "v3_secondary_auc": F["v3_secondary"]["probe"]["mean_auc"],
                "pass": (F["v6_slot2"]["probe"]["mean_auc"] or 0) >= (F["v3_secondary"]["probe"]["mean_auc"] or 1)},
         "G6": {"pose_only_share": out["action"]["pose_only_share"], "pass": out["action"]["pose_only_share"] <= .50}}
    gpass = {g: (v["pass"] if "pass" in v else all(x["pass"] for x in v.values())) for g, v in G.items()}
    R = {"R1_jaccard_vs_v3": {k: {"v6": F[f"v6_{k}"]["selfcons_jaccard"], "v3": F[f"v3_{r}"]["selfcons_jaccard"],
                                  "ok": F[f"v6_{k}"]["selfcons_jaccard"] >= F[f"v3_{r}"]["selfcons_jaccard"] - .05}
                              for k, r in (("primary", "primary"), ("action", "activity"), ("scene", "scene"))},
         "R2_auc_vs_v3": {k: {"v6": F[f"v6_{k}"]["probe"]["mean_auc"], "v3": F[f"v3_{r}"]["probe"]["mean_auc"],
                              "ok": (F[f"v6_{k}"]["probe"]["mean_auc"] or 0) >= (F[f"v3_{r}"]["probe"]["mean_auc"] or 1) - .02}
                          for k, r in (("primary", "primary"), ("action", "activity"), ("scene", "scene"))},
         "R3_colour": {**out["colour"], "ok": out["colour"]["rows_more_than_one_colour_word"] <= .05 and out["colour"]["rows_colour_outside_primary"] <= .05},
         "R4_banned": {"rows": out["banned_word_rows"], "ok": out["banned_word_rows"] <= .02},
         "R5_action_preposition": {"share": out["action"]["preposition_share"], "ok": out["action"]["preposition_share"] <= .10}}
    out["gates"] = G; out["gate_pass"] = gpass; out["all_gates_pass"] = all(gpass.values()); out["reported_checks"] = R
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print(f"== {ds}  n={len(img)}  prompt {out['prompt_sha256'][:12]}")
    for k, e in F.items():
        print(f"  {k:13s} fail {e.get('rows_any_problem', '-')!s:6s} len {e['median_length']:.0f} top {e['top_phrase_share']:.3f} distinct {e['distinct_elements']:4d} "
              f"erank {e['erank']:6.1f} jac {e['selfcons_jaccard']:.3f} exact {e['selfcons_exact']:.3f} auc {e['probe']['mean_auc']} ({e['probe']['n_elements']})")
    for k, v in pairs.items():
        print(f"  {k:24s} noun-shared {v['noun_shared_share']:.3f} content-shared {v['content_word_shared_share']:.3f} cos {v['mean_cos']:.3f}")
    print(f"  v3 pairs (noun rule): {out['v3_pairs_reference']}")
    for k in ("action", "colour", "banned_word_rows", "primary_plural_share", "labels", "coco_gt", "gate_pass", "all_gates_pass"):
        if k in out:
            print(f"  {k}: {json.dumps(out[k], default=str)}")
    print("  reported checks: " + json.dumps({k: v.get("ok") if "ok" in v else {kk: vv["ok"] for kk, vv in v.items()} for k, v in R.items()}))


if __name__ == "__main__":
    main()
