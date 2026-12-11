"""Q2: COCO VLM axis captions (v6r3a) vs the human captions of the same opt_train image (9,000 images).

Outputs (refuse to overwrite): out/q2_coco_vlm_vs_human.json, out/q2_coco_vlm_vs_human.md
Support = a VLM content word (crude stem, ax_lex.stem) also appears in >= 1 / >= 2 of the 5 human captions.
Unsupported = in no human caption (hallucination PROXY: also counts synonyms / finer detail humans skip).
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ax_common as C  # noqa: E402
import ax_fieldstats as F  # noqa: E402
import ax_lex as L  # noqa: E402

NCAP = 5
AX = C.AXES["coco"]


def main():
    z = C.code_npz("coco")
    g_paths = list(z["g_paths"])
    caps = C.coco_human_captions(g_paths, list(z["q_paths"]))
    fields = C.vlm_rows("coco", z["g_rows"])
    N = len(g_paths)
    htags = [[L.tag(c) for c in caps[p][:NCAP]] for p in g_paths]
    # human per-image stem counts (#captions containing the stem) and class counts
    h_stem, h_obj, h_verb, h_setting, h_cons_first, h_cons_second = [], [], [], [], [], []
    for tl in htags:
        sc = collections.Counter(); oc = collections.Counter(); vc = collections.Counter(); st = collections.Counter()
        for t in tl:
            sc.update({L.stem(w) for w in t["tokens"] if L.is_content(w)})
            oc.update(set(t["objects"]))
            vc.update({b for b, _ in t["verbs"]})
            st.update(set(t["place"]) | set(t["stuff"]))
        h_stem.append(sc); h_obj.append(oc); h_verb.append(vc); h_setting.append(st)
        fc = collections.Counter(t["objects"][0] for t in tl if t["objects"])
        f = fc.most_common(1)[0][0] if fc and fc.most_common(1)[0][1] >= 2 else None
        h_cons_first.append(f)
        s2 = collections.Counter()
        for t in tl:
            nx = next((o for o in t["objects"] if o != f), None)
            if nx:
                s2[nx] += 1
        h_cons_second.append(s2.most_common(1)[0][0] if f and s2 and s2.most_common(1)[0][1] >= 2 else None)

    res = {"n_images": N, "axes": {}}
    for a in AX:
        strings = [f[a] for f in fields]
        tok_tot = sup1 = sup2 = 0
        field_all1 = field_any_uns = 0
        uns_words = collections.Counter()
        for i, s in enumerate(strings):
            st = [L.stem(w) for w in L.tokenize(s) if L.is_content(w)]
            st = list(dict.fromkeys(st))
            if not st:
                continue
            ok1 = [h_stem[i][x] >= 1 for x in st]
            ok2 = [h_stem[i][x] >= 2 for x in st]
            tok_tot += len(st); sup1 += sum(ok1); sup2 += sum(ok2)
            field_all1 += all(ok1)
            if not all(ok1):
                field_any_uns += 1
                uns_words.update(x for x, o in zip(st, ok1) if not o)
        ax = {"genericness": F.genericness(strings), "word_rates": F.word_rates(strings),
              "top_words": F.top_words(strings),
              "support": {"content_word_in_ge1_human_caption": C.r3(sup1 / tok_tot),
                          "content_word_in_ge2_human_captions": C.r3(sup2 / tok_tot),
                          "content_word_in_no_human_caption(halluc_proxy)": C.r3(1 - sup1 / tok_tot),
                          "field_all_words_supported_ge1": C.r3(field_all1 / N),
                          "field_with_ge1_unsupported_word": C.r3(field_any_uns / N),
                          "top_unsupported_stems": uns_words.most_common(25)}}
        if a in ("C_action",):
            ax["leakage"] = F.leakage(strings, "action")
        if a == "C_scene_type":
            ax["leakage"] = F.leakage(strings, "scene")
            ax["plain_backdrop_share"] = C.r3(sum(F.norm_phrase(s) == "plain backdrop" for s in strings) / N)
        res["axes"][a] = ax

    # ---------- class-level alignment
    prim = [F.head_class(f["C_primary_object"]) for f in fields]
    oth = [F.head_class(f["C_other_object"]) for f in fields]
    def share(xs):
        xs = list(xs)
        return C.r3(sum(xs) / len(xs)) if xs else None
    other_toks = [set(L.tokenize(f["C_other_object"])) for f in fields]
    part_fallback = [bool({L.lemma(w) for w in t} & L.BODY_PART) and oth[i] is None for i, t in enumerate(other_toks)]
    align = {
        "primary_head_has_object_class": share(p is not None for p in prim),
        "primary_class==human_consensus_first": share(prim[i] == h_cons_first[i] for i in range(N)
                                                      if prim[i] and h_cons_first[i]),
        "primary_class_named_by_ge2_humans": share(h_obj[i][prim[i]] >= 2 for i in range(N) if prim[i]),
        "primary_class_named_by_ge1_human": share(h_obj[i][prim[i]] >= 1 for i in range(N) if prim[i]),
        "other_head_has_object_class": share(o is not None for o in oth),
        "other_is_part_fallback(body/part word, no object)": share(part_fallback),
        "other_is_person": share(o == "person" for o in oth),
        "other_class_named_by_ge1_human": share(h_obj[i][oth[i]] >= 1 for i in range(N) if oth[i]),
        "other_class_named_by_ge2_humans": share(h_obj[i][oth[i]] >= 2 for i in range(N) if oth[i]),
        "other_class==human_consensus_second(when humans have one)":
            share(oth[i] == h_cons_second[i] for i in range(N) if oth[i] and h_cons_second[i]),
        "human_consensus_second_exists": share(s is not None for s in h_cons_second),
        "other_class_same_as_primary_class": share(oth[i] == prim[i] for i in range(N) if oth[i] and prim[i]),
    }
    # action verb vs human verbs
    act_base = []
    for f in fields:
        t = L.tag(f["C_action"])
        act_base.append(t["verbs"][0] if t["verbs"] else None)
    align["action_has_verb(rule)"] = share(b is not None for b in act_base)
    align["action_verb_in_ge1_human_caption"] = share(h_verb[i][act_base[i][0]] >= 1 for i in range(N)
                                                      if act_base[i])
    align["action_verb_in_ge2_human_captions"] = share(h_verb[i][act_base[i][0]] >= 2 for i in range(N)
                                                       if act_base[i])
    align["action_is_posture_class"] = share(b[1] == "posture" for b in act_base if b)
    align["action_is_state_class"] = share(b[1] == "state" for b in act_base if b)
    # scene vs human place/stuff
    sc_set = []
    for f in fields:
        t = L.tag(f["C_scene_type"])
        sc_set.append(set(t["place"]) | set(t["stuff"]))
    align["scene_has_place_or_stuff_word"] = share(bool(s) for s in sc_set)
    align["scene_place_or_stuff_word_in_ge1_human"] = share(any(h_setting[i][w] >= 1 for w in sc_set[i])
                                                            for i in range(N) if sc_set[i])
    align["human_ge2_place_or_stuff_exists"] = share(any(c >= 2 for c in h_setting[i].values()) for i in range(N))
    res["alignment"] = align
    res["cross_axis_overlap"] = F.cross_axis_overlap(fields, AX)
    res["primary_class_dist_top"] = collections.Counter(prim).most_common(15)
    res["other_class_dist_top"] = collections.Counter(oth).most_common(15)

    # ---------- pair splitting of VLM fields (same groupings as Q1)
    labels = z["g_labels"]; dna = z["g_dna"]
    groupings = {"same_label_set": C.group_ids([labels[i].tobytes() for i in range(N)]),
                 "same_exact_code(CURRENT s42)": C.group_ids([dna[i].tobytes() for i in range(N)]),
                 "all_pairs(reference)": [list(range(N))]}
    vals = F.field_values(fields, AX)
    res["pair_split"] = {g: {k: {kk: (C.r3(vv) if kk != "n_ordered_pairs" else vv)
                                 for kk, vv in C.pair_split(G, v).items()} for k, v in vals.items()}
                         for g, G in groupings.items()}
    # ---------- concept-level dependency between axes (VLM heads) and between human consensus contents
    heads = {k.replace("C_", "").replace(":head", ""): v for k, v in vals.items() if k.endswith(":head")}
    res["vlm_head_dependency"] = F.axis_dependency(heads, list(heads))
    hv = {"first_object": h_cons_first, "second_object": h_cons_second}
    def cons_top(counters):
        out = []
        for c in counters:
            if c and c.most_common(1)[0][1] >= 2:
                out.append(c.most_common(1)[0][0])
            else:
                out.append(None)
        return out
    hv["place_or_stuff"] = cons_top(h_setting)
    hv["verb"] = cons_top(h_verb)
    ag, col, cnt, rel = [], [], [], []
    for tl in htags:
        ag.append(collections.Counter(L.lemma(w) for t in tl for w in set(t["agegender"])))
        col.append(collections.Counter(w for t in tl for w in set(t["colour"])))
        cnt.append(collections.Counter(w for t in tl for w in set(t["count_exact"]) | set(t["count_vague"])))
        rel.append(collections.Counter(w for t in tl for w in set(t["rel_specific"])))
    hv["age_gender"] = cons_top(ag); hv["colour"] = cons_top(col); hv["count"] = cons_top(cnt)
    hv["prep_specific"] = cons_top(rel)
    res["human_dependency_on_first_object"] = {k: F.uncertainty_coef(h_cons_first, v) for k, v in hv.items()
                                               if k != "first_object"}
    res["human_dependency_pairs"] = F.axis_dependency(
        {k: hv[k] for k in ["first_object", "second_object", "place_or_stuff", "verb"]},
        ["first_object", "second_object", "place_or_stuff", "verb"])
    C.save_json("q2_coco_vlm_vs_human.json", res)

    md = ["# Q2 COCO VLM axis captions (v6r3a) vs human captions, opt_train 9,000 images\n"]
    for a, ax in res["axes"].items():
        g = ax["genericness"]
        md += [f"## {a}", f"distinct {g['n_distinct']} ({g['distinct_per_image']}/img), top1 {g['top1_share']}, "
               f"top10 {g['top10_share']}, top20 {g['top20_share']}, eff-n {g['effective_n(2^H)']}",
               "top: " + "; ".join(f"{k} {s}" for k, _, s in g["top"]),
               f"word rates: {ax['word_rates']}", f"support: {ax['support']}"]
        if "leakage" in ax:
            md.append(f"leakage: {ax['leakage']}")
        if "plain_backdrop_share" in ax:
            md.append(f"plain backdrop: {ax['plain_backdrop_share']}")
        md.append("")
    md += ["## alignment"] + [f"- {k}: {v}" for k, v in align.items()]
    md += ["", "## cross-axis overlap", f"{res['cross_axis_overlap']}", "",
           f"primary classes: {res['primary_class_dist_top']}", f"other classes: {res['other_class_dist_top']}", ""]
    for g, d in res["pair_split"].items():
        md += [f"### pair split {g}", "| value | cov | p_differ | split |", "|---|---|---|---|"]
        md += [f"| {k} | {v['cov']} | {v['p_differ']} | {v['split']} |" for k, v in d.items()]
    md += ["", "## concept dependency U(B|A) (observed / shuffled / diff)"]
    for name in ["vlm_head_dependency", "human_dependency_on_first_object", "human_dependency_pairs"]:
        md.append(f"### {name}")
        md += [f"- {k}: n={v.get('n')} U={v.get('U')} shuf={v.get('U_shuffled')} diff={v.get('U_minus_shuffled')}"
               for k, v in res[name].items()]
    C.save_text("q2_coco_vlm_vs_human.md", "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
