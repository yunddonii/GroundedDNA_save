"""Q1: what COCO human captions (opt_train, 9,000 images, first 5 captions each) mention, and how consistently.

Outputs (refuse to overwrite): out/q1_coco_human.json, out/q1_coco_human.md, out/q1_examples.json
CPU only. Rules / word lists: ax_lex.py (hand-written; limits stated there and in the notes).
"""
import collections
import random
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import ax_common as C  # noqa: E402
import ax_lex as L  # noqa: E402

NCAP = 5


def caption_types(t):
    vcls = {c for _, c in t["verbs"]}
    sg = set(t["stuff_group"])
    ty = {
        "object_any": bool(t["objects"]),
        "person": "person" in t["obj_super"],
        "nonperson_object": any(s != "person" for s in t["obj_super"]),
        "two_plus_object_classes": len(set(t["objects"])) >= 2,
        "count_exact": bool(t["count_exact"]),
        "count_vague_or_collective": bool(t["count_vague"]),
        "count_any": bool(t["count_exact"] or t["count_vague"]),
        "colour": bool(t["colour"]),
        "material": bool(t["material"]),
        "size": bool(t["size"]),
        "pattern": bool(t["pattern"]),
        "age_gender_of_person": bool(t["agegender"]),
        "clothing": bool(t["clothing"]),
        "hair": "hair" in t["body"],
        "state_adjective": bool(t["state_adj"]),
        "subjective_adjective": bool(t["subjective"]),
        "verb_any": bool(t["verbs"]),
        "verb_activity": "activity" in vcls,
        "verb_posture": "posture" in vcls,
        "verb_state_participle": "state" in vcls,
        "posture_or_state_only": bool(vcls) and "activity" not in vcls,
        "sport_or_event_noun": bool(t["sport"] or t["event"]),
        "action_any(activity verb|sport|event)": "activity" in vcls or bool(t["sport"] or t["event"]),
        "prep_specific_spatial": bool(t["rel_specific"]),
        "prep_generic_on_in_at_by": bool(t["rel_generic"]),
        "prep_any_spatial": bool(t["rel_specific"] or t["rel_generic"]),
        "with": bool(t["with"]),
        "obj_obj_relation(any prep)": bool(t["obj_obj_rel"]),
        "obj_obj_relation(specific prep)": any(p in L.SPECIFIC_SPATIAL for p, _ in t["obj_obj_rel"]),
        "layout_word(background, air, corner..)": bool(t["layout"]),
        "place_noun": bool(t["place"]),
        "indoor_outdoor_word": bool(t["inout"]),
        "stuff_any": bool(t["stuff"]),
        "setting_any(place|stuff|in/out)": bool(t["place"] or t["stuff"] or t["inout"]),
        "condition(sky/weather/time/light)": bool(t["condition"]),
        "photo_word(photo, picture, close up..)": bool(t["photo"]),
    }
    for g in ["sky", "vegetation", "water", "snow_ice", "ground", "wall_fence", "terrain"]:
        ty[f"stuff:{g}"] = g in sg
    return ty


def caption_values(t):
    """Value-level content of one caption (set per type) for value consensus."""
    return {
        "object": set(t["objects"]),
        "place": set(t["place"]),
        "stuff": set(t["stuff"]),
        "stuff_group": set(t["stuff_group"]),
        "verb(any)": {b for b, _ in t["verbs"]},
        "verb(activity)": {b for b, c in t["verbs"] if c == "activity"},
        "sport_event": set(t["sport"]) | {L.lemma(e) for e in t["event"]},
        "colour": set(t["colour"]),
        "count_exact": set(t["count_exact"]),
        "count_any": set(t["count_exact"]) | set(t["count_vague"]),
        "prep_specific": set(t["rel_specific"]),
        "age_gender": {L.lemma(w) for w in t["agegender"]},
        "clothing": set(t["clothing"]),
        "layout": set(t["layout"]),
        "material": set(t["material"]),
        "obj_obj_rel": {f"{p}>{o}" for p, o in t["obj_obj_rel"]},
    }


def consensus_top(counter, k=2):
    """Top value named by >= k captions (ties: first in caption order), else None."""
    if not counter:
        return None
    v, c = counter.most_common(1)[0]
    return v if c >= k else None


def main():
    z = C.code_npz("coco")
    g_paths = list(z["g_paths"])
    caps = C.coco_human_captions(g_paths, list(z["q_paths"]))
    ncap_dist = collections.Counter(len(caps[p]) for p in g_paths)
    tags = [[L.tag(c) for c in caps[p][:NCAP]] for p in g_paths]
    N = len(g_paths)

    # ---------- type rates
    type_names = list(caption_types(tags[0][0]).keys())
    cap_hits = collections.Counter(); img2 = collections.Counter(); img3 = collections.Counter(); img1 = collections.Counter()
    ncaps = 0
    per_img_types = []
    for tl in tags:
        cnt = collections.Counter()
        for t in tl:
            ty = caption_types(t)
            ncaps += 1
            for k, v in ty.items():
                if v:
                    cap_hits[k] += 1; cnt[k] += 1
        per_img_types.append(cnt)
        for k in type_names:
            img1[k] += cnt[k] >= 1; img2[k] += cnt[k] >= 2; img3[k] += cnt[k] >= 3
    type_rates = {k: {"caption_share": C.r3(cap_hits[k] / ncaps), "img_ge1of5": C.r3(img1[k] / N),
                      "img_ge2of5": C.r3(img2[k] / N), "img_ge3of5": C.r3(img3[k] / N)} for k in type_names}
    # conditional: age/gender given a person is mentioned
    pc = sum(1 for tl in tags for t in tl if "person" in t["obj_super"])
    pag = sum(1 for tl in tags for t in tl if "person" in t["obj_super"] and t["agegender"])
    pcl = sum(1 for tl in tags for t in tl if "person" in t["obj_super"] and (t["clothing"] or "hair" in t["body"]))

    # ---------- value consensus (same value named by >= 2 captions)
    vtypes = list(caption_values(tags[0][0]).keys())
    img_val_counters = []
    for tl in tags:
        d = {k: collections.Counter() for k in vtypes}
        for t in tl:
            for k, vs in caption_values(t).items():
                for v in vs:
                    d[k][v] += 1
        img_val_counters.append(d)
    value_consensus = {}
    for k in vtypes:
        has = sum(1 for d in img_val_counters if d[k] and d[k].most_common(1)[0][1] >= 2)
        tot = collections.Counter()
        for d in img_val_counters:
            for v, c in d[k].items():
                if c >= 2:
                    tot[v] += 1
        value_consensus[k] = {"img_share_some_value_ge2of5": C.r3(has / N),
                              "n_distinct_consensus_values": len(tot),
                              "top_values": [(v, n, C.r3(n / N)) for v, n in tot.most_common(12)]}

    # ---------- objects per image
    per_cap_k = [len(set(t["objects"])) for tl in tags for t in tl]
    union_k = [len(set(o for t in tl for o in t["objects"])) for tl in tags]
    cons_k = [sum(1 for c in d["object"].values() if c >= 2) for d in img_val_counters]
    cons_k_np = [sum(1 for v, c in d["object"].items() if c >= 2 and v != "person") for d in img_val_counters]

    def dist(xs, cap=4):
        c = collections.Counter(min(x, cap) for x in xs)
        return {(f"{i}+" if i == cap else str(i)): C.r3(c[i] / len(xs)) for i in range(cap + 1)}
    objects_per_image = {
        "per_caption_distinct_classes": {"mean": C.r3(np.mean(per_cap_k)), "dist": dist(per_cap_k)},
        "per_image_union_classes": {"mean": C.r3(np.mean(union_k)), "median": float(np.median(union_k)),
                                    "dist": dist(union_k, 6)},
        "per_image_consensus_ge2_classes": {"mean": C.r3(np.mean(cons_k)), "dist": dist(cons_k)},
        "per_image_consensus_ge2_nonperson_classes": {"mean": C.r3(np.mean(cons_k_np)), "dist": dist(cons_k_np)},
    }

    # ---------- first / second object
    first_obj, second_obj = [], []
    for tl in tags:
        fc = collections.Counter(t["objects"][0] for t in tl if t["objects"])
        f = consensus_top(fc)
        first_obj.append(f)
        sc = collections.Counter()
        for t in tl:
            nxt = next((o for o in t["objects"] if o != f), None)
            if nxt is not None:
                sc[nxt] += 1
        second_obj.append(consensus_top(sc) if f is not None else None)
    by_first = collections.defaultdict(list)
    for i, f in enumerate(first_obj):
        if f is not None:
            by_first[f].append(i)
    within_first = []
    for f, idx in sorted(by_first.items(), key=lambda kv: -len(kv[1]))[:20]:
        sv = [second_obj[i] for i in idx if second_obj[i] is not None]
        c = collections.Counter(sv)
        gs = 1 - sum((n / len(sv)) ** 2 for n in c.values()) if sv else None
        within_first.append({"first": f, "n_img": len(idx), "second_coverage": C.r3(len(sv) / len(idx)),
                             "n_distinct_second": len(c), "gini_simpson_second": C.r3(gs),
                             "top_second": [(v, C.r3(n / len(sv))) for v, n in c.most_common(5)]})

    # ---------- pair splitting: per-image consensus values under 4 groupings
    def topval(k):
        return [consensus_top(d[k]) for d in img_val_counters]
    objset = []
    for d in img_val_counters:
        s = frozenset(v for v, c in d["object"].items() if c >= 2)
        objset.append(s if s else None)
    values = {
        "first_object": first_obj, "second_object": second_obj, "consensus_object_set": objset,
        "place": topval("place"), "stuff": topval("stuff"), "stuff_group": topval("stuff_group"),
        "verb(any)": topval("verb(any)"), "verb(activity)": topval("verb(activity)"),
        "sport_event": topval("sport_event"), "colour": topval("colour"), "count_exact": topval("count_exact"),
        "count_any": topval("count_any"), "prep_specific": topval("prep_specific"),
        "age_gender": topval("age_gender"), "clothing": topval("clothing"), "layout": topval("layout"),
        "material": topval("material"),
    }
    values["place_or_stuff"] = [p if p is not None else s for p, s in zip(values["place"], values["stuff"])]
    labels = z["g_labels"]; dna = z["g_dna"]
    groupings = {
        "same_first_object": C.group_ids(first_obj_key := [f if f is not None else ("none", i)
                                                           for i, f in enumerate(first_obj)]),
        "same_label_set": C.group_ids([labels[i].tobytes() for i in range(N)]),
        "same_exact_code(CURRENT s42)": C.group_ids([dna[i].tobytes() for i in range(N)]),
        "all_pairs(reference)": [list(range(N))],
    }
    split = {g: {k: {kk: C.r3(vv) if kk != "n_ordered_pairs" else vv for kk, vv in C.pair_split(G, v).items()}
                 for k, v in values.items()} for g, G in groupings.items()}
    # code-collision descriptives
    cg = groupings["same_exact_code(CURRENT s42)"]
    in_coll = sum(len(g) for g in cg)
    same_lab = tot = share_lab = 0
    for g in cg:
        for a in range(len(g)):
            for b in range(a + 1, len(g)):
                tot += 1
                same_lab += np.array_equal(labels[g[a]], labels[g[b]])
                share_lab += bool((labels[g[a]] & labels[g[b]]).any())
    collisions = {"images_in_exact_code_groups": C.r3(in_coll / N), "n_groups": len(cg),
                  "max_group": max(len(g) for g in cg), "pairs": tot,
                  "pair_same_label_set": C.r3(same_lab / tot), "pair_share_ge1_label": C.r3(share_lab / tot)}
    lg = groupings["same_label_set"]
    label_groups = {"images_in_shared_label_set": C.r3(sum(len(g) for g in lg) / N), "n_groups": len(lg)}

    # ---------- colour binding: noun right after a colour word
    bind = collections.Counter()
    for tl in tags:
        for t in tl:
            toks = t["tokens"]
            for i, w in enumerate(toks):
                if w in L.COLOUR and (w != "orange" or w in t["colour"]):
                    nxt = next((L.lemma(u) for u in toks[i + 1:i + 3] if L.lemma(u) in L.KNOWN), None)
                    if nxt is None:
                        bind["no_noun_within_2"] += 1
                    elif nxt in L.CLOTHING or nxt == "hair":
                        bind["clothing_or_hair"] += 1
                    elif nxt in L.FORM2OBJ:
                        bind["obj:" + L.FORM2OBJ[nxt][0]] += 1
                    elif nxt in L.STUFF or nxt in L.PLACE:
                        bind["stuff_or_place"] += 1
                    else:
                        bind["other"] += 1
    btot = sum(bind.values())
    colour_binding = {k: C.r3(v / btot) for k, v in bind.most_common()}

    # ---------- lexicon coverage residual
    cont = unc = 0
    for tl in tags:
        for t in tl:
            toks = t["tokens"]
            for i, w in enumerate(toks):
                if not L.is_content(w):
                    continue
                cont += 1
                lm = L.lemma(w)
                covered = (lm in L.KNOWN or w in L.COLOUR or w in L.MATERIAL or w in L.SIZE or w in L.AGE_ADJ
                           or w in L.STATE_ADJ or w in L.EXACT_COUNT or w in L.VAGUE_COUNT or w in L.PHOTO_WORDS
                           or w in L.CONDITION_WORDS or w in L.INOUT or w in ("orange", "glass") or w in L.SPORT
                           or lm in L.EVENT or w in L.LAYOUT or w in L.PATTERN or w in L.SUBJECTIVE
                           or L.verb_base(w, toks[i - 1] if i else ""))
                unc += not covered

    res = {"n_images": N, "captions_used_per_image": NCAP, "caption_count_dist": dict(ncap_dist),
           "type_rates": type_rates,
           "person_captions": {"n": pc, "age_gender_given_person": C.r3(pag / pc),
                               "clothing_or_hair_given_person": C.r3(pcl / pc)},
           "value_consensus": value_consensus, "objects_per_image": objects_per_image,
           "first_object_coverage": C.r3(sum(f is not None for f in first_obj) / N),
           "second_object_coverage": C.r3(sum(s is not None for s in second_obj) / N),
           "within_first_object": within_first, "pair_split": split, "code_collisions": collisions,
           "label_groups": label_groups, "colour_binding_next_noun": colour_binding,
           "lexicon_residual_content_token_share": C.r3(unc / cont)}
    C.save_json("q1_coco_human.json", res)

    # examples for manual review of the rules (opt_train only)
    rnd = random.Random(0)
    ex = []
    for i in rnd.sample(range(N), 25):
        ex.append({"captions": caps[g_paths[i]][:NCAP], "first": first_obj[i], "second": second_obj[i],
                   **{k: values[k][i] for k in ["place", "stuff", "verb(any)", "colour", "count_any",
                                                 "prep_specific", "age_gender"]},
                   "objset": sorted(objset[i]) if objset[i] else None})
    C.save_json("q1_examples.json", ex)

    # markdown digest
    md = ["# Q1 COCO human captions (opt_train 9,000 images x first 5 captions)\n",
          f"lexicon residual (content tokens not covered by any hand list): {res['lexicon_residual_content_token_share']}\n",
          "| type | caption share | img >=1/5 | img >=2/5 | img >=3/5 |", "|---|---|---|---|---|"]
    for k, v in type_rates.items():
        md.append(f"| {k} | {v['caption_share']} | {v['img_ge1of5']} | {v['img_ge2of5']} | {v['img_ge3of5']} |")
    md += ["", f"person captions: {res['person_captions']}", "", "## value consensus (same value in >= 2 of 5)",
           "| value type | img share | distinct | top values |", "|---|---|---|---|"]
    for k, v in value_consensus.items():
        md.append(f"| {k} | {v['img_share_some_value_ge2of5']} | {v['n_distinct_consensus_values']} | "
                  + ", ".join(f"{a}:{c}" for a, _, c in v["top_values"][:8]) + " |")
    md += ["", "## objects per image", f"{objects_per_image}", "",
           f"first object coverage {res['first_object_coverage']}, second {res['second_object_coverage']}", "",
           "| first | n | 2nd cov | distinct 2nd | GS | top 2nd |", "|---|---|---|---|---|---|"]
    for w in within_first:
        md.append(f"| {w['first']} | {w['n_img']} | {w['second_coverage']} | {w['n_distinct_second']} | "
                  f"{w['gini_simpson_second']} | {w['top_second']} |")
    md += ["", "## pair splitting (cov = both defined; p_differ | defined; split = defined & differ / all pairs)"]
    for g, d in split.items():
        md += [f"### {g} (ordered pairs {next(iter(d.values()))['n_ordered_pairs']})",
               "| value | cov | p_differ | split |", "|---|---|---|---|"]
        for k, v in d.items():
            md.append(f"| {k} | {v['cov']} | {v['p_differ']} | {v['split']} |")
    md += ["", f"code collisions: {collisions}", f"label groups: {label_groups}", "",
           f"colour binding (noun after colour word): {colour_binding}"]
    C.save_text("q1_coco_human.md", "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
