"""Q3: NUS-WIDE / MIRFLICKR-25K VLM axis captions (v6r1), opt_train rows only (NUS 9,450, Flickr 4,500).

No human captions exist for these datasets. Labels (from the stageSR code npz, g_labels = opt_train rows) are used
only (a) to describe what retrieval rewards (label TYPES and frequencies) and (b) as grouping for within-label
splitting / sanity of the condition field. Flickr column names are PROVISIONAL (sr_data.FLICKR_COLUMNS note).
Outputs (refuse to overwrite): out/q3_nus_flickr_vlm.json, out/q3_nus_flickr_vlm.md
"""
import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ax_common as C  # noqa: E402
import ax_fieldstats as F  # noqa: E402
import ax_lex as L  # noqa: E402

sys.path.insert(0, C.SR)
import sr_data  # noqa: E402  (constants only: column names / groups; no split file is read here)

COLS = {"nus": sr_data.NUS_COLUMNS, "flickr": sr_data.FLICKR_COLUMNS}
COND_LABEL_WORDS = {  # label -> condition-field words that would express it (hand-written)
    "night": {"night", "nighttime", "dark", "dim", "evening"},
    "sunset": {"sunset", "sunrise", "dusk", "dawn", "golden"},
    "clouds": {"cloud", "clouds", "cloudy", "overcast"},
}
PERSON_LABEL_WORDS = {"female": {"woman", "women", "girl", "girls", "lady", "female"},
                      "male": {"man", "men", "boy", "boys", "guy", "male"},
                      "baby": {"baby", "babies", "infant", "toddler"}}


def analyse(ds):
    z = C.code_npz(ds)
    fields = C.vlm_rows(ds, z["g_rows"])
    N = len(fields)
    AX = C.AXES[ds]
    labels = z["g_labels"].astype(bool)
    cols = COLS[ds]
    assert labels.shape[1] == len(cols)
    res = {"n_images": N, "axes": {}}
    for a in AX:
        strings = [f[a] for f in fields]
        ax = {"genericness": F.genericness(strings), "word_rates": F.word_rates(strings),
              "top_words": F.top_words(strings)}
        if a == "C_action":
            ax["leakage"] = F.leakage(strings, "action")
            vb = [L.tag(s)["verbs"] for s in strings]
            ax["verb_class"] = {c: C.r3(sum(1 for v in vb if v and v[0][1] == c) / N)
                                for c in ("posture", "state", "activity")}
            ax["no_verb_rule"] = C.r3(sum(1 for v in vb if not v) / N)
        if a == "C_scene_type":
            ax["leakage"] = F.leakage(strings, "scene")
            ax["plain_backdrop_exact"] = C.r3(sum(F.norm_phrase(s) == "plain backdrop" for s in strings) / N)
            ax["contains_backdrop"] = C.r3(sum("backdrop" in s.lower() for s in strings) / N)
        if a == "C_condition":
            cat = [F.condition_category(s) for s in strings]
            cc = collections.Counter(cat)
            ax["category"] = {k: C.r3(v / N) for k, v in cc.most_common()}
            ax["top_by_category"] = {k: collections.Counter(F.norm_phrase(s) for s, c in zip(strings, cat) if c == k)
                                     .most_common(6) for k in cc}
        res["axes"][a] = ax
    # plain backdrop x condition
    pb = [F.norm_phrase(f["C_scene_type"]) == "plain backdrop" for f in fields]
    cat = [F.condition_category(f["C_condition"]) for f in fields]
    res["plain_backdrop_x_condition"] = {k: v for k, v in collections.Counter(c for c, p in zip(cat, pb) if p)
                                         .most_common()}
    # primary person share and action for non-person primaries
    prim = [F.head_class(f["C_primary_object"]) for f in fields]
    res["primary_head_class_top"] = collections.Counter(prim).most_common(15)
    res["primary_is_person"] = C.r3(sum(p == "person" for p in prim) / N)
    np_act = collections.Counter(F.norm_phrase(f["C_action"]) for f, p in zip(fields, prim) if p != "person")
    p_act = collections.Counter(F.norm_phrase(f["C_action"]) for f, p in zip(fields, prim) if p == "person")
    res["action_top_nonperson_primary"] = [(k, C.r3(v / sum(np_act.values()))) for k, v in np_act.most_common(10)]
    res["action_top_person_primary"] = [(k, C.r3(v / max(1, sum(p_act.values())))) for k, v in p_act.most_common(10)]
    res["cross_axis_overlap"] = F.cross_axis_overlap(fields, AX)

    # ---------- labels: what retrieval rewards (types and frequencies)
    freq = labels.mean(0)
    grp = sr_data.GROUPS[ds]
    gi = {g: [cols.index(c) for c in cs] for g, cs in grp.items()}
    res["labels"] = {
        "mean_labels_per_image": C.r3(labels.sum(1).mean()),
        "share_no_label": C.r3((labels.sum(1) == 0).mean()),
        "freq": {c: C.r3(f) for c, f in sorted(zip(cols, freq), key=lambda x: -x[1])},
        "share_ge1_object_group_label": C.r3(labels[:, gi["object"]].any(1).mean()),
        "share_ge1_scene_group_label": C.r3(labels[:, gi["scene"]].any(1).mean()),
        "share_only_scene_group_labels": C.r3((labels[:, gi["scene"]].any(1) & ~labels[:, gi["object"]].any(1)
                                               & ~labels[:, gi["ambiguous"]].any(1)).mean()),
        "groups(sr_data, provisional for flickr)": grp,
    }
    # condition field vs condition-type labels
    cond_tok = [set(L.tokenize(f["C_condition"])) for f in fields] if "C_condition" in AX else None
    cl = {}
    for lab, words in COND_LABEL_WORDS.items():
        if lab in cols:
            j = cols.index(lab)
            hit = np.array([bool(t & words) for t in cond_tok])
            cl[lab] = {"P(word|label)": C.r3(hit[labels[:, j]].mean()), "P(word|no label)": C.r3(hit[~labels[:, j]].mean()),
                       "n_label": int(labels[:, j].sum())}
    if "sky" in cols:
        j = cols.index("sky")
        sky = np.array([c == "sky" for c in cat])
        cl["sky(category)"] = {"P(sky cat|label)": C.r3(sky[labels[:, j]].mean()),
                               "P(sky cat|no label)": C.r3(sky[~labels[:, j]].mean()), "n_label": int(labels[:, j].sum())}
    if "indoor" in cols:
        j = cols.index("indoor")
        cl["indoor->plain_backdrop"] = {"P(pb|indoor)": C.r3(np.array(pb)[labels[:, j]].mean()),
                                        "P(pb|not indoor)": C.r3(np.array(pb)[~labels[:, j]].mean())}
    res["condition_vs_labels"] = cl
    # person-attribute labels vs primary field wording (Flickr)
    pl = {}
    prim_tok = [set(L.tokenize(f["C_primary_object"])) for f in fields]
    for lab, words in PERSON_LABEL_WORDS.items():
        if lab in cols:
            j = cols.index(lab)
            hit = np.array([bool(t & words) for t in prim_tok])
            pl[lab] = {"P(word in primary|label)": C.r3(hit[labels[:, j]].mean()),
                       "P(word in primary|no label)": C.r3(hit[~labels[:, j]].mean()), "n_label": int(labels[:, j].sum())}
    res["person_labels_vs_primary"] = pl

    # ---------- pair splitting + dependency
    vals = F.field_values(fields, AX)
    groupings = {"same_label_set": C.group_ids([labels[i].tobytes() for i in range(N)]),
                 "same_exact_code(CURRENT s42)": C.group_ids([z["g_dna"][i].tobytes() for i in range(N)]),
                 "all_pairs(reference)": [list(range(N))]}
    res["pair_split"] = {g: {k: {kk: (C.r3(vv) if kk != "n_ordered_pairs" else vv)
                                 for kk, vv in C.pair_split(G, v).items()} for k, v in vals.items()}
                         for g, G in groupings.items()}
    cg = groupings["same_exact_code(CURRENT s42)"]
    same_lab = tot = 0
    for g in cg:
        for a_ in range(len(g)):
            for b_ in range(a_ + 1, len(g)):
                tot += 1
                same_lab += np.array_equal(labels[g[a_]], labels[g[b_]])
    res["code_collisions"] = {"images_in_exact_code_groups": C.r3(sum(len(g) for g in cg) / N),
                              "n_groups": len(cg), "max_group": max(len(g) for g in cg),
                              "pair_same_label_set": C.r3(same_lab / tot)}
    res["label_groups"] = {"images_in_shared_label_set": C.r3(sum(len(g) for g in groupings["same_label_set"]) / N)}
    heads = {k.replace("C_", "").replace(":head", ""): v for k, v in vals.items() if k.endswith(":head")}
    res["vlm_head_dependency"] = F.axis_dependency(heads, list(heads))
    return res


def to_md(ds, res):
    md = [f"# Q3 {ds} VLM axis captions (opt_train {res['n_images']} images)\n"]
    for a, ax in res["axes"].items():
        g = ax["genericness"]
        md += [f"## {a}", f"distinct {g['n_distinct']} ({g['distinct_per_image']}/img), top1 {g['top1_share']}, "
               f"top10 {g['top10_share']}, top20 {g['top20_share']}, eff-n {g['effective_n(2^H)']}",
               "top: " + "; ".join(f"{k} {s}" for k, _, s in g["top"]), f"word rates: {ax['word_rates']}"]
        for k in ("leakage", "verb_class", "no_verb_rule", "plain_backdrop_exact", "contains_backdrop", "category",
                  "top_by_category"):
            if k in ax:
                md.append(f"{k}: {ax[k]}")
        md.append("")
    for k in ("plain_backdrop_x_condition", "primary_is_person", "primary_head_class_top",
              "action_top_nonperson_primary", "action_top_person_primary", "cross_axis_overlap", "labels",
              "condition_vs_labels", "person_labels_vs_primary", "code_collisions", "label_groups"):
        md.append(f"- {k}: {res[k]}")
    for g, d in res["pair_split"].items():
        md += ["", f"### pair split {g}", "| value | cov | p_differ | split |", "|---|---|---|---|"]
        md += [f"| {k} | {v['cov']} | {v['p_differ']} | {v['split']} |" for k, v in d.items()]
    md += ["", "### head dependency U(B|A)"]
    md += [f"- {k}: n={v.get('n')} U={v.get('U')} shuf={v.get('U_shuffled')} diff={v.get('U_minus_shuffled')}"
           for k, v in res["vlm_head_dependency"].items()]
    return md


def main():
    out = {ds: analyse(ds) for ds in ("nus", "flickr")}
    C.save_json("q3_nus_flickr_vlm.json", out)
    md = []
    for ds, r in out.items():
        md += to_md(ds, r) + [""]
    C.save_text("q3_nus_flickr_vlm.md", "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
