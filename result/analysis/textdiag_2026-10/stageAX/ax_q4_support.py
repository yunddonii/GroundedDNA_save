"""Q4 support numbers (opt_train only; same rules as Q1-Q3).

(1) COCO human captions: per super-category of the consensus first object, share of images with a consensus
    activity verb / posture-or-state-only verbs / place-or-stuff / second object / age-gender (>= 2 of 5 captions).
(2) NUS / Flickr VLM: primary fields with no countable-object noun (top phrases); Flickr condition category by the
    (provisional) indoor / portrait labels; scene 'plain backdrop' by the same labels.
Outputs (refuse to overwrite): out/q4_support.json, out/q4_support.md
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
import sr_data  # noqa: E402  (constants only)


def coco_part():
    z = C.code_npz("coco")
    g = list(z["g_paths"])
    caps = C.coco_human_captions(g, list(z["q_paths"]))
    rows = collections.defaultdict(collections.Counter)
    for p in g:
        tl = [L.tag(c) for c in caps[p][:5]]
        fc = collections.Counter((t["objects"][0], t["obj_super"][0]) for t in tl if t["objects"])
        if not fc or fc.most_common(1)[0][1] < 2:
            continue
        (f, sup), _ = fc.most_common(1)[0]
        act = collections.Counter(b for t in tl for b in {b for b, c in t["verbs"] if c == "activity"})
        anyv = collections.Counter(b for t in tl for b in {b for b, _ in t["verbs"]})
        sett = collections.Counter(w for t in tl for w in set(t["place"]) | set(t["stuff"]))
        sec = collections.Counter()
        for t in tl:
            nx = next((o for o in t["objects"] if o != f), None)
            if nx:
                sec[nx] += 1
        ag = collections.Counter(w for t in tl for w in {L.lemma(x) for x in t["agegender"]})
        cnt = collections.Counter(w for t in tl for w in set(t["count_exact"]) | set(t["count_vague"]))
        r = rows[sup]
        r["n"] += 1
        r["activity_verb_ge2"] += bool(act) and act.most_common(1)[0][1] >= 2
        r["any_verb_ge2"] += bool(anyv) and anyv.most_common(1)[0][1] >= 2
        r["place_or_stuff_ge2"] += bool(sett) and sett.most_common(1)[0][1] >= 2
        r["second_object_ge2"] += bool(sec) and sec.most_common(1)[0][1] >= 2
        r["age_gender_ge2"] += bool(ag) and ag.most_common(1)[0][1] >= 2
        r["count_word_ge2"] += bool(cnt) and cnt.most_common(1)[0][1] >= 2
    out = {}
    for sup, r in sorted(rows.items(), key=lambda kv: -kv[1]["n"]):
        out[sup] = {"n": r["n"], **{k: C.r3(v / r["n"]) for k, v in r.items() if k != "n"}}
    return out


def nf_part(ds):
    z = C.code_npz(ds)
    fields = C.vlm_rows(ds, z["g_rows"])
    N = len(fields)
    cols = sr_data.NUS_COLUMNS if ds == "nus" else sr_data.FLICKR_COLUMNS
    lab = z["g_labels"].astype(bool)
    noobj = [F.norm_phrase(f["C_primary_object"]) for f in fields if not L.tag(f["C_primary_object"])["objects"]]
    out = {"primary_without_countable_noun": C.r3(len(noobj) / N),
           "top_phrases_without_countable_noun": collections.Counter(noobj).most_common(15)}
    cat = np.array([F.condition_category(f["C_condition"]) for f in fields])
    pb = np.array([F.norm_phrase(f["C_scene_type"]) == "plain backdrop" for f in fields])
    for name in ("indoor", "portrait", "sky", "night"):
        if name in cols:
            j = cols.index(name)
            out[f"label:{name}"] = {
                "n": int(lab[:, j].sum()),
                "light_only_cond|label": C.r3((cat[lab[:, j]] == "light_only").mean()),
                "light_only_cond|no_label": C.r3((cat[~lab[:, j]] == "light_only").mean()),
                "plain_backdrop|label": C.r3(pb[lab[:, j]].mean()),
                "plain_backdrop|no_label": C.r3(pb[~lab[:, j]].mean())}
    return out


def main():
    res = {"coco_by_first_object_super": coco_part(), "nus": nf_part("nus"), "flickr": nf_part("flickr")}
    C.save_json("q4_support.json", res)
    md = ["# Q4 support numbers\n", "## COCO human consensus by first-object super-category (>= 2 of 5)",
          "| super | n | activity verb | any verb | place/stuff | second obj | age/gender | count word |",
          "|---|---|---|---|---|---|---|---|"]
    for s, v in res["coco_by_first_object_super"].items():
        md.append(f"| {s} | {v['n']} | {v['activity_verb_ge2']} | {v['any_verb_ge2']} | {v['place_or_stuff_ge2']} | "
                  f"{v['second_object_ge2']} | {v['age_gender_ge2']} | {v['count_word_ge2']} |")
    for ds in ("nus", "flickr"):
        md += ["", f"## {ds}"] + [f"- {k}: {v}" for k, v in res[ds].items()]
    C.save_text("q4_support.md", "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
