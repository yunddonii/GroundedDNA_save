"""Q2b: COCO opt_train - for each labelled class of an image, is it named by the human captions (>=1 / >=2 of 5) and
by our VLM fields (primary / other / any field)? Grouped by supercategory. Tells which labelled content text can
supply at all. Class -> canonical-noun map hand-written below (ax_lex canonical classes). 'tie' is a clothing word
in ax_lex, matched via the clothing list.
Outputs (refuse to overwrite): out/q2b_coco_label_recall.json, out/q2b_coco_label_recall.md
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ax_common as C  # noqa: E402
import ax_lex as L  # noqa: E402
from ax_q3b_label_collisions import COCO_NAMES, NAME2SUP  # noqa: E402

CANON = {"sports ball": "ball", "baseball bat": "bat", "baseball glove": "glove", "tennis racket": "racket",
         "wine glass": "glass", "fork": "utensil", "knife": "utensil", "spoon": "utensil", "dining table": "table",
         "potted plant": "plant", "cell phone": "phone", "suitcase": "luggage", "hair drier": "hair_drier",
         "teddy bear": "teddy_bear", "traffic light": "traffic_light", "fire hydrant": "fire_hydrant",
         "stop sign": "stop_sign", "parking meter": "parking_meter", "hot dog": "hot_dog"}


def names_in(t):
    s = set(t["objects"]) | set(t["clothing"])
    if "glass" in t["tokens"]:
        s.add("glass")
    return s


def main():
    z = C.code_npz("coco")
    g_paths = list(z["g_paths"])
    caps = C.coco_human_captions(g_paths, list(z["q_paths"]))
    fields = C.vlm_rows("coco", z["g_rows"])
    lab = z["g_labels"].astype(bool)
    tot = collections.Counter(); h1 = collections.Counter(); h2 = collections.Counter()
    vp = collections.Counter(); vo = collections.Counter(); va = collections.Counter()
    for i, p in enumerate(g_paths):
        hc = collections.Counter()
        for c in caps[p][:5]:
            hc.update(names_in(L.tag(c)))
        fp = names_in(L.tag(fields[i]["C_primary_object"]))
        fo = names_in(L.tag(fields[i]["C_other_object"]))
        fa = set()
        for a in C.AXES["coco"]:
            fa |= names_in(L.tag(fields[i][a]))
        for j in lab[i].nonzero()[0]:
            n = COCO_NAMES[j]
            cn = CANON.get(n, n.replace(" ", "_"))
            for key in (NAME2SUP[n], "_all"):
                tot[key] += 1
                h1[key] += hc[cn] >= 1; h2[key] += hc[cn] >= 2
                vp[key] += cn in fp; vo[key] += cn in fo; va[key] += cn in fa
    res = {k: {"n_label_instances": tot[k], "human_ge1": C.r3(h1[k] / tot[k]), "human_ge2": C.r3(h2[k] / tot[k]),
               "vlm_primary": C.r3(vp[k] / tot[k]), "vlm_other": C.r3(vo[k] / tot[k]),
               "vlm_any_field": C.r3(va[k] / tot[k])} for k in sorted(tot, key=lambda k: -tot[k])}
    C.save_json("q2b_coco_label_recall.json", res)
    md = ["# Q2b COCO: labelled classes named by human captions vs our VLM fields (opt_train)\n",
          "| supercat | label instances | human >=1 | human >=2 | VLM primary | VLM other | VLM any |",
          "|---|---|---|---|---|---|---|"]
    md += [f"| {k} | {v['n_label_instances']} | {v['human_ge1']} | {v['human_ge2']} | {v['vlm_primary']} | "
           f"{v['vlm_other']} | {v['vlm_any_field']} |" for k, v in res.items()]
    C.save_text("q2b_coco_label_recall.md", "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
