"""Q3b: which label TYPES differ inside exact-code collision pairs (CURRENT s42, opt_train gallery rows).

Purpose: describe what retrieval rewards that the current code merges. Labels come from the stageSR code npz
(g_labels = opt_train rows). COCO class names / supercategories are hand-written here (no annotation file is
opened); column order = alphabetical class name (sanity: 'person' must be the most frequent column).
Outputs (refuse to overwrite): out/q3b_label_collisions.json, out/q3b_label_collisions.md
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ax_common as C  # noqa: E402

sys.path.insert(0, C.SR)
import sr_data  # noqa: E402  (constants only)

COCO_SUPER = {
    "person": "person person",
    "vehicle": "bicycle car motorcycle airplane bus train truck boat",
    "outdoor": "traffic_light fire_hydrant stop_sign parking_meter bench",
    "animal": "bird cat dog horse sheep cow elephant bear zebra giraffe",
    "accessory": "backpack umbrella handbag tie suitcase",
    "sports": "frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket",
    "kitchen": "bottle wine_glass cup fork knife spoon bowl",
    "food": "banana apple sandwich orange broccoli carrot hot_dog pizza donut cake",
    "furniture": "chair couch potted_plant bed dining_table toilet",
    "electronic": "tv laptop mouse remote keyboard cell_phone",
    "appliance": "microwave oven toaster sink refrigerator",
    "indoor": "book clock vase scissors teddy_bear hair_drier toothbrush",
}
COCO_NAMES = sorted({n.replace("_", " ") for v in COCO_SUPER.values() for n in v.split()})
assert len(COCO_NAMES) == 80
NAME2SUP = {n.replace("_", " "): s for s, v in COCO_SUPER.items() for n in v.split()}

FLICKR_TYPES = {  # provisional column names (sr_data note)
    "person_attribute": ["people", "female", "male", "baby", "portrait"],
    "view_time_light": ["indoor", "night", "sunset"],
    "sky": ["sky", "clouds"],
    "water_body": ["water", "sea", "lake", "river"],
    "plant": ["plant_life", "tree", "flower"],
    "animal": ["animals", "dog", "bird"],
    "artifact": ["car", "transport", "structures", "food"],
}
NUS_TYPES = {
    "sky_time": ["sky", "clouds", "sunset"],
    "water_body": ["water", "lake", "ocean", "beach", "reflection"],
    "ground_terrain": ["grass", "mountain", "rocks", "snow", "road"],
    "plant": ["plants", "tree", "flowers"],
    "person": ["person"],
    "animal": ["animal"],
    "artifact": ["buildings", "vehicle", "window"],
}


def type_cols(ds, cols):
    if ds == "coco":
        groups = {}
        for j, n in enumerate(COCO_NAMES):
            groups.setdefault(NAME2SUP[n], []).append(j)
        return groups
    T = FLICKR_TYPES if ds == "flickr" else NUS_TYPES
    assert sorted(c for v in T.values() for c in v) == sorted(cols), ds
    return {t: [cols.index(c) for c in cs] for t, cs in T.items()}


def stats(lab, pairs_a, pairs_b, groups):
    out = {}
    da = lab[pairs_a] != lab[pairs_b]
    for t, js in groups.items():
        d = da[:, js]
        out[t] = {"share_pairs_ge1_differ": C.r3(d.any(1).mean()), "mean_n_differ": C.r3(d.sum(1).mean()),
                  "base_rate_img": C.r3(lab[:, js].any(1).mean())}
    out["_any"] = {"share_pairs_ge1_differ": C.r3(da.any(1).mean()), "mean_n_differ": C.r3(da.sum(1).mean())}
    return out


def main():
    res = {}
    rng = np.random.default_rng(0)
    for ds in ("coco", "nus", "flickr"):
        z = C.code_npz(ds)
        lab = z["g_labels"].astype(bool)
        cols = COCO_NAMES if ds == "coco" else (sr_data.NUS_COLUMNS if ds == "nus" else sr_data.FLICKR_COLUMNS)
        freq = lab.mean(0)
        if ds == "coco":
            assert cols[int(freq.argmax())] == "person", "COCO column order check failed"
        groups = type_cols(ds, cols)
        dna = z["g_dna"]
        G = C.group_ids([dna[i].tobytes() for i in range(len(dna))])
        a, b = [], []
        for g in G:
            for x in range(len(g)):
                for y in range(x + 1, len(g)):
                    a.append(g[x]); b.append(g[y])
        a = np.array(a); b = np.array(b)
        ra = rng.integers(0, len(lab), 200000); rb = rng.integers(0, len(lab), 200000)
        keep = ra != rb
        res[ds] = {"n_collision_pairs": int(len(a)),
                   "collision_pairs": stats(lab, a, b, groups),
                   "random_pairs": stats(lab, ra[keep], rb[keep], groups)}
    C.save_json("q3b_label_collisions.json", res)
    md = ["# Q3b label types that differ inside exact-code collision pairs (CURRENT s42, opt_train)\n"]
    for ds, r in res.items():
        md += [f"## {ds} (collision pairs {r['n_collision_pairs']})",
               "| label type | img base rate | collision: P(>=1 differs) | random: P(>=1 differs) | ratio |",
               "|---|---|---|---|---|"]
        for t in r["collision_pairs"]:
            c = r["collision_pairs"][t]["share_pairs_ge1_differ"]; q = r["random_pairs"][t]["share_pairs_ge1_differ"]
            md.append(f"| {t} | {r['collision_pairs'][t].get('base_rate_img', '')} | {c} | {q} | "
                      f"{C.r3(c / q) if q else ''} |")
        md.append("")
    C.save_text("q3b_label_collisions.md", "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
