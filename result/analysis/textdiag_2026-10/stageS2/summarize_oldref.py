"""S2 secondary reading: S_obj (codon) and scene R (codon) of S2c / S2n against S1b with the OLD captions (V4 Flickr/NUS,
V5b COCO; slot 4 = scene) as the A3 reference (stageS2/a3v2_oldref/, written by secondary_oldref.sh). Same object axes and
thresholds as the primary reading (summarize_s2.py). Descriptive, n = 3 seeds, no test. Writes stageS2/summary_oldref.json."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(HERE, "a3v2_oldref")
OBJ = {"coco": ["C_primary_object", "C_secondary_object"], "nus": ["C_primary_object"], "flickr25k": ["C_primary_object", "C_secondary_object"]}
PRE = {"coco": "mscoco_setting1_td1_coco", "nus": "nuswide_setting1_td1_nus", "flickr25k": "flickr25k_setting1_td1_flickr"}
T = {"coco": .18, "nus": .15, "flickr25k": .10}
LENGTHS = {"coco": (39, 44), "nus": (4, 9), "flickr25k": (4, 9)}


def load(ds, arm, N, s):
    p = os.path.join(O, f"{PRE[ds]}_{arm}_N{N}_s{s}.json")
    if not os.path.exists(p):
        return None
    pa = json.load(open(p))["codon"]["lexical"]["per_axis"]
    v = [pa[ax]["R"] if pa.get(ax) else None for ax in OBJ[ds]]
    sc = pa.get("C_scene_type")
    return {"obj": None if None in v else float(np.mean(v)), "scene": sc["R"] if sc else None}


out = {}
for ds in ("coco", "nus", "flickr25k"):
    for N in LENGTHS[ds]:
        r = {s: {a: load(ds, a, N, s) for a in ("S1b", "S2c", "S2n")} for s in (42, 43, 44)}
        if any(v is None for x in r.values() for v in x.values()):
            print(ds, N, "incomplete"); continue
        row = {}
        for a in ("S2c", "S2n"):
            d = [round(r[s][a]["obj"] - r[s]["S1b"]["obj"], 3) for s in (42, 43, 44)]
            dsc = [round(r[s][a]["scene"] - r[s]["S1b"]["scene"], 3) for s in (42, 43, 44)]
            row[a] = {"dS_obj": d, "P_DELTA_obj": all(x >= T[ds] for x in d), "dscene": dsc, "P_SCENE": all(x > 0 for x in dsc)}
        row["S1b_S_obj"] = [round(r[s]["S1b"]["obj"], 3) for s in (42, 43, 44)]
        out[f"{ds}_N{N}"] = row
        print(f"{ds} N{N}: S1b S_obj {row['S1b_S_obj']} | S2c dS_obj {row['S2c']['dS_obj']} pass={row['S2c']['P_DELTA_obj']} "
              f"dscene {row['S2c']['dscene']} | S2n dS_obj {row['S2n']['dS_obj']} pass={row['S2n']['P_DELTA_obj']} dscene {row['S2n']['dscene']}")
json.dump(out, open(os.path.join(HERE, "summary_oldref.json"), "w"), indent=1)
