"""Summary of K1' pre-check 2 (precheck/gstrat/*.json): codon-level lexical S and object-axis S (mean R over the kept object
axes, as the P-DELTA endpoint) on all pairs, on pairs whose global codewords differ, and on the half of pairs with the least
alike global codewords; share of object-axis rule pairs sharing the global codeword; positive control (slot 1 := global
codeword mod 64: own-slot lift on the primary axis). Means over the three seeds (per-seed values in the JSON).
The Flickr B1 (gate ON) / G0 (gate OFF) pair separates the copy path from the change of pair population. Descriptive."""
import glob, json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAT = re.compile(r"td[13]_(coco|nus|flickr)_?(S1b|S1v|S2c|S2n|H2|G0)?(?:_N(\d+))?_s(\d+)")
OBJ = {"coco": ["C_primary_object", "C_secondary_object"], "nus": ["C_primary_object"], "flickr": ["C_primary_object", "C_secondary_object"]}


def key(n):
    m = re.search(r"td1_(coco|nus|flickr)_(S1b|S1v|S2c|S2n)_N(\d+)_s(\d+)", n)
    if m:
        return m.group(1), m.group(2), int(m.group(4))
    m = re.search(r"td1_flickr_(H2)_s(\d+)", n) or re.search(r"td3_(G0)_s(\d+)", n)
    if m:
        return "flickr", {"H2": "B1 (gate ON)", "G0": "G0 (gate OFF)"}[m.group(1)], int(m.group(2))
    return None


def obj(rd, ds):
    v = [rd["per_axis"][ax]["R"] if rd["per_axis"].get(ax) else None for ax in OBJ[ds]]
    return None if None in v else float(np.mean(v))


rows = {}
for p in sorted(glob.glob(os.path.join(HERE, "gstrat", "*.json"))):
    k = key(os.path.basename(p))
    if not k:
        continue
    c = json.load(open(p))["codon"]["lexical"]
    ds = k[0]
    rows.setdefault((ds, k[1]), []).append({
        "S_all": c["S"]["value"], "S_diff": c["global_differs"]["S"]["value"], "S_dis": c["global_dissimilar_half"]["S"]["value"],
        "O_all": obj(c, ds), "O_diff": obj(c["global_differs"], ds), "O_dis": obj(c["global_dissimilar_half"], ds),
        "share_same_global_obj": float(np.mean([c["share_rule_pairs_same_global"][ax] for ax in OBJ[ds]])),
        "share_same_global_all": c["share_all_pairs_same_global"],
        "ctrl_all": c["control_slot1_copies_global"]["plain"]["per_axis"]["C_primary_object"]["lift_own"],
        "ctrl_diff": c["control_slot1_copies_global"]["global_differs"]["per_axis"]["C_primary_object"]["lift_own"],
        "ctrl_dis": c["control_slot1_copies_global"]["global_dissimilar_half"]["per_axis"]["C_primary_object"]["lift_own"]})
f = lambda x: f"{np.mean(x):+.3f}"
print("| dataset | model | n | codon S: all / global differs / global dissimilar half | object-axis S: all / differs / dissimilar half | "
      "object pairs sharing the global codeword (all pairs) | control own lift: all / differs / dissimilar |")
print("|---|---|---|---|---|---|---|")
order = ["S1b", "S1v", "S2c", "S2n", "B1 (gate ON)", "G0 (gate OFF)"]
for ds in ("coco", "nus", "flickr"):
    for arm in order:
        r = rows.get((ds, arm))
        if not r:
            continue
        g = lambda k: [x[k] for x in r if x[k] is not None]
        print(f"| {ds} | {arm} | {len(r)} | {f(g('S_all'))} / {f(g('S_diff'))} / {f(g('S_dis'))} | {f(g('O_all'))} / {f(g('O_diff'))} / {f(g('O_dis'))} | "
              f"{np.mean(g('share_same_global_obj')):.3f} ({np.mean(g('share_same_global_all')):.4f}) | "
              f"{np.mean(g('ctrl_all')):.2f} / {np.mean(g('ctrl_diff')):.2f} / {np.mean(g('ctrl_dis')):.2f} |")
json.dump({f"{k[0]}|{k[1]}": v for k, v in rows.items()}, open(os.path.join(HERE, "gstrat_summary.json"), "w"), indent=1)
