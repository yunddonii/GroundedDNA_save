"""S2 summary against stageS2/PREREGISTRATION.md (amendments 3-4): S2c (v3 captions, colour words) and S2n (v3 with colour
words stripped) each against the base S1b, and S2c against S2n (colour comparison + colour-risk test).
All arms scored with stageS2/a3_v2_s2.py and the v3 captions as the reference (stageS2/a3v2_s2/). Writes
stageS2/summary_s2.json and stageS2/SUMMARY.md. Descriptive, n = 3 seeds, no test.
"""
import csv, json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
B1 = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1_dense_routing_keys_20261009/eval_runs.txt"
B2 = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009/eval_runs.txt"
SEEDS = (42, 43, 44)
OBJ = {"coco": ["C_primary_object", "C_secondary_object"], "nus": ["C_primary_object"], "flickr25k": ["C_primary_object", "C_secondary_object"]}
T = {"coco": .18, "nus": .15, "flickr25k": .10}
LENGTHS = {"coco": (39, 44), "nus": (4, 9), "flickr25k": (4, 9)}


def name_of(rd):
    return os.path.basename(rd.rstrip("/")).split("+", 1)[1].split("+bs")[0]


def load(rd, cr, ss):
    n = name_of(rd); r = list(csv.DictReader(open(os.path.join(rd, "log.csv"))))[-1]
    o = {"mAP": float(r["eval_mAP_at_R"]), "unique": float(r["eval_unique_code_ratio"]), "dead": float(r["eval_dead_code_ratio_mean"])}
    p = os.path.join(HERE, "a3v2_s2", n + ".json")
    if os.path.exists(p):
        j = json.load(open(p))
        for lvl in ("codon", "codeword"):
            o[lvl] = {ax: (v["R"] if v else None) for ax, v in j[lvl]["lexical"]["per_axis"].items()}
            o[lvl + "_S"] = j[lvl]["lexical"]["S"]["value"] if j[lvl]["lexical"]["S"] else None
    p = os.path.join(HERE, "d7c", n + ".json")
    if os.path.exists(p):
        (k, v), = json.load(open(p))["runs"].items(); o["slot1_dep"] = v["deployed"]["slot1_primary_object"]["mean"]
    if n in cr:
        o["colour_only_lift"] = cr[n]["codeword"]["slot1"]["colour_only"]; o["noun_only_lift"] = cr[n]["codeword"]["slot1"]["noun_only"]
        o["colour_pairs"] = cr[n]["pairs"]["colour_only"]
    if n in ss:
        o["slot_cos"] = ss[n]["deployed"]["slot_token_cos_mean"]; o["nmi"] = ss[n]["deployed"]["nmi_mean"]
    return o


def s_obj(o, ds, lvl="codon"):
    if lvl not in o:
        return None
    v = [o[lvl].get(ax) for ax in OBJ[ds]]
    return None if None in v else float(np.mean(v))


def scene(o, lvl="codon"):
    return o.get(lvl, {}).get("C_scene_type") if lvl in o else None


def main():
    runs = {}
    for f in (B1, B2):
        if not os.path.exists(f):
            continue
        for line in open(f):
            p = line.split()
            if len(p) == 4 and re.match(r"^(S1b|S2c|S2n)_N\d+$", p[1]):
                runs[(p[0], p[1], int(p[2]))] = p[3]
    cr, ss = {}, {}
    for f in sorted(os.listdir(HERE)):
        if f.startswith("colour_risk_") and f.endswith(".json"):
            cr.update(json.load(open(os.path.join(HERE, f)))["runs"])
    if os.path.exists(os.path.join(HERE, "slot_structure_s2.json")):
        ss = json.load(open(os.path.join(HERE, "slot_structure_s2.json")))
    f = lambda x, p=3: "—" if x is None else f"{x:+.{p}f}"
    out = {}; L = ["# Stage S2 summary: S2c (colour words) and S2n (colour stripped) against S1b, and S2c against S2n", "",
                   "Deployed codes; v3 captions as the A3 reference for every arm. Descriptive, n = 3 seeds, no test.", ""]
    for ds in ("coco", "nus", "flickr25k"):
        L.append(f"## {ds} (T {T[ds]})"); L.append("")
        L.append("| length | seed | mAP@R S1b / S2c / S2n | unique S1b / S2c / S2n | S_obj codon S1b / S2c / S2n | scene R codon S1b / S2c / S2n | colour-only lift slot 1 S2c / S2n | noun-only lift S2c / S2n |")
        L.append("|---|---|---|---|---|---|---|---|")
        res = {}
        for N in LENGTHS[ds]:
            rows = {}
            for s in SEEDS:
                k = {a: runs.get((ds, f"{a}_N{N}", s)) for a in ("S1b", "S2c", "S2n")}
                if None in k.values():
                    continue
                o = {a: load(k[a], cr, ss) for a in k}; rows[s] = o
                L.append(f"| N{N} | {s} | {o['S1b']['mAP']:.4f} / {o['S2c']['mAP']:.4f} / {o['S2n']['mAP']:.4f} | "
                         f"{o['S1b']['unique']:.3f} / {o['S2c']['unique']:.3f} / {o['S2n']['unique']:.3f} | "
                         + " / ".join(f(s_obj(o[a], ds)) for a in ("S1b", "S2c", "S2n")) + " | "
                         + " / ".join(f(scene(o[a])) for a in ("S1b", "S2c", "S2n")) + " | "
                         + " / ".join("—" if o[a].get("colour_only_lift") is None else f"{o[a]['colour_only_lift']:.2f}" for a in ("S2c", "S2n")) + " | "
                         + " / ".join("—" if o[a].get("noun_only_lift") is None else f"{o[a]['noun_only_lift']:.2f}" for a in ("S2c", "S2n")) + " |")
            r = {}
            if len(rows) == 3:
                for arm in ("S2c", "S2n"):
                    d = [s_obj(rows[s][arm], ds) - s_obj(rows[s]["S1b"], ds) for s in SEEDS]
                    dsc = [scene(rows[s][arm]) - scene(rows[s]["S1b"]) for s in SEEDS]
                    mb = np.mean([rows[s]["S1b"]["mAP"] for s in SEEDS]); ma = np.mean([rows[s][arm]["mAP"] for s in SEEDS])
                    hl = [rows[s][arm]["dead"] <= max(.30, rows[s]["S1b"]["dead"] + .05) and rows[s][arm]["unique"] >= rows[s]["S1b"]["unique"] - .08 for s in SEEDS]
                    r[arm] = {"P_DELTA_obj": {"deltas": [round(x, 4) for x in d], "pass": all(x >= T[ds] for x in d)},
                              "P_SCENE": {"deltas": [round(x, 4) for x in dsc], "pass": all(x > 0 for x in dsc)},
                              "P_RET": {"diff": round(float(ma - mb), 4), "verdict": "pass" if ma - mb >= -.008 else ("user zone" if ma - mb >= -.03 else "stop")},
                              "P_HEALTH": {"per_seed": hl, "pass": all(hl)}}
                cmp_ = {"dmAP_S2c_minus_S2n": [round(rows[s]["S2c"]["mAP"] - rows[s]["S2n"]["mAP"], 4) for s in SEEDS],
                        "dS_obj": [round(s_obj(rows[s]["S2c"], ds) - s_obj(rows[s]["S2n"], ds), 4) for s in SEEDS],
                        "dscene": [round(scene(rows[s]["S2c"]) - scene(rows[s]["S2n"]), 4) for s in SEEDS],
                        "dunique": [round(rows[s]["S2c"]["unique"] - rows[s]["S2n"]["unique"], 4) for s in SEEDS]}
                cl = [(rows[s]["S2c"].get("colour_only_lift"), rows[s]["S2n"].get("colour_only_lift")) for s in SEEDS]
                cmp_["colour_driven_grouping_called"] = all(a is not None and b is not None and a > b for a, b in cl)
                cmp_["mean_dmAP"] = round(float(np.mean(cmp_["dmAP_S2c_minus_S2n"])), 4)
                cmp_["keep_colour_words"] = cmp_["mean_dmAP"] >= -.008 and not cmp_["colour_driven_grouping_called"]
                r["colour_comparison"] = cmp_
                L.append(""); L.append(f"- N{N}: {json.dumps(r)}"); L.append("")
            res[f"N{N}"] = r
        out[ds] = res
    json.dump(out, open(os.path.join(HERE, "summary_s2.json"), "w"), indent=1)
    open(os.path.join(HERE, "SUMMARY.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
