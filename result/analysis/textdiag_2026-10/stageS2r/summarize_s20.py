"""S2-0 summary against the pre-registered rules (stageS2r/PREREGISTRATION.md): S20 (slot 4 = scene caption) vs S1b
(slot 4 = colour caption) at the same length, both scored with the scene-axis A3 wrapper.
Writes stageS2r/summary_s20.json and stageS2r/SUMMARY_S20.md. Descriptive, n = 3 seeds, no test.
"""
import csv, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LISTS = os.path.join(HERE, "lists", "all.txt")
SEEDS = (42, 43, 44)
OBJ = ["C_primary_object", "C_secondary_object"]
AX = ["C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_scene_type"]
BASE_ARM = {"flickr25k": "S1b_N4", "nus": "S1b_N4", "coco": "S1b_N39"}
ARM = {"flickr25k": "S20_N4", "nus": "S20_N4", "coco": "S20_N39"}
EXPECT = {"flickr25k": ">= 0", "nus": ">= 0", "coco": "may be <= 0"}


def name_of(rd):
    return os.path.basename(rd.rstrip("/")).split("+", 1)[1].split("+bs")[0]


def last_row(rd):
    r = list(csv.DictReader(open(os.path.join(rd, "log.csv"))))[-1]
    return {"mAP": float(r["eval_mAP_at_R"]), "unique": float(r["eval_unique_code_ratio"]), "dead": float(r["eval_dead_code_ratio_mean"])}


def a3(rd):
    p = os.path.join(HERE, "a3v2_scene", name_of(rd) + ".json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p)); out = {}
    for lvl in ("codon", "codeword"):
        x = d[lvl]["lexical"]
        R = {ax: (v["R"] if v else None) for ax, v in x["per_axis"].items()}
        ci = {ax: (v["R_ci95"] if v else None) for ax, v in x["per_axis"].items()}
        out[lvl] = {"R": R, "R_ci": ci, "S": x["S"]["value"] if x["S"] else None,
                    "S_obj": None if any(R.get(a) is None for a in OBJ) else float(np.mean([R[a] for a in OBJ]))}
    return out


def main():
    runs = {}
    for line in open(LISTS):
        ds, arm, seed, rd = line.split()
        runs[(ds, arm, int(seed))] = {"dir": rd, "log": last_row(rd), "a3": a3(rd)}
    out = {}; L = ["# S2-0 summary: slot 4 = existing scene captions (S20) vs colour captions (S1b)", "",
                   "Both arms scored with the scene-axis A3 wrapper (slots 1-3 identical to a3_v2). Deployed codes. Descriptive, n = 3 seeds, no test.", ""]
    for ds in ("flickr25k", "nus", "coco"):
        rows = {}
        for s in SEEDS:
            b, a = runs.get((ds, BASE_ARM[ds], s)), runs.get((ds, ARM[ds], s))
            if not (b and a and b["a3"] and a["a3"]):
                continue
            rows[s] = {"S1b": b, "S20": a}
        res = {"per_seed": {}}
        for s, v in rows.items():
            b, a = v["S1b"], v["S20"]
            res["per_seed"][s] = {
                "mAP": [b["log"]["mAP"], a["log"]["mAP"]], "unique": [b["log"]["unique"], a["log"]["unique"]], "dead": [b["log"]["dead"], a["log"]["dead"]],
                "R_scene_codon": [b["a3"]["codon"]["R"].get("C_scene_type"), a["a3"]["codon"]["R"].get("C_scene_type")],
                "R_scene_codeword": [b["a3"]["codeword"]["R"].get("C_scene_type"), a["a3"]["codeword"]["R"].get("C_scene_type")],
                "R_scene_codon_ci_S20": a["a3"]["codon"]["R_ci"].get("C_scene_type"),
                "S_obj_codon": [b["a3"]["codon"]["S_obj"], a["a3"]["codon"]["S_obj"]],
                "S4_codon": [b["a3"]["codon"]["S"], a["a3"]["codon"]["S"]],
                "R_codon": [b["a3"]["codon"]["R"], a["a3"]["codon"]["R"]]}
        ps = res["per_seed"]
        if len(ps) == 3:
            mb = np.mean([ps[s]["mAP"][0] for s in SEEDS]); ma = np.mean([ps[s]["mAP"][1] for s in SEEDS]); dm = ma - mb
            res["P_RET"] = {"mAP_S1b": round(float(mb), 4), "mAP_S20": round(float(ma), 4), "diff": round(float(dm), 4), "expected": EXPECT[ds],
                            "verdict": "pass" if dm >= -.008 else ("user zone" if dm >= -.03 else "stop")}
            dsc = [ps[s]["R_scene_codon"][1] - ps[s]["R_scene_codon"][0] for s in SEEDS if None not in ps[s]["R_scene_codon"]]
            res["P_SCENE"] = {"delta_R_scene_codon": [round(x, 4) for x in dsc], "pass": len(dsc) == 3 and all(x > 0 for x in dsc)}
            res["P_HEALTH"] = {"per_seed": [ps[s]["dead"][1] <= max(.30, ps[s]["dead"][0] + .05) and ps[s]["unique"][1] >= ps[s]["unique"][0] - .08 for s in SEEDS]}
            res["P_HEALTH"]["pass"] = all(res["P_HEALTH"]["per_seed"])
            dobj = [ps[s]["S_obj_codon"][1] - ps[s]["S_obj_codon"][0] for s in SEEDS if None not in ps[s]["S_obj_codon"]]
            res["delta_S_obj_codon"] = [round(x, 4) for x in dobj]
        out[ds] = res
        L.append(f"## {ds}"); L.append("")
        L.append("| seed | mAP@R S1b / S20 | unique S1b / S20 | dead S1b / S20 | R scene codon S1b / S20 | R scene codeword S1b / S20 | S_obj codon S1b / S20 |")
        L.append("|---|---|---|---|---|---|---|")
        f = lambda x: "—" if x is None else f"{x:+.3f}"
        for s, v in ps.items():
            L.append(f"| {s} | {v['mAP'][0]:.4f} / {v['mAP'][1]:.4f} | {v['unique'][0]:.3f} / {v['unique'][1]:.3f} | {v['dead'][0]:.3f} / {v['dead'][1]:.3f} | "
                     f"{f(v['R_scene_codon'][0])} / {f(v['R_scene_codon'][1])} | {f(v['R_scene_codeword'][0])} / {f(v['R_scene_codeword'][1])} | "
                     f"{f(v['S_obj_codon'][0])} / {f(v['S_obj_codon'][1])} |")
        L.append("")
        for k in ("P_RET", "P_SCENE", "P_HEALTH", "delta_S_obj_codon"):
            if k in res:
                L.append(f"- {k}: {res[k]}")
        L.append("")
    sup = [ds for ds in ("flickr25k", "nus") if out.get(ds, {}).get("P_RET", {}).get("verdict") == "pass"]
    sc = [ds for ds in ("flickr25k", "nus", "coco") if out.get(ds, {}).get("P_SCENE", {}).get("pass")]
    out["verdict"] = {"P_RET_pass_flickr_nus": sup, "P_SCENE_pass": sc, "axis_swap_supported": len(sup) == 2 and len(sc) >= 2}
    L.append(f"**Verdict (pre-registered):** P-RET pass on {sup or 'none'} of Flickr/NUS; P-SCENE on {sc or 'none'}; axis swap supported for the full S2: {out['verdict']['axis_swap_supported']}")
    json.dump(out, open(os.path.join(HERE, "summary_s20.json"), "w"), indent=1, default=str)
    open(os.path.join(HERE, "SUMMARY_S20.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
