"""Stage K1' follow-up summary (addendum 1; the reducer, declared before the cells finish). Base S2c; arms G0, K1d, K1dG0; COCO N44,
NUS N4 and N9, Flickr N4; seeds 42-44. Per arm against ITS base (K1d vs the Stage S2 S2c cells, K1dG0 vs G0; G0 vs the S2c cells).
Scores in stageK1/gstrat_b (A3 v2 S2 axes + stratified readings; v3 reference), stageK1/labels_b, stageK1/d4d6_b, slot_structure_k1b.json.
Writes stageK1/summary_k1b.json and SUMMARY_B.md. Descriptive, n = 3 seeds, no test."""
import csv, json, os, re
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; HERE = os.path.join(TD, "stageK1")
B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012/eval_runs.txt"
S2 = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009/eval_runs.txt"
SEEDS = (42, 43, 44)
OBJ = {"coco": ["C_primary_object", "C_secondary_object"], "nus": ["C_primary_object"], "flickr25k": ["C_primary_object", "C_secondary_object"]}
T = {"coco": .18, "nus": .15, "flickr25k": .10}
CELLS = (("coco", 44), ("nus", 4), ("nus", 9), ("flickr25k", 4))
ARMS = {"G0": "base", "K1d": "base", "K1dG0": "G0"}


def name_of(rd):
    return os.path.basename(rd.rstrip("/")).split("+", 1)[1].split("+bs")[0]


def runs(path, pat):
    out = {}
    for line in open(path):
        p = line.split()
        if len(p) == 4 and re.match(pat, p[1]):
            out[(p[0], p[1], int(p[2]))] = p[3]
    return out


def load(rd, ds):
    n = name_of(rd); r = list(csv.DictReader(open(os.path.join(rd, "log.csv"))))[-1]
    o = {"name": n, "mAP": float(r["eval_mAP_at_R"]), "unique": float(r["eval_unique_code_ratio"]), "dead": float(r["eval_dead_code_ratio_mean"])}
    p = os.path.join(HERE, "gstrat_b", n + ".json")
    if os.path.exists(p):
        c = json.load(open(p))["codon"]["lexical"]
        o["S_obj"] = float(np.mean([c["per_axis"][ax]["R"] for ax in OBJ[ds]]))
        o["S_obj_gdiff"] = float(np.mean([c["global_differs"]["per_axis"][ax]["R"] for ax in OBJ[ds]]))
        o["S_codon"] = c["S"]["value"]; o["scene_R"] = c["per_axis"]["C_scene_type"]["R"] if c["per_axis"].get("C_scene_type") else None
    p = os.path.join(HERE, "labels_b", n + ".json")
    if os.path.exists(p):
        jl = json.load(open(p)); o["label_lift1"] = jl["codon_all"]["lift_per_local_slot"][0]
    p = os.path.join(HERE, "d4d6_b", n + ".json")
    if os.path.exists(p):
        jd = json.load(open(p)); o["agree"] = float(np.mean([v["p_same_codeword_train_vs_deploy"] for v in jd["D4_pairwise"].values()]))
        o["cw_dep"] = jd["A3_codeword_lexical_deployed"]["S"]["value"]
    p = os.path.join(HERE, "slot_structure_k1b.json")
    if os.path.exists(p):
        js = json.load(open(p))
        if n in js:
            o["cos"] = js[n]["deployed"]["slot_token_cos_mean"]
    return o


def main():
    arms = runs(B, r"^S2c(G0|K1d|K1dG0)_N\d+$"); bases = runs(S2, r"^S2c_N\d+$")
    num = lambda o, k, p=3, sign=False: "—" if o.get(k) is None else (f"{o[k]:+.{p}f}" if sign else f"{o[k]:.{p}f}")
    L = ["# Stage K1′ follow-up (addendum 1): S2c base, arms G0 / K1d / K1dG0 at COCO N44, NUS N4 and N9, Flickr N4", "",
         "Deployed codes, validation rows; S_obj = mean codon R over the kept object axes (COCO/Flickr primary + secondary, NUS primary); v3 reference. Descriptive, n = 3 seeds, no test.", ""]
    out = {}
    for ds, N in CELLS:
        R = {"base": {s: load(bases[(ds, f"S2c_N{N}", s)], ds) for s in SEEDS}}
        for arm in ARMS:
            k = {s: arms.get((ds, f"S2c{arm}_N{N}", s)) for s in SEEDS}
            if None not in k.values():
                R[arm] = {s: load(k[s], ds) for s in SEEDS}
        L.append(f"## {ds} N{N} (T {T[ds]})"); L.append("")
        L.append("| arm | seed | mAP@R | unique | dead | S_obj codon (gdiff) | codon S | scene R | label lift slot 1 | agree / deployed codeword S | slot cos |"); L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for arm in R:
            for s in SEEDS:
                o = R[arm][s]
                L.append(f"| {arm} | {s} | {o['mAP']:.4f} | {o['unique']:.3f} | {o['dead']:.3f} | {num(o,'S_obj',3,True)} ({num(o,'S_obj_gdiff',3,True)}) | {num(o,'S_codon',3,True)} | {num(o,'scene_R',3,True)} | {num(o,'label_lift1',2)} | {num(o,'agree')} / {num(o,'cw_dep',3,True)} | {num(o,'cos')} |")
        V = {}
        for arm, ref in ARMS.items():
            if arm not in R or ref not in R:
                continue
            b = R[ref]; a = R[arm]
            ok = all(a[s].get("S_obj") is not None and b[s].get("S_obj") is not None for s in SEEDS)
            d = [round(a[s]["S_obj"] - b[s]["S_obj"], 4) for s in SEEDS] if ok else None
            dg = [round(a[s]["S_obj_gdiff"] - b[s]["S_obj_gdiff"], 4) for s in SEEDS] if ok else None
            ma = np.mean([a[s]["mAP"] for s in SEEDS]); mb = np.mean([b[s]["mAP"] for s in SEEDS])
            hl = [a[s]["dead"] <= max(.30, b[s]["dead"] + .05) and a[s]["unique"] >= b[s]["unique"] - .08 for s in SEEDS]
            V[arm] = {"vs": ref, "dS_obj": d, "P_DELTA_obj": bool(d) and all(x >= T[ds] for x in d), "dS_obj_gdiff": dg,
                      "gdiff_sign_kept_3of3": bool(dg) and all(x > 0 for x in dg), "dmAP": round(float(ma - mb), 4),
                      "P_RET": "pass" if ma - mb >= -.008 else ("user zone" if ma - mb >= -.03 else "stop"), "P_HEALTH": all(hl)}
            if arm == "K1dG0" and "base" in R and ok:
                V[arm]["dS_obj_vs_gate_on_base"] = [round(a[s]["S_obj"] - R["base"][s]["S_obj"], 4) for s in SEEDS]
                V[arm]["dmAP_vs_gate_on_base"] = round(float(ma - np.mean([R["base"][s]["mAP"] for s in SEEDS])), 4)
            L.append(f"- {arm} vs {ref}: {json.dumps(V[arm])}")
        L.append(""); out[f"{ds}_N{N}"] = {"verdicts": V, "runs": {a: {str(s): R[a][s] for s in SEEDS} for a in R}}
    json.dump(out, open(os.path.join(HERE, "summary_k1b.json"), "w"), indent=1)
    open(os.path.join(HERE, "SUMMARY_B.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
