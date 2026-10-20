"""Stage K1' addendum-2 summary (the reducer, declared before the cells finish). Arms S2cK1d0, S2cK1dDV, S2cK1dT1b vs the S2c base;
S2nK1d vs the S2n base; comparison row = the K1' screen's S2c K1d. COCO N39, seeds 42-44. Scores: stageK1/gstrat_c (arms),
precheck/gstrat (bases S2c/S2n N39), stageK1/gstrat (K1d). Writes summary_k1c.json and SUMMARY_C.md. Descriptive, no test."""
import csv, json, os, re
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; HERE = os.path.join(TD, "stageK1")
B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012/eval_runs.txt"
S2 = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009/eval_runs.txt"
SEEDS = (42, 43, 44); T = .18; OBJ = ("C_primary_object", "C_secondary_object")
ARMS = {"S2cK1d0": "S2c", "S2cK1dDV": "S2c", "S2cK1dT1b": "S2c", "S2nK1d": "S2n"}


def name_of(rd):
    return os.path.basename(rd.rstrip("/")).split("+", 1)[1].split("+bs")[0]


def runs(path, pat):
    out = {}
    for line in open(path):
        p = line.split()
        if len(p) == 4 and re.match(pat, p[1]):
            out[(p[1].split("_N")[0], int(p[2]))] = p[3]
    return out


def load(rd, gdir, ldir, ddir, ssfiles):
    n = name_of(rd); r = list(csv.DictReader(open(os.path.join(rd, "log.csv"))))[-1]
    o = {"name": n, "mAP": float(r["eval_mAP_at_R"]), "unique": float(r["eval_unique_code_ratio"]), "dead": float(r["eval_dead_code_ratio_mean"])}
    p = os.path.join(gdir, n + ".json")
    if os.path.exists(p):
        c = json.load(open(p))["codon"]["lexical"]
        o["S_obj"] = float(np.mean([c["per_axis"][ax]["R"] for ax in OBJ])); o["S_obj_gdiff"] = float(np.mean([c["global_differs"]["per_axis"][ax]["R"] for ax in OBJ])); o["S_codon"] = c["S"]["value"]
    p = os.path.join(ldir, n + ".json")
    if os.path.exists(p):
        o["label_lift1"] = json.load(open(p))["codon_all"]["lift_per_local_slot"][0]
    p = os.path.join(ddir, n + ".json")
    if os.path.exists(p):
        jd = json.load(open(p)); o["agree"] = float(np.mean([v["p_same_codeword_train_vs_deploy"] for v in jd["D4_pairwise"].values()])); o["cw_dep"] = jd["A3_codeword_lexical_deployed"]["S"]["value"]
    for f in ssfiles:
        if os.path.exists(f):
            js = json.load(open(f))
            if n in js:
                o["cos"] = js[n]["deployed"]["slot_token_cos_mean"]; break
    return o


def main():
    arms = runs(B, r"^(S2cK1d0|S2cK1dDV|S2cK1dT1b|S2nK1d|S2cK1d)_N39$"); bases = runs(S2, r"^(S2c|S2n)_N39$")
    pre, k1 = f"{TD}/precheck/gstrat", f"{HERE}/gstrat"
    R = {"S2c base": {s: load(bases[("S2c", s)], pre, f"{HERE}/labels", f"{TD}/stageS2/d4d6", [f"{TD}/stageS2/slot_structure_s2.json"]) for s in SEEDS},
         "S2n base": {s: load(bases[("S2n", s)], pre, f"{HERE}/labels_c", f"{TD}/stageS2/d4d6", [f"{TD}/stageS2/slot_structure_s2.json"]) for s in SEEDS},
         "S2cK1d (ref)": {s: load(arms[("S2cK1d", s)], k1, f"{HERE}/labels", f"{HERE}/d4d6", [f"{HERE}/slot_structure_k1.json"]) for s in SEEDS}}
    for arm in ARMS:
        k = {s: arms.get((arm, s)) for s in SEEDS}
        if None not in k.values():
            R[arm] = {s: load(k[s], f"{HERE}/gstrat_c", f"{HERE}/labels_c", f"{HERE}/d4d6_c", [f"{HERE}/slot_structure_k1c.json"]) for s in SEEDS}
    num = lambda o, k, p=3, sign=False: "—" if o.get(k) is None else (f"{o[k]:+.{p}f}" if sign else f"{o[k]:.{p}f}")
    L = ["# Stage K1′ addendum 2: K1d without sharing (K1d0), K1d on dense keys+values with v3 captions (K1dDV), K1d + whitened strong temperature (K1dT1b), K1d on colour-stripped captions (S2nK1d); COCO N39", "",
         "Deployed codes, validation rows, v3 reference; S_obj = mean codon R over primary + secondary; gdiff = pairs whose global codewords differ; label lift = COCO-category slot-1 lift (evaluation only). Descriptive, n = 3 seeds, no test.", "",
         "| arm | seed | mAP@R | unique | dead | S_obj codon (gdiff) | codon S | label lift slot 1 | agree / deployed codeword S | slot cos |", "|---|---|---|---|---|---|---|---|---|---|"]
    for arm in R:
        for s in SEEDS:
            o = R[arm][s]
            L.append(f"| {arm} | {s} | {o['mAP']:.4f} | {o['unique']:.3f} | {o['dead']:.3f} | {num(o,'S_obj',3,True)} ({num(o,'S_obj_gdiff',3,True)}) | {num(o,'S_codon',3,True)} | {num(o,'label_lift1',2)} | {num(o,'agree')} / {num(o,'cw_dep',3,True)} | {num(o,'cos')} |")
    L.append(""); V = {}
    for arm, base in list(ARMS.items()) + [("S2cK1d (ref)", "S2c")]:
        if arm not in R:
            continue
        a, b = R[arm], R[base + " base"]
        if any(a[s].get("S_obj") is None or b[s].get("S_obj") is None for s in SEEDS):
            continue
        d = [round(a[s]["S_obj"] - b[s]["S_obj"], 4) for s in SEEDS]; dg = [round(a[s]["S_obj_gdiff"] - b[s]["S_obj_gdiff"], 4) for s in SEEDS]
        ma, mb = np.mean([a[s]["mAP"] for s in SEEDS]), np.mean([b[s]["mAP"] for s in SEEDS])
        hl = [a[s]["dead"] <= max(.30, b[s]["dead"] + .05) and a[s]["unique"] >= b[s]["unique"] - .08 for s in SEEDS]
        V[arm] = {"vs": base + " base", "dS_obj": d, "mean_dS_obj": round(float(np.mean(d)), 4), "P_DELTA_obj_3of3": all(x >= T for x in d),
                  "pooled_secondary": float(np.mean(d)) >= T and sum(x > 0 for x in d) >= 2, "dS_obj_gdiff": dg, "P_ROBUST_sign_3of3": all(x > 0 for x in dg),
                  "dmAP": round(float(ma - mb), 4), "P_RET": "pass" if ma - mb >= -.008 else ("user zone" if ma - mb >= -.03 else "stop"), "P_HEALTH": all(hl),
                  "dunique": [round(a[s]["unique"] - b[s]["unique"], 3) for s in SEEDS]}
        L.append(f"- {arm} vs {base} base: {json.dumps(V[arm])}")
    json.dump({"verdicts": V, "runs": {a: {str(s): R[a][s] for s in SEEDS} for a in R}}, open(os.path.join(HERE, "summary_k1c.json"), "w"), indent=1)
    open(os.path.join(HERE, "SUMMARY_C.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
