"""Stage T1/T2 summary (the reducer, declared before the cells finish; rules: stageT12/PREREGISTRATION.md). Arms T1a, T1b, T2a, T2b
on the S2c base (COCO N39), against the S2c base; the K1′ screen's K1d (gate ON) as a comparison row. Scores: stageT12/gstrat
(arms), precheck/gstrat (base), stageK1/gstrat (K1d); labels, d4d6, slot structure in the stage dirs. Writes summary_t12.json and
SUMMARY.md. Descriptive, n = 3 seeds, no test."""
import csv, json, os, re
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; HERE = os.path.join(TD, "stageT12")
B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageT12_dynamic_tau_20261013/eval_runs.txt"
S2 = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009/eval_runs.txt"
K1 = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012/eval_runs.txt"
SEEDS = (42, 43, 44); T = .18; OBJ = ("C_primary_object", "C_secondary_object")


def name_of(rd):
    return os.path.basename(rd.rstrip("/")).split("+", 1)[1].split("+bs")[0]


def runs(path, pat):
    out = {}
    for line in open(path):
        p = line.split()
        if len(p) == 4 and re.match(pat, p[1]):
            out[(p[1].split("_N")[0], int(p[2]))] = p[3]
    return out


def load(rd, gdir, ldir, ddir, ssfile):
    n = name_of(rd); r = list(csv.DictReader(open(os.path.join(rd, "log.csv"))))[-1]
    o = {"name": n, "mAP": float(r["eval_mAP_at_R"]), "unique": float(r["eval_unique_code_ratio"]), "dead": float(r["eval_dead_code_ratio_mean"]),
         "cib": float(r.get("train_loss_cibhash_ntxent", "nan"))}
    p = os.path.join(gdir, n + ".json")
    if os.path.exists(p):
        c = json.load(open(p))["codon"]["lexical"]
        o["S_obj"] = float(np.mean([c["per_axis"][ax]["R"] for ax in OBJ])); o["S_obj_gdiff"] = float(np.mean([c["global_differs"]["per_axis"][ax]["R"] for ax in OBJ]))
        o["S_codon"] = c["S"]["value"]
    p = os.path.join(ldir, n + ".json")
    if os.path.exists(p):
        o["label_lift1"] = json.load(open(p))["codon_all"]["lift_per_local_slot"][0]
    p = os.path.join(ddir, n + ".json")
    if os.path.exists(p):
        jd = json.load(open(p)); o["agree"] = float(np.mean([v["p_same_codeword_train_vs_deploy"] for v in jd["D4_pairwise"].values()])); o["cw_dep"] = jd["A3_codeword_lexical_deployed"]["S"]["value"]
    if os.path.exists(ssfile):
        js = json.load(open(ssfile))
        if n in js:
            o["cos"] = js[n]["deployed"]["slot_token_cos_mean"]
    return o


def main():
    arms = runs(B, r"^S2c(T1a|T1b|T2a|T2b)_N39$"); base = runs(S2, r"^S2c_N39$"); k1 = runs(K1, r"^S2cK1d_N39$")
    R = {"base": {s: load(base[("S2c", s)], f"{TD}/precheck/gstrat", f"{TD}/stageK1/labels", f"{TD}/stageS2/d4d6", f"{TD}/stageS2/slot_structure_s2.json") for s in SEEDS},
         "K1d (ref)": {s: load(k1[("S2cK1d", s)], f"{TD}/stageK1/gstrat", f"{TD}/stageK1/labels", f"{TD}/stageK1/d4d6", f"{TD}/stageK1/slot_structure_k1.json") for s in SEEDS}}
    for arm in ("T1a", "T1b", "T2a", "T2b"):
        k = {s: arms.get((f"S2c{arm}", s)) for s in SEEDS}
        if None not in k.values():
            R[arm] = {s: load(k[s], f"{HERE}/gstrat", f"{HERE}/labels", f"{HERE}/d4d6", f"{HERE}/slot_structure_t12.json") for s in SEEDS}
    num = lambda o, k, p=3, sign=False: "—" if o.get(k) is None else (f"{o[k]:+.{p}f}" if sign else f"{o[k]:.{p}f}")
    L = ["# Stage T1/T2 summary: stronger / whitened-space dynamic temperature (T1a, T1b) and the dynamic-τ contrastive on the deployment path (T2a, T2b), S2c base, COCO N39", "",
         "Deployed codes, validation rows, v3 reference; S_obj = mean codon R over primary + secondary; gdiff = pairs whose global codewords differ; label lift = COCO-category slot-1 lift (evaluation only). Descriptive, n = 3 seeds, no test.", "",
         "| arm | seed | mAP@R | unique | dead | S_obj codon (gdiff) | codon S | label lift slot 1 | agree / deployed codeword S | slot cos | cibhash loss |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in R:
        for s in SEEDS:
            o = R[arm][s]
            L.append(f"| {arm} | {s} | {o['mAP']:.4f} | {o['unique']:.3f} | {o['dead']:.3f} | {num(o,'S_obj',3,True)} ({num(o,'S_obj_gdiff',3,True)}) | {num(o,'S_codon',3,True)} | {num(o,'label_lift1',2)} | {num(o,'agree')} / {num(o,'cw_dep',3,True)} | {num(o,'cos')} | {o['cib']:.4f} |")
    L.append(""); V = {}
    for arm in [a for a in R if a not in ("base",)]:
        a, b = R[arm], R["base"]
        if any(a[s].get("S_obj") is None or b[s].get("S_obj") is None for s in SEEDS):
            continue
        d = [round(a[s]["S_obj"] - b[s]["S_obj"], 4) for s in SEEDS]; dg = [round(a[s]["S_obj_gdiff"] - b[s]["S_obj_gdiff"], 4) for s in SEEDS]
        ma, mb = np.mean([a[s]["mAP"] for s in SEEDS]), np.mean([b[s]["mAP"] for s in SEEDS])
        hl = [a[s]["dead"] <= max(.30, b[s]["dead"] + .05) and a[s]["unique"] >= b[s]["unique"] - .08 for s in SEEDS]
        V[arm] = {"dS_obj": d, "P_DELTA_obj_3of3": all(x >= T for x in d), "pooled_secondary_mean_ge_T_and_2of3_positive": float(np.mean(d)) >= T and sum(x > 0 for x in d) >= 2,
                  "mean_dS_obj": round(float(np.mean(d)), 4), "dS_obj_gdiff": dg, "P_ROBUST_sign_3of3": all(x > 0 for x in dg),
                  "dmAP": round(float(ma - mb), 4), "P_RET": "pass" if ma - mb >= -.008 else ("user zone" if ma - mb >= -.03 else "stop"), "P_HEALTH": all(hl),
                  "dunique": [round(a[s]["unique"] - b[s]["unique"], 3) for s in SEEDS]}
        L.append(f"- {arm} vs base: {json.dumps(V[arm])}")
    json.dump({"verdicts": V, "runs": {a: {str(s): R[a][s] for s in SEEDS} for a in R}}, open(os.path.join(HERE, "summary_t12.json"), "w"), indent=1)
    open(os.path.join(HERE, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
