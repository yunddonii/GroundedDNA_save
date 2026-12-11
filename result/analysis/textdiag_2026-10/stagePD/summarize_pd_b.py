"""Stage PD addenda A/B summary (the reducer, declared before the cells finish; rules: stagePD/PREREGISTRATION.md, addenda A and B).
A: PD1 vs the S2c base at COCO N44, NUS N4, NUS N9, Flickr N4. B: PDK (PD1 + K1d0) vs the S2c base at COCO N39, plus the
descriptive PDK - PD1 and PDK - K1d0. All runs scored in stagePD/b/ on the amendment-2 tree. Writes summary_pd_b.json and
SUMMARY_B.md. Descriptive, n = 3, no test."""
import csv, json, os, re
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; HERE = os.path.join(TD, "stagePD"); O = os.path.join(HERE, "b")
B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/eval_runs.txt"
S2 = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009/eval_runs.txt"
K1 = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012/eval_runs.txt"
SEEDS = (42, 43, 44)
T = {"coco": .18, "nus": .15, "flickr25k": .10}
OBJ = {"coco": ["C_primary_object", "C_secondary_object"], "nus": ["C_primary_object"], "flickr25k": ["C_primary_object", "C_secondary_object"]}


def name_of(rd):
    return os.path.basename(rd.rstrip("/")).split("+", 1)[1].split("+bs")[0]


def runs(path, ds, arm_len):
    out = {}
    for line in open(path):
        p = line.split()
        if len(p) == 4 and p[0] == ds and p[1] == arm_len:
            out[int(p[2])] = p[3]
    return out


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def load(rd, ds):
    n = name_of(rd); rows = list(csv.DictReader(open(os.path.join(rd, "log.csv")))); r = rows[-1]; src = "log.csv final row"
    if r["eval_mAP_at_R"] == "":                       # PD1 N39 only (PD amendment 2): offline replay of the trainer's mid-eval
        r = json.load(open(os.path.join(HERE, "offline_eval", n + ".json"))); src = "offline replay (PD amendment 2)"
    o = {"name": n, "mAP": float(r["eval_mAP_at_R"]), "unique": float(r["eval_unique_code_ratio"]),
         "dead": float(r["eval_dead_code_ratio_mean"]), "eval_source": src}
    if "train_free_plan_agree" in rows[-1]:
        o["plan_agree_end"] = float(rows[-1]["train_free_plan_agree"])
    g = jload(os.path.join(O, "gstrat", n + ".json"))
    if g:
        c = g["codon"]["lexical"]; pa = c["per_axis"]
        o["S_obj"] = float(np.mean([pa[ax]["R"] for ax in OBJ[ds]]))
        o["S_obj_gdiff"] = float(np.mean([c["global_differs"]["per_axis"][ax]["R"] for ax in OBJ[ds]]))
        o["R_primary"] = pa["C_primary_object"]["R"]; o["R_secondary"] = pa["C_secondary_object"]["R"]
        o["R_scene"] = pa["C_scene_type"]["R"] if pa.get("C_scene_type") else None; o["S_codon"] = c["S"]["value"]
    for mode in ("noperson", "personly"):
        p = jload(os.path.join(O, "person_split", f"{n}_{mode}.json"))
        if p and p["codon"]["lexical"]["per_axis"].get("C_primary_object"):
            o[f"R_primary_{mode}"] = p["codon"]["lexical"]["per_axis"]["C_primary_object"]["R"]
    lab = jload(os.path.join(O, "labels", n + ".json"))
    if lab:
        o["label_lift1"] = lab["codon_all"]["lift_per_local_slot"][0]
    d = jload(os.path.join(O, "d4d6", n + ".json"))
    if d:
        o["agree"] = float(np.mean([v["p_same_codeword_train_vs_deploy"] for v in d["D4_pairwise"].values()]))
        o["cw_dep"] = d["A3_codeword_lexical_deployed"]["S"]["value"]
    d7 = jload(os.path.join(O, "d7c", n + ".json"))
    if d7:
        o["d7_slot1"] = list(d7["runs"].values())[0]["deployed"]["per_slot_mean"][0]
    ss = jload(os.path.join(O, "slot_structure_b.json"))
    if ss and n in ss:
        o["cos"] = ss[n]["deployed"]["slot_token_cos_mean"]; o["nmi"] = ss[n]["deployed"]["nmi_mean"]
    return o


def num(o, k, p=3, sign=False):
    v = o.get(k)
    return "—" if v is None else (f"{v:+.{p}f}" if sign else f"{v:.{p}f}")


def verdict(a, b, ds, role):
    d = [round(a[s]["S_obj"] - b[s]["S_obj"], 4) for s in SEEDS]; dg = [round(a[s]["S_obj_gdiff"] - b[s]["S_obj_gdiff"], 4) for s in SEEDS]
    dp = [round(a[s]["R_primary"] - b[s]["R_primary"], 4) for s in SEEDS]
    ma, mb = np.mean([a[s]["mAP"] for s in SEEDS]), np.mean([b[s]["mAP"] for s in SEEDS])
    hl = [a[s]["dead"] <= max(.30, b[s]["dead"] + .05) and a[s]["unique"] >= b[s]["unique"] - .08 for s in SEEDS]
    t = T[ds]; pooled = bool(np.mean(d) >= t and sum(x > 0 for x in d) >= 2); objax = bool(np.mean(dp) >= t and all(x > 0 for x in dp))
    ret = "pass" if ma - mb >= -.008 else ("user zone" if ma - mb >= -.03 else "stop")
    return {"role": role, "T": t, "dS_obj": d, "mean_dS_obj": round(float(np.mean(d)), 4), "P_DELTA_obj_3of3": all(x >= t for x in d),
            "pooled_secondary": pooled, "dR_primary": dp, "mean_dR_primary": round(float(np.mean(dp)), 4), "object_axis_secondary": objax,
            "dS_obj_gdiff": dg, "P_ROBUST_sign_3of3": all(x > 0 for x in dg), "dmAP": round(float(ma - mb), 4), "dmAP_per_seed":
            [round(a[s]["mAP"] - b[s]["mAP"], 4) for s in SEEDS], "P_RET": ret, "P_HEALTH": all(hl),
            "dunique": [round(a[s]["unique"] - b[s]["unique"], 3) for s in SEEDS],
            "secondary_stability_pass": bool(pooled and objax and ret == "pass" and all(hl))}


def main():
    SET = [("coco", "S2cPD1_N44", "S2c_N44"), ("nus", "S2cPD1_N4", "S2c_N4"), ("nus", "S2cPD1_N9", "S2c_N9"), ("flickr25k", "S2cPD1_N4", "S2c_N4")]
    R, V = {}, {}
    L = ["# Stage PD addenda A/B: PD1 stability (COCO N44, NUS N4/N9, Flickr N4) and PD1 + K1d0 (PDK, COCO N39)", "",
         "Deployed codes, validation rows, v3 reference; S_obj over the kept object axes (COCO/Flickr primary + secondary, NUS primary); all "
         "rows re-scored on the amendment-2 tree. Descriptive, n = 3 seeds, no test.", "",
         "| setting | arm | seed | mAP@R | unique | dead | S_obj (gdiff) | R primary | R primary no-person / person-only | R secondary | R scene | "
         "agree / deployed cw S | D7c slot 1 | label lift 1 | slot cos | NMI | plan agree (end) |", "|" + "---|" * 17]

    def rows_of(key, ds, arms_src):
        R[key] = {}
        for arm, path in arms_src:
            rr = runs(path, ds, arm)
            if all(s in rr for s in SEEDS):
                R[key][arm] = {s: load(rr[s], ds) for s in SEEDS}
        for arm in R[key]:
            for s in SEEDS:
                o = R[key][arm][s]
                L.append(f"| {key} | {arm} | {s} | {o['mAP']:.4f} | {o['unique']:.3f} | {o['dead']:.3f} | {num(o,'S_obj',3,True)} ({num(o,'S_obj_gdiff',3,True)}) | "
                         f"{num(o,'R_primary',3,True)} | {num(o,'R_primary_noperson',3,True)} / {num(o,'R_primary_personly',3,True)} | "
                         f"{num(o,'R_secondary',3,True)} | {num(o,'R_scene',3,True)} | {num(o,'agree')} / {num(o,'cw_dep',3,True)} | {num(o,'d7_slot1',2)} | "
                         f"{num(o,'label_lift1',2)} | {num(o,'cos')} | {num(o,'nmi')} | {num(o,'plan_agree_end')} |")

    for ds, arm, base in SET:
        key = f"{ds} {arm.split('_')[1]}"
        rows_of(key, ds, [(base, S2), (arm, B)])
        if base in R[key] and arm in R[key]:
            V[f"A {key}: PD1 vs S2c"] = verdict(R[key][arm], R[key][base], ds, "pre-registered (addendum A)")
    key = "coco N39"
    rows_of(key, "coco", [("S2c_N39", S2), ("S2cK1d0_N39", K1), ("S2cPD1_N39", B), ("S2cPDK_N39", B)])
    g = R[key]
    if "S2cPDK_N39" in g:
        V["B coco N39: PDK vs S2c"] = verdict(g["S2cPDK_N39"], g["S2c_N39"], "coco", "pre-registered (addendum B)")
        V["B coco N39: PDK vs PD1"] = verdict(g["S2cPDK_N39"], g["S2cPD1_N39"], "coco", "descriptive (what K1d0 adds)")
        V["B coco N39: PDK vs K1d0"] = verdict(g["S2cPDK_N39"], g["S2cK1d0_N39"], "coco", "descriptive (what the router adds)")
    V["ref coco N39: PD1 vs S2c"] = verdict(g["S2cPD1_N39"], g["S2c_N39"], "coco", "reference (PD screen, re-scored)")
    V["ref coco N39: K1d0 vs S2c"] = verdict(g["S2cK1d0_N39"], g["S2c_N39"], "coco", "reference")
    L.append("")
    for k, v in V.items():
        L.append(f"- {k}: {json.dumps(v)}")
    json.dump({"verdicts": V, "runs": {k: {a: {str(s): R[k][a][s] for s in SEEDS} for a in R[k]} for k in R}},
              open(os.path.join(HERE, "summary_pd_b.json"), "w"), indent=1)
    open(os.path.join(HERE, "SUMMARY_B.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
