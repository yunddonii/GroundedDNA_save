"""Stage PD summary (the reducer, declared before the cells finish; rules: stagePD/PREREGISTRATION.md). COCO N39, seeds 42-44.
Arms PD1, PD2 vs the Stage S2 S2c base (all re-scored on this tree in stagePD/*); reference row S2cK1d0 (no verdict).
Writes summary_pd.json and SUMMARY.md. Descriptive, n = 3, no test."""
import csv, json, os, re
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; HERE = os.path.join(TD, "stagePD")
B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/eval_runs.txt"
S2 = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009/eval_runs.txt"
K1 = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012/eval_runs.txt"
SEEDS = (42, 43, 44); T = .18; OBJ = ("C_primary_object", "C_secondary_object"); FREEZE = 20
ARMS = ("S2cPD1", "S2cPD2")


def name_of(rd):
    return os.path.basename(rd.rstrip("/")).split("+", 1)[1].split("+bs")[0]


def runs(path, pat):
    out = {}
    for line in open(path):
        p = line.split()
        if len(p) == 4 and p[0] == "coco" and re.match(pat, p[1]):
            out[(p[1].split("_N")[0], int(p[2]))] = p[3]
    return out


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def load(rd):
    n = name_of(rd); rows = list(csv.DictReader(open(os.path.join(rd, "log.csv")))); r = rows[-1]
    src = "log.csv final row"
    if r["eval_mAP_at_R"] == "":
        # amendment 2: the PD cells' in-training mid-evals were skipped (extraction guard); the SAME trainer function is
        # replayed offline on the final checkpoint (stagePD/offline_mideval.py; reproduces a base run's logged row exactly)
        r = json.load(open(os.path.join(HERE, "offline_eval", n + ".json")))
        src = "offline replay (amendment 2)"
    o = {"name": n, "run": rd, "mAP": float(r["eval_mAP_at_R"]), "unique": float(r["eval_unique_code_ratio"]),
         "dead": float(r["eval_dead_code_ratio_mean"]), "eval_source": src}
    if "train_free_plan_agree" in rows[-1]:
        st1 = [x for x in rows if float(x.get("train_loss_plan_distill") or 0) > 0]
        o["plan_agree_end_stage1"] = float(st1[-1]["train_free_plan_agree"]) if st1 else None
        o["plan_distill_end_stage1"] = float(st1[-1]["train_loss_plan_distill"]) if st1 else None
        o["plan_agree_first"] = float(rows[0]["train_free_plan_agree"])
    g = jload(os.path.join(HERE, "gstrat", n + ".json"))
    if g:
        c = g["codon"]["lexical"]
        o["S_obj"] = float(np.mean([c["per_axis"][ax]["R"] for ax in OBJ]))
        o["S_obj_gdiff"] = float(np.mean([c["global_differs"]["per_axis"][ax]["R"] for ax in OBJ]))
        o["R_primary"] = c["per_axis"]["C_primary_object"]["R"]; o["R_primary_ci"] = c["per_axis"]["C_primary_object"]["R_ci95"]
        o["R_secondary"] = c["per_axis"]["C_secondary_object"]["R"]; o["S_codon"] = c["S"]["value"]
    for mode in ("noperson", "personly"):
        p = jload(os.path.join(HERE, "person_split", f"{n}_{mode}.json"))
        if p:
            o[f"R_primary_{mode}"] = p["codon"]["lexical"]["per_axis"]["C_primary_object"]["R"]
    lab = jload(os.path.join(HERE, "labels", n + ".json"))
    if lab:
        o["label_lift1"] = lab["codon_all"]["lift_per_local_slot"][0]
    d = jload(os.path.join(HERE, "d4d6", n + ".json"))
    if d:
        o["agree"] = float(np.mean([v["p_same_codeword_train_vs_deploy"] for v in d["D4_pairwise"].values()]))
        o["cw_dep"] = d["A3_codeword_lexical_deployed"]["S"]["value"]
    d7 = jload(os.path.join(HERE, "d7c", n + ".json"))
    if d7:
        rr = list(d7["runs"].values())[0]
        o["d7_slot1_deployed"] = rr["deployed"]["per_slot_mean"][0]; o["d7_mode_deployed"] = rr["mode_deployed"]
    ss = jload(os.path.join(HERE, "slot_structure_pd.json"))
    if ss and n in ss:
        o["cos"] = ss[n]["deployed"]["slot_token_cos_mean"]
    return o


def num(o, k, p=3, sign=False):
    v = o.get(k)
    return "—" if v is None else (f"{v:+.{p}f}" if sign else f"{v:.{p}f}")


def main():
    arms = runs(B, r"^S2cPD[12]_N39$"); bases = runs(S2, r"^S2c_N39$"); ref = runs(K1, r"^S2cK1d0_N39$")
    R = {"S2c base": {s: load(bases[("S2c", s)]) for s in SEEDS}, "S2cK1d0 (ref)": {s: load(ref[("S2cK1d0", s)]) for s in SEEDS}}
    for arm in ARMS:
        if all((arm, s) in arms for s in SEEDS):
            R[arm] = {s: load(arms[(arm, s)]) for s in SEEDS}
    L = ["# Stage PD: caption-free student router + transport-plan distillation (PD1 one stage; PD2 frozen from epoch 20); COCO N39", "",
         "Deployed codes, validation rows, v3 reference; S_obj = mean codon R over primary + secondary object axes; gdiff = pairs whose global "
         "codewords differ; label lift = COCO-category slot-1 lift (evaluation only); D7c = slot-1 deployed routing mass on the named COCO "
         "object / chance. All rows re-scored on this tree. Descriptive, n = 3 seeds, no test.", "",
         "| arm | seed | mAP@R | unique | dead | S_obj (gdiff) | R primary [95 % CI] | R primary no-person / person-only | R secondary | codon S | "
         "label lift 1 | agree / deployed cw S | D7c slot 1 | slot cos | plan agree (end stage 1) |", "|" + "---|" * 15]
    for arm in R:
        for s in SEEDS:
            o = R[arm][s]; ci = o.get("R_primary_ci")
            L.append(f"| {arm} | {s} | {o['mAP']:.4f} | {o['unique']:.3f} | {o['dead']:.3f} | {num(o,'S_obj',3,True)} ({num(o,'S_obj_gdiff',3,True)}) | "
                     f"{num(o,'R_primary',3,True)} [{'—' if ci is None else f'{ci[0]:+.2f}, {ci[1]:+.2f}'}] | "
                     f"{num(o,'R_primary_noperson',3,True)} / {num(o,'R_primary_personly',3,True)} | {num(o,'R_secondary',3,True)} | "
                     f"{num(o,'S_codon',3,True)} | {num(o,'label_lift1',2)} | {num(o,'agree')} / {num(o,'cw_dep',3,True)} | "
                     f"{num(o,'d7_slot1_deployed',2)} | {num(o,'cos')} | {num(o,'plan_agree_end_stage1')} |")
    L.append(""); V = {}
    pairs = [(a, "S2c base") for a in ARMS if a in R] + ([("S2cPD2", "S2cPD1")] if all(a in R for a in ARMS) else []) + [("S2cK1d0 (ref)", "S2c base")]
    for arm, base in pairs:
        a, b = R[arm], R[base]
        if any(a[s].get("S_obj") is None or b[s].get("S_obj") is None for s in SEEDS):
            continue
        d = [round(a[s]["S_obj"] - b[s]["S_obj"], 4) for s in SEEDS]; dg = [round(a[s]["S_obj_gdiff"] - b[s]["S_obj_gdiff"], 4) for s in SEEDS]
        dp = [round(a[s]["R_primary"] - b[s]["R_primary"], 4) for s in SEEDS]
        ma, mb = np.mean([a[s]["mAP"] for s in SEEDS]), np.mean([b[s]["mAP"] for s in SEEDS])
        hl = [a[s]["dead"] <= max(.30, b[s]["dead"] + .05) and a[s]["unique"] >= b[s]["unique"] - .08 for s in SEEDS]
        V[f"{arm} vs {base}"] = {
            "dS_obj": d, "mean_dS_obj": round(float(np.mean(d)), 4), "P_DELTA_obj_3of3": all(x >= T for x in d),
            "pooled_secondary": bool(np.mean(d) >= T and sum(x > 0 for x in d) >= 2),
            "dR_primary": dp, "object_axis_secondary": bool(np.mean(dp) >= T and all(x > 0 for x in dp)),
            "dS_obj_gdiff": dg, "P_ROBUST_sign_3of3": all(x > 0 for x in dg),
            "dmAP": round(float(ma - mb), 4), "P_RET": "pass" if ma - mb >= -.008 else ("user zone" if ma - mb >= -.03 else "stop"),
            "P_HEALTH": all(hl), "dunique": [round(a[s]["unique"] - b[s]["unique"], 3) for s in SEEDS],
            "verdict_role": "reference (no verdict)" if "ref" in arm else ("stage-2 effect (descriptive)" if base == "S2cPD1" else "pre-registered verdict")}
        L.append(f"- {arm} vs {base}: {json.dumps(V[f'{arm} vs {base}'])}")
    json.dump({"verdicts": V, "runs": {a: {str(s): R[a][s] for s in SEEDS} for a in R}}, open(os.path.join(HERE, "summary_pd.json"), "w"), indent=1)
    open(os.path.join(HERE, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
