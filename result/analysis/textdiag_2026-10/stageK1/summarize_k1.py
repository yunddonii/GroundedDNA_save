"""Stage K1' summary against stageK1/PREREGISTRATION.md (the reducer, declared before the cells finish).
Per base family (S1v, S2c) and arm (G0, K1t, K1tG0, K1d, K1dG0) against ITS base: gate-ON base = the Stage S1v / S2 cells
(scores in precheck/gstrat), gate-OFF base = G0 (scores in stageK1/gstrat). Deployed codes, validation rows.
Reads: log.csv (mAP@R, unique, dead), stageK1/gstrat (codon S_obj all pairs and 'global codeword differs'), stageK1/labels
(COCO-category lift of slot 1, evaluation only), stageK1/d4d6 (train/deploy agreement, caption-routed / deployed codeword S),
stageK1/slot_structure_k1.json (slot-token cos, NMI). Writes stageK1/summary_k1.json and SUMMARY.md. Descriptive, no test."""
import csv, json, os, re
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; HERE = os.path.join(TD, "stageK1")
B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageK1_soft_share_20261012/eval_runs.txt"
BASES = {"S1v": "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS1v_dense_values_20261009/eval_runs.txt",
         "S2c": "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009/eval_runs.txt"}
SEEDS = (42, 43, 44); T = .18; OBJ = ("C_primary_object", "C_secondary_object")
ARMS = {"G0": None, "K1t": "base", "K1tG0": "G0", "K1d": "base", "K1dG0": "G0"}


def name_of(rd):
    return os.path.basename(rd.rstrip("/")).split("+", 1)[1].split("+bs")[0]


def runs_from(path, pattern):
    out = {}
    for line in open(path):
        p = line.split()
        if len(p) == 4 and re.match(pattern, p[1]):
            out[(p[1].split("_N")[0], int(p[2]))] = p[3]
    return out


def load(rd, gstrat_dir):
    n = name_of(rd); r = list(csv.DictReader(open(os.path.join(rd, "log.csv"))))[-1]
    o = {"name": n, "mAP": float(r["eval_mAP_at_R"]), "unique": float(r["eval_unique_code_ratio"]), "dead": float(r["eval_dead_code_ratio_mean"]),
         "tck": float(r.get("train_loss_text_code_kl", "nan"))}
    p = os.path.join(gstrat_dir, n + ".json")
    if os.path.exists(p):
        c = json.load(open(p))["codon"]["lexical"]
        o["S_obj"] = float(np.mean([c["per_axis"][ax]["R"] for ax in OBJ]))
        o["S_obj_gdiff"] = float(np.mean([c["global_differs"]["per_axis"][ax]["R"] for ax in OBJ]))
        o["S_codon"] = c["S"]["value"]
    p = os.path.join(HERE, "labels", n + ".json")
    if os.path.exists(p):
        j = json.load(open(p)); o["label_lift1"] = j["codon_all"]["lift_per_local_slot"][0]; o["label_R1"] = j["codon_all"]["R_label_slot1"]
    for d in (os.path.join(HERE, "d4d6"), os.path.join(TD, "stageS1v", "d4d6"), os.path.join(TD, "stageS2", "d4d6")):
        p = os.path.join(d, n + ".json")
        if os.path.exists(p):
            j = json.load(open(p)); o["agree"] = float(np.mean([v["p_same_codeword_train_vs_deploy"] for v in j["D4_pairwise"].values()]))
            o["cw_tr"] = j["A3_codeword_lexical_train_routed"]["S"]["value"]; o["cw_dep"] = j["A3_codeword_lexical_deployed"]["S"]["value"]; break
    for p in (os.path.join(HERE, "slot_structure_k1.json"), os.path.join(TD, "stageS1v", "slot_structure_s1v.json"), os.path.join(TD, "stageS2", "slot_structure_s2.json")):
        if os.path.exists(p):
            j = json.load(open(p))
            if n in j:
                o["cos"] = j[n]["deployed"]["slot_token_cos_mean"]; o["nmi"] = j[n]["deployed"]["nmi_mean"]; break
    return o


def main():
    arms = runs_from(B, r"^(S1v|S2c)(G0|K1t|K1tG0|K1d|K1dG0)_N39$")
    L = ["# Stage K1′ summary: soft-shared text→code target (K1t), on the deployment path (K1d), with the global gate ON / OFF (G0)", "",
         "Deployed codes, COCO N39, validation rows; S_obj = mean codon R over the two object axes (V5b reference for the S1v family, v3 for S2c). "
         "'gdiff' = pairs whose global codewords differ. Label lift = COCO-category pairs, evaluation only. Descriptive, n = 3 seeds, no test.", ""]
    out = {}
    for fam in ("S1v", "S2c"):
        base_runs = runs_from(BASES[fam], rf"^{fam}_N39$")
        R = {"base": {s: load(base_runs[(fam, s)], os.path.join(TD, "precheck", "gstrat")) for s in SEEDS}}
        for arm in ARMS:
            k = {s: arms.get((fam + arm, s)) for s in SEEDS}
            if None in k.values():
                continue
            R[arm] = {s: load(k[s], os.path.join(HERE, "gstrat")) for s in SEEDS}
        L.append(f"## base {fam}"); L.append("")
        L.append("| arm | seed | mAP@R | unique | dead | S_obj codon (gdiff) | codon S | label lift slot 1 / R_label | agree / caption-routed S / deployed S | slot cos / NMI | tck loss |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        def num(o, k, p=3, sign=False):
            v = o.get(k)
            return "—" if v is None else (f"{v:+.{p}f}" if sign else f"{v:.{p}f}")
        for arm in ["base"] + [a for a in ARMS if a in R]:
            for s in SEEDS:
                o = R[arm][s]
                L.append(f"| {arm} | {s} | {o['mAP']:.4f} | {o['unique']:.3f} | {o['dead']:.3f} | "
                         f"{num(o, 'S_obj', sign=True)} ({num(o, 'S_obj_gdiff', sign=True)}) | {num(o, 'S_codon', sign=True)} | "
                         f"{num(o, 'label_lift1', 2)} / {num(o, 'label_R1', sign=True)} | "
                         f"{num(o, 'agree')} / {num(o, 'cw_tr', sign=True)} / {num(o, 'cw_dep', sign=True)} | "
                         f"{num(o, 'cos')} / {num(o, 'nmi')} | {o['tck']:.4f} |")
        L.append(""); V = {}
        for arm, ref in ARMS.items():
            if arm not in R or (ref == "G0" and "G0" not in R):
                continue
            base = R["base"] if ref in (None, "base") else R["G0"]
            if arm == "G0":
                base = R["base"]
            d = [R[arm][s].get("S_obj") - base[s].get("S_obj") if R[arm][s].get("S_obj") is not None and base[s].get("S_obj") is not None else None for s in SEEDS]
            dg = [R[arm][s].get("S_obj_gdiff") - base[s].get("S_obj_gdiff") if R[arm][s].get("S_obj_gdiff") is not None and base[s].get("S_obj_gdiff") is not None else None for s in SEEDS]
            mb = np.mean([base[s]["mAP"] for s in SEEDS]); ma = np.mean([R[arm][s]["mAP"] for s in SEEDS])
            hl = [R[arm][s]["dead"] <= max(.30, base[s]["dead"] + .05) and R[arm][s]["unique"] >= base[s]["unique"] - .08 for s in SEEDS]
            V[arm] = {"vs": "base (gate ON)" if arm in ("G0", "K1t", "K1d") else "G0", "dS_obj": [None if x is None else round(x, 4) for x in d],
                      "P_DELTA_obj": (None not in d) and all(x >= T for x in d), "dS_obj_gdiff": [None if x is None else round(x, 4) for x in dg],
                      "P_ROBUST_sign_kept_3of3": (None not in dg) and all(x > 0 for x in dg) if arm in ("K1t", "K1d") else "n/a",
                      "dmAP": round(float(ma - mb), 4), "P_RET": "pass" if ma - mb >= -.008 else ("user zone" if ma - mb >= -.03 else "stop"),
                      "P_HEALTH": all(hl), "dunique": [round(R[arm][s]["unique"] - base[s]["unique"], 3) for s in SEEDS],
                      "dlabel_lift1": [None if R[arm][s].get("label_lift1") is None or base[s].get("label_lift1") is None
                                       else round(R[arm][s]["label_lift1"] - base[s]["label_lift1"], 3) for s in SEEDS]}
            L.append(f"- {arm} vs {V[arm]['vs']}: {json.dumps(V[arm])}")
        L.append(""); out[fam] = {"verdicts": V, "runs": {a: {str(s): R[a][s] for s in SEEDS} for a in R}}
    json.dump(out, open(os.path.join(HERE, "summary_k1.json"), "w"), indent=1)
    open(os.path.join(HERE, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
