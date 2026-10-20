"""Stage PD addendum K summary (declared before the cells finish).
On K64ap: G0 (global codeword removed from the local codons), PS (per-position codon classifiers), TR (tree codon head + exact joint
in codon_joint), TRG0 (TR + G0). COCO N44, seeds 42-44.
(1) epoch curves of the new arms as addendum E (student = the run's own routing and mid-eval; cbmean = codebook-mean sibling);
(2) final-checkpoint (e044) differences vs K64ap (single delta; TRG0 also vs G0 and vs TR), per-seed paired, P-HEALTH vs K64, and
    the pre-registered readings; K64ap numbers come from the addendum I/J scoring (ij/);
(3) codon map table (codonmap/: k/ for the new arms, ij/ for K64 / K64ap); (4) codon stability per epoch (stability/).
Writes summary_pd_k.json and SUMMARY_K.md. Descriptive, n = 3, no test."""
import csv, glob, json, os
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; HERE = os.path.join(TD, "stagePD")
B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/eval_runs.txt"
S2B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageS2_axis_captions_20261009/eval_runs.txt"
OBJ = {"coco": ["C_primary_object", "C_secondary_object"]}
SEEDS = (42, 43, 44)
NEW = ("S2cK64apG0_N44", "S2cK64apPS_N44", "S2cK64apTR_N44", "S2cK64apTRG0_N44"); OLD = ("S2cK64_N44", "S2cK64ap_N44")
SCORE_DIR = {**{a: os.path.join(HERE, "k") for a in NEW}, "S2cK64ap_N44": os.path.join(HERE, "ij"), "S2cK64_N44": os.path.join(HERE, "g")}
COMP = [("S2cK64apG0_N44", "S2cK64ap_N44"), ("S2cK64apPS_N44", "S2cK64ap_N44"), ("S2cK64apTR_N44", "S2cK64ap_N44"),
        ("S2cK64apTRG0_N44", "S2cK64ap_N44"), ("S2cK64apTRG0_N44", "S2cK64apG0_N44"), ("S2cK64apTRG0_N44", "S2cK64apTR_N44")]
KEYS = ["mAP", "unique", "dead", "S_obj", "R_primary", "R_scene", "label_lift1", "d7_slot1", "agree", "cos", "overlap", "nmi", "kept_student"]
HIGHER_BETTER = {"mAP": True, "unique": True, "dead": False, "S_obj": True, "R_primary": True, "R_scene": True, "label_lift1": True,
                 "d7_slot1": True, "agree": True, "cos": False, "overlap": False, "nmi": False, "kept_student": False}


def jl(p):
    return json.load(open(p)) if os.path.exists(p) and os.path.getsize(p) > 0 else None


def runname(rd):
    return os.path.basename(rd.rstrip("/")).split("+", 1)[1].split("+bs")[0]


def metrics(O, ds, rd, edir, routing, logrows):
    n = runname(rd) + "__" + os.path.basename(edir); e = int(os.path.basename(edir)[1:4]); o = {}
    if routing == "student":
        r = [x for x in logrows if int(x["epoch"]) == e][0]
        if r.get("eval_mAP_at_R", ""):
            o.update(mAP=float(r["eval_mAP_at_R"]), unique=float(r["eval_unique_code_ratio"]), dead=float(r["eval_dead_code_ratio_mean"]))
        md = jl(os.path.join(O, "mask_diag", n + ".json"))
        if md:
            o["kept_student"] = md["kept_slots_student_post"]
    else:
        m = jl(os.path.join(O, "mideval", n + ".json"))
        if m:
            o.update(mAP=m["eval_mAP_at_R"], unique=m["eval_unique_code_ratio"], dead=m["eval_dead_code_ratio_mean"])
    g = jl(os.path.join(O, "gstrat", n + ".json"))
    if g:
        pa = g["codon"]["lexical"]["per_axis"]
        o["S_obj"] = float(np.mean([pa[a]["R"] for a in OBJ[ds]])); o["R_primary"] = pa["C_primary_object"]["R"]
        o["R_scene"] = pa["C_scene_type"]["R"] if pa.get("C_scene_type") else None
    lab = jl(os.path.join(O, "labels", n + ".json"))
    if lab:
        o["label_lift1"] = lab["codon_all"]["lift_per_local_slot"][0]
    d4 = jl(os.path.join(O, "d4d6", n + ".json"))
    if d4:
        o["agree"] = float(np.mean([v["p_same_codeword_train_vs_deploy"] for v in d4["D4_pairwise"].values()]))
    sl = jl(os.path.join(O, "slot", n + ".json"))
    if sl:
        v = list(sl.values())[0]["deployed"]; o.update(cos=v["slot_token_cos_mean"], overlap=v["slot_overlap_mean"], nmi=v["nmi_mean"])
    d7 = jl(os.path.join(O, "d7c", n + ".json"))
    if d7:
        o["d7_slot1"] = list(d7["runs"].values())[0]["deployed"]["per_slot_mean"][0]
    return e, o


def load_runs():
    runs = {}
    for f in (B, S2B):
        for line in open(f):
            p = line.split()
            if len(p) == 4 and p[0] == "coco" and p[1] in NEW + OLD + ("S2c_N44",):
                runs.setdefault(p[1], {})[int(p[2])] = p[3]
    return runs


def curves(runs):
    out, L = {}, []
    for arm in NEW:
        O = SCORE_DIR[arm]; D = {}
        for s, rd in runs.get(arm, {}).items():
            logrows = list(csv.DictReader(open(os.path.join(rd, "log.csv"))))
            for edir in sorted(glob.glob(os.path.join(rd, "epoch_ckpt", "e[0-9][0-9][0-9]"))):
                for routing, d in (("student", edir), ("cbmean", edir + "_cb")):
                    if routing == "cbmean" and not os.path.isdir(d):
                        continue
                    e, o = metrics(O, "coco", rd, d, routing, logrows)
                    D.setdefault(e, {}).setdefault(routing, {})[s] = o
        key = f"coco {arm}"; out[key] = {}
        L += [f"## Epoch curves: {key}", "", "| epoch | routing | " + " | ".join(KEYS) + " |", "|" + "---|" * (len(KEYS) + 2)]
        for e in sorted(D):
            for routing in ("cbmean", "student"):
                if routing not in D[e]:
                    continue
                row = []; out[key].setdefault(str(e), {})[routing] = {}
                for k in KEYS:
                    vals = [v for v in (D[e][routing].get(s, {}).get(k) for s in SEEDS) if v is not None]
                    m = float(np.mean(vals)) if vals else None
                    out[key][str(e)][routing][k] = m
                    row.append("—" if m is None else (f"{m:+.3f}" if k in ("S_obj", "R_primary", "R_scene") else f"{m:.3f}"))
                L.append(f"| {e} | {routing} | " + " | ".join(row) + " |")
        best = {}
        for routing in ("cbmean", "student"):
            for k in KEYS:
                cand = [(e, out[key][str(e)][routing][k]) for e in sorted(D) if routing in out[key][str(e)] and out[key][str(e)][routing].get(k) is not None]
                if cand:
                    be = (max if HIGHER_BETTER[k] else min)(cand, key=lambda t: t[1]); best[f"{routing}:{k}"] = {"epoch": be[0], "value": be[1]}
        out[key]["best_epoch"] = best
        L += ["", "Best epoch per metric: " + "; ".join(f"{k} e{v['epoch']} ({v['value']:.3f})" for k, v in best.items()), ""]
    return out, L


def final(runs, arm):
    """per seed: e044 metrics with the run's own routing (student where present)."""
    O = SCORE_DIR[arm]; res = {}
    for s, rd in runs.get(arm, {}).items():
        logrows = list(csv.DictReader(open(os.path.join(rd, "log.csv"))))
        edir = os.path.join(rd, "epoch_ckpt", "e044")
        if os.path.isdir(edir):
            res[s] = metrics(O, "coco", rd, edir, "student", logrows)[1]
    return res


def codonmap(runs):
    tab = {}
    for arm in ("S2c_N44",) + OLD + NEW:
        for s, rd in runs.get(arm, {}).items():
            j = jl(os.path.join(HERE, "k" if arm in NEW else "ij", "codonmap", runname(rd) + ".json"))
            if j:
                tab.setdefault(arm, {})[s] = j
    return tab


def main():
    runs = load_runs(); out = {"runs": {a: {str(s): rd for s, rd in v.items()} for a, v in runs.items()}}
    L = ["# Stage PD addendum K: codon collision on K64ap — G0 (global codeword removed), PS (per-position classifiers), TR (tree head), TRG0; COCO N44", "",
         "Means of seeds 42–44. Descriptive, n = 3, no test. Final = epoch-44 checkpoint with the run's own routing (student where present).", ""]
    fin = {a: final(runs, a) for a in NEW + OLD}
    base = fin["S2cK64_N44"]
    L += ["## Final checkpoint vs the single-delta comparator", "",
          "| arm | vs | ΔmAP@R | Δunique | Δdead | ΔS_obj | ΔR_primary | Δcos | Δoverlap | Δkept | health vs K64 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    out["final"] = {a: {str(s): v for s, v in fin[a].items()} for a in fin}; out["delta"] = {}
    for arm, c in COMP:
        row = [arm, c]; key = f"{arm} vs {c}"; out["delta"][key] = {}
        for k in ("mAP", "unique", "dead", "S_obj", "R_primary", "cos", "overlap", "kept_student"):
            d = [fin[arm][s][k] - fin[c][s][k] for s in SEEDS if s in fin[arm] and s in fin[c]
                 and fin[arm][s].get(k) is not None and fin[c][s].get(k) is not None]
            out["delta"][key][k] = {"mean": float(np.mean(d)) if d else None, "per_seed": d}
            row.append("—" if not d else f"{np.mean(d):+.3f} ({sum(x > 0 for x in d)}/{len(d)} up)")
        hu = [fin[arm][s]["unique"] >= base[s]["unique"] - 0.08 for s in SEEDS if s in fin[arm] and s in base and "unique" in fin[arm][s]]
        hd = [fin[arm][s]["dead"] <= max(0.30, base[s]["dead"] + 0.05) for s in SEEDS if s in fin[arm] and s in base and "dead" in fin[arm][s]]
        row.append(f"unique {sum(hu)}/{len(hu)}, dead {sum(hd)}/{len(hd)}"); L.append("| " + " | ".join(row) + " |")
    cm = codonmap(runs); out["codonmap"] = cm
    L += ["", "## Codon map (final checkpoint, mid-eval validation rows; means over seeds)", "",
          "| arm | K | distinct codons, codeword-only (per codebook) | codons used per sample (local mean) | H(codon∣codeword) local | codewords per codon local | share = codeword-only decode (local) | unique tuples | unique codon codes |",
          "|---|---|---|---|---|---|---|---|---|"]
    agg = {}
    for arm, per in cm.items():
        J = list(per.values()); M = J[0]["M"]
        dco = [float(np.mean([j["distinct_codons_codeword_only"][m] for j in J])) for m in range(M)]
        loc = lambda key: float(np.mean([np.mean([j["per_codebook"][m][key] for m in range(1, M)]) for j in J]))
        a = {"K": J[0]["K"], "distinct_codeword_only": dco, "codons_used_local": loc("codons_used"), "H_codon_given_codeword_local": loc("H_codon_given_codeword_bits"),
             "codewords_per_codon_local": loc("codewords_per_used_codon"), "share_equal_local": loc("share_codon_equals_codeword_only_decode"),
             "unique_tuples": float(np.mean([j["unique_codeword_tuples_all"] for j in J])), "unique_codon_codes": float(np.mean([j["unique_codon_codes_all"] for j in J])), "n_seeds": len(J)}
        agg[arm] = a
        L.append(f"| {arm} | {a['K']} | {' / '.join(f'{x:.1f}' for x in dco)} | {a['codons_used_local']:.1f} | {a['H_codon_given_codeword_local']:.3f} | "
                 f"{a['codewords_per_codon_local']:.2f} | {a['share_equal_local']:.3f} | {a['unique_tuples']:.3f} | {a['unique_codon_codes']:.3f} |")
    out["codonmap_mean"] = agg
    # codon stability: codeword-only distinct codons and the share of codewords whose codon changed, per epoch (local mean)
    L += ["", "## Codon stability (codeword-only decode at every checkpoint; local codebooks; means over seeds)", "",
          "| arm | " + " | ".join(f"e{e}" for e in range(4, 45, 5)) + " |", "|---|" + "---|" * 9]
    stab = {}
    for arm in ("S2cK64ap_N44",) + NEW:
        J = [jl(os.path.join(HERE, "k", "stability", runname(rd) + ".json")) for s, rd in runs.get(arm, {}).items()]
        J = [j for j in J if j]
        if not J:
            continue
        cells = []
        for e in range(4, 45, 5):
            ds = [np.mean([p["distinct"] for p in j["epochs"][str(e)]["per_codebook"][1:]]) for j in J if str(e) in j["epochs"]]
            chs = [np.mean([p["changed_vs_prev"] for p in j["epochs"][str(e)]["per_codebook"][1:]]) for j in J
                   if str(e) in j["epochs"] and j["epochs"][str(e)]["per_codebook"][1]["changed_vs_prev"] is not None]
            stab.setdefault(arm, {})[e] = {"distinct": float(np.mean(ds)) if ds else None, "changed": float(np.mean(chs)) if chs else None}
            cells.append("—" if not ds else (f"{np.mean(ds):.1f}" + ("" if not chs else f" ({np.mean(chs):.2f})")))
        L.append(f"| {arm} | " + " | ".join(cells) + " |")
    L += ["", "Cell = distinct codons among 64 codewords (share of codewords whose codon changed since the previous checkpoint)."]
    out["stability"] = stab
    # pre-registered readings (addendum K)
    R = ["", "## Pre-registered readings (addendum K)", ""]; dl = out["delta"]
    def m(key, k):
        return dl.get(key, {}).get(k, {}).get("mean")
    base_cpc = agg.get("S2cK64ap_N44", {}).get("codewords_per_codon_local")
    for arm in NEW:
        key = f"{arm} vs S2cK64ap_N44"
        if m(key, "mAP") is None or arm not in agg:
            continue
        cpc, du, ma, so = agg[arm]["codewords_per_codon_local"], m(key, "unique"), m(key, "mAP"), m(key, "S_obj")
        fell = cpc <= 1.35 or du >= 0.03
        unchanged = cpc > 1.50 and du < 0.015
        rd = ("(a) collision falls at no cost — candidate" if fell and ma >= -0.008 and so is not None and abs(so) <= 0.05 else
              "(b) collision falls, retrieval < K64ap − .008 — trade-off, user decision" if fell and ma < -0.008 else
              "(c) collision unchanged — the lever does not reach it" if unchanged else
              "collision falls but S_obj moves > .05" if fell else "none of (a)-(c) fits exactly")
        R.append(f"- {arm}: codewords per codon (local, per sample) {cpc:.2f} (K64ap {base_cpc:.2f}), Δunique {du:+.3f}, ΔmAP@R {ma:+.3f}, "
                 f"ΔS_obj {so:+.3f} → {rd}")
    for key in ("S2cK64apTRG0_N44 vs S2cK64apG0_N44", "S2cK64apTRG0_N44 vs S2cK64apTR_N44"):
        if m(key, "unique") is not None:
            R.append(f"- interaction, {key}: Δunique {m(key, 'unique'):+.3f}, ΔmAP@R {m(key, 'mAP'):+.3f}, ΔS_obj {m(key, 'S_obj'):+.3f}")
    cur, CL = curves(runs); out["curves"] = cur
    L += R + [""] + CL
    json.dump(out, open(os.path.join(HERE, "summary_pd_k.json"), "w"), indent=1)
    open(os.path.join(HERE, "SUMMARY_K.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
