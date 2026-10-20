"""Stage PD addendum L summary (declared before the cells finish): P-TXT of the interpretability-centred candidate K64apG0 against its
matched text-OFF (K64G0OFF), on COCO N44 and NUS N9, plus the COCO N39 stability length.
(1) P-TXT per seed (codon and codeword S_obj, S4) with T = .18 (COCO) / .15 (NUS); COCO N39 is read against the OFF N44 run's e039
    checkpoint (labelled: OFF with the N44 epsilon schedule);
(2) P-A3 per seed; (3) within-network student - codebook-mean; (4) retrieval vs OFF (and vs K64ap on COCO N44);
(5) codon map; (6) epoch curves (student / codebook-mean / OFF).
Scores: K64apG0 COCO N44 from stagePD/k/, K64ap COCO N44 from stagePD/ij/, everything else from stagePD/l/.
Writes summary_pd_l.json and SUMMARY_L.md. Descriptive, n = 3, no test."""
import csv, glob, json, os
import numpy as np

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"; HERE = os.path.join(TD, "stagePD")
B = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePD_plan_distill_20261013/eval_runs.txt"
OBJ = {"coco": ["C_primary_object", "C_secondary_object"], "nus": ["C_primary_object"]}
AX = ["C_primary_object", "C_secondary_object", "C_activity_or_relation", "C_scene_type"]
T = {"coco": 0.18, "nus": 0.15}
SEEDS = (42, 43, 44)
SCORE = {("coco", "S2cK64apG0_N44"): "k", ("coco", "S2cK64ap_N44"): "ij"}
ARMS = [("coco", "S2cK64apG0_N44"), ("coco", "S2cK64G0OFF_N44"), ("coco", "S2cK64apG0_N39"), ("nus", "S2cK64apG0_N9"),
        ("nus", "S2cK64G0OFF_N9"), ("coco", "S2cK64ap_N44")]
PTXT = [("coco", "S2cK64apG0_N44", 44, "S2cK64G0OFF_N44", 44, "matched"),
        ("nus", "S2cK64apG0_N9", 9, "S2cK64G0OFF_N9", 9, "matched"),
        ("coco", "S2cK64apG0_N39", 39, "S2cK64G0OFF_N44", 39, "OFF = the N44 run's e039 checkpoint (N44 epsilon schedule)")]


def jl(p):
    return json.load(open(p)) if os.path.exists(p) and os.path.getsize(p) > 0 else None


def runname(rd):
    return os.path.basename(rd.rstrip("/")).split("+", 1)[1].split("+bs")[0]


def load_runs():
    runs = {}
    for line in open(B):
        p = line.split()
        if len(p) == 4 and (p[0], p[1]) in ARMS:
            runs.setdefault((p[0], p[1]), {})[int(p[2])] = p[3]
    return runs


def odir(ds, arm):
    return os.path.join(HERE, SCORE.get((ds, arm), "l"))


def metrics(ds, arm, rd, e, routing):
    """routing: 'own' (the run's own routing = student or OFF) or 'cb' (codebook-mean sibling)."""
    O = odir(ds, arm); n = runname(rd) + f"__e{e:03d}" + ("_cb" if routing == "cb" else ""); o = {}
    if routing == "own":
        rows = [r for r in csv.DictReader(open(os.path.join(rd, "log.csv"))) if int(r["epoch"]) == e]
        if rows and rows[0].get("eval_mAP_at_R", ""):
            r = rows[0]; o.update(mAP=float(r["eval_mAP_at_R"]), unique=float(r["eval_unique_code_ratio"]), dead=float(r["eval_dead_code_ratio_mean"]))
    else:
        m = jl(os.path.join(O, "mideval", n + ".json"))
        if m:
            o.update(mAP=m["eval_mAP_at_R"], unique=m["eval_unique_code_ratio"], dead=m["eval_dead_code_ratio_mean"])
    g = jl(os.path.join(O, "gstrat", n + ".json"))
    if g:
        for lev in ("codon", "codeword"):
            lx = g[lev]["lexical"]; pa = lx["per_axis"]
            o[f"{lev}_Sobj"] = float(np.mean([pa[a]["R"] for a in OBJ[ds]])); o[f"{lev}_S4"] = lx["S"]["value"]
            o[f"{lev}_S4ci"] = lx["S"].get("ci95"); o[f"{lev}_axes_pos"] = sum(pa[a]["R"] > 0 for a in AX if a in pa)
            for a in AX:
                if a in pa:
                    o[f"{lev}_R_{a.split('_', 1)[1]}"] = pa[a]["R"]
    sl = jl(os.path.join(O, "slot", n + ".json"))
    if sl:
        v = list(sl.values())[0]["deployed"]; o.update(cos=v["slot_token_cos_mean"], overlap=v["slot_overlap_mean"], nmi=v["nmi_mean"])
    lab = jl(os.path.join(O, "labels", n + ".json"))
    if lab:
        o["label_lift1"] = lab["codon_all"]["lift_per_local_slot"][0]
    return o


def fmt(x, sign=True):
    return "—" if x is None else (f"{x:+.3f}" if sign else f"{x:.3f}")


def main():
    runs = load_runs(); out = {"runs": {f"{d} {a}": {str(s): r for s, r in v.items()} for (d, a), v in runs.items()}}
    L = ["# Stage PD addendum L: K64apG0 vs its matched text-OFF (COCO N44, NUS N9) and the COCO N39 length", "",
         "Deployed codes. Means of seeds 42–44; per seed in brackets. Descriptive, n = 3, no test.", ""]
    # (1) P-TXT
    L += ["## P-TXT (S_obj: COCO = primary + secondary object R, NUS = primary object R)", "",
          "| dataset | arm (epoch) | OFF reference | level | arm S_obj | OFF S_obj | Δ per seed | ≥ T on | ΔS4 per seed |", "|---|---|---|---|---|---|---|---|---|"]
    out["ptxt"] = {}
    for ds, arm, ea, off, eo, note in PTXT:
        A = {s: metrics(ds, arm, runs[(ds, arm)][s], ea, "own") for s in SEEDS if s in runs.get((ds, arm), {})}
        Z = {s: metrics(ds, off, runs[(ds, off)][s], eo, "own") for s in SEEDS if s in runs.get((ds, off), {})}
        for lev in ("codon", "codeword"):
            ss = [s for s in SEEDS if A.get(s, {}).get(f"{lev}_Sobj") is not None and Z.get(s, {}).get(f"{lev}_Sobj") is not None]
            d = [A[s][f"{lev}_Sobj"] - Z[s][f"{lev}_Sobj"] for s in ss]
            d4 = [A[s][f"{lev}_S4"] - Z[s][f"{lev}_S4"] for s in ss]
            npass = sum(x >= T[ds] for x in d)
            out["ptxt"][f"{ds} {arm} {lev}"] = {"delta": d, "delta_S4": d4, "pass": npass, "n": len(d), "T": T[ds], "off": off, "off_epoch": eo, "note": note}
            L.append(f"| {ds} | {arm} (e{ea}) | {off} e{eo} ({note}) | {lev} | {fmt(np.mean([A[s][f'{lev}_Sobj'] for s in ss]) if ss else None)} | "
                     f"{fmt(np.mean([Z[s][f'{lev}_Sobj'] for s in ss]) if ss else None)} | {' / '.join(f'{x:+.3f}' for x in d)} | {npass}/{len(d)} (T {T[ds]}) | "
                     f"{' / '.join(f'{x:+.3f}' for x in d4)} |")
    # (2) P-A3, (3) within-network, (4) retrieval
    L += ["", "## P-A3 (per seed: S4 [CI], axes with R > 0) and within-network student − codebook-mean (S_obj)", "",
          "| dataset | arm (epoch) | level | S4 per seed | CI excludes 0 | axes R > 0 | student − cbmean S_obj per seed |", "|---|---|---|---|---|---|---|"]
    out["pa3"] = {}
    for ds, arm, e in (("coco", "S2cK64apG0_N44", 44), ("coco", "S2cK64apG0_N39", 39), ("nus", "S2cK64apG0_N9", 9),
                       ("coco", "S2cK64G0OFF_N44", 44), ("nus", "S2cK64G0OFF_N9", 9)):
        if (ds, arm) not in runs:
            continue
        A = {s: metrics(ds, arm, runs[(ds, arm)][s], e, "own") for s in SEEDS if s in runs[(ds, arm)]}
        Cb = {s: metrics(ds, arm, runs[(ds, arm)][s], e, "cb") for s in SEEDS if s in runs[(ds, arm)]} if "OFF" not in arm else {}
        for lev in ("codon", "codeword"):
            s4 = [A[s].get(f"{lev}_S4") for s in SEEDS if s in A]
            ci = [A[s].get(f"{lev}_S4ci") for s in SEEDS if s in A]
            cie = sum(1 for c in ci if c and c[0] > 0)
            ap = [A[s].get(f"{lev}_axes_pos") for s in SEEDS if s in A]
            wn = [A[s][f"{lev}_Sobj"] - Cb[s][f"{lev}_Sobj"] for s in SEEDS
                  if s in Cb and A[s].get(f"{lev}_Sobj") is not None and Cb[s].get(f"{lev}_Sobj") is not None]
            out["pa3"][f"{ds} {arm} {lev}"] = {"S4": s4, "ci_excl0": cie, "axes_pos": ap, "within": wn}
            L.append(f"| {ds} | {arm} (e{e}) | {lev} | {' / '.join(fmt(x) for x in s4)} | {cie}/{len(ci)} | {', '.join(str(x) for x in ap)} | "
                     f"{' / '.join(f'{x:+.3f}' for x in wn) if wn else '— (no student)'} |")
    L += ["", "## Retrieval and per-axis codon R (epoch N; mean [per seed])", "",
          "| dataset | arm (epoch) | mAP@R | unique | dead | codon R primary / secondary / activity / scene | slot cos | label lift slot 1 |", "|---|---|---|---|---|---|---|---|"]
    out["final"] = {}
    for ds, arm, e in (("coco", "S2cK64ap_N44", 44), ("coco", "S2cK64apG0_N44", 44), ("coco", "S2cK64G0OFF_N44", 44), ("coco", "S2cK64apG0_N39", 39),
                       ("nus", "S2cK64apG0_N9", 9), ("nus", "S2cK64G0OFF_N9", 9)):
        if (ds, arm) not in runs:
            continue
        A = {s: metrics(ds, arm, runs[(ds, arm)][s], e, "own") for s in SEEDS if s in runs[(ds, arm)]}
        out["final"][f"{ds} {arm}"] = {str(s): v for s, v in A.items()}
        mv = lambda k: [A[s].get(k) for s in SEEDS if A.get(s, {}).get(k) is not None]
        rr = " / ".join(fmt(np.mean(mv(f"codon_R_{a.split('_', 1)[1]}"))) if mv(f"codon_R_{a.split('_', 1)[1]}") else "—" for a in AX)
        L.append(f"| {ds} | {arm} (e{e}) | {fmt(np.mean(mv('mAP')), False) if mv('mAP') else '—'} [{' / '.join(f'{x:.4f}' for x in mv('mAP'))}] | "
                 f"{fmt(np.mean(mv('unique')), False) if mv('unique') else '—'} | {fmt(np.mean(mv('dead')), False) if mv('dead') else '—'} | {rr} | "
                 f"{fmt(np.mean(mv('cos')), False) if mv('cos') else '—'} | {fmt(np.mean(mv('label_lift1')), False) if mv('label_lift1') else '—'} |")
    # (5) codon map
    L += ["", "## Codon map (final checkpoint; local slots; means over seeds)", "",
          "| dataset | arm | codewords per used codon | codons per used codeword | H(codon∣codeword) | unique codeword tuples | unique codon codes |", "|---|---|---|---|---|---|---|"]
    for ds, arm in ARMS:
        if (ds, arm) not in runs:
            continue
        J = [jl(os.path.join(odir(ds, arm), "codonmap", runname(rd) + ".json")) for rd in runs[(ds, arm)].values()]
        J = [j for j in J if j]
        if not J:
            continue
        loc = lambda k: float(np.mean([np.mean([j["per_codebook"][m][k] for m in range(1, j["M"])]) for j in J]))
        L.append(f"| {ds} | {arm} | {loc('codewords_per_used_codon'):.2f} | {loc('codons_per_used_codeword'):.2f} | {loc('H_codon_given_codeword_bits'):.3f} | "
                 f"{np.mean([j['unique_codeword_tuples_all'] for j in J]):.3f} | {np.mean([j['unique_codon_codes_all'] for j in J]):.3f} |")
    # (6) epoch curves
    L += ["", "## Epoch curves (means over seeds): mAP@R / unique / codon S_obj / codeword S_obj / slot cos", ""]
    out["curves"] = {}
    for ds, arm in ARMS[:5]:
        if (ds, arm) not in runs:
            continue
        rd0 = list(runs[(ds, arm)].values())[0]
        eps = sorted(int(os.path.basename(x)[1:4]) for x in glob.glob(os.path.join(rd0, "epoch_ckpt", "e[0-9][0-9][0-9]")))
        for routing in (("own",) if "OFF" in arm else ("own", "cb")):
            row = []
            for e in eps:
                A = [metrics(ds, arm, rd, e, routing) for rd in runs[(ds, arm)].values()]
                mv = lambda k: [a[k] for a in A if a.get(k) is not None]
                cell = "/".join("—" if not mv(k) else (f"{np.mean(mv(k)):+.2f}" if "Sobj" in k else f"{np.mean(mv(k)):.3f}")
                                for k in ("mAP", "unique", "codon_Sobj", "codeword_Sobj", "cos"))
                row.append(f"e{e}: {cell}")
                out["curves"].setdefault(f"{ds} {arm} {routing}", {})[str(e)] = {k: (float(np.mean(mv(k))) if mv(k) else None) for k in ("mAP", "unique", "codon_Sobj", "codeword_Sobj", "cos")}
            L.append(f"- {ds} {arm} [{'student' if routing == 'own' and 'OFF' not in arm else ('OFF' if 'OFF' in arm else 'codebook-mean')}]: " + "; ".join(row))
    json.dump(out, open(os.path.join(HERE, "summary_pd_l.json"), "w"), indent=1)
    open(os.path.join(HERE, "SUMMARY_L.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
