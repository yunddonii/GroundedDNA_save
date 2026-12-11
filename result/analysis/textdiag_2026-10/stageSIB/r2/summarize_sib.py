"""SIB summary, revision r2 (2026-11-03; + completion guards of decision_ia_completed_sib_review_20261103 section 5 and the view-metric finite check of decision_sib_pev_completed_20261103; directive_sib_pev_20261103.txt sections 1 and 3). CURRENT = the working parent (existing outputs via
summarize_rcd.read; an additional benchmark, NOT the beta control); SIB0 (beta 0) and SIBb01 (beta .1) = from-scratch runs scored by the
existing chain (default path; SIB keeps the CURRENT architecture). Same validation queries -> full opt_train DB, final global-first BIOG.
Per dataset and arm vs CURRENT: the selection_policy final-BIOG screen guard (own-lift rel >= -.05 every axis, S4 delta >= 0, U/N delta >= -.05,
mAP delta >= -.008, validity finite and 1.0 / 15); "collision metrics improved" = U/N up AND pair down, separate from a useful claim that also
needs the guard. SIBb01 vs SIB0 = the beta effect (the matched control). Also: graph coverage per axis, the run's own SIB stats (R, q
entropy, usage entropy, hard codon sharing on edges, sampler coverage), the fixed view diagnostic. Missing / non-finite / no SIB steps /
missing view diagnostic -> INCOMPLETE. Seed 42 = screening only. Exit 0 = complete, 1 = incomplete."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TDIR = os.path.dirname(os.path.dirname(HERE))   # stageSIB/r2 -> textdiag root
RA = os.path.join(TDIR, "stageRA"); IA = os.path.join(TDIR, "stageIA")
sys.path.insert(0, RA)
import summarize_rcd as SR                                    # noqa: E402
RCD_O = SR.O; ARMS = ("SIB0r2", "SIBb01r2")
GROUPS = ("coco_T10W15", "nus_base", "flickr25k_base"); DS = {"coco_T10W15": "coco", "nus_base": "nus", "flickr25k_base": "flickr25k"}
RES = "/home/yschoi/GroundedDNA/result"
TAG = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s42", "nus_base": "td1_nus_V6fK64apG0PS{a}_N9_s42", "flickr25k_base": "td1_flickr_V6fK64apG0PS{a}_N9_s42"}


def read(g, which):
    SR.O = RCD_O if which == "CURRENT" else os.path.join(HERE, "out", which)
    try:
        return SR.read(g, 42, which)
    finally:
        SR.O = RCD_O


def jl(p):
    return json.load(open(p)) if p and os.path.exists(p) else None


def coll(g, which):
    p = os.path.join(RA, "collision", f"{g}_s42.json") if which == "CURRENT" else os.path.join(HERE, "out", which, "collision", f"{g}_s42.json")
    return ((jl(p) or {}).get("BIOG")) or {}


def vd(which, g):
    p = jl(os.path.join(IA, "out", "viewdiag", f"CURRENT_{DS[g]}_s42.json") if which == "CURRENT" else os.path.join(HERE, "out", "viewdiag", f"{which}_{DS[g]}_s42.json"))
    if p is None:
        return None
    q = p["pairs"]["aug0_vs_aug1"]
    return {"tuple5": q["tuple5_codeword_agree"], "local12": q["biog_local12_agree"], "biog15": q["biog15_agree"],
            "repeat": all(p["repeat_same_input"][k] for k in ("codeword_equal", "raw_equal", "biog_equal"))}


def run_dir(g, arm):
    import glob
    m = glob.glob(os.path.join(RES, f"*_{TAG[g].format(a=arm)}+bs+64+e+60+proj_lr+0.001"))
    return m[0] if len(m) == 1 else None


def cell(g):
    c = read(g, "CURRENT"); out = {"c": c, "arms": {}, "missing": []}
    vc = vd("CURRENT", g)
    if c is None or vc is None or not vc["repeat"] or not all(SR.finite(vc[k]) for k in ("tuple5", "local12", "biog15")):
        out["missing"].append("CURRENT readings / view diagnostic (present, repeat identical, tuple5 / local12 / biog15 finite)"); return out
    if not (SR.finite(c.get("own")) and len(c["own"]) == 4 and all(v > 0 for v in c["own"])):
        out["missing"].append("CURRENT own"); return out
    if not all(SR.finite(c.get(k)) for k in ("mAP", "UB", "pair", "S4", "dec", "p1")):
        out["missing"].append("CURRENT mAP / U / pair / S4 / decoding / near"); return out
    gs = jl(os.path.join(HERE, "graph", f"graph_{DS[g]}_s42.json"))
    if gs is None or not all(SR.finite(v.get("coverage_rows_with_edge")) for v in gs.get("axes", {}).values()) or len(gs.get("axes", {})) != 4:
        out["missing"].append("graph coverage missing / non-finite"); return out
    for arm in ARMS:
        d = read(g, arm); rd = run_dir(g, arm); st = jl(os.path.join(rd, "sib_stats.json")) if rd else None; v = vd(arm, g)
        a = {"d": d, "coll": coll(g, arm), "stats": st, "vd": v, "run_dir": rd}
        bad = []
        if d is None:
            bad.append("scorer outputs")
        else:
            bad += [k for k in ("mAP", "UB", "pair", "S4", "own", "valid", "L") if not SR.finite(d.get(k))]
            if SR.finite(d.get("own")) and len(d["own"]) != 4:
                bad.append("own (4)")
        if st is None or not st.get("per_epoch") or not all(e["steps"] > 0 for e in st["per_epoch"].values()):
            bad.append("SIB stats / steps")
        else:
            ls_ = lastep(st)
            if not all(SR.finite(ls_[k]) for k in ("R", "loc", "it", "glob", "qH", "useH", "share")) or ls_["R_steps"] == 0:
                bad.append("R / entropy / sharing statistics missing or non-finite")
        if d is not None and not (SR.finite(d.get("dec")) and SR.finite(d.get("p1"))):
            bad.append("decoding AP / near P(share|d=1) missing or non-finite")
        if v is None or not v["repeat"] or not all(SR.finite(v[k]) for k in ("tuple5", "local12", "biog15")):
            bad.append("view diagnostic present with identical repeat and finite tuple5 / local12 / biog15")
        a["missing"] = bad
        if not bad:
            own_rel = (np.array(d["own"]) / np.array(c["own"]) - 1).tolist()
            crit = {"mAP delta >= -.008": d["mAP"] - c["mAP"] >= -0.008, "U/N delta >= -.05": d["UB"] - c["UB"] >= -0.05, "S4 delta >= 0": d["S4"] - c["S4"] >= 0,
                    "own lift rel >= -.05 every axis": all(x >= -0.05 for x in own_rel), "validity 1.0 / 15": d["valid"] == 1.0 and d["L"] == 15}
            imp = bool(d["UB"] > c["UB"] and d["pair"] < c["pair"])
            a.update(own_rel=own_rel, criteria=crit, gate=all(crit.values()), collision_metrics_improved=imp, useful_collision_improvement_claim=imp and all(crit.values()))
        out["arms"][arm] = a
    return out


def lastep(st):
    e = st["per_epoch"][max(st["per_epoch"], key=int)]; n = e["steps"]
    return {"R_steps": e["R_steps"], "R": e["R"] / max(1, e["R_steps"]), "loc": e["loc"] / n, "it": e["it"] / n, "glob": e["glob"] / n, "anchors": [x / n for x in e["anchors"]],
            "qH": [x / n for x in e["q_entropy"]], "useH": [x / n for x in e["usage_entropy"]], "share": e["hard_share_sum"] / max(1, e["hard_share_n"])}


def main():
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); pc = lambda v: " / ".join(f"{x:+.1%}" for x in v)
    L = ["# SIB r2 (corrected negative-relation contract) — semantic-neighbourhood conditional-IB surrogate (SIB0 beta 0, SIBb01 beta .1) vs the working parent (seed 42)", "",
         "Same command as the parent through sib_entry.py: the local instance NT-Xent and the diagonal text-DNA NT-Xent are replaced by graph",
         "multi-positive contrastives (clean pre-VQ local tokens; RAW 64-codon distributions vs captions), global keeps the aug0/aug1 visual-token",
         "NT-Xent at lambda/5 (a retrieval surrogate, not full-DNA sufficiency), R = pair JS / log 2 on trusted pseudo-caption edges (beta 0 / .1).",
         "UOT teacher / student kept; balanced batches; clean main forward (EMA once), caption-free aux forwards (no EMA). Readings: validation",
         "queries -> full opt_train DB, final BIOG, existing scorers (default path). CURRENT is an extra benchmark; SIBb01 vs SIB0 is the beta",
         "control. Seed 42 = screening only; no test.", ""]
    out, verd, complete = {}, {a: [] for a in ARMS}, True
    for g in GROUPS:
        L += [f"## {g}", ""]; r = cell(g); out[g] = r
        if r["missing"]:
            L += [f"INCOMPLETE — {'; '.join(r['missing'])}", ""]; complete = False; continue
        c = r["c"]; gs = jl(os.path.join(HERE, "graph", f"graph_{DS[g]}_s42.json"))
        if gs:
            L.append("Graph coverage (rows with >= 1 trusted edge / valid rows): " + "; ".join(f"{ax} {d['coverage_rows_with_edge']:.3f} ({d['edges']} edges)" for ax, d in gs["axes"].items()))
            L.append("")
        cc = coll(g, "CURRENT"); vc = vd("CURRENT", g)
        for arm in ARMS:
            a = r["arms"][arm]
            if a["missing"]:
                L += [f"### {arm}: INCOMPLETE — {'; '.join(a['missing'])}", ""]; complete = False; verd[arm].append(None); continue
            d, dc, v = a["d"], a["coll"], a["vd"]; s = lastep(a["stats"])
            L += [f"### {arm} (seed 42)", "", "| reading | CURRENT -> arm |", "|---|---|",
                  f"| val mAP@R (full DB, BIOG) | {c['mAP']:.4f} -> {d['mAP']:.4f} (Δ {d['mAP'] - c['mAP']:+.4f}) |",
                  f"| U/N | {c['UB']:.4f} -> {d['UB']:.4f} (Δ {d['UB'] - c['UB']:+.4f}) |", f"| pair collision | {c['pair']:.3e} -> {d['pair']:.3e} |",
                  f"| singleton fraction / largest bucket | {cc.get('singleton_fraction', float('nan')):.3f} / {cc.get('largest_bucket')} -> {dc.get('singleton_fraction', float('nan')):.3f} / {dc.get('largest_bucket')} |",
                  f"| S4 | {c['S4']:.4f} -> {d['S4']:.4f} (Δ {d['S4'] - c['S4']:+.4f}) |",
                  f"| own lift per axis | {f3(c['own'])} -> {f3(d['own'])} (rel {pc(a['own_rel'])}) |",
                  (f"| codon-only decoding AP per axis | {f3(c['dec'])} -> {f3(d['dec'])} |" if SR.finite(c.get('dec')) and SR.finite(d.get('dec')) else "| decoding AP | n/a |"),
                  (f"| near: absolute P(share given d = 1) per axis | {f3(c['p1'])} -> {f3(d['p1'])} |" if SR.finite(c.get('p1')) and SR.finite(d.get('p1')) else "| near | n/a |"),
                  f"| validity / length | {d['valid']} / {d['L']} |",
                  f"| aug0-aug1 5-tuple / local-12 BIOG / BIOG-15 | {vc['tuple5']:.3f} / {vc['local12']:.3f} / {vc['biog15']:.3f} -> {v['tuple5']:.3f} / {v['local12']:.3f} / {v['biog15']:.3f} |",
                  f"| last-epoch SIB stats: R / local / image-text / global; anchors per step per axis | {s['R']:.4f} / {s['loc']:.3f} / {s['it']:.3f} / {s['glob']:.3f}; {' / '.join(f'{x:.1f}' for x in s['anchors'])} |",
                  f"| last-epoch q entropy / usage entropy per local slot (max log 64 = 4.159); hard codon sharing on edges | {f3(s['qH'])} / {f3(s['useH'])}; {s['share']:.3f} |", "",
                  "guard: " + "; ".join(f"{k} {'✓' if v_ else '✗'}" for k, v_ in a["criteria"].items()) + f" -> {'PASS' if a['gate'] else 'FAIL'}; "
                  f"collision metrics improved: {'yes' if a['collision_metrics_improved'] else 'no'}; useful collision claim: {'yes' if a['useful_collision_improvement_claim'] else 'no'}", ""]
            verd[arm].append(a["gate"])
        if all(not r["arms"][x]["missing"] for x in ARMS):
            p, q = r["arms"]["SIB0r2"]["d"], r["arms"]["SIBb01r2"]["d"]
            L += [f"Beta effect (SIBb01r2 − SIB0r2): mAP {q['mAP'] - p['mAP']:+.4f}, U/N {q['UB'] - p['UB']:+.4f}, pair {q['pair'] - p['pair']:+.2e}, S4 {q['S4'] - p['S4']:+.4f}, "
                  f"own rel {pc((np.array(q['own']) / np.array(p['own']) - 1).tolist())}.", ""]
    for arm in ARMS:
        x = verd[arm]
        L.append(f"Seed-42 screen guard {arm}: " + ("INCOMPLETE" if not complete or len(x) < 3 or any(v is None for v in x) else (f"PASS 3 / 3" if all(x) else f"FAIL ({sum(map(bool, x))} / 3 pass)")))
    L += ["", "Limits: R is a conditional-IB surrogate on RAW soft codons under pseudo-caption edges (not the true semantic I(X;C|S), not final-BIOG MI);",
          "the global visual-token NT-Xent is a retrieval surrogate, not a full-DNA sufficiency objective; axes with little graph coverage are untested."]
    open(os.path.join(HERE, "SUMMARY_SIB_s42.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary_sib_s42.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
