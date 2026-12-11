"""R4-REPEAT summary (2026-11-03; review_macro_r4_repeat_20261103.txt section 4). The FIXED no-training R4 (K8 + CURRENT top-p) vs its own
CURRENT parent, seeds 42 (reused from stageRK/out, unmodified) and 43 / 44 (stageRK/r4repeat/out). Validation queries -> full opt_train DB,
final global-first BIOG, the existing scorers through rk_score.py --mode R4.
Per dataset: every seed separately, then the mean (and descriptive SD, n = 3, no significance claim) of the PAIRED deltas computed per seed from
its matched parent before rounding.
  General screen (the existing 3-seed definitions): mean mAP delta >= -.008; mean U/N delta >= -.05; mean S4 delta >= 0; mean seedwise own-lift
  relative delta >= -.05 on EVERY axis.
  Collision signal (reported separately): mean U/N up AND mean pair collision down, with per-seed directions and tuple -> RAW -> BIOG U/N.
  Semantic protection (decision_r4_rg8 section 4 tolerances, separate table, per seed and mean): codon-only decoding AP delta >= -.005 on every
  axis; near P(share | d = 1) relative delta >= -.05 on every axis.
Any missing / non-finite gate input, non-positive own denominator, or R4 validity != 1.0 / 15 -> INCOMPLETE (never a pass). The seed-42 FAIL is
preserved; pooled 3-seed and the newly evaluated 43 / 44 are reported separately. Selection-informed exploratory repetition, not independent
confirmation; no adoption follows from this file."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RK = os.path.dirname(HERE); RA = os.path.join(os.path.dirname(RK), "stageRA")
sys.path.insert(0, RA)
import summarize_rcd as SR                                    # noqa: E402
RCD_O = SR.O
GROUPS = ("coco_T10W15", "nus_base", "flickr25k_base"); AXN = ("primary", "slot 2", "action", "scene"); SEEDS = (42, 43, 44)


def read(g, s, which):
    SR.O = RCD_O if which == "CURRENT" else os.path.join(RK, "out", "R4") if s == 42 else os.path.join(HERE, "out", "R4")
    try:
        return SR.read(g, s, which)
    finally:
        SR.O = RCD_O


def seed_cell(g, s):
    c, d = read(g, s, "CURRENT"), read(g, s, "R4")
    if c is None or d is None:
        return {"ok": False, "why": f"missing input: CURRENT {c is not None}, R4 {d is not None}"}
    bad = [f"CURRENT {k}" for k in ("mAP", "UB", "pair", "S4") if not SR.finite(c.get(k))] + [f"R4 {k}" for k in ("mAP", "UB", "pair", "S4") if not SR.finite(d.get(k))]
    four = lambda v: SR.finite(v) and len(v) == 4
    for w, x in (("CURRENT", c), ("R4", d)):
        bad += [f"{w} {k} (4 finite)" for k in ("own", "dec", "p1") if not four(x.get(k))]
    if four(c.get("own")) and not all(v > 0 for v in c["own"]):
        bad.append("CURRENT own <= 0")
    if four(c.get("p1")) and not all(v > 0 for v in c["p1"]):
        bad.append("CURRENT P(share|d=1) <= 0")
    if not (d.get("valid") == 1.0 and d.get("L") == 15):
        bad.append(f"R4 validity / length {d.get('valid')} / {d.get('L')}")
    if bad:
        return {"ok": False, "why": "; ".join(bad), "c": c, "d": d}
    r = {"ok": True, "c": c, "d": d, "dmAP": d["mAP"] - c["mAP"], "dUB": d["UB"] - c["UB"], "dpair": d["pair"] - c["pair"], "dS4": d["S4"] - c["S4"],
         "own_rel": (np.array(d["own"]) / np.array(c["own"]) - 1).tolist(), "dec_d": (np.array(d["dec"]) - np.array(c["dec"])).tolist(),
         "p1_rel": (np.array(d["p1"]) / np.array(c["p1"]) - 1).tolist(),
         "chain": {w: [x.get("UK"), x.get("UR"), x.get("UB")] for w, x in (("CURRENT", c), ("R4", d))}}
    return r


def mean_sd(v):
    a = np.array(v, dtype=float); return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else float("nan")


def screen(cells):
    """cells: ok seed cells -> general screen / collision signal / semantic protection on the means of the paired deltas."""
    m = lambda k: float(np.mean([c[k] for c in cells])); ma = lambda k: np.mean([c[k] for c in cells], 0)
    own, dec, p1 = ma("own_rel"), ma("dec_d"), ma("p1_rel")
    gen = {"mean mAP delta >= -.008": m("dmAP") >= -0.008, "mean U/N delta >= -.05": m("dUB") >= -0.05, "mean S4 delta >= 0": m("dS4") >= 0,
           "mean own-lift rel >= -.05 every axis": bool((own >= -0.05).all())}
    col = {"mean U/N up": m("dUB") > 0, "mean pair down": m("dpair") < 0, "seed directions U/N up": [c["dUB"] > 0 for c in cells], "seed directions pair down": [c["dpair"] < 0 for c in cells]}
    sem = {"mean decoding AP delta >= -.005 every axis": bool((dec >= -0.005).all()), "mean near rel >= -.05 every axis": bool((p1 >= -0.05).all())}
    return {"general": gen, "general_pass": all(gen.values()), "collision": col, "collision_signal": col["mean U/N up"] and col["mean pair down"],
            "semantic": sem, "semantic_pass": all(sem.values()), "mean_own_rel": own.tolist(), "mean_dec_d": dec.tolist(), "mean_p1_rel": p1.tolist()}


def main():
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); pc = lambda v: " / ".join(f"{x:+.1%}" for x in v); sg = lambda v: " / ".join(f"{x:+.4f}" for x in v)
    L = ["# R4-REPEAT — the fixed no-training R4 (K8 cluster UOT + CURRENT adaptive top-p) on seeds 42 (reused) / 43 / 44 vs each own CURRENT parent", "",
         "Selection-informed exploratory repetition (the seed-42 near-threshold result motivated it), not independent confirmation. Validation",
         "queries -> full opt_train DB, final global-first BIOG, existing scorers through rk_score.py --mode R4 (unchanged). Paired deltas per seed from",
         "the matched parent, before rounding; mean and descriptive SD over n = 3 (no significance claim). The seed-42 FAIL is preserved. No adoption,",
         "extra seeds, alternative K, trained-router restart or combination follows from this file.", ""]
    out, complete = {}, True
    for g in GROUPS:
        cells = {s: seed_cell(g, s) for s in SEEDS}; out[g] = {"seeds": cells}
        L += [f"## {g}", ""]
        inc = [s for s in SEEDS if not cells[s]["ok"]]
        if inc:
            L += ["INCOMPLETE — " + "; ".join(f"seed {s}: {cells[s]['why']}" for s in inc), ""]; complete = False; continue
        L += ["| seed | mAP Δ | U/N Δ | pair Δ | S4 Δ | own-lift rel (primary / slot 2 / action / scene) | decoding AP Δ | near P(share\|d=1) rel | tuple→RAW→BIOG U/N CURRENT → R4 |", "|---|---|---|---|---|---|---|---|---|"]
        for s in SEEDS:
            c = cells[s]; ch = c["chain"]
            L.append(f"| {s} | {c['dmAP']:+.4f} | {c['dUB']:+.4f} | {c['dpair']:+.2e} | {c['dS4']:+.4f} | {pc(c['own_rel'])} | {sg(c['dec_d'])} | {pc(c['p1_rel'])} | "
                     f"{f3(ch['CURRENT'])} → {f3(ch['R4'])} |")
        ok = [cells[s] for s in SEEDS]
        for k, nm in (("dmAP", "mAP Δ"), ("dUB", "U/N Δ"), ("dpair", "pair Δ"), ("dS4", "S4 Δ")):
            mu, sd = mean_sd([c[k] for c in ok]); L.append(f"- 3-seed mean {nm}: {mu:+.4f} (SD {sd:.4f})")
        for label, cs in (("pooled 3 seeds (42-44)", ok), ("new seeds 43 / 44 only", [cells[43], cells[44]])):
            sc = screen(cs); out[g][label] = sc
            L += ["", f"### {label}",
                  "general screen: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in sc["general"].items()) + f" -> {'PASS' if sc['general_pass'] else 'FAIL'}",
                  f"mean own-lift rel {pc(sc['mean_own_rel'])}",
                  f"collision signal (mean U/N up and mean pair down): {'yes' if sc['collision_signal'] else 'no'}; seed U/N-up {sc['collision']['seed directions U/N up']}, pair-down {sc['collision']['seed directions pair down']}",
                  "semantic protection (separate; decision_r4_rg8 section 4): " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in sc["semantic"].items())
                  + f" -> {'PASS' if sc['semantic_pass'] else 'FAIL'}; mean decoding AP Δ {sg(sc['mean_dec_d'])}; mean near rel {pc(sc['mean_p1_rel'])}"]
        L.append("")
    if complete:
        L += ["## Verdict", ""] + [f"- {g}: pooled general {'PASS' if out[g]['pooled 3 seeds (42-44)']['general_pass'] else 'FAIL'}, collision signal "
              f"{'yes' if out[g]['pooled 3 seeds (42-44)']['collision_signal'] else 'no'}, semantic protection {'PASS' if out[g]['pooled 3 seeds (42-44)']['semantic_pass'] else 'FAIL'}; "
              f"new 43/44 general {'PASS' if out[g]['new seeds 43 / 44 only']['general_pass'] else 'FAIL'}" for g in GROUPS]
    L += ["", "Seed-42 record (SUMMARY_RK_R4_s42.md): general screen FAIL on NUS slot-2 own lift (-5.44 %); unchanged. Passing any screen here is a",
          "diagnostic result for the 11/4 review, not adoption; weak-axis AP / near, OFF-controlled meaning, absolute reliability and composition are",
          "assessed separately. No test, terminal or pin access; nothing trained."]
    open(os.path.join(HERE, "SUMMARY_RK_R4_REPEAT.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary_r4repeat.json"), "w"), indent=1, default=float)
    print("\n".join(L)); sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
