"""R4K16-3S summary (2026-11-04; decision_k16_bounded_screen_20261104 section 4). The fixed R4 with K = 16 (stageRK/k16/rk_score_k16.py) vs each
seed's own CURRENT parent, seeds 42 / 43 / 44 -- ALL NINE K16 results read from stageRK/k16/out/R4K16 for the parents in manifest.txt (no K8 or
seed-42 reuse, no fallback). Validation queries -> full opt_train DB, final global-first BIOG, existing scorers through the K16 copy.
Paired deltas per seed before rounding; dataset readings = unrounded means of the paired deltas (descriptive SD, n = 3, no significance).
  Guards (all required, on the means): mAP >= -.008; U/N >= -.05; S4 >= 0; own-lift rel >= -.05 every axis; decoding AP >= -.005 every axis;
  near P(share | d = 1) rel >= -.05 every axis; every seed valid 1.0 / length 15.
  Worthwhile collision gain (prospective practical minimum, not a statistical claim): mean BIOG U/N delta >= +.010 on EACH dataset AND mean
  BIOG pair-collision delta < 0 on EACH dataset AND pair collision down on >= 8 of the 9 seed-dataset pairs.
Missing / non-finite input, non-positive CURRENT denominators, or a collision file without valid counts -> INCOMPLETE (never a pass). Guards
without the gain = no worthwhile improvement. A pass is a screen result for a model decision, not adoption."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(os.path.dirname(HERE)); RA = os.path.join(TD, "stageRA")
sys.path.insert(0, RA)
import summarize_rcd as SR                                    # noqa: E402
RCD_O = SR.O; K16 = os.path.join(HERE, "out", "R4K16")
GROUPS = {"coco": "coco_T10W15", "nus": "nus_base", "flickr25k": "flickr25k_base"}; AXN = ("primary", "slot 2", "action", "scene"); SEEDS = (42, 43, 44)
MAN = {}
for line in open(os.path.join(HERE, "manifest.txt")):
    if line.strip() and not line.startswith("#"):
        ds, s, d = line.split(); MAN[(GROUPS[ds], int(s))] = d


def read(g, s, which):
    SR.O = RCD_O if which == "CURRENT" else K16
    try:
        return SR.read(g, s, which)
    finally:
        SR.O = RCD_O


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def fin(v):
    try:
        return bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def coll(g, s, which):
    co = jl(os.path.join(RA, "collision", f"{g}_s{s}.json") if which == "CURRENT" else os.path.join(K16, "collision", f"{g}_s{s}.json"))
    try:
        b = co["BIOG"]; N = int(co["N"]); tot = N * (N - 1) / 2
        if N <= 1 or not all(fin(b[k]) and float(b[k]) >= 0 for k in ("pair_collision", "unrelated_colliding_pairs", "unrelated_pairs")) or float(b["unrelated_pairs"]) <= 0:
            return None
        cp = round(float(b["pair_collision"]) * tot); uc = float(b["unrelated_colliding_pairs"])
        if not uc.is_integer() or uc > cp or uc > float(b["unrelated_pairs"]):
            return None
        return {"result_dir": co.get("result_dir"), "cp": cp, "P(coll | no label)": uc / float(b["unrelated_pairs"]), "P(no label | coll)": (uc / cp) if cp > 0 else None}
    except (TypeError, KeyError, ValueError):
        return None


def seed_cell(g, s):
    c, d = read(g, s, "CURRENT"), read(g, s, "K16"); cc, dc = coll(g, s, "CURRENT"), coll(g, s, "K16")
    if c is None or d is None:
        return {"ok": False, "why": f"missing scorer input: CURRENT {c is not None}, K16 {d is not None}"}
    bad = [f"CURRENT {k}" for k in ("mAP", "UB", "UK", "UR", "pair", "S4") if not SR.finite(c.get(k))] + [f"K16 {k}" for k in ("mAP", "UB", "UK", "UR", "pair", "S4") if not SR.finite(d.get(k))]
    four = lambda v: SR.finite(v) and len(v) == 4
    for w, x in (("CURRENT", c), ("K16", d)):
        bad += [f"{w} {k} (4 finite)" for k in ("own", "dec", "p1") if not four(x.get(k))]
    if four(c.get("own")) and not all(v > 0 for v in c["own"]):
        bad.append("CURRENT own <= 0")
    if four(c.get("p1")) and not all(v > 0 for v in c["p1"]):
        bad.append("CURRENT P(share|d=1) <= 0")
    if not (d.get("valid") == 1.0 and d.get("L") == 15):
        bad.append(f"K16 validity / length {d.get('valid')} / {d.get('L')}")
    if cc is None or dc is None:
        bad.append("collision counts / denominators")
    elif os.path.realpath(str(dc["result_dir"])) != os.path.realpath(MAN[(g, s)]):
        bad.append(f"K16 collision parent {dc['result_dir']} != manifest {MAN[(g, s)]}")
    if bad:
        return {"ok": False, "why": "; ".join(bad)}
    return {"ok": True, "c": c, "d": d, "cc": cc, "dc": dc, "dmAP": d["mAP"] - c["mAP"], "dUB": d["UB"] - c["UB"], "dpair": d["pair"] - c["pair"], "dS4": d["S4"] - c["S4"],
            "own_rel": (np.array(d["own"]) / np.array(c["own"]) - 1).tolist(), "dec_d": (np.array(d["dec"]) - np.array(c["dec"])).tolist(),
            "p1_rel": (np.array(d["p1"]) / np.array(c["p1"]) - 1).tolist(), "chain": {w: [x["UK"], x["UR"], x["UB"]] for w, x in (("CURRENT", c), ("K16", d))}}


def main():
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); pc = lambda v: " / ".join(f"{x:+.1%}" for x in v); sg = lambda v: " / ".join(f"{x:+.4f}" for x in v)
    pu = lambda p: "undefined (0 colliding pairs)" if p is None else f"{p:.3e}"
    L = ["# R4K16-3S — the fixed R4 with K = 16 (deploy-only cluster UOT + CURRENT adaptive top-p) on all nine CURRENT parents (seeds 42 / 43 / 44)", "",
         "Only algorithm change vs the reviewed R4 (rk_score.py b91efe73): K 8 -> 16 (diagnostics-only diff in DIAG_DIFF.txt). Validation queries -> full",
         "opt_train DB, final global-first BIOG, existing scorers. All nine K16 results are new (manifest.txt); paired with each seed's own CURRENT.",
         "Means of paired deltas, SD descriptive (n = 3, selection-informed follow-up on reused validation, no significance claim).", ""]
    out, complete, gate_all, gain_all, pair_down = {}, True, [], [], []
    for ds, g in GROUPS.items():
        cells = {s: seed_cell(g, s) for s in SEEDS}; out[g] = {"seeds": cells}; L += [f"## {g}", ""]
        inc = [s for s in SEEDS if not cells[s]["ok"]]
        if inc:
            L += ["INCOMPLETE — " + "; ".join(f"seed {s}: {cells[s]['why']}" for s in inc), ""]; complete = False; continue
        L += ["| seed | mAP Δ | U/N Δ | pair Δ | S4 Δ | own-lift rel (" + " / ".join(AXN) + ") | decoding AP Δ | near rel | tuple→RAW→BIOG U/N CURRENT → K16 | P(coll given no label) / P(no label given coll) CURRENT → K16 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for s in SEEDS:
            c = cells[s]; pair_down.append(c["dpair"] < 0)
            L.append(f"| {s} | {c['dmAP']:+.4f} | {c['dUB']:+.4f} | {c['dpair']:+.2e} | {c['dS4']:+.4f} | {pc(c['own_rel'])} | {sg(c['dec_d'])} | {pc(c['p1_rel'])} | "
                     f"{f3(c['chain']['CURRENT'])} → {f3(c['chain']['K16'])} | {pu(c['cc']['P(coll | no label)'])} / {pu(c['cc']['P(no label | coll)'])} → {pu(c['dc']['P(coll | no label)'])} / {pu(c['dc']['P(no label | coll)'])} |")
        ok = [cells[s] for s in SEEDS]; m = lambda k: float(np.mean([c[k] for c in ok])); sd = lambda k: float(np.std([c[k] for c in ok], ddof=1))
        own, dec, p1 = (np.mean([c[k] for c in ok], 0) for k in ("own_rel", "dec_d", "p1_rel"))
        guard = {"mAP >= -.008": m("dmAP") >= -0.008, "U/N >= -.05": m("dUB") >= -0.05, "S4 >= 0": m("dS4") >= 0, "own-lift rel >= -.05 every axis": bool((own >= -0.05).all()),
                 "decoding AP >= -.005 every axis": bool((dec >= -0.005).all()), "near rel >= -.05 every axis": bool((p1 >= -0.05).all()), "valid 1.0 / 15 every seed": True}
        gain = {"mean U/N >= +.010": m("dUB") >= 0.010, "mean pair < 0": m("dpair") < 0}
        gate_all.append(all(guard.values())); gain_all.append(all(gain.values()))
        out[g].update(guard=guard, gain=gain, mean_own_rel=own.tolist(), mean_dec_d=dec.tolist(), mean_p1_rel=p1.tolist())
        L += ["", f"Means (SD): mAP Δ {m('dmAP'):+.4f} ({sd('dmAP'):.4f}); U/N Δ {m('dUB'):+.4f} ({sd('dUB'):.4f}); pair Δ {m('dpair'):+.2e}; S4 Δ {m('dS4'):+.4f} ({sd('dS4'):.4f})",
              f"mean own-lift rel {pc(own)}; mean decoding AP Δ {sg(dec)}; mean near rel {pc(p1)}",
              "guard: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in guard.items()) + f" -> {'PASS' if all(guard.values()) else 'FAIL'}",
              "worthwhile gain (this dataset): " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in gain.items()), ""]
    if complete:
        n_down = sum(pair_down); g8 = n_down >= 8
        verdict = ("PASS: guards and the worthwhile collision gain on all three datasets (screen result for a model decision; not adoption)" if all(gate_all) and all(gain_all) and g8
                   else "guards pass without the worthwhile gain -> no worthwhile improvement; retire" if all(gate_all)
                   else f"FAIL ({sum(gate_all)} / 3 datasets pass the guards) -> retire this fixed follow-up")
        L += ["## Verdict", "", f"- pair collision down on {n_down} of 9 seed-dataset pairs (required >= 8): {'✓' if g8 else '✗'}",
              f"- guards per dataset (COCO / NUS / Flickr): {' / '.join('PASS' if x else 'FAIL' for x in gate_all)}; worthwhile gain per dataset: {' / '.join('✓' if x else '✗' for x in gain_all)}",
              f"- R4K16-3S: {verdict}"]
        out["verdict"] = verdict; out["pair_down_9"] = n_down
    else:
        L += ["## Verdict", "", "- INCOMPLETE (no verdict)"]
    L += ["", "Context (not a control): the K8 R4-REPEAT 3-seed means were mAP −.0038 / −.0024 / −.0005, U/N +.0143 / +.0290 / +.0158, S4 −.0194 / −.0182 /",
          "+.0083 (SUMMARY_RK_R4_REPEAT.md). K = N is not guaranteed to reproduce CURRENT when ties / duplicate keys leave clusters empty. No other K,",
          "threshold, training, combination or seed follows from this file; no test, terminal or pin access."]
    open(os.path.join(HERE, "SUMMARY_RK_K16.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(HERE, "summary_k16.json"), "w"), indent=1, default=float)
    print("\n".join(L)); sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
