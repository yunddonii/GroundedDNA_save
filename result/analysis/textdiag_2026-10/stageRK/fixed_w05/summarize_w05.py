"""FIXED-K16 x existing W .05 (COCO) summary / parity (2026-11-04; decision_fixed_k16_existing_w_20261104; PREREGISTRATION.md in this dir).
  summarize_w05.py --parity   fresh R0 (out/R0) vs the stored W05 readouts: every extracted field within 1e-6 -> exit 0, else exit 1
  summarize_w05.py            the 2x2 (W05 / W15 x R0 / K16), protocol verdicts (a) own parent and (b) original CURRENT, interaction"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(os.path.dirname(HERE)); RA = os.path.join(TD, "stageRA")
sys.path.insert(0, RA)
import summarize_rcd as SR                                    # noqa: E402
RCD_O = SR.O; OUT = os.path.join(HERE, "out"); K16_15 = os.path.join(os.path.dirname(HERE), "k16", "out", "R4K16")
SEEDS = (42, 43, 44); AXN = ("primary", "slot 2", "action", "scene")
FIELDS = ("mAP", "unique", "pair", "UK", "UR", "UB", "S4", "own", "dec", "p0", "p1", "l1", "base")
MAN = {int(l.split()[1]): l.split()[2] for l in open(os.path.join(HERE, "manifest.txt")) if l.strip() and not l.startswith("#")}


def read(g, s, where):
    """where: 'stored' (W05 R0 or W15 R0 = CURRENT readouts) or an output root for the non-CURRENT layout."""
    SR.O = RCD_O if where == "stored" else where
    try:
        return SR.read(g, s, "CURRENT" if where == "stored" else "X")
    finally:
        SR.O = RCD_O


def coll(path):
    try:
        co = json.load(open(path)); b = co["BIOG"]; N = int(co["N"]); tot = N * (N - 1) / 2
        return {"result_dir": co.get("result_dir"), "cp": round(float(b["pair_collision"]) * tot)}
    except (OSError, KeyError, TypeError, ValueError):
        return None


def flat(v):
    return [float(x) for x in (v if isinstance(v, (list, tuple)) else [v])]


def parity():
    worst, bad = 0.0, []
    for s in SEEDS:
        a, b = read("coco_base", s, "stored"), read("coco_base", s, os.path.join(OUT, "R0"))
        if a is None or b is None:
            bad.append(f"s{s}: missing ({a is not None}, {b is not None})"); continue
        for k in FIELDS:
            if a.get(k) is None and b.get(k) is None:
                continue
            if a.get(k) is None or b.get(k) is None or len(flat(a[k])) != len(flat(b[k])):
                bad.append(f"s{s} {k}: presence / length"); continue
            d = max(abs(x - y) for x, y in zip(flat(a[k]), flat(b[k]))); worst = max(worst, d)
            if not d <= 1e-6:
                bad.append(f"s{s} {k}: |diff| {d:.3e}")
        ma = json.load(open(os.path.join(RA, "postbio", "mideval", f"coco_base_s{s}_BIOG.json")))
        mb = json.load(open(os.path.join(OUT, "R0", "mideval", f"coco_base_s{s}.json")))
        for k, v in ma.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                d = abs(float(v) - float(mb.get(k, float("nan"))))
                if not d <= 1e-6:
                    bad.append(f"s{s} mideval {k}: {v} vs {mb.get(k)}")
                else:
                    worst = max(worst, d)
        for w, p in (("stored", os.path.join(RA, "collision", f"coco_base_s{s}.json")), ("fresh", os.path.join(OUT, "R0", "collision", f"coco_base_s{s}.json"))):
            c = coll(p)
            if c is None or os.path.realpath(str(c["result_dir"])) != os.path.realpath(MAN[s]):
                bad.append(f"s{s} {w} collision parent / counts")
    print(f"R0 parity (fresh vs stored W05 readouts, 3 seeds): max |diff| {worst:.3e}; failures {len(bad)}", bad[:8])
    return not bad


def cell(x, y):
    """y - x for one seed (x = reference)."""
    return {"dmAP": y["mAP"] - x["mAP"], "dUB": y["UB"] - x["UB"], "dUK": y["UK"] - x["UK"], "dUR": y["UR"] - x["UR"], "dpair": y["pair"] - x["pair"],
            "dS4": y["S4"] - x["S4"], "own_rel": (np.array(y["own"]) / np.array(x["own"]) - 1).tolist(), "dec_d": (np.array(y["dec"]) - np.array(x["dec"])).tolist(),
            "p1_rel": (np.array(y["p1"]) / np.array(x["p1"]) - 1).tolist()}


def verdict(cells):
    m = lambda k: float(np.mean([c[k] for c in cells])); v = lambda k: np.mean([c[k] for c in cells], 0)
    own, dec, p1 = v("own_rel"), v("dec_d"), v("p1_rel")
    guard = {"mAP >= -.008": m("dmAP") >= -0.008, "U/N >= -.05": m("dUB") >= -0.05, "S4 >= 0": m("dS4") >= 0, "own rel >= -.05 every axis": bool((own >= -0.05).all()),
             "decoding AP >= -.005 every axis": bool((dec >= -0.005).all()), "near rel >= -.05 every axis": bool((p1 >= -0.05).all())}
    gain = {"mean U/N >= +.010": m("dUB") >= 0.010, "mean pair < 0": m("dpair") < 0}
    return guard, gain, own, dec, p1, m


def main():
    if "--parity" in sys.argv:
        sys.exit(0 if parity() else 1)
    V = {}
    for s in SEEDS:
        V[s] = {"R0_05": read("coco_base", s, "stored"), "K16_05": read("coco_base", s, os.path.join(OUT, "R4K16")),
                "R0_15": read("coco_T10W15", s, "stored"), "K16_15": read("coco_T10W15", s, K16_15)}
        miss = [k for k, x in V[s].items() if x is None or not all(SR.finite(x.get(f)) for f in ("mAP", "UB", "UK", "UR", "pair", "S4", "own", "dec", "p1"))]
        if miss:
            print(f"INCOMPLETE s{s}: {miss}"); sys.exit(1)
        k = V[s]["K16_05"]
        if not (k.get("valid") == 1.0 and k.get("L") == 15):
            print(f"INCOMPLETE s{s}: K16(W05) validity / length {k.get('valid')} / {k.get('L')}"); sys.exit(1)
        c = coll(os.path.join(OUT, "R4K16", "collision", f"coco_base_s{s}.json"))
        if c is None or os.path.realpath(str(c["result_dir"])) != os.path.realpath(MAN[s]):
            print(f"INCOMPLETE s{s}: K16(W05) collision parent"); sys.exit(1)
    comps = {"D05 = K16(W05) - R0(W05)  [verdict (a): own parent]": ("R0_05", "K16_05"),
             "D15 = K16(W15) - R0(W15)  [recorded K16]": ("R0_15", "K16_15"),
             "R0(W05) - original CURRENT": ("R0_15", "R0_05"),
             "K16(W05) - original CURRENT  [verdict (b): final candidate]": ("R0_15", "K16_05")}
    pc = lambda v: " / ".join(f"{x:+.1%}" for x in v); sg = lambda v: " / ".join(f"{x:+.4f}" for x in v)
    L = ["# FIXED-K16 x existing W .05 (COCO; decision_fixed_k16_existing_w_20261104)", "",
         "R4K16 held fixed (rk_score_k16.py b29e0200); the only varied existing hyperparameter is lambda_wasserstein: .05 (already trained COCO",
         "parents, seeds 42-44, N44) vs .15 (CURRENT). Final global-first BIOG, validation queries -> full opt_train DB. R0(W05) = the stored readouts",
         "(fresh R0 parity passed within 1e-6). Per seed and means (SD), n = 3, selection-informed, no significance claim. PREREGISTRATION.md.", ""]
    out = {}
    for name, (x, y) in comps.items():
        cs = [cell(V[s][x], V[s][y]) for s in SEEDS]; guard, gain, own, dec, p1, m = verdict(cs)
        sd = lambda k: float(np.std([c[k] for c in cs], ddof=1))
        L += [f"## {name}", "", "| seed | mAP Δ | tuple / RAW / BIOG U/N Δ | pair Δ | S4 Δ | own rel (" + " / ".join(AXN) + ") | decoding AP Δ | near rel |", "|---|---|---|---|---|---|---|---|"]
        for s, c in zip(SEEDS, cs):
            L.append(f"| {s} | {c['dmAP']:+.4f} | {c['dUK']:+.4f} / {c['dUR']:+.4f} / {c['dUB']:+.4f} | {c['dpair']:+.2e} | {c['dS4']:+.4f} | {pc(c['own_rel'])} | {sg(c['dec_d'])} | {pc(c['p1_rel'])} |")
        L += ["", f"Means (SD): mAP Δ {m('dmAP'):+.4f} ({sd('dmAP'):.4f}); BIOG U/N Δ {m('dUB'):+.4f} ({sd('dUB'):.4f}); pair Δ {m('dpair'):+.2e} (down {sum(c['dpair'] < 0 for c in cs)}/3); "
              f"S4 Δ {m('dS4'):+.4f} ({sd('dS4'):.4f})", f"mean own rel {pc(own)}; mean decoding AP Δ {sg(dec)}; mean near rel {pc(p1)}"]
        if "verdict" in name:
            L.append("guard: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in guard.items()) + f" -> {'PASS' if all(guard.values()) else 'FAIL'}; "
                     "gain: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in gain.items()))
        L.append(""); out[name] = {"cells": cs, "guard": guard, "gain": gain}
    i05 = [cell(V[s]["R0_05"], V[s]["K16_05"]) for s in SEEDS]; i15 = [cell(V[s]["R0_15"], V[s]["K16_15"]) for s in SEEDS]
    keys = ("dmAP", "dUB", "dpair", "dS4")
    L += ["## Interaction D05 - D15 (per seed; descriptive)", "", "| seed | mAP | BIOG U/N | pair | S4 | own rel (pp) | decoding AP | near rel (pp) |", "|---|---|---|---|---|---|---|---|"]
    for s, a, b in zip(SEEDS, i05, i15):
        L.append(f"| {s} | " + " | ".join(f"{a[k] - b[k]:+.4f}" if k != "dpair" else f"{a[k] - b[k]:+.2e}" for k in keys) + " | "
                 + " / ".join(f"{100 * (x - y):+.1f}" for x, y in zip(a["own_rel"], b["own_rel"])) + " | " + sg(np.array(a["dec_d"]) - np.array(b["dec_d"])) + " | "
                 + " / ".join(f"{100 * (x - y):+.1f}" for x, y in zip(a["p1_rel"], b["p1_rel"])) + " |")
    mi = {k: float(np.mean([a[k] - b[k] for a, b in zip(i05, i15)])) for k in keys}
    L += ["", "Mean interaction: " + "; ".join(f"{k[1:]} {v:+.4f}" if k != "dpair" else f"pair {v:+.2e}" for k, v in mi.items()), "",
          "## Reading", "",
          f"- (a) R4K16 on its own W .05 parent: guards {'PASS' if all(out[list(comps)[0]]['guard'].values()) else 'FAIL'}, gain {'✓' if all(out[list(comps)[0]]['gain'].values()) else '✗'}.",
          f"- (b) R4K16 on W .05 vs ORIGINAL CURRENT (the only reading that could count as a COCO rescue): guards {'PASS' if all(out[list(comps)[3]]['guard'].values()) else 'FAIL'}, "
          f"gain {'✓' if all(out[list(comps)[3]]['gain'].values()) else '✗'}.",
          "- Only the COCO cell is examined; Flickr's K16 gain miss and the other cells are unchanged, so no outcome here makes R4K16 a three-dataset",
          "  candidate. The interaction is an observation at one alternative value of one existing h (n = 3): it neither establishes general",
          "  tunability nor shows that other existing h values are futile. No adoption, W .30, other dataset, threshold change or test read follows."]
    open(os.path.join(HERE, "SUMMARY_FIXED_K16_W05.md"), "w").write("\n".join(L) + "\n")
    json.dump({k: v for k, v in out.items()} | {"interaction_mean": mi}, open(os.path.join(HERE, "summary_w05.json"), "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
