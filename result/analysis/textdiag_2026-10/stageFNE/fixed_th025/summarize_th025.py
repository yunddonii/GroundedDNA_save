"""FIXED-FNE x lambda_text_hash_ntxent .025 summary (Flickr seed 42; decision_fixed_w05_completed_fne_next_20261104 section 4; PREREGISTRATION.md).
B0 = CURRENT (.05), A0 = FNE-LEO (.05), B1 = BASE (.025), A1 = FNE (.025). Final global-first BIOG endpoints; single seed, no significance."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.dirname(HERE); TD = os.path.dirname(F); RA = os.path.join(TD, "stageRA")
sys.path.insert(0, RA)
import summarize_rcd as SR                                    # noqa: E402
RCD_O = SR.O; G, S = "flickr25k_base", 42; AXN = ("primary", "condition", "action", "scene")
SRC = {"B0": "stored", "A0": os.path.join(F, "out", "FNELEO"), "B1": os.path.join(HERE, "out", "BASE"), "A1": os.path.join(HERE, "out", "FNE")}
TAG = {"B1": "td1_flickr_V6fK64apG0PSTH025_N9_s42", "A1": "td1_flickr_V6fK64apG0PSFNELEOTH025_N9_s42"}


def read(where):
    SR.O = RCD_O if where == "stored" else where
    try:
        return SR.read(G, S, "CURRENT" if where == "stored" else "X")
    finally:
        SR.O = RCD_O


def cpairs(where):
    p = os.path.join(RA, "collision", f"{G}_s{S}.json") if where == "stored" else os.path.join(where, "collision", f"{G}_s{S}.json")
    co = json.load(open(p)); N = int(co["N"]); return co.get("result_dir"), round(float(co["BIOG"]["pair_collision"]) * N * (N - 1) / 2)


def delta(x, y):
    return {"mAP": y["mAP"] - x["mAP"], "UK": y["UK"] - x["UK"], "UR": y["UR"] - x["UR"], "UB": y["UB"] - x["UB"], "pair": y["pair"] - x["pair"], "S4": y["S4"] - x["S4"],
            "own": (np.array(y["own"]) / np.array(x["own"]) - 1).tolist(), "dec": (np.array(y["dec"]) - np.array(x["dec"])).tolist(),
            "near": (np.array(y["p1"]) / np.array(x["p1"]) - 1).tolist()}


def guard(d, a1):
    g = {"mAP >= -.008": d["mAP"] >= -0.008, "U/N >= -.05": d["UB"] >= -0.05, "S4 >= 0": d["S4"] >= 0,
         "own rel >= -5% each axis": all(v >= -0.05 for v in d["own"]), "decoding AP >= -.005 each axis": all(v >= -0.005 for v in d["dec"]),
         "near rel >= -5% each axis": all(v >= -0.05 for v in d["near"]), "A1 valid 1.0 / 15": a1.get("valid") == 1.0 and a1.get("L") == 15}
    return g


def main():
    V = {k: read(w) for k, w in SRC.items()}
    miss = [k for k, x in V.items() if x is None or not all(SR.finite(x.get(f)) for f in ("mAP", "UB", "UK", "UR", "pair", "S4", "own", "dec", "p1"))]
    if miss:
        print("INCOMPLETE:", miss); sys.exit(1)
    for k in ("B1", "A1"):
        rd, _ = cpairs(SRC[k])
        if TAG[k] not in str(rd) or not str(rd).endswith("e009"):
            print(f"INCOMPLETE: {k} collision result_dir {rd}"); sys.exit(1)
    cp = {k: cpairs(w)[1] for k, w in SRC.items()}
    comps = {"A1 - B1 (FNE effect at .025)": ("B1", "A1"), "B1 - B0 (the h effect on BASE)": ("B0", "B1"), "A1 - B0 (vs original CURRENT)": ("B0", "A1"),
             "A0 - B0 (recorded FNE effect at .05)": ("B0", "A0")}
    D = {n: delta(V[x], V[y]) for n, (x, y) in comps.items()}
    pc = lambda v: " / ".join(f"{x:+.1%}" for x in v); sg = lambda v: " / ".join(f"{x:+.4f}" for x in v)
    L = ["# FIXED-FNE x lambda_text_hash_ntxent .025 (Flickr25K seed 42 pilot)", "",
         "FNE-LEO full exclusion held fixed; the only varied existing hyperparameter is lambda_text_hash_ntxent .05 -> .025 (per_codebook, skip_global).",
         "Final global-first BIOG, validation queries -> full opt_train DB. Single seed, selection-informed, no significance claim. PREREGISTRATION.md.", "",
         "## Absolute readings", "", "| arm | mAP | tuple / RAW / BIOG U/N | pair (colliding pairs) | S4 | own lift (" + " / ".join(AXN) + ") | decoding AP | near P(share given d=1) |",
         "|---|---|---|---|---|---|---|---|"]
    names = {"B0": "B0 CURRENT (.05)", "A0": "A0 FNE (.05)", "B1": "B1 BASE (.025)", "A1": "A1 FNE (.025)"}
    for k in ("B0", "A0", "B1", "A1"):
        x = V[k]
        L.append(f"| {names[k]} | {x['mAP']:.4f} | {x['UK']:.4f} / {x['UR']:.4f} / {x['UB']:.4f} | {x['pair']:.3e} ({cp[k]}) | {x['S4']:.4f} | "
                 + " / ".join(f"{v:.3f}" for v in x["own"]) + " | " + " / ".join(f"{v:.3f}" for v in x["dec"]) + " | " + " / ".join(f"{v:.3f}" for v in x["p1"]) + " |")
    L += ["", "## Deltas", "", "| comparison | mAP | tuple / RAW / BIOG U/N | pair | S4 | own rel | decoding AP | near rel |", "|---|---|---|---|---|---|---|---|"]
    for n, d in D.items():
        L.append(f"| {n} | {d['mAP']:+.4f} | {d['UK']:+.4f} / {d['UR']:+.4f} / {d['UB']:+.4f} | {d['pair']:+.2e} | {d['S4']:+.4f} | {pc(d['own'])} | {sg(d['dec'])} | {pc(d['near'])} |")
    a, b = D["A1 - B1 (FNE effect at .025)"], D["A0 - B0 (recorded FNE effect at .05)"]
    L += ["", "Interaction (A1 - B1) - (A0 - B0): " + f"mAP {a['mAP'] - b['mAP']:+.4f}; BIOG U/N {a['UB'] - b['UB']:+.4f}; pair {a['pair'] - b['pair']:+.2e}; S4 {a['S4'] - b['S4']:+.4f}; "
          + "own rel (pp) " + " / ".join(f"{100 * (x - y):+.1f}" for x, y in zip(a["own"], b["own"])) + "; decoding AP " + sg(np.array(a["dec"]) - np.array(b["dec"]))
          + "; near rel (pp) " + " / ".join(f"{100 * (x - y):+.1f}" for x, y in zip(a["near"], b["near"])), ""]
    g1, g0 = guard(D["A1 - B1 (FNE effect at .025)"], V["A1"]), guard(D["A1 - B0 (vs original CURRENT)"], V["A1"])
    adv = {"A1 - B0 U/N >= +.010": D["A1 - B0 (vs original CURRENT)"]["UB"] >= 0.010, "pair(A1) < pair(B0)": V["A1"]["pair"] < V["B0"]["pair"],
           "U/N(A1) > U/N(B1)": V["A1"]["UB"] > V["B1"]["UB"], "pair(A1) < pair(B1)": V["A1"]["pair"] < V["B1"]["pair"]}
    passed = all(g1.values()) and all(g0.values()) and all(adv.values())
    L += ["## Verdict (pre-registered)", "",
          "- Guards A1 - B1: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in g1.items()) + f" -> {'PASS' if all(g1.values()) else 'FAIL'}",
          "- Guards A1 - B0 (original CURRENT): " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in g0.items()) + f" -> {'PASS' if all(g0.values()) else 'FAIL'}",
          "- Advance conditions: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in adv.items()),
          f"- Pilot: {'ADVANCE-ELIGIBLE (next design review only; not adoption, not a three-dataset rescue)' if passed else 'FAIL -> the .025 value stops; no other value, seed or dataset follows automatically'}.",
          "- Seed 42 only; a pass does not fix the large COCO / NUS near losses of FNE."]
    open(os.path.join(HERE, "SUMMARY_FIXED_FNE_TH025.md"), "w").write("\n".join(L) + "\n")
    json.dump({"V": V, "D": D, "pairs": cp, "guard_A1_B1": g1, "guard_A1_B0": g0, "advance": adv, "pass": passed}, open(os.path.join(HERE, "summary_th025.json"), "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    main()
