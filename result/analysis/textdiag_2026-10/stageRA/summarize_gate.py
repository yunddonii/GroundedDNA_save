"""Addendum GATE summary (2026-10-31): G4a (global codon removed from the distance), G4b (GEOM table on the global slot only) and G7 (REPAIR / GEOM
tables on all five slots) against the CURRENT global-first DNA of the v6 base finals, validation, seeds 42-44. Pre-registered readings (prereg GATE):
G4a: |Δ BIOG val mAP@R| < .003 on >= 2 datasets -> the global codon carries ~no retrieval information in the current output.
G4b: GEOM-global Δ BIOG val mAP@R >= +.003 on >= 2 datasets -> supports the cb0 direction.
G7: REPAIR-all or GEOM-all raises mean BIOG decoding AP by >= .005 on >= 2 datasets with mean Δ BIOG val mAP@R >= -.003.
Denominators differ: decoding AP = mean over held-out queries with a positive word in the train vocabulary; pair readings = all held-out pairs.
Descriptive, n = 3, no test."""
import json, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); PB = os.path.join(RA, "postbio"); CM = os.path.join(RA, "codonmap", "out")
DS = {"coco": ("mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44", "e044", ["C_primary_object", "C_other_object", "C_action", "C_scene_type"]),
      "nus": ("nuswide_setting1_td1_nus_V6fK64apG0PS_N9", "e009", ["C_primary_object", "C_condition", "C_action", "C_scene_type"]),
      "flickr25k": ("flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9", "e009", ["C_primary_object", "C_condition", "C_action", "C_scene_type"])}
VARS = [("CURRENT", None), ("REPAIR-all", "REPAIR_all"), ("GEOM-all", "GEOM_all"), ("GEOM-global", "GEOM_global")]
jl = lambda p: json.load(open(p)) if os.path.exists(p) else None


def get(ds, s, var, AX):
    pre, e, _ = DS[ds]; n = f"{pre}_s{s}__{e}"; k = f"{ds}_base_s{s}"
    if var is None:
        mi = jl(os.path.join(PB, "mideval", f"{k}_BIOG.json")); de = jl(os.path.join(PB, "decoding_BIOG", ds, n + ".json"))
        gs = jl(os.path.join(PB, "BIOG", ds, n + ".json")); ne = jl(os.path.join(PB, "near", n + ".json"))
    else:
        mi, de, gs, ne = (jl(os.path.join(CM, var, x, k + ".json")) for x in ("mideval", "decoding", "gstrat", "near"))
    o = {}
    if mi: o["mAP"] = mi["eval_mAP_at_R"]; o["unique"] = mi["eval_unique_code_ratio"]
    if de: o["dec"] = de["codon"]["own_slot"]
    if gs:
        lx = gs["codon"]["lexical"]; o["S4"] = lx["S"]["value"]; o["rows"] = gs.get("rows")
        o["own"] = [lx["per_axis"][a]["lift_own"] for a in AX]
    if ne:
        o["p0"] = [ne["per_axis"][a]["all_pairs"]["by_distance"]["0"]["p_share_given_d"] or 0 for a in AX]
        o["lift1"] = [ne["per_axis"][a]["all_pairs"]["by_distance"]["1"]["lift"] or 0 for a in AX]
    return o


L = ["# Addendum GATE — G4a / G4b / G7 (v6 base, global-first DNA, validation, seed means)", "",
     "Decoding AP: mean over held-out queries with a positive word in the train vocabulary (own refit per variant). Pair readings (own lift,",
     "P(share | same codon), lift at distance 1): all held-out pairs of the gstrat rows. Tables use no validation data. Descriptive, no test.", ""]
res = {}
for ds, (pre, e, AX) in DS.items():
    L += [f"## {ds} (axes {' / '.join(a[2:] for a in AX)})", "",
          "| variant | val mAP@R | unique | decoding AP | own lift | P(share | same codon) | lift d=1 | S4 |", "|---|---|---|---|---|---|---|---|"]
    base = None
    for lab, var in VARS:
        rows = [get(ds, s, var, AX) for s in (42, 43, 44)]
        if not all("mAP" in r and "dec" in r for r in rows):
            L.append(f"| {lab} | incomplete | | | | | | |"); continue
        mean = lambda k: np.mean([r[k] for r in rows], 0) if all(k in r for r in rows) else None
        v = {k: mean(k) for k in ("mAP", "unique", "dec", "own", "p0", "lift1", "S4")}
        f = lambda x, p=3: "—" if x is None else (" / ".join(f"{y:.{p}f}" for y in np.atleast_1d(x)))
        L.append(f"| {lab} | {f(v['mAP'], 4)} | {f(v['unique'])} | {f(v['dec'])} | {f(v['own'], 2)} | {f(v['p0'])} | {f(v['lift1'], 2)} | {f(v['S4'])} |")
        res.setdefault(ds, {})[lab] = {k: (x.tolist() if isinstance(x, np.ndarray) else (float(x) if x is not None else None)) for k, x in v.items()}
    ng = [jl(os.path.join(PB, "mideval", f"{ds}_base_s{s}_BIOG_NOGLOBAL.json")) for s in (42, 43, 44)]
    if all(ng) and "CURRENT" in res.get(ds, {}):
        d = np.mean([x["eval_mAP_at_R"] for x in ng]) - res[ds]["CURRENT"]["mAP"]
        res[ds]["G4a_delta_mAP"] = float(d); L.append(f"| G4a: global codon removed | Δ {d:+.4f} | | | | | | |")
    L.append("")
dl = lambda ds, lab, k: (np.mean(res[ds][lab][k]) - np.mean(res[ds]["CURRENT"][k])) if lab in res.get(ds, {}) and res[ds][lab].get(k) is not None else None
g4a = sum(abs(res[ds].get("G4a_delta_mAP", 9)) < .003 for ds in DS)
g4b = sum((dl(ds, "GEOM-global", "mAP") or -9) >= .003 for ds in DS)
g7 = {lab: sum((dl(ds, lab, "dec") or -9) >= .005 for ds in DS) for lab in ("REPAIR-all", "GEOM-all")}
g7m = {lab: np.mean([dl(ds, lab, "mAP") for ds in DS if dl(ds, lab, "mAP") is not None]) if any(dl(ds, lab, "mAP") is not None for ds in DS) else None for lab in g7}
L += ["## Pre-registered readings", "",
      f"- G4a: |Δ mAP@R| < .003 on {g4a} of 3 datasets -> {'the global codon carries ~no retrieval information in the current output' if g4a >= 2 else 'the global codon carries retrieval information'}",
      f"- G4b: GEOM-global Δ mAP@R >= +.003 on {g4b} of 3 -> {'supports' if g4b >= 2 else 'does not support'} the cb0 direction",
      *[f"- G7 {lab}: mean decoding AP Δ >= .005 on {g7[lab]} of 3, mean Δ mAP@R {('%+.4f' % g7m[lab]) if g7m[lab] is not None else '—'} -> "
        + ("PASS" if g7[lab] >= 2 and g7m[lab] is not None and g7m[lab] >= -.003 else "no") for lab in g7], ""]
json.dump(res, open(os.path.join(RA, "summary_gate.json"), "w"), indent=1, default=float)
open(os.path.join(RA, "SUMMARY_GATE.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
