"""Addendum UA (2026-10-30, plan v5 stage A): uniform deployment screen. For every (training t, deployment m) the same on all three datasets,
seed-paired against each dataset's v6 base D, applies the rule pre-registered in stageV6/PREREGISTRATION.md (addendum UA):
(i) mean dS4 > 0 with >= 2/3 seeds > 0; (ii) mean d val mAP@R >= 0; (iii) mean d unique >= -.05 and mean d slot cosine <= +.05; (iv) axis rule (b):
per axis fewer than 2 of 3 seeds with dR < -T/2; (v) mean val mAP@R >= anchor recipe B0 - .008; (vi) P1 (codon S4 CI lower bound > 0 and >= 3 axes
R > 0) and P2 (object Slot Specificity minus matched OFF >= T), both on 3/3 seeds. Uniform candidate = passes all three datasets; preferred =
largest minimum (over datasets) mean dS4. Positive control: D3 under mode D reproduces its logged eval mAP@R / unique (1e-6) and its existing
scores in stageV6/vz{c}_<ds> (S4, slot cosine). Reads the same files and fields as summarize_cwm_score.read / summarize_c1f.metrics.
n = 3, descriptive, no test. Writes SUMMARY_UNIFORM.md and summary_uniform.json next to this file.
"""
import csv, json, os

import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); V6 = os.path.join(os.path.dirname(RA), "stageV6")
R = "/home/yschoi/GroundedDNA/result"; SUF = "+bs+64+e+60+proj_lr+0.001"; SEEDS = (42, 43, 44)
DS = {  # ds: (run prefix, base arm, N, slot-2 axis, P2 object axes, T, B0, OFF arm, existing D3 score dir)
    "coco": ("mscoco_setting1_td1_coco", "V6c1fK64apG0PS", 44, "C_other_object", ["C_primary_object", "C_other_object"], .18, .6356,
             "S2cK64G0OFF", "vzc_coco", "v6c1f_coco"),
    "nus": ("nuswide_setting1_td1_nus", "V6fK64apG0PS", 9, "C_condition", ["C_primary_object"], .15, .7255, "S2cK64G0OFF", "vz_nus", "v6f_nus"),
    "flickr25k": ("flickr25k_setting1_td1_flickr", "V6fK64apG0PS", 9, "C_condition", ["C_primary_object"], .10, .7479, "S2condK64G0OFF",
                  "vz_flickr25k", "v6f_flickr25k")}
MODES = ("D", "Q10", "Q20", "Q40")


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def read(O, n, AX, obj):
    o = {}
    m = jl(os.path.join(O, "mideval", n + ".json"))
    if m:
        o["mAP"] = m["eval_mAP_at_R"]; o["unique"] = m["eval_unique_code_ratio"]
    g = jl(os.path.join(O, "gstrat", n + ".json"))
    if g:
        lx = g["codon"]["lexical"]; pa = lx["per_axis"]
        o["S4"] = lx["S"]["value"]; o["S4ci"] = lx["S"].get("ci95")
        o["Sobj"] = float(np.mean([pa[a]["R"] for a in obj]))
        o["axes_pos"] = sum(pa[a]["R"] > 0 for a in AX if pa.get(a) is not None)
        for a in AX:
            if pa.get(a) is not None:
                o[f"R_{a}"] = pa[a]["R"]
        ex = g["codon"].get("lexical_axis_exclusive")
        if ex:
            o["xS4"] = ex["S"]["value"]
    s = jl(os.path.join(O, "slot", n + ".json"))
    if s:
        d = list(s.values())[0]["deployed"]; o["cos"] = d["slot_token_cos_mean"]; o["spp"] = d.get("eff_slots_per_patch")
    dec = jl(os.path.join(O, "decoding", n + ".json"))
    if dec:
        o["c2w"] = float(np.mean(dec["codon"]["own_slot"]))
    return o


def logged(pre, arm, N, s):
    d = [x for x in os.listdir(R) if x.endswith(f"+{pre}_{arm}_N{N}_s{s}{SUF}")]
    assert len(d) == 1, (pre, arm, s, d)
    r = {int(x["epoch"]): x for x in csv.DictReader(open(os.path.join(R, d[0], "log.csv")))}
    return float(r[N]["eval_mAP_at_R"]), float(r[N]["eval_unique_code_ratio"])


def main():
    out = {"datasets": {}, "candidates": {}}; L = ["# Addendum UA — uniform deployment screen (no training)", "",
         "Seed-paired against each dataset's v6 base D; val split; n = 3, descriptive, no test. Rule pre-registered in addendum UA.", ""]
    ctrl = []
    res = {}
    for ds, (pre, base, N, ax2, obj, T, B0, off, d3dir, v6dir) in DS.items():
        AX = ["C_primary_object", ax2, "C_action", "C_scene_type"]
        nm = lambda arm, s: f"{pre}_{arm}_N{N}_s{s}__e{N:03d}"
        Bd = {s: read(os.path.join(RA, f"cwm_D_{ds}"), nm(base, s), AX, obj) for s in SEEDS}
        Fo = {s: read(os.path.join(V6, v6dir), nm(off, s), AX, obj) for s in SEEDS}
        for t, arm, sx in (("base", base, ""), ("D3", base + "S", "d3")):
            for m in MODES:
                if t == "base" and m == "D":
                    continue
                A = {s: read(os.path.join(RA, f"cwm_{m}_{ds}{sx}"), nm(arm, s), AX, obj) for s in SEEDS}
                need = ["mAP", "unique", "S4", "cos"] + [f"R_{a}" for a in AX]
                if not all(all(k in A[s] for k in need) for s in SEEDS):
                    res[(t, m, ds)] = None; continue
                d = lambda k: [A[s][k] - Bd[s][k] for s in SEEDS]
                items = {
                    "S4 up (mean > 0, >= 2/3 seeds)": np.mean(d("S4")) > 0 and sum(x > 0 for x in d("S4")) >= 2,
                    "retrieval mean d >= 0": np.mean(d("mAP")) >= 0,
                    "unique mean d >= -.05": np.mean(d("unique")) >= -0.05,
                    "slot cosine mean d <= +.05": np.mean(d("cos")) <= 0.05,
                    "guard (na): mean mAP@R >= B0 - .008": np.mean([A[s]["mAP"] for s in SEEDS]) >= B0 - 0.008,
                    "P1 3/3": all(A[s].get("S4ci") and A[s]["S4ci"][0] > 0 and A[s].get("axes_pos", 0) >= 3 for s in SEEDS),
                    "P2 3/3": all(A[s]["Sobj"] - Fo[s]["Sobj"] >= T for s in SEEDS),
                }
                for a in AX:
                    items[f"axis (b) {a}"] = sum(x < -T / 2 for x in d(f"R_{a}")) < 2
                res[(t, m, ds)] = {"items": items, "pass": all(items.values()),
                                   "mean_d": {k: float(np.mean(d(k))) for k in ["mAP", "unique", "S4", "cos"] + [f"R_{a}" for a in AX]
                                              + [k for k in ("c2w", "xS4", "spp") if all(k in A[s] and k in Bd[s] for s in SEEDS)]},
                                   "per_seed_axis_d": {a: [round(x, 3) for x in d(f"R_{a}")] for a in AX},
                                   "mean_mAP": float(np.mean([A[s]["mAP"] for s in SEEDS]))}
                if t == "D3" and m == "D":   # positive control
                    for s in SEEDS:
                        lm, lu = logged(pre, arm, N, s)
                        ex = read(os.path.join(V6, d3dir), nm(arm, s), AX, obj)
                        bad = [k for k, a, b in (("mAP", A[s]["mAP"], lm), ("unique", A[s]["unique"], lu), ("S4", A[s]["S4"], ex.get("S4")),
                                                 ("cos", A[s]["cos"], ex.get("cos"))) if b is None or abs(a - b) > 1e-6]
                        ctrl.append((ds, s, bad))
    L += ["D3 mode-D positive control (logged eval mAP@R / unique, existing S4 / slot cosine): "
          + ("PASS" if ctrl and all(not b for *_, b in ctrl) else f"FAIL {[(d, s, b) for d, s, b in ctrl if b]}" if ctrl else "not available yet"), ""]
    L += ["| training + deployment | " + " | ".join(DS) + " | uniform candidate | min mean ΔS4 |", "|---|---|---|---|---|---|"]
    cands = []
    for t in ("base", "D3"):
        for m in MODES:
            if t == "base" and m == "D":
                continue
            cells = []; allp = True; mins = []
            for ds in DS:
                r = res.get((t, m, ds))
                if r is None:
                    cells.append("—"); allp = False; continue
                failed = [k for k, v in r["items"].items() if not v]
                cells.append(f"{'PASS' if not failed else 'fail: ' + '; '.join(failed)} (ΔS4 {r['mean_d']['S4']:+.3f}, ΔmAP {r['mean_d']['mAP']:+.4f})")
                allp = allp and not failed; mins.append(r["mean_d"]["S4"])
            mn = min(mins) if len(mins) == 3 else None
            L.append(f"| {t} + {m} | " + " | ".join(cells) + f" | {'YES' if allp else 'no'} | {mn:+.3f} |" if mn is not None else
                     f"| {t} + {m} | " + " | ".join(cells) + " | no | — |")
            out["candidates"][f"{t}+{m}"] = {"uniform": allp, "min_mean_dS4": mn,
                                             "per_dataset": {ds: res.get((t, m, ds)) for ds in DS}}
            if allp:
                cands.append((mn, f"{t}+{m}"))
    L += ["", "Per-dataset mean differences vs the base D (Δ mAP@R / unique / S4 / slot cos / axes R in order primary, slot 2, action, scene):", ""]
    for (t, m, ds), r in sorted(res.items(), key=lambda x: (x[0][2], x[0][0], x[0][1])):
        if r:
            md = r["mean_d"]; ax = [k for k in md if k.startswith("R_")]
            L.append(f"- {ds} {t}+{m}: {md['mAP']:+.4f} / {md['unique']:+.3f} / {md['S4']:+.3f} / {md['cos']:+.3f} / "
                     + " / ".join(f"{md[k]:+.3f}" for k in ax) + f"; per-seed axis Δ {r['per_seed_axis_d']}")
    best = max(cands)[1] if cands else None
    L += ["", f"Reading (pre-registered): {'uniform candidate(s): ' + ', '.join(c for _, c in sorted(cands, reverse=True)) + f' — preferred {best}' if cands else 'NO (t, m) passes all three datasets'}"]
    out["preferred"] = best; out["control"] = ctrl
    json.dump(out, open(os.path.join(RA, "summary_uniform.json"), "w"), indent=1, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    open(os.path.join(RA, "SUMMARY_UNIFORM.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
