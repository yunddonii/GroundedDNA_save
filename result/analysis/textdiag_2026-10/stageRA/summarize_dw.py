"""Addendum DW seed-42 summary (2026-11-01): --ema_writer notext vs its working-selection parent (COCO T10W15 N44, NUS base N9, Flickr base N9),
same seed, same split, same global-first DNA. Pre-registered seed-42 cost gate: on ALL three datasets Δ val mAP@R >= -.008, Δ U/N >= -.05, every axis
own-lift relative change >= -.05; AND on the same >= 2 datasets ΔS4 >= 0 and a real gain (Δ mAP > 0, or U/N up AND pair collision down).
Missing / non-finite inputs -> INCOMPLETE (no gate reading). One seed: neither a general refutation nor an adoption."""
import json, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); DWO = os.path.join(RA, "dw", "out")
import sys; sys.path.insert(0, RA)
import summarize_rcd as SR                                   # same CURRENT readers, finite() and the RC-D field layout
PARENT = {"coco": "coco_T10W15", "nus": "nus_base", "flickr25k": "flickr25k_base"}


def read_dw(ds):
    g = PARENT[ds]; _, pre, e, f2 = SR.GROUPS[g]; AX = ["C_primary_object", f2, "C_action", "C_scene_type"]; n = f"{ds}_DW_s42"
    mi, de, nr, co = (SR.jl(os.path.join(DWO, k, n + ".json")) for k in ("mideval", "decoding", "near", "collision"))
    gs = SR.jl(os.path.join(DWO, "near", "gstrat", n + ".json"))
    if not all((mi, de, gs, co)):
        return None
    lx = SR._g(gs, "codon", "lexical") or {}; c = SR._g(de, "codon") or {}
    d = lambda a, k, key: SR._g(nr, "per_axis", a, "all_pairs", "by_distance", k, key)
    return {"mAP": mi.get("eval_mAP_at_R"), "unique": mi.get("eval_unique_code_ratio"), "pair": SR._g(co, "BIOG", "pair_collision"),
            "UK": SR._g(co, "K", "U_over_N"), "UR": SR._g(co, "RAW", "U_over_N"), "UB": SR._g(co, "BIOG", "U_over_N"),
            "valid": co.get("BIOG_valid_fraction"), "L": co.get("BIOG_length"), "S4": SR._g(lx, "S", "value"),
            "own": [SR._g(lx, "per_axis", a, "lift_own") for a in AX], "dec": c.get("own_slot"),
            "shuf": [SR._g(c, "D_shuffled")[m][m] for m in range(4)] if SR._g(c, "D_shuffled") else None,
            "cov": min(min(x) for x in c["coverage"]) if c.get("coverage") else None,
            "p0": [d(a, "0", "p_share_given_d") for a in AX] if nr else None, "p1": [d(a, "1", "p_share_given_d") for a in AX] if nr else None,
            "l1": [d(a, "1", "lift") for a in AX] if nr else None, "base": [SR._g(nr, "per_axis", a, "all_pairs", "p_share") for a in AX] if nr else None}


def main():
    f = lambda v, p=3: " / ".join(f"{x:.{p}f}" for x in np.atleast_1d(v))
    L = ["# Addendum DW — seed 42: caption-free local EMA writer (--ema_writer notext) vs its parent (global-first DNA, validation)", "",
         "Parents: COCO T10W15 (N44), NUS base (N9), Flickr base (N9); same seed / split / scorers. Axes primary / slot 2 / action / scene.",
         "INCOMPLETE = a value missing or non-finite (never 0-filled). Validity is computed on the DB rows. One seed: a cost screen, not a final judgement.", ""]
    res = {}; complete = True
    for ds, g in PARENT.items():
        c = SR.read(g, 42, "CURRENT"); r = read_dw(ds)
        core = c is not None and r is not None and all(SR.finite(x[k]) for x in (c, r) for k in SR.CORE) and all(v > 0 for v in c["own"])
        if not core:
            L += [f"## {ds}", "", "INCOMPLETE — a core input is missing / non-finite or a parent own lift is <= 0", ""]; complete = False; continue
        rel = np.array(r["own"]) / np.array(c["own"]) - 1
        if not SR.finite(rel.tolist()):
            L += [f"## {ds}", "", "INCOMPLETE — a derived own-lift relative change is non-finite", ""]; complete = False; continue
        REPORT = ("UK", "UR", "UB", "shuf", "cov", "p0", "p1", "l1", "base")
        missing = [f"{who}:{k}" for who, x in (("parent", c), ("DW", r)) for k in REPORT if not SR.finite(x[k])]
        missing += [f"DW:{k}" for k in ("valid", "L") if not SR.finite(r[k])]
        anomaly = (not missing) and (float(r["valid"]) != 1.0 or int(r["L"]) != 15)
        dm, du, dS4, dp = r["mAP"] - c["mAP"], r["unique"] - c["unique"], r["S4"] - c["S4"], r["pair"] - c["pair"]
        opt = lambda x, k, p=3: f(x[k], p) if SR.finite(x[k]) else "INCOMPLETE"
        valid = f"{r['valid']:.4f} / {int(r['L'])}" if SR.finite(r["valid"]) and SR.finite(r["L"]) else "INCOMPLETE"
        res[ds] = {"dm": dm, "du": du, "dS4": dS4, "dp": dp, "rel": rel.tolist(), "report_missing": missing, "validity_anomaly": bool(anomaly),
                   "base_ok": bool(dm >= -.008 and du >= -.05 and all(rel >= -.05)), "gain_ok": bool(dS4 >= 0 and (dm > 0 or (du > 0 and dp < 0)))}
        L += [f"## {ds} (parent {g})", "", "| reading | parent s42 | DW s42 | Δ |", "|---|---|---|---|",
              f"| val mAP@R | {c['mAP']:.4f} | {r['mAP']:.4f} | {dm:+.4f} |",
              f"| validity / length (DB rows) | not recorded for the parent outputs | {valid} | |",
              f"| U/N | {c['unique']:.3f} | {r['unique']:.3f} | {du:+.3f} |",
              f"| pair collision | {c['pair']:.2e} | {r['pair']:.2e} | {dp:+.2e} |",
              f"| U_K / U_R / U_B | {opt(c,'UK')} / {opt(c,'UR')} / {opt(c,'UB')} | {opt(r,'UK')} / {opt(r,'UR')} / {opt(r,'UB')} | |",
              f"| S4 | {c['S4']:.3f} | {r['S4']:.3f} | {dS4:+.3f} |",
              f"| own lift per axis | {f(c['own'],2)} | {f(r['own'],2)} | rel {' / '.join(f'{100*x:+.1f}%' for x in rel)} |",
              f"| decoding AP per axis | {f(c['dec'])} | {f(r['dec'])} | {f(np.array(r['dec']) - np.array(c['dec']))} |",
              f"| shuffled-codon control | {opt(c,'shuf')} | {opt(r,'shuf')} | |", f"| coverage (min) | {opt(c,'cov')} | {opt(r,'cov')} | |",
              f"| P(share | d = 0) | {opt(c,'p0')} | {opt(r,'p0')} | |", f"| P(share | d = 1) | {opt(c,'p1')} | {opt(r,'p1')} | |",
              f"| lift at d = 1 | {opt(c,'l1',2)} | {opt(r,'l1',2)} | |", f"| base P(share) | {opt(c,'base')} | {opt(r,'base')} | |", "",
              f"per-dataset: Δ mAP >= -.008 / Δ U >= -.05 / own >= -5 % on every axis -> {'✓' if res[ds]['base_ok'] else '✗'}; ΔS4 >= 0 and real gain -> {'✓' if res[ds]['gain_ok'] else '✗'}",
              f"required report values: {'complete' if not missing else 'MISSING / non-finite: ' + ', '.join(missing)}; DW validity / 15 nt: {'ANOMALY' if anomaly else ('ok' if not missing else 'not checked')}", ""]
    if complete and len(res) == 3:
        all_base = all(v["base_ok"] for v in res.values()); n_gain = sum(v["gain_ok"] for v in res.values())
        verdict = all_base and n_gain >= 2
        report_ok = all(not v["report_missing"] for v in res.values()); anomaly = any(v["validity_anomaly"] for v in res.values())
        L += [f"Seed-42 core gate (pre-registered): all three datasets meet the base conditions: {'yes' if all_base else 'no'}; datasets with ΔS4 >= 0 and a real gain: {n_gain} of 3 -> {'pass' if verdict else 'fail'}",
              f"Required report complete: {'yes' if report_ok else 'NO'}; DW validity / 15 nt anomaly: {'YES' if anomaly else 'no'}",
              "Expansion: " + ("FAIL: the remaining 6 cells are not run (cost stop; not a general refutation)" if not verdict else
                              ("HOLD / NO READING: core gate passed but a required report value is missing or the DW validity is anomalous — no automatic expansion" if (not report_ok or anomaly) else
                               "PASS: seeds 43-44 (6 cells) may run"))]
    else:
        L += ["Seed-42 gate: NO READING — incomplete inputs"]
    json.dump(res, open(os.path.join(RA, "summary_dw_s42.json"), "w"), indent=1, default=float)
    open(os.path.join(RA, "SUMMARY_DW_S42.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
