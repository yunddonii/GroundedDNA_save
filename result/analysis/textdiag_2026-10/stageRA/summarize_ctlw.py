"""Addendum CTLW summary (2026-11-01): COCO working recipe T10W15 (ON, existing finals) vs the OFF-W15 system control (existing validation OFF command,
lambda_wasserstein .15), seed-paired 42-44, global-first DNA, validation. OFF-W15 removes text supervision AND the caption-taught student router (no
free_router / distillation), uses axis_center anchors, the s2cap cache and no per-slot whitening: a system control, not "the same architecture minus text".
P1-P4 with the addendum P15B definitions / thresholds (COCO T = .18; P4 = slot-2 codon label nMI mean over the 80 categories). Missing / non-finite ->
INCOMPLETE. Descriptive, no test."""
import json, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); PB = os.path.join(RA, "postbio"); CT = os.path.join(RA, "ctlw")
import sys; sys.path.insert(0, RA)
import summarize_rcd as SR
AX = ["C_primary_object", "C_other_object", "C_action", "C_scene_type"]; OBJ = ["C_primary_object", "C_other_object"]; T = .18
PRE = "mscoco_setting1_td1_coco"; ON_ARM = "V6c1fK64apG0PSLT10W15"; OFF_ARM = "S2cK64G0OFFW15"


def read_off(s):
    n = f"coco_OFFW15_s{s}"; O = os.path.join(CT, "out")
    mi, de, nr, co = (SR.jl(os.path.join(O, k, n + ".json")) for k in ("mideval", "decoding", "near", "collision"))
    gs = SR.jl(os.path.join(O, "near", "gstrat", n + ".json"))
    if not all((mi, de, gs, co)):
        return None, None
    lx = SR._g(gs, "codon", "lexical") or {}; c = SR._g(de, "codon") or {}
    d = lambda a, k, key: SR._g(nr, "per_axis", a, "all_pairs", "by_distance", k, key)
    r = {"mAP": mi.get("eval_mAP_at_R"), "unique": mi.get("eval_unique_code_ratio"), "pair": SR._g(co, "BIOG", "pair_collision"),
         "UK": SR._g(co, "K", "U_over_N"), "UR": SR._g(co, "RAW", "U_over_N"), "UB": SR._g(co, "BIOG", "U_over_N"),
         "valid": co.get("BIOG_valid_fraction"), "L": co.get("BIOG_length"), "S4": SR._g(lx, "S", "value"),
         "own": [SR._g(lx, "per_axis", a, "lift_own") for a in AX], "dec": c.get("own_slot"),
         "shuf": [SR._g(c, "D_shuffled")[m][m] for m in range(4)] if SR._g(c, "D_shuffled") else None,
         "cov": min(min(x) for x in c["coverage"]) if c.get("coverage") else None,
         "p0": [d(a, "0", "p_share_given_d") for a in AX] if nr else None, "p1": [d(a, "1", "p_share_given_d") for a in AX] if nr else None,
         "l1": [d(a, "1", "lift") for a in AX] if nr else None, "base": [SR._g(nr, "per_axis", a, "all_pairs", "p_share") for a in AX] if nr else None}
    return r, lx


def main():
    f = lambda v, p=3: " / ".join(f"{x:.{p}f}" for x in np.atleast_1d(v))
    L = ["# Addendum CTLW — COCO T10W15 (ON) vs OFF-W15 system control (global-first DNA, validation, seed-paired 42-44)", "",
         "OFF-W15 = existing validation OFF command with lambda_wasserstein .15: no text supervision, no caption-taught student router, axis_center anchors,",
         "s2cap cache, no per-slot whitening (a system control). Axes primary / other / action / scene. INCOMPLETE = missing / non-finite.", ""]
    ON = [SR.read("coco_T10W15", s, "CURRENT") for s in (42, 43, 44)]; OFF = [read_off(s)[0] for s in (42, 43, 44)]
    lxON = [SR.jl(os.path.join(PB, "BIOG", "lam", f"{PRE}_{ON_ARM}_N44_s{s}__e044.json")) for s in (42, 43, 44)]
    lxOFF = [read_off(s)[1] for s in (42, 43, 44)]
    core = all(x is not None and all(SR.finite(x[k]) for k in SR.CORE) for x in ON + OFF) and all(lxON) and all(lxOFF)
    if not core:
        L += ["INCOMPLETE — a core input is missing or non-finite: no reading"]; out = {"complete": False}
    else:
        m = lambda X, k: np.mean([x[k] for x in X], 0)
        mo = lambda X, k: (f(m(X, k)) if all(SR.finite(x[k]) for x in X) else "INCOMPLETE")
        dm = [a["mAP"] - b["mAP"] for a, b in zip(ON, OFF)]
        L += ["| reading | ON (T10W15) | OFF-W15 | ON − OFF (per seed) |", "|---|---|---|---|",
              f"| val mAP@R | {m(ON,'mAP'):.4f} | {m(OFF,'mAP'):.4f} | {np.mean(dm):+.4f} ({' / '.join(f'{x:+.4f}' for x in dm)}) |",
              f"| validity / length (DB rows) | not recorded for the ON outputs | " + (f"{m(OFF,'valid'):.4f} / {int(OFF[0]['L'])}" if all(SR.finite(x['valid']) and SR.finite(x['L']) for x in OFF) else "INCOMPLETE") + " | |",
              f"| U/N | {m(ON,'unique'):.3f} | {m(OFF,'unique'):.3f} | {m(ON,'unique') - m(OFF,'unique'):+.3f} |",
              f"| pair collision | {m(ON,'pair'):.2e} | {m(OFF,'pair'):.2e} | |",
              f"| U_K / U_R / U_B | {mo(ON,'UK')} / {mo(ON,'UR')} / {mo(ON,'UB')} | {mo(OFF,'UK')} / {mo(OFF,'UR')} / {mo(OFF,'UB')} | |",
              f"| S4 | {m(ON,'S4'):.3f} | {m(OFF,'S4'):.3f} | {m(ON,'S4') - m(OFF,'S4'):+.3f} |",
              f"| own lift per axis | {f(m(ON,'own'),2)} | {f(m(OFF,'own'),2)} | |",
              f"| codon-only decoding AP per axis | {f(m(ON,'dec'))} | {f(m(OFF,'dec'))} | {f(m(ON,'dec') - m(OFF,'dec'))} |",
              f"| shuffled-codon control | {mo(ON,'shuf')} | {mo(OFF,'shuf')} | |", f"| coverage (min) | {mo(ON,'cov')} | {mo(OFF,'cov')} | |",
              f"| P(share | d = 0) | {mo(ON,'p0')} | {mo(OFF,'p0')} | |", f"| P(share | d = 1) | {mo(ON,'p1')} | {mo(OFF,'p1')} | |",
              f"| lift at d = 1 | {mo(ON,'l1')} | {mo(OFF,'l1')} | |", f"| base P(share) | {mo(ON,'base')} | {mo(OFF,'base')} | |", ""]
        lexON = [SR._g(x, "codon", "lexical") or {} for x in lxON]
        _ci0 = lambda lx: (lambda ci: ci[0] if isinstance(ci, (list, tuple)) and len(ci) > 0 else None)(SR._g(lx, "S", "ci95"))
        pin = lambda lx: [_ci0(lx)] + [SR._g(lx, "per_axis", a, "R") for a in AX]
        p_inputs_ok = all(SR.finite(pin(x)) for x in lexON + lxOFF)
        REPORT = ("UK", "UR", "UB", "shuf", "cov", "p0", "p1", "l1", "base")
        report_missing = [f"{who}:{k}" for who, X in (("ON", ON), ("OFF", OFF)) for k in REPORT if not all(SR.finite(x[k]) for x in X)]
        report_missing += [f"OFF:{k}" for k in ("valid", "L") if not all(SR.finite(x[k]) for x in OFF)]
        off_anomaly = (not any(k.startswith("OFF:valid") or k.startswith("OFF:L") for k in report_missing)) and any(float(x["valid"]) != 1.0 or int(x["L"]) != 15 for x in OFF)
        p1 = all(x["S"]["ci95"][0] > 0 and sum(x["per_axis"][a]["R"] > 0 for a in AX) >= 3 for x in lexON) if p_inputs_ok else None
        sobj = lambda x: float(np.mean([x["per_axis"][a]["R"] for a in OBJ]))
        d2 = [sobj(a) - sobj(b) for a, b in zip(lexON, lxOFF)] if p_inputs_ok else []; p2 = all(v >= T for v in d2) if p_inputs_ok and SR.finite(d2) else None
        p3 = all(a["per_axis"]["C_other_object"]["R"] > 0 and a["per_axis"]["C_other_object"]["R"] > b["per_axis"]["C_other_object"]["R"] for a, b in zip(lexON, lxOFF)) if p_inputs_ok else None
        ln = SR.jl(os.path.join(CT, "labelnmi_coco.json")); p4 = None; p4v = []
        if ln:
            runs = ln["runs"]; labs = ln["labels"]; nz = lambda v: np.nan if v is None else v
            key = lambda arm, s: next((k for k in runs if f"_{arm}_N44_s{s}+" in k), None)
            ks = [(key(ON_ARM, s), key(OFF_ARM, s)) for s in (42, 43, 44)]
            if all(a and b for a, b in ks):
                for a, b in ks:
                    t = np.nanmean([nz(runs[a]["nmi_corrected_per_slot"][l][2]) for l in labs]); o = np.nanmean([nz(runs[b]["nmi_corrected_per_slot"][l][2]) for l in labs])
                    p4v.append((t, o))
                p4 = all(t > o for t, o in p4v) if all(SR.finite([t, o]) for t, o in p4v) else None
        fm = lambda v: "PASS" if v is True else ("fail" if v is False else "INCOMPLETE")
        L += ["P1-P4 for T10W15 against OFF-W15 (addendum P15B definitions; each 3 / 3 seeds):",
              f"- P1 (S4 CI lower bound > 0 and >= 3 axes R > 0): {fm(p1)}",
              f"- P2 (S_obj − OFF-W15 >= .18): {fm(p2)} (per seed {' / '.join(f'{x:+.3f}' for x in d2)})",
              f"- P3 (R(other object) > 0 and > OFF-W15): {fm(p3)}",
              f"- P4 (slot-2 codon label nMI, 80-category mean, > OFF-W15): {fm(p4)}" + (f" (ON / OFF per seed {'; '.join(f'{t:.4f} / {o:.4f}' for t, o in p4v)})" if p4v else ""),
              "- P5: not run (no permuted T10W15 arm).",
              f"Required report values: {'complete' if not report_missing else 'MISSING / non-finite: ' + ', '.join(report_missing)}; OFF validity / 15 nt: "
              + ("ANOMALY" if off_anomaly else ("ok" if not any(k.startswith('OFF:valid') or k.startswith('OFF:L') for k in report_missing) else "not checked")),
              f"P1-P4 inputs complete: {'yes' if p_inputs_ok and p4 is not None else 'NO (INCOMPLETE readings above)'}", ""]
        out = {"complete": bool(p_inputs_ok and p4 is not None and not report_missing), "report_missing": report_missing, "off_validity_anomaly": bool(off_anomaly), "d_mAP": dm, "P1": p1, "P2": p2, "P2_d": d2, "P3": p3, "P4": p4, "P4_values": p4v}
    L += ["System control only; the existing NUS / Flickr official tests are not used; no adoption follows from this summary."]
    json.dump(out, open(os.path.join(RA, "summary_ctlw.json"), "w"), indent=1, default=float)
    open(os.path.join(RA, "SUMMARY_CTLW.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
