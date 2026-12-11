"""DGH summary (2026-11-02; directive_dgh_20261102.txt section 6). CURRENT = the working parent (existing outputs via summarize_rcd.read); DGH =
the parent + direct global head (stageDGH/out, the same scorers through dgh_score.py). Retrieval / U / pair on DB = opt_train half B (out-of-fit for
the head only); full DB reference only. The parent's 5-codeword tuple is a diagnostic (it no longer determines the DGH code). Seed-42 gate per
dataset (unchanged from GD): half-B Δ mAP@R > 0, half-B final-DNA U/N up, pair collision down, own lift rel Δ >= -.05 every axis, ΔS4 >= 0,
validity 1.0 / 15, plus the structural controls (final local 12 nt == parent final BIOG; BIOG re-apply identity). Exit 0 = PASS 3 / 3, 3 = FAIL,
1 = incomplete.   summarize_dgh.py --seeds 42 [43 44] [--gate]"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RA = os.path.join(os.path.dirname(HERE), "stageRA")
sys.path.insert(0, RA)
import summarize_rcd as SR                                    # noqa: E402
RCD_O, DGH_O = SR.O, os.path.join(HERE, "out")
GROUPS = ("coco_T10W15", "nus_base", "flickr25k_base")


def read(g, s, which):
    SR.O = RCD_O if which == "CURRENT" else DGH_O
    try:
        return SR.read(g, s, which)
    finally:
        SR.O = RCD_O


def cell(g, s):
    c, d = read(g, s, "CURRENT"), read(g, s, "DGH")
    p = os.path.join(DGH_O, "evalB", f"{g}_s{s}.json"); e = json.load(open(p)) if os.path.exists(p) else None
    if c is None or d is None or e is None:
        return {"complete": False, "why": f"missing input: CURRENT {c is not None}, DGH {d is not None}, evalB {e is not None}"}
    hb = lambda lab, *ks: SR._g(e, lab, "half_B", *ks)
    r = {"complete": True, "control": e["control"], "control_ok": all(e["control"].values()),
         "mAP_B": (e["CURRENT"]["mAP_DB_half_B"], e["DGH"]["mAP_DB_half_B"]), "mAP_all": (e["CURRENT"]["mAP_DB_all"], e["DGH"]["mAP_DB_all"]),
         "UB_B": (hb("CURRENT", "BIOG", "U_over_N"), hb("DGH", "BIOG", "U_over_N")), "pair_B": (hb("CURRENT", "BIOG", "pair_collision"), hb("DGH", "BIOG", "pair_collision")),
         "single_B": (hb("CURRENT", "BIOG", "singleton_fraction"), hb("DGH", "BIOG", "singleton_fraction")),
         "UB_all": (SR._g(e, "CURRENT", "all", "BIOG", "U_over_N"), SR._g(e, "DGH", "all", "BIOG", "U_over_N")),
         "UK_parent_B": hb("CURRENT", "K_parent_diagnostic", "U_over_N"), "valid": (hb("DGH", "BIOG_valid_fraction"), hb("DGH", "BIOG_length")),
         "split": e["split"]["half_B"], "S4": (c["S4"], d["S4"]), "own": (c["own"], d["own"]), "dec": (c["dec"], d["dec"]), "p1": (c["p1"], d["p1"])}
    if not all(SR.finite(x) for x in (r["mAP_B"][0], r["mAP_B"][1], r["S4"][0], r["S4"][1], c["own"], d["own"])) or not all(x > 0 for x in c["own"]):
        r["gate"] = None; return r
    r["own_rel"] = (np.array(d["own"]) / np.array(c["own"]) - 1).tolist()
    crit = {"mAP_B up": r["mAP_B"][1] - r["mAP_B"][0] > 0, "U_B up": r["UB_B"][1] > r["UB_B"][0], "pair_B down": r["pair_B"][1] < r["pair_B"][0],
            "own rel >= -.05 every axis": all(x >= -0.05 for x in r["own_rel"]), "S4 not down": r["S4"][1] - r["S4"][0] >= 0,
            "validity 1.0 / 15": r["valid"][0] == 1.0 and r["valid"][1] == 15}
    r["criteria"] = crit; r["gate"] = all(crit.values()) and r["control_ok"]
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="+", type=int, required=True); ap.add_argument("--gate", action="store_true"); a = ap.parse_args()
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); dl = lambda t, p=4: f"{t[0]:.{p}f} -> {t[1]:.{p}f} (Δ {t[1] - t[0]:+.{p}f})"
    sx = "_".join(map(str, a.seeds))
    L = [f"# DGH — direct global head on the frozen parent (seeds {', '.join(map(str, a.seeds))})", "",
         "Fixed: 200 steps, batch 64, Adam 1e-4, wd 0, tau .3, delta .01, temp 1, H 816-128-64 (last layer 0); fit = opt_train half A. Readings: validation",
         "queries -> DB = half B (out-of-fit for the head; the parent saw both halves); full DB reference only. Final local 12 nt = the parent's final BIOG",
         "(checked). The parent's 5-codeword tuple is a diagnostic. Semantic readings from the existing scorers through dgh_score.py. Descriptive; no test.", ""]
    out, gates, complete = {}, {}, True
    for g in GROUPS:
        L += [f"## {g}", ""]; rows = {s: cell(g, s) for s in a.seeds}; out[g] = rows
        for s, r in rows.items():
            if not r.get("complete"):
                L += [f"seed {s}: INCOMPLETE — {r.get('why')}", ""]; complete = False; continue
            if not r["control_ok"]:
                L += [f"seed {s}: CONTROL FAILED {r['control']} — no reading", ""]; complete = False; continue
            sp = r["split"]
            L += [f"### seed {s}", "", "| reading | CURRENT -> DGH |", "|---|---|",
                  f"| val mAP@R, DB = half B | {dl(r['mAP_B'])} |", f"| val mAP@R, DB = all opt_train (incl. fit half A; reference) | {dl(r['mAP_all'])} |",
                  f"| final-DNA U/N, half B | {dl(r['UB_B'], 3)} |", f"| final-DNA pair collision, half B | {r['pair_B'][0]:.2e} -> {r['pair_B'][1]:.2e} |",
                  f"| final-DNA singleton fraction, half B | {dl(r['single_B'], 3)} |", f"| final-DNA U/N, all opt_train (reference) | {dl(r['UB_all'], 3)} |",
                  f"| validity / length (DGH, half B) | {r['valid'][0]:.4f} / {r['valid'][1]} |",
                  f"| rows whose global codon changed, half B | {sp['global_changed_rows']:.3f} |",
                  f"| parent same-5-tuple pairs separated by DGH (diagnostic; parent U_K/N {r['UK_parent_B']:.3f}) | {sp['parent_same_tuple_pairs_separated_frac'] or 0:.3f} of {sp['parent_same_tuple_pairs']} |",
                  f"| CURRENT exact-DNA collision pairs separated / new collision pairs | {sp['current_collision_pairs_separated_frac'] or 0:.3f} of {sp['current_collision_pairs']} / {sp['new_collision_pairs_not_in_current']} |"]
            if r.get("gate") is None:
                L += ["| semantic readings | INCOMPLETE |", ""]; complete = False; continue
            L += [f"| S4 | {dl(r['S4'], 3)} |", f"| own lift per axis | {f3(r['own'][0])} -> {f3(r['own'][1])} (rel {' / '.join(f'{x:+.1%}' for x in r['own_rel'])}) |",
                  f"| decoding AP per axis | {f3(r['dec'][0])} -> {f3(r['dec'][1])} |",
                  f"| P(share | d = 1) per axis | {f3(r['p1'][0])} -> {f3(r['p1'][1])} |" if r['p1'][0] and r['p1'][1] else "| P(share | d = 1) | n/a |", "",
                  "criteria: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["criteria"].items()) + f" -> {'PASS' if r['gate'] else 'FAIL'}", ""]
            gates[(g, s)] = r["gate"]
        if len(a.seeds) > 1 and all(rows[s].get("gate") is not None for s in a.seeds):
            m = lambda k, i: np.mean([rows[s][k][i] for s in a.seeds], 0)
            per = " / ".join(f"{rows[s]['mAP_B'][1] - rows[s]['mAP_B'][0]:+.4f}" for s in a.seeds)
            L += [f"### mean over seeds", "", f"mAP@R half B {m('mAP_B', 0):.4f} -> {m('mAP_B', 1):.4f} (per seed Δ {per}); U/N {m('UB_B', 0):.3f} -> {m('UB_B', 1):.3f}; "
                  f"pair {m('pair_B', 0):.2e} -> {m('pair_B', 1):.2e}; S4 {m('S4', 0):.3f} -> {m('S4', 1):.3f}; gate per seed {' / '.join('PASS' if rows[s]['gate'] else 'FAIL' for s in a.seeds)}", ""]
    s42 = [gates.get((g, 42)) for g in GROUPS] if 42 in a.seeds else []
    verdict = "INCOMPLETE" if not complete or any(x is None for x in s42) else ("PASS 3 / 3" if all(s42) else f"FAIL ({sum(bool(x) for x in s42)} / 3)")
    L += [f"Seed-42 expansion gate: {verdict}. A pass is a screen for seeds 43 / 44, not an adoption.", "Nothing here touches the official test; the fixed setting was not changed after any result."]
    open(os.path.join(HERE, f"SUMMARY_DGH_s{sx}.md"), "w").write("\n".join(L) + "\n")
    json.dump({g: {str(s): r for s, r in v.items()} for g, v in out.items()} | {"seed42_verdict": verdict}, open(os.path.join(HERE, f"summary_dgh_s{sx}.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    if a.gate:
        sys.exit(1 if verdict == "INCOMPLETE" else (0 if verdict == "PASS 3 / 3" else 3))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
