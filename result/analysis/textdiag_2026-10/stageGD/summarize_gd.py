"""GLOBAL-DNA summary (2026-11-02; decision_global_dna_stage_20261102.txt section 5). CURRENT = the working parent (existing outputs, read with
summarize_rcd.read); GD = the candidate (stageGD/out, same scorers). Retrieval / U / pair collision on DB = opt_train half B (out-of-fit for the new
stage only; the parent saw both halves); full-DB values are reported separately and never mixed. Seed-42 expansion gate per dataset (screen, not an
adoption): half-B Δ mAP@R > 0, half-B BIOG U/N up, half-B BIOG pair collision down, own lift relative Δ >= -.05 on every axis, ΔS4 >= 0, validity
1.0 / 15 nt. A tuple-collision claim needs half-B U_K up and tuple pair collision down. Exit 0 = gate passes on 3 / 3, 3 = gate fails, 1 = incomplete.
  summarize_gd.py --seeds 42 [43 44] [--gate]"""
import argparse, json, math, os, sys
import numpy as np

GD_DIR = os.path.dirname(os.path.abspath(__file__)); RA = os.path.join(os.path.dirname(GD_DIR), "stageRA")
sys.path.insert(0, RA)
import summarize_rcd as SR                                    # noqa: E402
RCD_O, GD_O = SR.O, os.path.join(GD_DIR, "out")              # candidate outputs use the RC-D layout; CURRENT T10W15 near stays in rcd/out/curnear


def read_cur(g, s):
    SR.O = RCD_O
    return SR.read(g, s, "CURRENT")


def read_gd(g, s):
    SR.O = GD_O
    try:
        return SR.read(g, s, "GD")
    finally:
        SR.O = RCD_O
GROUPS = ("coco_T10W15", "nus_base", "flickr25k_base")
AXN = ("primary", "slot 2", "action", "scene")


def evb(g, s):
    p = os.path.join(GD_DIR, "out", "evalB", f"{g}_s{s}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def cell(g, s):
    c, d, e = read_cur(g, s), read_gd(g, s), evb(g, s)
    tr = os.path.join(GD_DIR, "out", "train", f"{g}_s{s}.log")
    if c is None or d is None or e is None:
        return {"complete": False, "why": f"missing input: CURRENT {c is not None}, GD {d is not None}, evalB {e is not None}"}
    ctrl = e["control"]; ctrl_ok = all(v for k, v in ctrl.items() if k != "rcp_values")
    hb = lambda lab, *ks: SR._g(e, lab, "half_B", *ks)
    r = {"complete": True, "control_ok": ctrl_ok, "control": ctrl,
         "mAP_B": (e["CURRENT"]["mAP_DB_half_B"], e["GD"]["mAP_DB_half_B"]), "mAP_all": (e["CURRENT"]["mAP_DB_all"], e["GD"]["mAP_DB_all"]),
         "UB_B": (hb("CURRENT", "BIOG", "U_over_N"), hb("GD", "BIOG", "U_over_N")), "pairB_B": (hb("CURRENT", "BIOG", "pair_collision"), hb("GD", "BIOG", "pair_collision")),
         "UK_B": (hb("CURRENT", "K", "U_over_N"), hb("GD", "K", "U_over_N")), "pairK_B": (hb("CURRENT", "K", "pair_collision"), hb("GD", "K", "pair_collision")),
         "UR_B": (hb("CURRENT", "RAW", "U_over_N"), hb("GD", "RAW", "U_over_N")), "single_B": (hb("CURRENT", "BIOG", "singleton_fraction"), hb("GD", "BIOG", "singleton_fraction")),
         "UB_all": (SR._g(e, "CURRENT", "all", "BIOG", "U_over_N"), SR._g(e, "GD", "all", "BIOG", "U_over_N")),
         "valid": (hb("GD", "BIOG_valid_fraction"), hb("GD", "BIOG_length")), "change": e["change"],
         "S4": (c["S4"], d["S4"]), "own": (c["own"], d["own"]), "dec": (c["dec"], d["dec"]), "shuf": (c["shuf"], d["shuf"]),
         "p1": (c["p1"], d["p1"]), "l1": (c["l1"], d["l1"]), "mideval_mAP_all": (c["mAP"], d["mAP"])}
    vals = [r["mAP_B"], r["UB_B"], r["pairB_B"], r["S4"]] + [r["own"]]
    r["finite"] = all(SR.finite(list(v[0]) if isinstance(v[0], list) else v[0]) and SR.finite(list(v[1]) if isinstance(v[1], list) else v[1]) for v in vals)
    if not r["finite"] or not all(x > 0 for x in c["own"]):
        r["gate"] = None; return r
    rel = (np.array(d["own"]) / np.array(c["own"]) - 1).tolist(); r["own_rel"] = rel
    crit = {"mAP_B up": r["mAP_B"][1] - r["mAP_B"][0] > 0, "U_B up": r["UB_B"][1] > r["UB_B"][0], "pair_B down": r["pairB_B"][1] < r["pairB_B"][0],
            "own rel >= -.05 every axis": all(x >= -0.05 for x in rel), "S4 not down": r["S4"][1] - r["S4"][0] >= 0,
            "validity 1.0 / 15": r["valid"][0] == 1.0 and r["valid"][1] == 15}
    r["criteria"] = crit; r["gate"] = all(crit.values()) and ctrl_ok
    r["tuple_claim"] = r["UK_B"][1] > r["UK_B"][0] and r["pairK_B"][1] < r["pairK_B"][0]
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="+", type=int, required=True); ap.add_argument("--gate", action="store_true"); a = ap.parse_args()
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); dl = lambda t, p=4: f"{t[0]:.{p}f} -> {t[1]:.{p}f} (Δ {t[1] - t[0]:+.{p}f})"
    sx = "_".join(map(str, a.seeds))
    L = [f"# GLOBAL-DNA — global_adapter + codon_heads[0] only, full-DNA NT-Xent on final BIOG (seeds {', '.join(map(str, a.seeds))})", "",
         "Fixed setting: 200 steps, batch 64, Adam 1e-4, wd 0, tau .3, last step. Fit = opt_train half A. Retrieval / U / pair = validation queries -> DB",
         "= half B (out-of-fit for this stage only; the parent saw both halves). Full-DB values are reference only. Semantic readings: the existing scorers",
         "(global-first BIOG; own lift / S4 from codon lexical, decoding = codon-only AP, near = P(share | d = 1)). Descriptive; no test.", ""]
    out, gates, complete = {}, {}, True
    for g in GROUPS:
        L += [f"## {g}", ""]
        rows = {s: cell(g, s) for s in a.seeds}; out[g] = rows
        for s, r in rows.items():
            if not r.get("complete"):
                L += [f"seed {s}: INCOMPLETE — {r.get('why')}", ""]; complete = False; continue
            if not r["control_ok"]:
                L += [f"seed {s}: CONTROL FAILED (CURRENT half-B / DB_all values do not reproduce the RC-P output) — no reading", ""]; complete = False; continue
            ch = r["change"]["half_B"]
            L += [f"### seed {s}", "", "| reading | CURRENT -> GD |", "|---|---|",
                  f"| val mAP@R, DB = half B | {dl(r['mAP_B'])} |", f"| val mAP@R, DB = all opt_train (incl. fit half A; reference) | {dl(r['mAP_all'])} |",
                  f"| BIOG U/N, half B | {dl(r['UB_B'], 3)} |", f"| BIOG pair collision, half B | {r['pairB_B'][0]:.2e} -> {r['pairB_B'][1]:.2e} |",
                  f"| tuple U_K/N, half B | {dl(r['UK_B'], 3)} |", f"| tuple pair collision, half B | {r['pairK_B'][0]:.2e} -> {r['pairK_B'][1]:.2e} |",
                  f"| RAW U/N, half B | {dl(r['UR_B'], 3)} |", f"| BIOG singleton fraction, half B | {dl(r['single_B'], 3)} |",
                  f"| BIOG U/N, all opt_train (reference) | {dl(r['UB_all'], 3)} |",
                  f"| validity / length (GD, half B) | {r['valid'][0]:.4f} / {r['valid'][1]} |",
                  f"| rows changed, half B: global codeword / global RAW codon / local RAW / local BIOG | {ch['global_codeword_changed_rows']:.3f} / {ch['global_raw_codon_changed_rows']:.3f} / {ch['local_raw_changed_rows']:.3f} / {ch['local_biog_changed_rows']:.3f} |",
                  f"| local BIOG codon changed per slot (half B) | {f3(ch['local_biog_codons_changed_per_slot'])} |"]
            if r.get("gate") is None:
                L += ["| semantic readings | INCOMPLETE (missing / non-finite, or CURRENT own lift <= 0) |", ""]; complete = False; continue
            L += [f"| S4 | {dl(r['S4'], 3)} |", f"| own lift per axis | {f3(r['own'][0])} -> {f3(r['own'][1])} (rel {' / '.join(f'{x:+.1%}' for x in r['own_rel'])}) |",
                  f"| decoding AP per axis | {f3(r['dec'][0])} -> {f3(r['dec'][1])} |", f"| shuffled-codon control | {f3(r['shuf'][0])} -> {f3(r['shuf'][1])} |" if r['shuf'][0] and r['shuf'][1] else "| shuffled-codon control | n/a |",
                  f"| P(share | d = 1) per axis | {f3(r['p1'][0])} -> {f3(r['p1'][1])} |" if r['p1'][0] and r['p1'][1] else "| P(share | d = 1) | n/a |",
                  "", "criteria: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["criteria"].items()) + f" -> {'PASS' if r['gate'] else 'FAIL'}"
                  + f"; tuple-collision claim: {'yes' if r['tuple_claim'] else 'no'}", ""]
            gates[(g, s)] = r["gate"]
        if len(a.seeds) > 1 and all(rows[s].get("gate") is not None for s in a.seeds):
            m = lambda k, i: np.mean([rows[s][k][i] for s in a.seeds], 0)
            per_seed = " / ".join(f"{rows[s]['mAP_B'][1] - rows[s]['mAP_B'][0]:+.4f}" for s in a.seeds)
            L += [f"### mean over seeds {', '.join(map(str, a.seeds))}", "",
                  f"mAP@R half B {m('mAP_B', 0):.4f} -> {m('mAP_B', 1):.4f} (per seed Δ {per_seed}); "
                  f"BIOG U/N half B {m('UB_B', 0):.3f} -> {m('UB_B', 1):.3f}; pair {m('pairB_B', 0):.2e} -> {m('pairB_B', 1):.2e}; S4 {m('S4', 0):.3f} -> {m('S4', 1):.3f}; "
                  f"gate per seed: {' / '.join('PASS' if rows[s]['gate'] else 'FAIL' for s in a.seeds)}", ""]
    s42 = [gates.get((g, 42)) for g in GROUPS] if 42 in a.seeds else []
    verdict = ("INCOMPLETE" if not complete or any(x is None for x in s42) else ("PASS 3 / 3" if all(s42) else f"FAIL ({sum(bool(x) for x in s42)} / 3)"))
    L += [f"Seed-42 expansion gate: {verdict}. A pass is a screen for seeds 43 / 44, not an adoption; a fail stops the automatic expansion.",
          "Nothing here touches the official test; the fixed setting was not changed after any result."]
    open(os.path.join(GD_DIR, f"SUMMARY_GD_s{sx}.md"), "w").write("\n".join(L) + "\n")
    json.dump({g: {str(s): r for s, r in v.items()} for g, v in out.items()} | {"seed42_verdict": verdict}, open(os.path.join(GD_DIR, f"summary_gd_s{sx}.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    if a.gate:
        sys.exit(1 if verdict == "INCOMPLETE" else (0 if verdict == "PASS 3 / 3" else 3))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
