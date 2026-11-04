"""RGS8 summary (2026-11-03; decision_rg8_completed_rgs8_20261103.txt; gate = decision_r4_rg8_20261102.txt section 4). CURRENT = the working parent (existing outputs via summarize_rcd.read; the
same-budget from-scratch control); RGS8 = the same command through rgs8_entry.py --student_regions 8 (fine-patch caption teacher; K8 region router for the image-only student and deployment; stageRGS8/out, the same scorers through rgs8_entry.py).
Primary = the standard validation queries -> full opt_train DB, final global-first BIOG (RG8 trains on all of opt_train; no half-B premise).
Gate per dataset, on unrounded values: mAP > parent, U/N > parent, pair collision < parent, S4 >= parent, own lift relative >= -.05 on every
axis, validity 1.0 / 15, codon-only decoding AP delta >= -.005 on every axis, near P(share | d = 1) relative >= -.05 on every axis (a missing or
zero parent denominator -> HOLD, never a pass). Exit 0 = PASS 3 / 3, 3 = FAIL, 1 = incomplete / hold.   summarize_rg8.py --seeds 42 [43 44] [--gate]"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RA = os.path.join(os.path.dirname(HERE), "stageRA")
sys.path.insert(0, RA)
import summarize_rcd as SR                                    # noqa: E402
RCD_O = SR.O
GROUPS = ("coco_T10W15", "nus_base", "flickr25k_base"); AXN = ("primary", "slot 2", "action", "scene")


def read(g, s, which):
    SR.O = RCD_O if which == "CURRENT" else os.path.join(HERE, "out")
    try:
        return SR.read(g, s, which)
    finally:
        SR.O = RCD_O


def cell(g, s):
    c, d = read(g, s, "CURRENT"), read(g, s, "RGS8")
    if c is None or d is None:
        return {"complete": False, "why": f"missing input: CURRENT {c is not None}, RGS8 {d is not None}"}
    r = {"complete": True, "c": c, "d": d}
    need = ("mAP", "UB", "pair", "S4", "own", "dec", "p1")
    if not all(SR.finite(c[k]) and SR.finite(d[k]) for k in need):
        r["gate"] = None; r["why"] = "a required reading is missing / non-finite"; return r
    hold = [f"own {AXN[i]}" for i, x in enumerate(c["own"]) if not x > 0] + [f"P(share|d=1) {AXN[i]}" for i, x in enumerate(c["p1"]) if not x > 0]
    if hold:
        r["gate"] = None; r["why"] = "zero / negative parent denominator: " + ", ".join(hold); return r
    own_rel = (np.array(d["own"]) / np.array(c["own"]) - 1).tolist(); dec_d = (np.array(d["dec"]) - np.array(c["dec"])).tolist()
    p1_rel = (np.array(d["p1"]) / np.array(c["p1"]) - 1).tolist()
    crit = {"mAP up": d["mAP"] > c["mAP"], "U/N up": d["UB"] > c["UB"], "pair down": d["pair"] < c["pair"], "S4 not down": d["S4"] >= c["S4"],
            "own lift rel >= -.05 every axis": all(x >= -0.05 for x in own_rel),
            "validity 1.0 / 15": d.get("valid") == 1.0 and d.get("L") == 15,
            "decoding AP delta >= -.005 every axis": all(x >= -0.005 for x in dec_d),
            "near P(share|d=1) rel >= -.05 every axis": all(x >= -0.05 for x in p1_rel)}
    r.update(own_rel=own_rel, dec_d=dec_d, p1_rel=p1_rel, criteria=crit, gate=all(crit.values()))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="+", type=int, required=True); ap.add_argument("--gate", action="store_true"); a = ap.parse_args()
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); pc = lambda v: " / ".join(f"{x:+.1%}" for x in v); sx = "_".join(map(str, a.seeds))
    L = [f"# RGS8 — fine-patch caption teacher + K8 region router for the image-only student / deployment, from scratch, vs the working parent (seeds {', '.join(map(str, a.seeds))})", "",
         "Same command as the parent through rgs8_entry.py --student_regions 8 (overlay of model_siglip2.py with explicit router roles; pinned sources unchanged). Primary: validation queries -> full opt_train DB,",
         "final global-first BIOG, existing scorers (RGS8 scored through the same entry: image-only = region router). Gate on unrounded values (decision_r4_rg8 section 4).",
         "Axes primary / slot 2 / action / scene (COCO slot 2 = other object; NUS / Flickr slot 2 = condition). Descriptive; no test.", ""]
    out, gates, complete = {}, {}, True
    for g in GROUPS:
        L += [f"## {g}", ""]; rows = {s: cell(g, s) for s in a.seeds}; out[g] = rows
        for s, r in rows.items():
            if not r.get("complete") or r.get("gate") is None:
                L += [f"seed {s}: {'INCOMPLETE' if not r.get('complete') else 'HOLD'} — {r.get('why')}", ""]; complete = False; continue
            c, d = r["c"], r["d"]
            L += [f"### seed {s}", "", "| reading | parent -> RGS8 |", "|---|---|",
                  f"| val mAP@R (full DB, BIOG) | {c['mAP']:.4f} -> {d['mAP']:.4f} (Δ {d['mAP'] - c['mAP']:+.4f}) |",
                  f"| U/N (BIOG) | {c['UB']:.4f} -> {d['UB']:.4f} (Δ {d['UB'] - c['UB']:+.4f}) |",
                  f"| pair collision (BIOG) | {c['pair']:.3e} -> {d['pair']:.3e} |",
                  f"| tuple U_K/N | {c['UK']:.3f} -> {d['UK']:.3f} |" if SR.finite(c.get('UK')) and SR.finite(d.get('UK')) else "| tuple U_K/N | n/a |",
                  f"| S4 | {c['S4']:.4f} -> {d['S4']:.4f} (Δ {d['S4'] - c['S4']:+.4f}) |",
                  f"| own lift per axis | {f3(c['own'])} -> {f3(d['own'])} (rel {pc(r['own_rel'])}) |",
                  f"| codon-only decoding AP per axis | {f3(c['dec'])} -> {f3(d['dec'])} (Δ {' / '.join(f'{x:+.4f}' for x in r['dec_d'])}) |",
                  f"| near P(share | d = 1) per axis | {f3(c['p1'])} -> {f3(d['p1'])} (rel {pc(r['p1_rel'])}) |",
                  f"| validity / length (RGS8) | {d.get('valid')} / {d.get('L')} |", "",
                  "criteria: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["criteria"].items()) + f" -> {'PASS' if r['gate'] else 'FAIL'}", ""]
            gates[(g, s)] = r["gate"]
        ok = [s for s in a.seeds if rows[s].get("gate") is not None]
        if len(a.seeds) > 1 and len(ok) == len(a.seeds):
            m = lambda k: (np.mean([rows[s]["c"][k] for s in ok], 0), np.mean([rows[s]["d"][k] for s in ok], 0))
            per_seed = " / ".join(f"{rows[s]['d']['mAP'] - rows[s]['c']['mAP']:+.4f}" for s in ok)
            L += ["### mean over seeds", "", f"mAP@R {m('mAP')[0]:.4f} -> {m('mAP')[1]:.4f} (per seed Δ {per_seed}); "
                  f"U/N {m('UB')[0]:.3f} -> {m('UB')[1]:.3f}; pair {m('pair')[0]:.2e} -> {m('pair')[1]:.2e}; S4 {m('S4')[0]:.3f} -> {m('S4')[1]:.3f}; "
                  f"gate per seed {' / '.join('PASS' if rows[s]['gate'] else 'FAIL' for s in ok)}", ""]
    rk4 = os.path.join(os.path.dirname(HERE), "stageRK", "summary_rk_r4_s42.json")
    if 42 in a.seeds and os.path.exists(rk4):
        R4 = json.load(open(rk4)); L += ["## auxiliary: RGS8 - R4 (seed 42; R4 = no-fit K8 + top-p on the parent, existing readings; not a gate)", "",
                                         "| dataset | mAP@R | U/N | pair collision | S4 |", "|---|---|---|---|---|"]
        for g in GROUPS:
            r = out[g].get(42, {}); r4 = (R4.get(g, {}).get("readings") or {}).get("R4")
            if r.get("complete") and r4 and r.get("d"):
                d = r["d"]; L.append(f"| {g} | {d['mAP'] - r4['mAP']:+.4f} | {d['UB'] - r4['UB']:+.4f} | {d['pair'] - r4['pair']:+.2e} | {d['S4'] - r4['S4']:+.4f} |")
        L.append("")
    s42 = [gates.get((g, 42)) for g in GROUPS] if 42 in a.seeds else []
    verdict = "INCOMPLETE/HOLD" if not complete or any(x is None for x in s42) else ("PASS 3 / 3" if all(s42) else f"FAIL ({sum(bool(x) for x in s42)} / 3)")
    L += [f"Seed-42 gate: {verdict}. A pass starts seeds 43 / 44 (same setting); final adoption is a separate review (matched OFF, weak axes,",
          "composition). Nothing here touches the official test; the setting was not changed after any result."]
    open(os.path.join(HERE, f"SUMMARY_RGS8_s{sx}.md"), "w").write("\n".join(L) + "\n")
    json.dump({g: {str(s): {k: v for k, v in r.items()} for s, r in v.items()} for g, v in out.items()} | {"seed42_verdict": verdict},
              open(os.path.join(HERE, f"summary_rgs8_s{sx}.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    if a.gate:
        sys.exit(1 if verdict == "INCOMPLETE/HOLD" else (0 if verdict == "PASS 3 / 3" else 3))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
