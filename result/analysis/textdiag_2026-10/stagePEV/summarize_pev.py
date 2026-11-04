"""PEV summary (2026-11-03; directive_sib_pev_20261103.txt sections 2-3). CURRENT = the working parent (existing outputs via
summarize_rcd.read); PEVM / PEVL = the same command with the patch-evidence quantizer (stagePEV/out/<arm>, the same scorers through
pev_entry.py with the run's mode). Same validation queries -> full opt_train DB, final global-first BIOG 15 nt.
Screen guard per dataset and arm (selection_policy final-BIOG guard, unchanged): each-axis own-lift relative delta >= -.05, S4 delta >= 0,
U/N delta >= -.05, mAP delta >= -.008, validity / length present, finite and 1.0 / 15. "Collision metrics improved" = U/N up AND pair
collision down (reported separately); a useful collision-improvement claim also needs the guard. Also: parent 5-codeword-tuple pairs split
by the arm AND newly merged pairs (per-row DB codes, same rows), the same on final BIOG, the tuple -> RAW -> BIOG decomposition
(collision_decomp), the fixed view diagnostic, MEAN vs LSE. Every gate input must be present and finite, every PEV scorer log must show
PEV image calls > 0, CURRENT / arm view diagnostics must exist with the same-input repeat identical; otherwise INCOMPLETE (never a FAIL).
Seed 42 = screening only. Exit 0 = complete, 1 = incomplete.   summarize_pev.py --seeds 42"""
import argparse, json, os, re, sys
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); RA = os.path.join(TD, "stageRA")
sys.path.insert(0, RA)
import summarize_rcd as SR                                    # noqa: E402
RCD_O = SR.O
GROUPS = ("coco_T10W15", "nus_base", "flickr25k_base"); DS = {"coco_T10W15": "coco", "nus_base": "nus", "flickr25k_base": "flickr25k"}
ARMS = {"PEVM": "mean", "PEVL": "lse"}
BUNDLE = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stagePEV_patch_evidence_20261103"
TAGS = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10W15{}_N44", "nus_base": "td1_nus_V6fK64apG0PS{}_N9", "flickr25k_base": "td1_flickr_V6fK64apG0PS{}_N9"}


def read(g, s, which):
    SR.O = RCD_O if which == "CURRENT" else os.path.join(HERE, "out", which)
    try:
        return SR.read(g, s, which)
    finally:
        SR.O = RCD_O


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def coll(g, s, which):
    p = os.path.join(RA, "collision", f"{g}_s{s}.json") if which == "CURRENT" else os.path.join(HERE, "out", which, "collision", f"{g}_s{s}.json")
    return jl(p) or {}


def pev_ok(g, s, arm):
    logs = [os.path.join(HERE, "out", arm, k, f"{g}_s{s}.log") for k in ("mideval", "decoding", "near", "collision")]
    return all(os.path.exists(f) and re.search(rf"^\[pev\] mode={ARMS[arm]}; image calls [1-9]", open(f).read(), re.M) for f in logs)


def vd(which, g, s):
    p = jl(os.path.join(TD, "stageIA", "out", "viewdiag", f"CURRENT_{DS[g]}_s{s}.json")) if which == "CURRENT" else \
        jl(os.path.join(HERE, "out", which, "viewdiag", f"{g}_s{s}.json"))
    if p is None:
        return None
    q = p["pairs"]["aug0_vs_aug1"]
    return {"tuple5": q["tuple5_codeword_agree"], "local12_biog": q["biog_local12_agree"], "biog15": q["biog15_agree"],
            "repeat_identical": all(p["repeat_same_input"][k] for k in ("codeword_equal", "raw_equal", "biog_equal"))}


def pairs_same(*keys):
    k = [b"|".join(t) for t in zip(*[[r.tobytes() for r in np.ascontiguousarray(x)] for x in keys])]
    n = np.array(list(Counter(k).values()), dtype=np.int64)
    return int((n * (n - 1) // 2).sum())


def split_merge(cur, new):
    b = pairs_same(cur); kept = pairs_same(cur, new); nb = pairs_same(new)
    return {"parent_pairs": b, "split_frac": (1 - kept / b) if b else None, "new_merged_pairs": nb - kept, "arm_pairs": nb}


def codes(g, s, arm):
    pc = os.path.join(HERE, "out", "CURRENT", "codes", f"{g}_s{s}.npz"); pa = os.path.join(HERE, "out", arm, "codes", f"{g}_s{s}.npz")
    if not (os.path.exists(pc) and os.path.exists(pa)):
        return None
    c, a = np.load(pc), np.load(pa)
    if not np.array_equal(c["rows"], a["rows"]):
        return {"rows_mismatch": True}
    return {"tuple5": split_merge(c["cbi"], a["cbi"]), "biog15": split_merge(c["biog"], a["biog"]), "rows": int(len(c["rows"]))}


def taus(g, s, arm):
    p = os.path.join(BUNDLE, f"{TAGS[g].format(arm)}_s{s}.log")
    m = re.findall(r"^\[pev\] mode=\w+; image calls \d+; ema writes \d+; stats (\{.*\})$", open(p).read(), re.M) if os.path.exists(p) else []
    return json.loads(m[-1]) if m else None


def cell(g, s, arm):
    c, d = read(g, s, "CURRENT"), read(g, s, arm)
    if c is None or d is None:
        return {"complete": False, "why": f"missing input: CURRENT {c is not None}, {arm} {d is not None}"}
    r = {"complete": True, "c": c, "d": d, "cc": coll(g, s, "CURRENT"), "dc": coll(g, s, arm), "codes": codes(g, s, arm), "train": taus(g, s, arm)}
    need = ("mAP", "UB", "pair", "S4", "own")
    bad = [f"{w} {k}" for w, x in (("CURRENT", c), (arm, d)) for k in need if not SR.finite(x.get(k))]
    bad += [] if SR.finite(c.get("own")) and len(c["own"]) == 4 and all(v > 0 for v in c["own"]) else ["CURRENT own (4, > 0)"]
    bad += [] if SR.finite(d.get("own")) and len(d["own"]) == 4 else [f"{arm} own (4)"]
    bad += [] if SR.finite(d.get("valid")) and SR.finite(d.get("L")) else [f"{arm} validity / length (present and finite)"]
    bad += [] if pev_ok(g, s, arm) else [f"a {arm} scorer log without PEV image calls"]
    for w in ("CURRENT", arm):
        v = vd(w, g, s)
        bad += [f"{w} view diagnostic missing"] if v is None else ([] if v["repeat_identical"] else [f"{w} view diagnostic same-input repeat not identical"])
    bad += [] if r["codes"] is not None and not r["codes"].get("rows_mismatch") else ["per-row DB codes missing / row mismatch"]
    r["missing"] = bad
    if bad:
        r["gate"] = None; return r
    own_rel = (np.array(d["own"]) / np.array(c["own"]) - 1).tolist()
    crit = {"mAP delta >= -.008": d["mAP"] - c["mAP"] >= -0.008, "U/N delta >= -.05": d["UB"] - c["UB"] >= -0.05, "S4 delta >= 0": d["S4"] - c["S4"] >= 0,
            "own lift rel >= -.05 every axis": all(x >= -0.05 for x in own_rel), "validity 1.0 / 15": d.get("valid") == 1.0 and d.get("L") == 15}
    imp = bool(d["UB"] > c["UB"] and d["pair"] < c["pair"])
    r.update(own_rel=own_rel, criteria=crit, gate=all(crit.values()), collision_metrics_improved=imp, useful_collision_improvement_claim=imp and all(crit.values()))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="+", type=int, required=True); a = ap.parse_args()
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); pc = lambda v: " / ".join(f"{x:+.1%}" for x in v); sx = "_".join(map(str, a.seeds))
    fx = lambda v, p=3: "n/a" if v is None else f"{v:.{p}f}"
    L = [f"# PEV — patch evidence before codeword selection (MEAN / LSE) vs the working parent (seeds {', '.join(map(str, a.seeds))})", "",
         "Same command as the parent with pev_entry.py --pev mean|lse (centered-L2 patch scores; MEAN = alpha-weighted mean, LSE = tau_p log-sum-exp;",
         "pi = softmax(e / tau_c), STE, hard = one codeword; EMA / commitment on the selected evidence mu; text-code KL / usage on pi; global and text",
         "paths unchanged). From scratch, same seed / epochs / data order. Readings: validation queries -> full opt_train DB, final BIOG 15 nt; the",
         "existing scorers through the entry. Guard = selection_policy final-BIOG screen guard. Seed 42 = screening only; no test.", ""]
    out, gates, complete = {}, {}, True
    for g in GROUPS:
        L += [f"## {g}", ""]; out[g] = {}
        for s in a.seeds:
            rows = {arm: cell(g, s, arm) for arm in ARMS}; out[g][str(s)] = rows
            for arm, r in rows.items():
                if not r.get("complete") or r.get("gate") is None:
                    L += [f"{arm} seed {s}: INCOMPLETE — {r.get('why') or '; '.join(r.get('missing', []))}", ""]; complete = False; continue
                c, d, cc, dc, cd, t = r["c"], r["d"], r["cc"], r["dc"], r["codes"], r["train"] or {}
                dk = lambda x, k: (x.get(k) or {})
                L += [f"### {arm} seed {s} (tau source {t.get('tau_source')}, tau_p {fx(t.get('tau_p'), 5)}, tau_c {fx(t.get('tau_c'), 5)})", "",
                      f"| reading | CURRENT -> {arm} |", "|---|---|",
                      f"| val mAP@R (full DB, BIOG) | {c['mAP']:.4f} -> {d['mAP']:.4f} (Δ {d['mAP'] - c['mAP']:+.4f}) |",
                      f"| U/N (BIOG) | {c['UB']:.4f} -> {d['UB']:.4f} (Δ {d['UB'] - c['UB']:+.4f}) |",
                      f"| pair collision (BIOG) | {c['pair']:.3e} -> {d['pair']:.3e} |",
                      f"| tuple -> RAW -> BIOG U/N | {fx(dk(cc, 'K').get('U_over_N'))} / {fx(dk(cc, 'RAW').get('U_over_N'))} / {fx(dk(cc, 'BIOG').get('U_over_N'))} -> "
                      f"{fx(dk(dc, 'K').get('U_over_N'))} / {fx(dk(dc, 'RAW').get('U_over_N'))} / {fx(dk(dc, 'BIOG').get('U_over_N'))} |",
                      f"| tuple -> RAW -> BIOG pair collision | {fx(dk(cc, 'K').get('pair_collision'), 5)} / {fx(dk(cc, 'RAW').get('pair_collision'), 5)} / {fx(dk(cc, 'BIOG').get('pair_collision'), 5)} -> "
                      f"{fx(dk(dc, 'K').get('pair_collision'), 5)} / {fx(dk(dc, 'RAW').get('pair_collision'), 5)} / {fx(dk(dc, 'BIOG').get('pair_collision'), 5)} |",
                      f"| parent 5-tuple pairs split / newly merged tuple pairs (DB {cd['rows']}) | {fx(cd['tuple5']['split_frac'])} of {cd['tuple5']['parent_pairs']} / {cd['tuple5']['new_merged_pairs']} |",
                      f"| parent same-BIOG pairs split / newly merged BIOG pairs | {fx(cd['biog15']['split_frac'])} of {cd['biog15']['parent_pairs']} / {cd['biog15']['new_merged_pairs']} |",
                      f"| S4 | {c['S4']:.4f} -> {d['S4']:.4f} (Δ {d['S4'] - c['S4']:+.4f}) |",
                      f"| own lift per axis | {f3(c['own'])} -> {f3(d['own'])} (rel {pc(r['own_rel'])}) |",
                      (f"| codon-only decoding AP per axis | {f3(c['dec'])} -> {f3(d['dec'])} |" if SR.finite(c.get('dec')) and SR.finite(d.get('dec')) else "| decoding AP | n/a |"),
                      (f"| near: P(element shared given d = 1) per axis | {f3(c['p1'])} -> {f3(d['p1'])} |" if SR.finite(c.get('p1')) and SR.finite(d.get('p1')) else "| near P(share given d = 1) | n/a |"),
                      f"| validity / length ({arm}) | {d.get('valid')} / {d.get('L')} |"]
                vc, va = vd("CURRENT", g, s), vd(arm, g, s)
                L.append(f"| aug0-aug1 agreement 5-tuple / local-12 BIOG / BIOG 15 (256 fixed half-A rows) | {vc['tuple5']:.3f} / {vc['local12_biog']:.3f} / {vc['biog15']:.3f} -> "
                         f"{va['tuple5']:.3f} / {va['local12_biog']:.3f} / {va['biog15']:.3f} |")
                if t:
                    L.append(f"| PEV over the run: support / assignment entropy, score spread / tau_p, e std / tau_c | {fx(t.get('mean_support_entropy'))} / "
                             f"{fx(t.get('mean_assign_entropy'))} / {fx(t.get('mean_score_spread_over_tau_p'))} / {fx(t.get('mean_e_std_over_tau_c'))} |")
                L += ["", "guard: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["criteria"].items()) + f" -> {'PASS' if r['gate'] else 'FAIL'}; "
                      f"collision metrics improved (U/N up and pair down): {'yes' if r['collision_metrics_improved'] else 'no'}; "
                      f"useful collision-improvement claim (also needs the guard): {'yes' if r['useful_collision_improvement_claim'] else 'no'}", ""]
                gates[(g, s, arm)] = r["gate"]
            if all(rows[x].get("gate") is not None for x in ARMS):
                m, l = rows["PEVM"]["d"], rows["PEVL"]["d"]
                L += [f"MEAN vs LSE (seed {s}): Δ(LSE − MEAN) mAP {l['mAP'] - m['mAP']:+.4f}, U/N {l['UB'] - m['UB']:+.4f}, pair {l['pair'] - m['pair']:+.2e}, "
                      f"S4 {l['S4'] - m['S4']:+.4f}; tuple split {fx(rows['PEVM']['codes']['tuple5']['split_frac'])} vs {fx(rows['PEVL']['codes']['tuple5']['split_frac'])}, "
                      f"new merges {rows['PEVM']['codes']['tuple5']['new_merged_pairs']} vs {rows['PEVL']['codes']['tuple5']['new_merged_pairs']}.", ""]
    verdict = {}
    for arm in ARMS:
        s42 = [gates.get((g, 42, arm)) for g in GROUPS] if 42 in a.seeds else []
        verdict[arm] = "INCOMPLETE" if not complete or any(x is None for x in s42) else (f"PASS 3 / 3" if all(s42) else f"FAIL ({sum(map(bool, s42))} / 3 pass)")
    L += [f"Seed-42 screen guard: PEVM {verdict['PEVM']}; PEVL {verdict['PEVL']}. Screening material only (not adoption, not a 3-seed result);",
          "no automatic 43 / 44 or combination. No test / refit / terminal change."]
    open(os.path.join(HERE, f"SUMMARY_PEV_s{sx}.md"), "w").write("\n".join(L) + "\n")
    json.dump({g: v for g, v in out.items()} | {"seed42_verdict": verdict}, open(os.path.join(HERE, f"summary_pev_s{sx}.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
