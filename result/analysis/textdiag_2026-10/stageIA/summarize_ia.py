"""IA summary (2026-11-03; directive_independent_attention_20261103.txt section 5). CURRENT = the working parent (existing outputs via
summarize_rcd.read); IA = the same command with the independent attention reader (stageIA/out, the same scorers through ia_entry.py --ia 1).
Same validation queries -> full opt_train DB, final global-first BIOG 15 nt. Screen guard (selection_policy.txt final-BIOG guard, unchanged):
each-axis own-lift relative delta >= -.05, S4 delta >= 0, U/N delta >= -.05, mAP delta >= -.008, validity 1.0 / 15. A collision-improvement
claim additionally needs U/N up AND pair collision down (reported separately). Every gate input must be present and finite, the CURRENT own
lift > 0, and every IA scorer log must show reader calls > 0; otherwise INCOMPLETE. Seed 42 is screening material only (not adoption, not a
3-seed result); the IA effect is that of the whole structure (dense keys + one image-only reader + the OT / plan losses it no longer needs),
not the causal effect of removing OT. Exit 0 = complete, 1 = incomplete.   summarize_ia.py --seeds 42
2026-11-03 completion fix (decision_ia_tau_launch_20261103): validity / length must be present AND finite; the CURRENT and IA view
diagnostics must exist for the dataset with the same-input repeat identical (otherwise INCOMPLETE / INVALID, never a performance FAIL);
U/N up + pair down is reported as "collision metrics improved", and a useful collision-improvement claim is yes only when the retrieval /
semantic guard also passes. Thresholds unchanged."""
import argparse, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RA = os.path.join(os.path.dirname(HERE), "stageRA")
sys.path.insert(0, RA)
import summarize_rcd as SR                                    # noqa: E402
RCD_O = SR.O
GROUPS = ("coco_T10W15", "nus_base", "flickr25k_base"); AXN = ("primary", "slot 2", "action", "scene")
DS = {"coco_T10W15": "coco", "nus_base": "nus", "flickr25k_base": "flickr25k"}


def read(g, s, which):
    SR.O = RCD_O if which == "CURRENT" else os.path.join(HERE, "out")
    try:
        return SR.read(g, s, which)
    finally:
        SR.O = RCD_O


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def coll(g, s, which):
    p = os.path.join(RA, "collision", f"{g}_s{s}.json") if which == "CURRENT" else os.path.join(HERE, "out", "collision", f"{g}_s{s}.json")
    c = jl(p)
    return (c or {}).get("BIOG") or {}


def reader_ok(g, s):
    logs = [os.path.join(HERE, "out", k, f"{g}_s{s}.log") for k in ("mideval", "decoding", "near", "collision")]
    return all(os.path.exists(f) and re.search(r"^\[ia\] ia=1; reader calls [1-9]", open(f).read(), re.M) for f in logs)


def cell(g, s):
    c, d = read(g, s, "CURRENT"), read(g, s, "IA")
    if c is None or d is None:
        return {"complete": False, "why": f"missing input: CURRENT {c is not None}, IA {d is not None}"}
    r = {"complete": True, "c": c, "d": d, "cc": coll(g, s, "CURRENT"), "dc": coll(g, s, "IA"), "reader_ok": reader_ok(g, s)}
    need = ("mAP", "UB", "pair", "S4", "own")
    bad = [f"{w} {k}" for w, x in (("CURRENT", c), ("IA", d)) for k in need if not SR.finite(x.get(k))]
    bad += [] if SR.finite(c.get("own")) and len(c["own"]) == 4 and all(v > 0 for v in c["own"]) else ["CURRENT own (4, > 0)"]
    bad += [] if SR.finite(d.get("own")) and len(d["own"]) == 4 else ["IA own (4)"]
    bad += [] if SR.finite(d.get("valid")) and SR.finite(d.get("L")) else ["IA validity / length (present and finite)"]
    bad += [] if r["reader_ok"] else ["an IA scorer log without reader calls"]
    for w in ("CURRENT", "IA"):                                         # requested view diagnostic: present, same-input repeat identical
        v = vd(w, g, s)
        bad += [f"{w} view diagnostic missing"] if v is None else ([] if v["repeat_identical"] else [f"{w} view diagnostic same-input repeat not identical"])
    r["missing"] = bad
    if bad:
        r["gate"] = None; return r                                      # INCOMPLETE / INVALID evidence, never a performance FAIL
    own_rel = (np.array(d["own"]) / np.array(c["own"]) - 1).tolist()
    crit = {"mAP delta >= -.008": d["mAP"] - c["mAP"] >= -0.008, "U/N delta >= -.05": d["UB"] - c["UB"] >= -0.05, "S4 delta >= 0": d["S4"] - c["S4"] >= 0,
            "own lift rel >= -.05 every axis": all(x >= -0.05 for x in own_rel), "validity 1.0 / 15": d.get("valid") == 1.0 and d.get("L") == 15}
    imp = bool(d["UB"] > c["UB"] and d["pair"] < c["pair"])
    r.update(own_rel=own_rel, criteria=crit, gate=all(crit.values()), collision_metrics_improved=imp, useful_collision_improvement_claim=imp and all(crit.values()))
    return r


def vd(which, g, s):
    p = jl(os.path.join(HERE, "out", "viewdiag", f"{which}_{DS[g]}_s{s}.json"))
    if p is None:
        return None
    q = p["pairs"]["aug0_vs_aug1"]
    return {"tuple5": q["tuple5_codeword_agree"], "local12_biog": q["biog_local12_agree"], "biog15": q["biog15_agree"],
            "slot_cw": [x["codeword_agree"] for x in q["per_slot"]], "slot_biog": [x["biog_codon_agree"] for x in q["per_slot"]],
            "repeat_identical": all(p["repeat_same_input"][k] for k in ("codeword_equal", "raw_equal", "biog_equal"))}


BUNDLE = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageIA_independent_attention_20261103"
TAGS = {"coco_T10W15": "td1_coco_V6c1fK64apG0PSLT10IA_N44", "nus_base": "td1_nus_V6fK64apG0PSIA_N9", "flickr25k_base": "td1_flickr_V6fK64apG0PSIA_N9"}


def attn(g, s):
    """The trainer cell's own '[ia] ... stats' line (run_queue_main.sh writes the cell output to <bundle>/<tag>.log)."""
    p = os.path.join(BUNDLE, f"{TAGS[g]}_s{s}.log")
    m = re.findall(r"^\[ia\] ia=1; reader calls \d+; stats (\{.*\})$", open(p).read(), re.M) if os.path.exists(p) else []
    return json.loads(m[-1]) if m else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="+", type=int, required=True); a = ap.parse_args()
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); pc = lambda v: " / ".join(f"{x:+.1%}" for x in v); sx = "_".join(map(str, a.seeds))
    L = [f"# IA — independent attention reader (dense CLIP keys, image-only 512-d query, adapter values) vs the working parent (seeds {', '.join(map(str, a.seeds))})", "",
         "Same command as the parent with: entry ia_entry.py --ia 1; --routing_space clip_dense; --lambda_plan_distill 0; --lambda_wasserstein 0; no top-p",
         "mask flags. From scratch, same seed / epochs / data order. Readings: validation queries -> full opt_train DB, final global-first BIOG 15 nt,",
         "existing scorers (IA through ia_entry.py --ia 1). Guard = selection_policy final-BIOG screen guard. Descriptive; seed 42 = screening only; no test.", ""]
    out, gates, complete = {}, {}, True
    for g in GROUPS:
        L += [f"## {g}", ""]; rows = {s: cell(g, s) for s in a.seeds}; out[g] = rows
        for s, r in rows.items():
            if not r.get("complete") or r.get("gate") is None:
                L += [f"seed {s}: INCOMPLETE — {r.get('why') or '; '.join(r.get('missing', []))}", ""]; complete = False; continue
            c, d, cc, dc = r["c"], r["d"], r["cc"], r["dc"]
            fx = lambda v, p: "n/a" if v is None else f"{v:.{p}f}"
            L += [f"### seed {s}", "", "| reading | CURRENT -> IA |", "|---|---|",
                  f"| val mAP@R (full DB, BIOG) | {c['mAP']:.4f} -> {d['mAP']:.4f} (Δ {d['mAP'] - c['mAP']:+.4f}) |",
                  f"| U/N (BIOG) | {c['UB']:.4f} -> {d['UB']:.4f} (Δ {d['UB'] - c['UB']:+.4f}) |",
                  f"| pair collision (BIOG) | {c['pair']:.3e} -> {d['pair']:.3e} |",
                  f"| singleton fraction / largest bucket | {fx(cc.get('singleton_fraction'), 3)} / {cc.get('largest_bucket')} -> {fx(dc.get('singleton_fraction'), 3)} / {dc.get('largest_bucket')} |",
                  f"| S4 | {c['S4']:.4f} -> {d['S4']:.4f} (Δ {d['S4'] - c['S4']:+.4f}) |",
                  f"| own lift per axis | {f3(c['own'])} -> {f3(d['own'])} (rel {pc(r['own_rel'])}) |",
                  (f"| codon-only decoding AP per axis | {f3(c['dec'])} -> {f3(d['dec'])} |" if SR.finite(c.get('dec')) and SR.finite(d.get('dec')) else "| decoding AP | n/a |"),
                  (f"| near: absolute P(element shared given codon distance d = 1) per axis | {f3(c['p1'])} -> {f3(d['p1'])} |" if SR.finite(c.get('p1')) and SR.finite(d.get('p1')) else "| near P(share given d = 1) | n/a |"),
                  (f"| near: lift at d = 1 per axis | {f3(c['l1'])} -> {f3(d['l1'])} |" if SR.finite(c.get('l1')) and SR.finite(d.get('l1')) else "| near lift at d = 1 | n/a |"),
                  (f"| element base rate P(share) per axis (caption property, model-independent) | {f3(c['base'])} / {f3(d['base'])} |" if SR.finite(c.get('base')) and SR.finite(d.get('base')) else "| element base rate | n/a |"),
                  f"| validity / length (IA) | {d.get('valid')} / {d.get('L')} |"]
            vc, vi = vd("CURRENT", g, s), vd("IA", g, s)
            if vc and vi:
                L.append(f"| aug0-aug1 agreement: 5-tuple / local-12 BIOG / BIOG 15 (256 fixed half-A rows) | {vc['tuple5']:.3f} / {vc['local12_biog']:.3f} / {vc['biog15']:.3f} -> "
                         f"{vi['tuple5']:.3f} / {vi['local12_biog']:.3f} / {vi['biog15']:.3f} |")
            at = attn(g, s)
            if at:
                L.append(f"| IA attention over the run (all reader calls): effective patches / max weight / entropy | {at['mean_effective_patches']:.1f} / {at['mean_max_weight']:.4f} / {at['mean_entropy_nats']:.3f} (uniform {at['uniform_entropy_196']:.3f}) |")
            L += ["", "guard: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in r["criteria"].items()) + f" -> {'PASS' if r['gate'] else 'FAIL'}; "
                  f"collision metrics improved (U/N up and pair down): {'yes' if r['collision_metrics_improved'] else 'no'}; "
                  f"useful collision-improvement claim (also needs the guard): {'yes' if r['useful_collision_improvement_claim'] else 'no'}", ""]
            gates[(g, s)] = r["gate"]
    s42 = [gates.get((g, 42)) for g in GROUPS] if 42 in a.seeds else []
    verdict = "INCOMPLETE" if not complete or any(x is None for x in s42) else (f"PASS {sum(map(bool, s42))} / 3" if all(s42) else f"FAIL ({sum(map(bool, s42))} / 3 pass)")
    L += [f"Seed-42 screen guard: {verdict}. Screening material only (not adoption, not a 3-seed result). The IA effect is the whole structure's,",
          "not the causal effect of removing OT; a matched UOT control on the same Q / K / V would be a separate review. No test / refit / terminal change."]
    open(os.path.join(HERE, f"SUMMARY_IA_s{sx}.md"), "w").write("\n".join(L) + "\n")
    json.dump({g: {str(s): r for s, r in v.items()} for g, v in out.items()} | {"seed42_verdict": verdict},
              open(os.path.join(HERE, f"summary_ia_s{sx}.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
