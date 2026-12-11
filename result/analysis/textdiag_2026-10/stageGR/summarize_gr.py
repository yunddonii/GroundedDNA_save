"""GR summary (2026-11-03; directive_global_residual_20261103.txt section 5). CURRENT = the working parent (existing outputs via summarize_rcd.read);
G / GR = the parent + the matched global head on y / on r = y - XW (stageGR/out/<arm>, the same scorers through gr_score.py). Retrieval / U / pair
on DB = opt_train half B (out-of-fit for R and the heads); full DB reference only. Seed-42 gate per dataset and arm (unchanged from GD / DGH):
half-B Δ mAP@R > 0, half-B final-DNA U/N up, pair collision down, own lift rel Δ >= -.05 every axis, ΔS4 >= 0, validity 1.0 / 15, plus the
structural controls. 3 / 3 is the condition for an expansion REVIEW (no automatic 43 / 44). G vs GR is reported separately: a GR pass that G
also shows is a generic-head effect, not a residual effect. Exit 0 = complete, 1 = incomplete.   summarize_gr.py --seeds 42
2026-11-03 completion guard (gr_source_review_20261103.txt): a dataset gets a performance verdict only if every eval control, every training
control gr.py recorded (fixed setting, parent unchanged, R and H fit on half A only, identical init / batches, step-0 and probe identities,
step-1 gradients, every H tensor updated and finite) and every gate input (CURRENT / G / GR mAP_B, U_B/N, pair, S4, own x 4, validity /
length) is present, true and finite; otherwise INCOMPLETE / INVALID. Thresholds unchanged; undefined descriptive fractions print n/a."""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); RA = os.path.join(os.path.dirname(HERE), "stageRA")
sys.path.insert(0, RA)
import summarize_rcd as SR                                    # noqa: E402
RCD_O = SR.O; ARMS = ("G", "GR")
HB = "/home/yschoi/GroundedDNA/result/analysis/textdiag_stageGR_global_residual_20261103/H"
GROUPS = ("coco_T10W15", "nus_base", "flickr25k_base")


def read(g, s, which):
    SR.O = RCD_O if which == "CURRENT" else os.path.join(HERE, "out", which)
    try:
        return SR.read(g, s, which)
    finally:
        SR.O = RCD_O


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def _get(x, *ks):
    for k in ks:
        if not isinstance(x, dict) or k not in x:
            return None
        x = x[k]
    return x


def train_controls(t):
    """The training controls gr.py recorded, as booleans. A missing field is a failed control (INCOMPLETE / INVALID, never a pass)."""
    cfg = _get(t, "config") or {}
    c = {"fixed setting (200 steps, batch 64, lr 1e-4, tau .3, seed 42, not a smoke)": cfg.get("steps") == 200 and cfg.get("bs") == 64
         and cfg.get("lr") == 1e-4 and cfg.get("tau") == 0.3 and cfg.get("seed") == 42 and cfg.get("smoke") == 0,
         "parent state unchanged": _get(t, "parent_state_changed") == [],
         "R fit on half A only (3 views x half-A rows)": _get(t, "R", "fit_rows_are_half_A") is True
         and _get(t, "R", "n_fit_rows") == 3 * (_get(t, "fit_rows_half_A") or -1),
         "H fit rows all in half A": _get(t, "fit_rows_all_in_half_A") is True,
         "identical head init": _get(t, "heads_identical_init") is True, "same batches both arms": _get(t, "same_batches_both_arms") is True,
         "hard similarity == 1 - Hamming / 15": _get(t, "step1", "hard_sim_equals_1_minus_hamming_over_15") is True}
    for arm in ARMS:
        s0, p, s1, hc = (_get(t, k, arm) or {} for k in ("step0", "probe", "step1", "H_changed_from_init"))
        c[f"{arm} step 0 == CURRENT (batch, singleton), valid 1.0 / 15, BIOG identity"] = (
            s0.get("equals_current_biog_batch") is True and s0.get("equals_current_biog_singleton") is True and s0.get("valid_fraction") == 1.0
            and s0.get("length") == 15 and s0.get("biog_reapply_identity") is True)
        c[f"{arm} probe after training: local == parent, valid 1.0 / 15, BIOG identity, singleton == batch"] = (
            p.get("local_equals_parent_final") is True and p.get("valid_fraction") == 1.0 and p.get("length") == 15
            and p.get("biog_reapply_identity") is True and p.get("singleton_equals_batch") is True)
        c[f"{arm} step 1: H grads finite, last-layer grad > 0, no parent grad, local == parent"] = (
            s1.get("grads_finite") is True and s1.get("last_layer_grad_nonzero") is True and s1.get("parent_params_with_grad") == []
            and s1.get("local_equals_parent_final") is True)
        c[f"{arm} every H tensor updated, all finite"] = bool(hc) and all(v is True for v in hc.values()) and _get(t, "H_finite", arm) is True
    return c


def cell(g, s):
    c = read(g, s, "CURRENT"); d = {arm: read(g, s, arm) for arm in ARMS}
    e = jl(os.path.join(HERE, "out", "evalB", f"{g}_s{s}.json")); t = jl(os.path.join(HB, f"{g}_s{s}", "gr_train_final.json"))
    if c is None or e is None or t is None or any(v is None for v in d.values()):
        return {"complete": False, "why": f"missing input: CURRENT {c is not None}, evalB {e is not None}, train {t is not None}, "
                                          + ", ".join(f"{arm} {d[arm] is not None}" for arm in ARMS)}
    hb = lambda lab, *ks: _get(e, lab, "half_B", *ks)
    ctl = e.get("control") or {}; tc = train_controls(t)
    r = {"complete": True, "control": ctl, "control_ok": bool(ctl) and all(v is True for v in ctl.values()), "train": t, "train_controls": tc,
         "train_ok": all(tc.values()), "arms": {}}
    cur = {"mAP_B": _get(e, "CURRENT", "mAP_DB_half_B"), "mAP_all": _get(e, "CURRENT", "mAP_DB_all"), "UB_B": hb("CURRENT", "BIOG", "U_over_N"),
           "pair_B": hb("CURRENT", "BIOG", "pair_collision"), "single_B": hb("CURRENT", "BIOG", "singleton_fraction"),
           "max_B": hb("CURRENT", "BIOG", "largest_bucket"), "UK_parent_B": hb("CURRENT", "K_parent_diagnostic", "U_over_N"),
           "S4": c.get("S4"), "own": c.get("own"), "dec": c.get("dec"), "p1": c.get("p1")}
    r["CURRENT"] = cur
    for arm in ARMS:
        x = d[arm]
        r["arms"][arm] = {"mAP_B": _get(e, arm, "mAP_DB_half_B"), "mAP_all": _get(e, arm, "mAP_DB_all"), "UB_B": hb(arm, "BIOG", "U_over_N"),
                          "pair_B": hb(arm, "BIOG", "pair_collision"), "single_B": hb(arm, "BIOG", "singleton_fraction"), "max_B": hb(arm, "BIOG", "largest_bucket"),
                          "valid": (hb(arm, "BIOG_valid_fraction"), hb(arm, "BIOG_length")), "split": _get(e, "split", "half_B", arm) or {},
                          "S4": x.get("S4"), "own": x.get("own"), "dec": x.get("dec"), "p1": x.get("p1")}
    # every quantity the gate uses must be present and finite (own: 4 axes, CURRENT own > 0 as the denominator)
    four = lambda v: SR.finite(v) and len(v) == 4
    bad = [f"CURRENT {k}" for k in ("mAP_B", "UB_B", "pair_B", "S4") if not SR.finite(cur[k])]
    bad += [] if four(cur["own"]) and all(v > 0 for v in cur["own"]) else ["CURRENT own (4 finite, > 0)"]
    for arm, a in r["arms"].items():
        bad += [f"{arm} {k}" for k in ("mAP_B", "UB_B", "pair_B", "S4") if not SR.finite(a[k])]
        bad += [] if four(a["own"]) else [f"{arm} own (4 finite)"]
        bad += [] if SR.finite(a["valid"][0]) and SR.finite(a["valid"][1]) else [f"{arm} validity / length"]
    r["missing_or_nonfinite"] = bad; r["finite_ok"] = not bad
    r["valid_evidence"] = r["control_ok"] and r["train_ok"] and r["finite_ok"]
    r["G_vs_GR"] = _get(e, "split", "half_B", "G_vs_GR") or {}
    if not r["valid_evidence"]:
        return r                                                       # no performance verdict on invalid / incomplete evidence
    for arm, a in r["arms"].items():
        a["own_rel"] = (np.array(a["own"]) / np.array(cur["own"]) - 1).tolist()
        crit = {"mAP_B up": a["mAP_B"] - cur["mAP_B"] > 0, "U_B up": a["UB_B"] > cur["UB_B"], "pair_B down": a["pair_B"] < cur["pair_B"],
                "own rel >= -.05 every axis": all(v >= -0.05 for v in a["own_rel"]), "S4 not down": a["S4"] - cur["S4"] >= 0,
                "validity 1.0 / 15": a["valid"][0] == 1.0 and a["valid"][1] == 15}
        a["criteria"] = crit; a["gate"] = all(crit.values())
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", nargs="+", type=int, required=True); a = ap.parse_args()
    f3 = lambda v: " / ".join(f"{x:.3f}" for x in v); sx = "_".join(map(str, a.seeds))
    L = [f"# GR — matched global heads on the frozen parent: G (normalised pre-VQ global y) vs GR (residual r = y - XW) (seeds {', '.join(map(str, a.seeds))})", "",
         "Fixed: R = ridge (.001) regression of y on the 4 final local codons' one-hots (256), fit once on opt_train half A (clean + aug0 + aug1), frozen",
         "before any head; G input y = (g - mu_g) / s_A, GR input r = y - XW (no re-normalisation). H 768-128-64 GELU (last layer 0), delta .01, temp 1;",
         "both arms: same init, same batches, independent Adam 1e-4, 200 steps, batch 64, tau .3, full 15-nt NT-Xent with STE on the global 3 nt; last step.",
         "Readings: validation queries -> DB = half B (out-of-fit for R and heads; the parent saw both halves); full DB reference only. Final local",
         "12 nt = the parent's final BIOG (checked). Semantic readings from the existing scorers through gr_score.py. Descriptive; no test.", ""]
    out, gates, complete = {}, {arm: {} for arm in ARMS}, True
    for g in GROUPS:
        L += [f"## {g}", ""]; rows = {s: cell(g, s) for s in a.seeds}; out[g] = rows
        for s, r in rows.items():
            if not r.get("complete"):
                L += [f"seed {s}: INCOMPLETE — {r.get('why')}", ""]; complete = False; continue
            if not r["valid_evidence"]:
                why = ([f"eval control {k}" for k, v in r["control"].items() if v is not True] or ([] if r["control"] else ["eval controls missing"]))
                why += [f"training control: {k}" for k, v in r["train_controls"].items() if not v] + [f"missing / non-finite: {k}" for k in r["missing_or_nonfinite"]]
                L += [f"seed {s}: INCOMPLETE / INVALID EVIDENCE — no performance verdict. Failed: " + "; ".join(why), ""]; complete = False; continue
            C, A = r["CURRENT"], r["arms"]; t = r["train"]
            fr = lambda x: "n/a" if x is None else f"{x:.3f}"
            dl = lambda k, p=4: " | ".join([f"{C[k]:.{p}f}"] + [f"{A[arm][k]:.{p}f} (Δ {A[arm][k] - C[k]:+.{p}f})" for arm in ARMS])
            L += [f"### seed {s}", "", "| reading | CURRENT | G | GR |", "|---|---|---|---|",
                  f"| val mAP@R, DB = half B | {dl('mAP_B')} |", f"| val mAP@R, DB = all opt_train (incl. fit half A; reference) | {dl('mAP_all')} |",
                  f"| final-DNA U/N, half B | {dl('UB_B', 4)} |",
                  f"| final-DNA pair collision, half B | {C['pair_B']:.3e} | " + " | ".join(f"{A[arm]['pair_B']:.3e}" for arm in ARMS) + " |",
                  f"| singleton fraction, half B | {dl('single_B', 4)} |",
                  f"| largest bucket, half B | {C['max_B']} | " + " | ".join(str(A[arm]['max_B']) for arm in ARMS) + " |",
                  f"| validity / length, half B | — | " + " | ".join(f"{A[arm]['valid'][0]:.4f} / {A[arm]['valid'][1]}" for arm in ARMS) + " |",
                  "| rows whose global codon changed, half B | — | " + " | ".join(f"{A[arm]['split']['global_changed_rows']:.3f}" for arm in ARMS) + " |",
                  f"| parent same-5-tuple pairs separated (parent U_K/N {C['UK_parent_B']:.3f}) | — | " + " | ".join(
                      f"{fr(A[arm]['split']['vs_parent_same_tuple']['separated_frac'])} of {A[arm]['split']['vs_parent_same_tuple']['base_pairs']}" for arm in ARMS) + " |",
                  "| CURRENT same-DNA pairs separated / new collision pairs | — | " + " | ".join(
                      f"{fr(A[arm]['split']['vs_current_same_dna']['separated_frac'])} of {A[arm]['split']['vs_current_same_dna']['base_pairs']} / {A[arm]['split']['vs_current_same_dna']['new_pairs']}" for arm in ARMS) + " |",
                  "| aug0-aug1 global prefix agreement, half B (out-of-fit) | " + " | ".join(f"{t['aug0_aug1_agreement']['half_B'][k]['prefix']:.3f}" for k in ("CURRENT",) + ARMS) + " |",
                  "| aug0-aug1 full 15-nt agreement, half B | " + " | ".join(f"{t['aug0_aug1_agreement']['half_B'][k]['full15']:.3f}" for k in ("CURRENT",) + ARMS) + " |",
                  f"| S4 | {C['S4']:.3f} | " + " | ".join(f"{A[arm]['S4']:.3f} (Δ {A[arm]['S4'] - C['S4']:+.3f})" for arm in ARMS) + " |",
                  f"| own lift per axis | {f3(C['own'])} | " + " | ".join(f"{f3(A[arm]['own'])} (rel {' / '.join(f'{x:+.1%}' for x in A[arm]['own_rel'])})" for arm in ARMS) + " |",
                  f"| decoding AP per axis | {f3(C['dec'])} | " + " | ".join(f3(A[arm]['dec']) for arm in ARMS) + " |",
                  (f"| P(share given d = 1) per axis | {f3(C['p1'])} | " + " | ".join(f3(A[arm]['p1']) for arm in ARMS) + " |") if C['p1'] and all(A[arm]['p1'] for arm in ARMS) else "| P(share given d = 1) | n/a | | |", ""]
            for arm in ARMS:
                L.append(f"{arm} criteria: " + "; ".join(f"{k} {'✓' if v else '✗'}" for k, v in A[arm]["criteria"].items()) + f" -> {'PASS' if A[arm]['gate'] else 'FAIL'}")
                gates[arm][(g, s)] = A[arm]["gate"]
            gv = r["G_vs_GR"]; RA_, RB_ = t["R"]["halfA"], t["R"]["halfB_out_of_fit"]
            first = lambda arm: np.mean([x["loss"] for x in t["log"][arm][:20]]); last = lambda arm: np.mean([x["loss"] for x in t["log"][arm][-20:]])
            L += ["", "G vs GR (half B): " + f"GR − G mAP_B {A['GR']['mAP_B'] - A['G']['mAP_B']:+.4f}, U/N {A['GR']['UB_B'] - A['G']['UB_B']:+.4f}, "
                  f"pair {A['GR']['pair_B'] - A['G']['pair_B']:+.2e}; global codon differs on {gv['global_differs_rows']:.3f} of rows; "
                  f"G collision pairs separated by GR {fr(gv['G_collisions_separated_by_GR']['separated_frac'])} of {gv['G_collisions_separated_by_GR']['base_pairs']}, "
                  f"GR collision pairs separated by G {fr(gv['GR_collisions_separated_by_G']['separated_frac'])} of {gv['GR_collisions_separated_by_G']['base_pairs']}.",
                  f"R (technical): s_A {t['R']['s_A']:.4f}; R² half A {RA_['R2_vs_halfA_centre']:.3f}, half B (out-of-fit) {RB_['R2_vs_halfA_centre']:.3f}; "
                  f"|r| / |y| {RA_['norm_r_mean'] / RA_['norm_y_mean']:.3f} (B {RB_['norm_r_mean'] / RB_['norm_y_mean']:.3f}); aug0-aug1 cos y {RB_['aug0_aug1_cos']['y']:.3f}, "
                  f"r {RB_['aug0_aug1_cos']['r']:.3f} (B); local 12 nt equal across aug0 / aug1 on {RB_['aug0_aug1_local12_equal_rows']:.3f} of B rows; unobserved categories {t['R']['unobserved_categories']}.",
                  "Train hard loss mean, first 20 -> last 20 steps: " + "; ".join(f"{arm} {first(arm):.4f} -> {last(arm):.4f}" for arm in ARMS) + ".",
                  f"Validity of the evidence: eval controls {sum(v is True for v in r['control'].values())} / {len(r['control'])}, training controls "
                  f"{sum(map(bool, r['train_controls'].values()))} / {len(r['train_controls'])}, gate inputs present and finite.", ""]
    v = {}
    for arm in ARMS:
        s42 = [gates[arm].get((g, 42)) for g in GROUPS]
        v[arm] = "INCOMPLETE" if not complete or any(x is None for x in s42) else (f"PASS 3 / 3" if all(s42) else f"FAIL ({sum(bool(x) for x in s42)} / 3 pass)")
    L += [f"Seed-42 gate: GR {v['GR']}; G (matched control) {v['G']}. 3 / 3 is the condition for an expansion review, not an adoption; no automatic",
          "seeds 43 / 44. A GR effect that G shares is a generic-head effect. Nothing here touches the official test; the setting was not changed after any result."]
    open(os.path.join(HERE, f"SUMMARY_GR_s{sx}.md"), "w").write("\n".join(L) + "\n")
    slim = {g: {str(s): {k: x for k, x in r.items() if k != "train"} for s, r in rows.items()} for g, rows in out.items()}
    json.dump(slim | {"seed42_verdict": v}, open(os.path.join(HERE, f"summary_gr_s{sx}.json"), "w"), indent=1, default=float)
    print("\n".join(L))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
