"""Addendum RCD summary (2026-11-01): one-step deployment-path recentring (RC-D) vs its own CURRENT, seed-paired 42-44, same global-first DNA, validation.
Guard (eligibility for later review only): each axis own-lift seed-wise relative change mean >= -.05, mean ΔS4 >= 0, Δ unique >= -.05, Δ val mAP@R >= -.008;
retrieval recovery also needs Δ mAP > 0; a collision improvement needs unique up AND pair collision down. Missing / non-finite inputs -> no reading."""
import json, math, os
import numpy as np

RA = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(RA, "rcd", "out"); PB = os.path.join(RA, "postbio")
GROUPS = {"coco_base": ("coco", "mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44", "e044", "C_other_object"),
          "coco_T10W15": ("coco", "mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44", "e044", "C_other_object"),
          "nus_base": ("nus", "nuswide_setting1_td1_nus_V6fK64apG0PS_N9", "e009", "C_condition"),
          "flickr25k_base": ("flickr25k", "flickr25k_setting1_td1_flickr_V6fK64apG0PS_N9", "e009", "C_condition")}
jl = lambda p: json.load(open(p)) if os.path.exists(p) else None


def _g(x, *ks):
    """Nested get; None when any key is missing."""
    for k in ks:
        if not isinstance(x, dict) or k not in x:
            return None
        x = x[k]
    return x


def read(g, s, variant):
    ds, pre, e, f2 = GROUPS[g]; AX = ["C_primary_object", f2, "C_action", "C_scene_type"]; name = f"{pre}_s{s}__{e}"; n = f"{g}_s{s}"
    if variant == "CURRENT":
        mi = jl(os.path.join(PB, "mideval", f"{ds}_base_s{s}_BIOG.json")) if g.endswith("base") else jl(os.path.join(PB, "mideval_lam", name + "_BIOG.json"))
        de = jl(os.path.join(PB, "decoding_BIOG", ds, name + ".json"))
        nr, gs = ((jl(os.path.join(PB, "near", name + ".json")), jl(os.path.join(PB, "near", "gstrat", name + ".json"))) if g.endswith("base") else
                  (jl(os.path.join(O, "curnear", n + ".json")), jl(os.path.join(O, "curnear", "gstrat", n + ".json"))))
    else:
        mi, de, nr = (jl(os.path.join(O, k, n + ".json")) for k in ("mideval", "decoding", "near"))
        gs = jl(os.path.join(O, "near", "gstrat", n + ".json"))
    co = jl(os.path.join(RA, "collision", n + ".json")) if variant == "CURRENT" else jl(os.path.join(O, "collision", n + ".json"))
    if not all((mi, de, gs, co)):
        return None                                                    # a core input is missing
    lx = _g(gs, "codon", "lexical") or {}; c = _g(de, "codon") or {}
    d = lambda a, k, key: _g(nr, "per_axis", a, "all_pairs", "by_distance", k, key)
    return {"mAP": mi.get("eval_mAP_at_R"), "unique": mi.get("eval_unique_code_ratio"), "pair": _g(co, "BIOG", "pair_collision"),
            "UK": _g(co, "K", "U_over_N"), "UR": _g(co, "RAW", "U_over_N"), "UB": _g(co, "BIOG", "U_over_N"),
            "valid": co.get("BIOG_valid_fraction"), "L": co.get("BIOG_length"),
            "S4": _g(lx, "S", "value"), "own": [_g(lx, "per_axis", a, "lift_own") for a in AX], "dec": c.get("own_slot"),
            "shuf": [_g(c, "D_shuffled")[m][m] for m in range(4)] if _g(c, "D_shuffled") else None,
            "cov": min(min(x) for x in c["coverage"]) if c.get("coverage") else None,
            "p0": [d(a, "0", "p_share_given_d") for a in AX] if nr else None, "p1": [d(a, "1", "p_share_given_d") for a in AX] if nr else None,
            "l1": [d(a, "1", "lift") for a in AX] if nr else None, "base": [_g(nr, "per_axis", a, "all_pairs", "p_share") for a in AX] if nr else None}


def finite(v):
    """True iff v (scalar or list) is present and every entry is a finite number."""
    if v is None:
        return False
    vs = v if isinstance(v, (list, tuple, np.ndarray)) else [v]
    try:
        return len(vs) > 0 and all(x is not None and math.isfinite(float(x)) for x in vs)
    except (TypeError, ValueError):
        return False


CORE = ("mAP", "unique", "pair", "S4", "own", "dec")
OPTIONAL = ("UK", "UR", "UB", "shuf", "cov", "p0", "p1", "l1", "base")


def main(out_dir=RA):
    f = lambda v, p=3: " / ".join(f"{x:.{p}f}" for x in v)
    L = ["# Addendum RCD — one-step deployment-path recentring (RC-D) vs its own CURRENT (global-first DNA, validation, seed-paired 42-44)", "",
         "Axes: primary / slot 2 / action / scene. Decoding = codon-only AP (dictionary fitted on each variant's own opt_train BIOG codes); shuffled =",
         "decoder's shuffled-codon control; P(share | d) = element-sharing probability at codon base distance d (all pairs); base = P(share).",
         "INCOMPLETE = a required value is missing or non-finite in at least one seed (never filled with 0). Validity is computed on the DB rows.", ""]
    out = {}
    for g in GROUPS:
        C = [read(g, s, "CURRENT") for s in (42, 43, 44)]; R = [read(g, s, "RCD") for s in (42, 43, 44)]
        core_ok = all(x is not None and all(finite(x[k]) for k in CORE) for x in C + R)
        own_ok = core_ok and all(all(v > 0 for v in c["own"]) for c in C)
        rel = [np.array(r["own"]) / np.array(c["own"]) - 1 for c, r in zip(C, R)] if own_ok else None
        own_ok = own_ok and finite(np.ravel(rel).tolist())
        if not (core_ok and own_ok):
            L += [f"## {g}", "", "INCOMPLETE — a core input (mAP, unique, pair collision, S4, own lift, decoding) is missing or non-finite, or a CURRENT own lift is <= 0: no reading", ""]
            out[g] = {"complete": False}; continue
        m = lambda X, k: np.mean([x[k] for x in X], 0)
        mo = lambda X, k: np.mean([x[k] for x in X], 0) if all(finite(x[k]) for x in X) else None
        show = lambda X, k, p=3: "INCOMPLETE" if mo(X, k) is None else (f(np.atleast_1d(mo(X, k)), p))
        rel_own = np.mean(rel, 0)
        dmap = [r["mAP"] - c["mAP"] for c, r in zip(C, R)]; dS4 = m(R, "S4") - m(C, "S4"); du = m(R, "unique") - m(C, "unique"); dp = m(R, "pair") - m(C, "pair")
        guard = bool(all(rel_own >= -.05) and dS4 >= 0 and du >= -.05 and np.mean(dmap) >= -.008)
        rv = "INCOMPLETE" if not all(finite(r["valid"]) and finite(r["L"]) for r in R) else f"{m(R, 'valid'):.4f} / {int(R[0]['L'])}"
        semantic_complete = all(mo(X, k) is not None for X in (C, R) for k in OPTIONAL) and rv != "INCOMPLETE"
        L += [f"## {g}", "",
              "| reading | CURRENT | RC-D | Δ |", "|---|---|---|---|",
              f"| val mAP@R (per seed Δ) | {m(C,'mAP'):.4f} | {m(R,'mAP'):.4f} | {np.mean(dmap):+.4f} ({' / '.join(f'{x:+.4f}' for x in dmap)}) |",
              f"| validity fraction / length (DB rows) | not recorded for the earlier CURRENT outputs | {rv} | |",
              f"| unique U/N (val DB) | {m(C,'unique'):.3f} | {m(R,'unique'):.3f} | {du:+.3f} |",
              f"| pair collision (BIOG) | {m(C,'pair'):.2e} | {m(R,'pair'):.2e} | {dp:+.2e} |",
              f"| U_K / U_R / U_B (÷N) | " + (" / ".join(f"{mo(C, k):.3f}" for k in ("UK", "UR", "UB")) if all(mo(C, k) is not None for k in ("UK", "UR", "UB")) else "INCOMPLETE")
              + " | " + (" / ".join(f"{mo(R, k):.3f}" for k in ("UK", "UR", "UB")) if all(mo(R, k) is not None for k in ("UK", "UR", "UB")) else "INCOMPLETE") + " | |",
              f"| S4 | {m(C,'S4'):.3f} | {m(R,'S4'):.3f} | {dS4:+.3f} |",
              f"| own lift per axis | {f(m(C,'own'),2)} | {f(m(R,'own'),2)} | rel {' / '.join(f'{100*x:+.1f}%' for x in rel_own)} |",
              f"| decoding AP per axis | {f(m(C,'dec'))} | {f(m(R,'dec'))} | {f(m(R,'dec') - m(C,'dec'))} (mean {np.mean(m(R,'dec') - m(C,'dec')):+.3f}) |",
              f"| shuffled-codon control per axis | {show(C,'shuf')} | {show(R,'shuf')} | |",
              f"| decoding coverage (min) | {show(C,'cov')} | {show(R,'cov')} | |",
              f"| P(share | d = 0) per axis | {show(C,'p0')} | {show(R,'p0')} | |",
              f"| P(share | d = 1) per axis | {show(C,'p1')} | {show(R,'p1')} | |",
              f"| lift at d = 1 per axis | {show(C,'l1',2)} | {show(R,'l1',2)} | |",
              f"| base rate P(share) per axis | {show(C,'base')} | {show(R,'base')} | |", "",
              f"Guard (eligibility only): own-lift rel >= -5 % on every axis {'✓' if all(rel_own >= -.05) else '✗'}; ΔS4 >= 0 {'✓' if dS4 >= 0 else '✗'}; "
              f"Δ unique >= -.05 {'✓' if du >= -.05 else '✗'}; Δ mAP >= -.008 {'✓' if np.mean(dmap) >= -.008 else '✗'} -> {'ELIGIBLE for later review' if guard else 'not eligible'}; "
              f"retrieval recovery (Δ mAP > 0): {'yes' if np.mean(dmap) > 0 else 'no'}; collision improvement (unique up and pair down): {'yes' if du > 0 and dp < 0 else 'no'}; "
              f"semantic readings complete (near / shuffled / coverage / validity): {'yes' if semantic_complete else 'NO — the meaning check is not complete'}", ""]
        out[g] = {"complete": True, "semantic_complete": semantic_complete, "d_mAP": dmap, "d_S4": float(dS4), "d_unique": float(du), "d_pair": float(dp),
                  "rel_own": rel_own.tolist(), "guard": guard, "d_dec": (m(R, "dec") - m(C, "dec")).tolist()}
    L += ["Not a final adoption; decoding / near / composition failures are not waived by the guard. No training, grid, test access or HQT restart."]
    json.dump(out, open(os.path.join(out_dir, "summary_rcd.json"), "w"), indent=1, default=float)
    open(os.path.join(out_dir, "SUMMARY_RCD.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
