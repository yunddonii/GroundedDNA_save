"""TF results (PREREGISTRATION_TF.md sections 3 / 4). No model, no scoring: reads the outputs of run_tf_sr.sh (v2.2 score JSONs, their
contract checks, pair recounts, verify records, D-a) and the layer-1 table TABLE_TF.json, applies the pre-registered rule R1-R5 per
dataset / neighbour / endpoint, the pre-fixed choice, the sensitivity variants, and writes the response curve TW -> S -> BU0 -> D.
Rule (fixed 12-11 before any TF result; same wording as the verified 12-11 rule, AMEND1):
  R1 own - other > 0 in 3/3 seeds for every own axis under c   (own-slot B-layer AP minus the mean of the other three local slots)
  R2 no own axis with own-slot AP marked ▼ (paired query bootstrap vs BU0) in >= 2/3 seeds
  R3 no own axis where, in >= 2/3 seeds, exact own-slot precision falls AND U1 rises in the same seed
  R4 layer-1 retrieval guard "no harm" (D1-D4)
  R5 some own axis with ▲ in >= 2/3 seeds, or with precision up AND U1 down in >= 2/3 seeds
  c admissible iff R1-R5 at P AND at L; any NOT ESTABLISHED input -> not admissible.
Choice: none -> proposed window retained; one -> round-1 winner; both -> larger worst-own-axis mean Δ own-slot AP at P (tie within 1e-4 ->
the same at L -> the sparser).
v2 (2026-12-11, before any TF result; PREREGISTRATION_TF_AMEND1.md; supervision TF_design_selection_review_20261211):
  - the v1 "P only" sensitivity is relabelled "P admission, P/L tie-break": admissibility from P alone, ties broken exactly as in the
    main choice (P, then L within 1e-4, then the sparser); computation unchanged from v1 (parent decision TF_package_supervision_20261211);
  - each neighbour gets a status: admissible / not admissible (complete inputs, rule failed) / NOT ESTABLISHED (missing inputs), and
    "retained" says which; "retained" never means a local optimum, absence of harm, or worse neighbours;
  - the report shows next to each recommendation the per-axis support context (valid queries, chance, coverage, judged-exclusion rate,
    queries without a judged gallery) and the A-layer (whole 15-nt DNA) AP trade-offs, and the response curve includes E1.
  rule(), admissible() and the main choice are unchanged (v1 kept as v1_preserved/tf_results_v1_67080323.py).
Usage: tf_results.py --table TABLE_TF.json --out_json OUT.json --out_md OUT.md   (refuses existing outputs)"""
import argparse
import hashlib
import json
import os
import sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
B = os.path.join(TD, "stageTF", "sr")
O = os.path.join(B, "out")
SEEDS = (42, 43, 44)
DS = ("coco", "nus", "flickr")
EP = {"coco": {"P": 44, "L": 59}, "nus": {"P": 9, "L": 59}, "flickr": {"P": 9, "L": 59}}
OWN = {"coco": {"O": 1, "A": 3, "L": 4}, "nus": {"object": 1, "scene": 4}, "flickr": {"object": 1, "condition": 2, "scene": 4}}
LOCAL = (1, 2, 3, 4)
NBS = ("BU0TFS", "BU0TFD")
SPARSER = "BU0TFS"
TIE = 1e-4
VARIANTS = {"drop R3": ("R1", "R2", "R4", "R5"), "drop R5": ("R1", "R2", "R3", "R4"), "drop R3 and R5": ("R1", "R2", "R4")}
TWR = os.path.join(TD, "stageTW/sr/TW_SR_RESULTS_20261210.json")
Q2 = os.path.join(TD, "stageTW/analysis_20261210/out_q2/q2_flickr_rescore.json")
TABTW = os.path.join(TD, "stageTW/out/table/TABLE_TW.json")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def jl(p):
    return json.load(open(p))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def sym(b):
    if b is None or b.get("lo") is None or b.get("hi") is None:
        return None
    return "▲" if b["lo"] > 0 else ("▼" if b["hi"] < 0 else "○")


def own_other(m, ax, own):
    o = m["B"][f"slot{own}/{ax}"]
    others = [m["B"][f"slot{k}/{ax}"] for k in LOCAL if k != own]
    if o["ap"] is None or any(x["ap"] is None for x in others):
        return None
    return o["ap"] - sum(x["ap"] for x in others) / len(others)


# ---------------------------------------------------------------- rule (generic: also replayed on the stored stage-TW evidence)
def rule(E, nb):
    """E = {"axes": {axis: {own_minus_other_<nb>: [3], own_ap_marks_<nb>: [3], precision_BU0 / _<nb>: [3], U1_BU0 / _<nb>: [3]}},
    "retrieval_guard": {nb: {"status": str}}, "not_established": [reasons]}. Returns the R1-R5 record."""
    ne = list(E.get("not_established") or [])
    r1, r2, r3, r5, fails = True, True, True, False, []
    for axis, a in E["axes"].items():
        oo_l, mk = a[f"own_minus_other_{nb}"], a[f"own_ap_marks_{nb}"]
        pb, pt, ub, ut = a["precision_BU0"], a[f"precision_{nb}"], a["U1_BU0"], a[f"U1_{nb}"]
        if any(x is None for x in oo_l + mk + pb + pt + ub + ut) or not (len(oo_l) == len(mk) == len(pb) == len(pt) == len(ub) == len(ut) == 3):
            ne.append(f"{axis}: missing value")
            continue
        oo = sum(1 for x in oo_l if x > 0)
        down, up = mk.count("▼"), mk.count("▲")
        worse = sum(1 for b_, t_, u_, v_ in zip(pb, pt, ub, ut) if t_ < b_ and v_ > u_)
        better = sum(1 for b_, t_, u_, v_ in zip(pb, pt, ub, ut) if t_ > b_ and v_ < u_)
        if oo < 3:
            r1 = False; fails.append(f"{axis}: own−other>0 {oo}/3")
        if down >= 2:
            r2 = False; fails.append(f"{axis}: own AP ▼ {down}/3")
        if worse >= 2:
            r3 = False; fails.append(f"{axis}: prec↓&U1↑ {worse}/3")
        if up >= 2 or better >= 2:
            r5 = True
    st = (E["retrieval_guard"].get(nb) or {}).get("status")
    if st not in ("no harm", "harm"):
        ne.append(f"retrieval guard {st!r}")
    r4 = st == "no harm"
    ok = r1 and r2 and r3 and r4 and r5 and not ne
    return {"R1": r1, "R2": r2, "R3": r3, "R4": r4, "R5": r5, "not_established": ne, "pass": ok, "failing": fails}


def admissible(rec_by_end, keep=("R1", "R2", "R3", "R4", "R5"), ends=("P", "L")):
    return all(all(rec_by_end[e][k] for k in keep) and not rec_by_end[e]["not_established"] for e in ends)


def worst_axis_delta(E, nb):
    """min over own axes of the mean over seeds of (own AP under nb - own AP under BU0)."""
    vals = []
    for a in E["axes"].values():
        d = [t - b for b, t in zip(a["own_ap_BU0"], a[f"own_ap_{nb}"]) if b is not None and t is not None]
        if len(d) != 3:
            return None
        vals.append(sum(d) / 3)
    return min(vals) if vals else None


def status(rec_by_end, keep=("R1", "R2", "R3", "R4", "R5"), ends=("P", "L")):
    """admissible / NOT ESTABLISHED (some input missing at an endpoint used) / not admissible (inputs complete, rule failed)."""
    if admissible(rec_by_end, keep, ends):
        return "admissible"
    if any(rec_by_end[e]["not_established"] for e in ends):
        return "NOT ESTABLISHED"
    return "not admissible"


def choose(adm, ev_by_end, st=None):
    """adm = {nb: bool}; ev_by_end = {"P": E, "L": E}; st = {nb: status} for the reason text (v2). Returns (choice, reason)."""
    ok = [nb for nb in NBS if adm.get(nb)]
    if not ok:
        detail = ", ".join(f"{nb}: {st[nb]}" for nb in NBS) if st else ""
        return "retained", ("no neighbour satisfied the fixed acceptance rule on this round" + (f" ({detail})" if detail else ""))
    if len(ok) == 1:
        return ok[0], "only admissible neighbour"
    for end in ("P", "L"):
        w = {nb: worst_axis_delta(ev_by_end[end], nb) for nb in ok}
        if any(v is None for v in w.values()):
            return "retained", f"tie-break input missing at {end}"
        a, b = w[NBS[0]], w[NBS[1]]
        if abs(a - b) > TIE:
            return (NBS[0] if a > b else NBS[1]), f"larger worst-own-axis mean Δ own AP at {end} ({a:+.5f} vs {b:+.5f})"
    return SPARSER, "tie at P and L within 1e-4 -> sparser (a declared sparsity preference, not semantic evidence)"


# ---------------------------------------------------------------- evidence from the TF outputs
def score_p(ds, ep, s):
    return os.path.join(O, "score", ds, f"e{ep:03d}", f"{ds}_TF_vs_BU0_s{s}.json")


def evidence(table):
    ev, problems = {}, []
    for ds in DS:
        ev[ds] = {}
        for end, ep in EP[ds].items():
            E = {"axes": {}, "retrieval_guard": {}, "not_established": [], "allocation": {}, "legacy_biog": {}}
            for nb in NBS:
                cs = [c for c in table["results"][nb][end]["cells"] if c["dataset"] == ds and c["epoch"] == ep]
                if len(cs) != 1:
                    E["not_established"].append(f"{nb}: layer-1 cell missing"); E["retrieval_guard"][nb] = {"status": None}
                    continue
                c = cs[0]
                E["retrieval_guard"][nb] = {"status": c["status"], "rules": c["rules"], "mean_delta_vs_bu0": {k: c["mean_delta_vs_bu0"].get(k) for k in
                                            ("eval_mAP_at_R", "eval_unique_code_ratio", "eval_dead_code_ratio_mean")}}
                for who, arm in (("arm", nb), ("bu0", "BU0")):
                    E["allocation"][arm] = {k: [c["per_seed"][str(s)][who].get(k) for s in SEEDS]
                                            for k in ("val_routing_mean_effective_k", "val_routing_fraction_top1")}
            sc, pr = {}, {}
            for s in SEEDS:
                p = score_p(ds, ep, s)
                cc = os.path.join(O, "verify", ds, f"e{ep:03d}", f"score_s{s}_contract.json")
                pp = os.path.join(O, "pairs", ds, f"e{ep:03d}", f"{ds}_pairs_s{s}.json")
                try:
                    if not jl(cc)["pass"]:
                        raise ValueError("contract check not passed")
                    sc[s], pr[s] = jl(p), jl(pp)
                    if not pr[s]["pass"] or pr[s]["score"]["sha256"] != sha(p):
                        raise ValueError("pair recount not passed / not this score file")
                except (OSError, ValueError, KeyError) as ex:
                    E["not_established"].append(f"s{s}: {type(ex).__name__}: {ex}")
                    problems.append(f"{ds} {end} s{s}: {ex}")
            for arm in ("BU0",) + NBS:
                lg = []
                for s in SEEDS:
                    try:
                        lg.append(jl(os.path.join(O, "codes", ds, f"e{ep:03d}", f"{arm}_{ds}_s{s}.json"))["legacy_mAP_at_R"])
                    except (OSError, KeyError):
                        lg.append(None)
                E["legacy_biog"][arm] = lg
            for axis, own in OWN[ds].items():
                a = {"own_slot": own}
                for arm in ("BU0",) + NBS:
                    for q in ("own_ap", "own_minus_other", "precision", "E1", "U1", "A_ap", "lift"):
                        a[f"{q}_{arm}"] = []
                for nb in NBS:
                    a[f"own_ap_marks_{nb}"], a[f"A_ap_marks_{nb}"] = [], []
                for s in SEEDS:
                    if s not in sc:
                        for k in list(a):
                            if isinstance(a[k], list):
                                a[k].append(None)
                        continue
                    k = f"slot{own}/{axis}"
                    for arm in ("BU0",) + NBS:
                        m = sc[s]["models"][f"{arm}_s{s}"]
                        a[f"own_ap_{arm}"].append(m["B"][k]["ap"])
                        a[f"own_minus_other_{arm}"].append(own_other(m, axis, own))
                        a[f"A_ap_{arm}"].append(m["A"][axis]["ap"])
                        a[f"lift_{arm}"].append(m["pairs"][k]["lift"])
                        pc = pr[s]["pairs"][f"{arm}_s{s}"][axis]
                        a[f"precision_{arm}"].append(pc["precision"]); a[f"E1_{arm}"].append(pc["E1"]); a[f"U1_{arm}"].append(pc["U1"])
                        a["chance"], a["n_query"] = m["B"][k]["ap_chance"], m["B"][k]["ap_n"]
                        # v2: label-side support context (identical for every arm / seed of one dataset and endpoint; checked)
                        sup = {**{q: m["coverage"][axis][q] for q in ("coverage", "judged_exclusion_rate_mean", "queries_without_judged_gallery")},
                               "valid_queries": m["B"][k]["ap_n"], "chance_ap": m["B"][k]["ap_chance"],
                               "A_valid_queries": m["A"][axis]["ap_n"], "A_chance_ap": m["A"][axis]["ap_chance"],
                               "share_pairs": (pc.get("counts") or {}).get("sh"), "unrelated_judged_pairs": (pc.get("counts") or {}).get("un")}
                        if "support" not in a:
                            a["support"], a["support_consistent"] = sup, True
                        elif sup != a["support"]:
                            a["support_consistent"] = False
                    bt = sc[s][f"bootstrap_vs_BU0_s{s}"]
                    for nb in NBS:
                        a[f"own_ap_marks_{nb}"].append(sym(bt[f"{nb}_s{s}"].get(f"B/{k}/ap")))
                        a[f"A_ap_marks_{nb}"].append(sym(bt[f"{nb}_s{s}"].get(f"A/{axis}/ap")))
                E["axes"][axis] = a
            ev[ds][end] = E
    return ev, problems


def bu0_cross_check(ev):
    """Report only: BU0 code = the stage-TW BU0 code (bridge), so its own-slot AP and pair statistics must equal the stored stage-TW
    (COCO / NUS) and Q2 (Flickr, v2.2 grouping) values."""
    twr, q2 = jl(TWR), jl(Q2)
    n, mism = 0, []
    for ds in DS:
        for end, ep in EP[ds].items():
            for axis, a in ev[ds][end]["axes"].items():
                for i, s in enumerate(SEEDS):
                    if ds == "flickr":
                        R = q2["results"][f"e{ep:03d}_s{s}"]
                        ref = {"own_ap": R["models"][f"BU0_s{s}"]["B"][f"slot{a['own_slot']}/{axis}"]["ap"],
                               **{q: R["own_pairs_recount"][f"BU0_s{s}"][axis][q] for q in ("E1", "U1", "precision")}}
                    else:
                        row = [x for x in twr["abs_rows"] if x["arm"] == "BU0" and x["ds"] == ds and x["ep"] == ep and x["axis"] == axis][0]
                        ref = {"own_ap": row["B_ap"][i], "E1": row["exact_E1"][i], "U1": row["exact_U1"][i], "precision": row["exact_precision"][i]}
                    for q, v in ref.items():
                        n += 1
                        if a[f"{q}_BU0"][i] != v:
                            mism.append(f"{ds} {end} s{s} {axis} {q}: {a[f'{q}_BU0'][i]} vs stored {v}")
    return {"compared": n, "mismatches": mism}


def tw_curve():
    """Stored stage-TW (window one further step sparser) per own axis: mean own AP, own-other, E1 / U1 / precision; val mean effective k."""
    twr, q2, tab = jl(TWR), jl(Q2), jl(TABTW)
    out = {}
    for ds in DS:
        for end, ep in EP[ds].items():
            c = [x for x in tab["results"][end]["cells"] if x["dataset"] == ds and x["epoch"] == ep][0]
            k = mean([c["per_seed"][str(s)]["arm"].get("val_routing_mean_effective_k") for s in SEEDS])
            ax = {}
            for axis, own in OWN[ds].items():
                if ds == "flickr":
                    v = {"own_ap": [], "own_minus_other": [], "E1": [], "U1": [], "precision": []}
                    for s in SEEDS:
                        R = q2["results"][f"e{ep:03d}_s{s}"]
                        m = R["models"][f"BU0TW_s{s}"]
                        v["own_ap"].append(m["B"][f"slot{own}/{axis}"]["ap"]); v["own_minus_other"].append(own_other(m, axis, own))
                        for q in ("E1", "U1", "precision"):
                            v[q].append(R["own_pairs_recount"][f"BU0TW_s{s}"][axis][q])
                else:
                    row = [x for x in twr["abs_rows"] if x["arm"] == "BU0TW" and x["ds"] == ds and x["ep"] == ep and x["axis"] == axis][0]
                    v = {"own_ap": row["B_ap"], "own_minus_other": row["own_minus_other"], "E1": row["exact_E1"], "U1": row["exact_U1"],
                         "precision": row["exact_precision"]}
                ax[axis] = {q: mean(x) for q, x in v.items()}
            out[f"{ds}|{end}"] = {"val_mean_effective_k": k, "axes": ax}
    return out


def da():
    out = {}
    for ds in DS:
        for end, ep in EP[ds].items():
            for arm in ("BU0",) + NBS:
                for s in SEEDS:
                    try:
                        c = jl(os.path.join(O, "da", f"collision_{ds}_e{ep:03d}_{arm}_s{s}.json"))
                        u = jl(os.path.join(O, "da", f"usage_{ds}_e{ep:03d}_{arm}_s{s}.json"))
                        out[f"{ds}_e{ep:03d}_{arm}_s{s}"] = {
                            "BIOG_U_over_N": c["BIOG"]["U_over_N"], "BIOG_unrelated_pair_collision": c["BIOG"]["unrelated_pair_collision"],
                            "usage_perplexity_mean": mean([v["perplexity"] for v in u["slots"].values()]),
                            "usage_used_min": min(v["used"] for v in u["slots"].values())}
                    except (OSError, KeyError, ValueError) as ex:
                        out[f"{ds}_e{ep:03d}_{arm}_s{s}"] = {"missing": f"{type(ex).__name__}: {ex}"}
    return out


def decide(ev):
    res = {}
    for ds in DS:
        recs = {nb: {end: rule(ev[ds][end], nb) for end in ("P", "L")} for nb in NBS}
        adm = {nb: admissible(recs[nb]) for nb in NBS}
        st = {nb: status(recs[nb]) for nb in NBS}
        ch, why = choose(adm, ev[ds], st=st)
        sens = {}
        for name, keep in VARIANTS.items():
            a2 = {nb: admissible(recs[nb], keep) for nb in NBS}
            sens[name] = {"admissible": a2, "choice": choose(a2, ev[ds])[0]}
        a3 = {nb: admissible(recs[nb], ends=("P",)) for nb in NBS}
        # v2: same computation as v1, relabelled (admissibility at P only; tie-break P, then L, then the sparser, as in the main choice)
        sens["P admission, P/L tie-break"] = {"admissible": a3, "choice": choose(a3, ev[ds])[0]}
        res[ds] = {"rule": recs, "admissible": adm, "status": st, "choice": ch, "why": ch and why, "sensitivity": sens,
                   "worst_axis_mean_delta_own_ap": {end: {nb: worst_axis_delta(ev[ds][end], nb) for nb in NBS} for end in ("P", "L")}}
    return res


def f4(x):
    return "NA" if x is None else f"{x:.4f}"


def s4(x):
    return "NA" if x is None else f"{x:+.4f}"


def md(out):
    L = []
    w = L.append
    win = out["windows"]
    w("# Stage TF results: confidence-adaptive top-p window, one .05 step sparser (S) / denser (D) around the proposed window")
    w("")
    w("Pre-registered rule R1–R5 (PREREGISTRATION_TF.md §3, AMEND1) per dataset, neighbour and endpoint; admissible = R1–R5 at P AND at L. "
      "Selection uses validation labels (SR v2.2, validation query vs opt_train gallery); n = 3 seeds; P and L are two endpoints of the same "
      "runs, not independent replications; bootstrap marks uncorrected; pair statistics are point values without intervals. No adoption.")
    w("")
    w("How to read the choice: a chosen neighbour is rule-preferred among the tested windows (one .05 step on a one-dimensional line, the "
      "denser upper end clipped at .99), not an optimized or certified optimum. 'retained' means no neighbour satisfied the fixed acceptance "
      "rule on this round; it does not show a local optimum, absence of harm, or that the neighbours are worse. 'not admissible' = inputs "
      "complete, rule failed; 'NOT ESTABLISHED' = some input missing.")
    w("")
    w("Known rule limits: R1 is own-slot AP minus the mean of the other three local slots (not superiority over every slot, not improvement "
      "vs BU0); R2 is an uncorrected bootstrap sign count, not formal non-inferiority; R3 is the conjunction precision down AND U1 up; R5 can be "
      "met by one own axis while another metric trades off; E1 and the A-layer AP are not selection gates and are shown below.")
    w("")
    for ds in DS:
        d = out["decision"][ds]
        w(f"## {ds}: BU0 {tuple(win['BU0'][ds])}, S {tuple(win['BU0TFS'][ds])}, D {tuple(win['BU0TFD'][ds])} -> **{d['choice']}** ({d['why']})")
        w("")
        w("Neighbour status: " + "; ".join(f"{nb} {d['status'][nb]}" for nb in NBS) + ".")
        w("")
        word = ("retained" if d["choice"] == "retained" else "preferred")
        cand = ("the proposed window (BU0)" if d["choice"] == "retained" else f"{d['choice']} {tuple(win[d['choice']][ds])}")
        w(f"Claim form: among the predeclared nearby windows, {cand} was {word} under the fixed conservative R1–R5 validation rule, with the "
          "per-axis trade-offs below. This is a local tested-setting comparison, not proof of an optimum or of test-set generalization.")
        w("")
        w("| neighbour | endpoint | R1 | R2 | R3 | R4 guard | R5 gain | NOT ESTABLISHED | failing axes |")
        w("|---|---|---|---|---|---|---|---|---|")
        yn = lambda b: "pass" if b else "FAIL"
        for nb in NBS:
            for end in ("P", "L"):
                r = d["rule"][nb][end]
                w(f"| {nb} | {end} | {yn(r['R1'])} | {yn(r['R2'])} | {yn(r['R3'])} | {yn(r['R4'])} | {'yes' if r['R5'] else 'no'} | "
                  f"{'; '.join(r['not_established']) or '—'} | {'; '.join(r['failing']) or '—'} |")
        w("")
        w("Sensitivity (reported, not used): " + "; ".join(f"{k} -> {v['choice']}" for k, v in d["sensitivity"].items())
          + " ('P admission, P/L tie-break' = admissibility from P alone; ties broken as in the main choice: P, then L, then the sparser).")
        w("")
        w("Support context next to this recommendation (labels only; identical for every arm and seed of one endpoint) and the A-layer "
          "(whole 15-nt DNA ranking) own-axis AP trade-offs (mean over seeds; marks = paired query bootstrap vs BU0 per seed):")
        w("")
        w("| end | axis (slot) | valid queries B / A | chance AP | coverage | judged-exclusion rate | queries w/o judged gallery | share pairs | "
          "unrelated judged pairs | A-layer AP BU0 / S / D | A marks S / D |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for end in ("P", "L"):
            for axis, a in out["evidence"][ds][end]["axes"].items():
                sp = a.get("support") or {}
                flag = "" if a.get("support_consistent", True) else " (DIFFERS across arms/seeds)"
                atri = " / ".join(f4(mean(a[f"A_ap_{arm}"])) for arm in ("BU0",) + NBS)
                w(f"| {end} | {axis} (slot{a['own_slot']}) | {sp.get('valid_queries')} / {sp.get('A_valid_queries')} | {f4(sp.get('chance_ap'))} | "
                  f"{f4(sp.get('coverage'))} | {f4(sp.get('judged_exclusion_rate_mean'))} | {sp.get('queries_without_judged_gallery')} | "
                  f"{sp.get('share_pairs')} | {sp.get('unrelated_judged_pairs')}{flag} | {atri} | "
                  f"{''.join(x or '?' for x in a['A_ap_marks_BU0TFS'])} / {''.join(x or '?' for x in a['A_ap_marks_BU0TFD'])} |")
        w("")
        for end in ("P", "L"):
            E = out["evidence"][ds][end]
            w(f"### {ds} {end} (e{EP[ds][end]:03d})")
            w("")
            for nb in NBS:
                g = E["retrieval_guard"].get(nb) or {}
                md_ = g.get("mean_delta_vs_bu0") or {}
                w(f"- {nb} layer-1 guard: **{g.get('status')}**; mean ΔmAP@R {s4(md_.get('eval_mAP_at_R'))}, Δunique {s4(md_.get('eval_unique_code_ratio'))}, "
                  f"Δdead {s4(md_.get('eval_dead_code_ratio_mean'))}.")
            al = E["allocation"]
            w("- val mean effective k (mean over seeds): " + ", ".join(f"{a} {f4(mean(al[a]['val_routing_mean_effective_k']))}" for a in al)
              + "; one-slot share: " + ", ".join(f"{a} {f4(mean(al[a]['val_routing_fraction_top1']))}" for a in al))
            w("")
            w("| axis (slot) | n | chance | own AP BU0 / S / D | marks S / D | own−other BU0 / S / D | precision BU0 / S / D | E1 BU0 / S / D | U1 BU0 / S / D |")
            w("|---|---|---|---|---|---|---|---|---|")
            for axis, a in E["axes"].items():
                tri = lambda q: " / ".join(f4(mean(a[f"{q}_{arm}"])) for arm in ("BU0",) + NBS)
                w(f"| {axis} (slot{a['own_slot']}) | {a.get('n_query')} | {f4(a.get('chance'))} | {tri('own_ap')} | "
                  f"{''.join(x or '?' for x in a['own_ap_marks_BU0TFS'])} / {''.join(x or '?' for x in a['own_ap_marks_BU0TFD'])} | "
                  f"{tri('own_minus_other')} | {tri('precision')} | {tri('E1')} | {tri('U1')} |")
            w("")
    w("## Response curve (descriptive; TW = stored stage TW, one further step sparser): mean own AP / own−other / precision / E1 / U1; "
      "val mean effective k")
    w("")
    w("| dataset | end | axis | TW | S | BU0 | D |")
    w("|---|---|---|---|---|---|---|")
    for ds in DS:
        for end in ("P", "L"):
            tw = out["response_curve_tw"][f"{ds}|{end}"]
            E = out["evidence"][ds][end]
            ks = {a: mean(E["allocation"].get(a, {}).get("val_routing_mean_effective_k", [])) for a in ("BU0",) + NBS}
            w(f"| {ds} | {end} | mean k | {f4(tw['val_mean_effective_k'])} | {f4(ks['BU0TFS'])} | {f4(ks['BU0'])} | {f4(ks['BU0TFD'])} |")
            for axis, a in E["axes"].items():
                t = tw["axes"][axis]
                cell = lambda arm: (f"{f4(mean(a[f'own_ap_{arm}']))} / {s4(mean(a[f'own_minus_other_{arm}']))} / {f4(mean(a[f'precision_{arm}']))} / "
                                    f"{f4(mean(a[f'E1_{arm}']))} / {f4(mean(a[f'U1_{arm}']))}")
                w(f"| {ds} | {end} | {axis} | {f4(t['own_ap'])} / {s4(t['own_minus_other'])} / {f4(t['precision'])} / {f4(t['E1'])} / {f4(t['U1'])} | "
                  f"{cell('BU0TFS')} | {cell('BU0')} | {cell('BU0TFD')} |")
    w("")
    cc = out["bu0_cross_check"]
    w(f"BU0 cross-check vs stored stage-TW / Q2 values (report only): {cc['compared']} compared, {len(cc['mismatches'])} mismatches.")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--out_md", required=True)
    a = ap.parse_args(argv)
    for p in (a.out_json, a.out_md):
        if os.path.lexists(p):
            print(f"[tf-results] {p} exists; refusing", file=sys.stderr)
            return 2
    table = jl(a.table)
    ev, problems = evidence(table)
    out = {"prereg": "stageTF/PREREGISTRATION_TF.md", "windows": {"BU0": table["window_bu0"], **table["window_arm"]},
           "inputs": {"table": {"path": a.table, "sha256": sha(a.table)}, "tw_results": sha(TWR), "q2": sha(Q2), "table_tw": sha(TABTW)},
           "this_sha256": sha(os.path.abspath(__file__)), "problems": problems, "evidence": ev, "decision": decide(ev),
           "sparsity_layer1": {nb: {end: table["results"][nb][end]["sparsity"] for end in ("P", "L")} for nb in NBS},
           "response_curve_tw": tw_curve(), "bu0_cross_check": bu0_cross_check(ev), "da": da()}
    with open(a.out_json, "x") as f:
        json.dump(out, f, indent=1, allow_nan=False)
    with open(a.out_md, "x") as f:
        f.write(md(out))
    for ds in DS:
        print(f"[tf-results] {ds}: {out['decision'][ds]['choice']} ({out['decision'][ds]['why']})")
    print(f"[tf-results] problems {len(problems)}; BU0 cross-check mismatches {len(out['bu0_cross_check']['mismatches'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
