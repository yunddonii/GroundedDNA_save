"""Stage V7 U2 v3 = U2S (spherical local quantisation) summary, with the prospective armwise admission rule
(2026-11-14; PREREGISTRATION_U2.md + PREREGISTRATION_U2_V3.md). The readers, tolerances, harm rule, selection rule and added-effect
rule are the unchanged functions of summarize_u2.py (loaded from this directory and pointed at the v3 namespace); only the gate and
the handling of an arm that was not admitted are new. Internal arm names stay U2T / U2TP; in v3 they are U2ST / U2STP
(tags ...U2Tv3... / ...U2TPv3...), both with --u2_sphere_local.
  summarize_u2v3.py --check-gates   common checks (G1 identity, both smokes complete with the right args / provenance / sphere metadata)
                                    + per-arm usage (>= 32 of 64 on every local slot at the smoke end). Always writes out_v3/gates_report.json;
                                    writes out_v3/gates_ok.json and exits 0 only if the common checks pass and at least one arm is admitted.
  summarize_u2v3.py --admitted      prints the admitted arms from a valid out_v3/gates_ok.json (exit 1 if there is none)
  summarize_u2v3.py --check-cells   the three cells of each ADMITTED arm; cells of an arm that was not admitted must not exist
  summarize_u2v3.py                 readings and verdicts for the admitted arms. An arm that was not admitted is NOT ADMITTED: never PASS,
                                    never a candidate, no reader is called for it; if only one arm is admitted the added-target effect
                                    is NOT ESTABLISHED. Outputs for a non-admitted arm, or a missing reading of an admitted arm, give INCOMPLETE."""
import glob, importlib.machinery, importlib.util, json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
_old = os.environ.get("U2_VERSION"); os.environ["U2_VERSION"] = "v2"          # summarize_u2.py only knows v1 / v2 at import; re-pointed below
try:
    _ld = importlib.machinery.SourceFileLoader("summarize_u2_base", os.path.join(HERE, "summarize_u2.py"))
    B = importlib.util.module_from_spec(importlib.util.spec_from_loader(_ld.name, _ld)); _ld.exec_module(B)
finally:
    if _old is None:
        os.environ.pop("U2_VERSION", None)
    else:
        os.environ["U2_VERSION"] = _old
ARMS, GROUPS, SEEDS, AXN = B.ARMS, B.GROUPS, B.SEEDS, B.AXN
B.V = "v3"; B.VS = "v3"; B.OUT = os.path.join(HERE, "out_v3"); B.U2O = os.path.join(B.OUT, "u2"); B.RR = "/data/yschoi/gdna_fixedh_route/u2v3/result"
B.G1T = "td1_flickr_V6fK64apG0PSG1U2v3_s42"; B.SMK = {a: f"td1_flickr_V6fK64apG0PS{a}v3SMK_s42" for a in ARMS}
SCALE = math.sqrt(768.0); READINGS = ("near", "decoding", "collision", "mideval", "usage")
assert B.tag("flickr25k_base", "U2TP", 42) == "td1_flickr_V6fK64apG0PSU2TPv3_N9_s42" and B.tag("coco_T10W15", "CURRENT", 42) == "td1_coco_V6c1fK64apG0PSLT10W15_N44_s42"


def arm_flags(g, arm):
    f = dict(B.arm_flags(g, arm)); f["u2_sphere_local"] = "True"; return f


def args_check(d, ref, flags, allow_stop=False):
    """The base comparison plus: every arm flag must be present in the run's args.txt with the wanted value. The base loop only visits keys
    that occur in the run or in the reference, so a flag missing from both would not be compared (found 2026-11-14 by replaying this gate on
    the v2 runs, whose args.txt has no u2_sphere_local line)."""
    bad = B.args_check(d, ref, flags, allow_stop=allow_stop); a = B.args_of(d)
    for k, want in flags.items():
        if a.get(k) != want:
            bad[k] = (want, a.get(k))
    return bad


def sphere_meta_ok(d):
    u = B.jl(os.path.join(d, "u2_codebook.json"))
    return bool(u) and u.get("sphere_local") is True and isinstance(u.get("scale"), (int, float)) and abs(u["scale"] - SCALE) < 1e-9


def usage(g, arms):
    return {a: B.jl(os.path.join(B.OUT, a, "usage", f"{g}_s42.json")) for a in arms}


def check_gates():
    common = {}; rc = B.cells_rc()
    d1, base = B.rdir(B.G1T), B.rdir(B.tag("flickr25k_base", "CURRENT", 42))
    common["G1 run rc 0"] = rc.get(B.G1T) == 0 and d1 is not None
    common["stored CURRENT Flickr s42 run found"] = base is not None
    ref = {}
    if d1 and base:
        r1, rb = B.rows(d1), B.rows(base)
        tr = [k for k in rb[0] if k.startswith("train_")]
        diff = [(e, k, r1[e].get(k), rb[e][k]) for e in (0, 1) for k in tr if len(r1) > e and r1[e].get(k) != rb[e][k]]
        common[f"G1: {len(tr)} train columns x epochs 0-1 equal to stored CURRENT Flickr s42"] = len(r1) >= 2 and len(tr) >= 20 and not diff
        if diff:
            print("G1 differences (first 3):", diff[:3])
        ref = B.args_of(d1)
        common["G1 args: u2 off, sphere off, target own_text"] = (ref.get("u2_local_codebook_npz") == "None" and ref.get("u2_sphere_local") == "False"
                                                                  and ref.get("text_code_kl_target") == "own_text")
    use = {}; arms = {}
    for a in ARMS:
        d = B.rdir(B.SMK[a]); common[f"smoke {a} rc 0"] = rc.get(B.SMK[a]) == 0 and d is not None
        us = None
        if d:
            bad = args_check(d, ref, arm_flags("flickr25k_base", a), allow_stop=False)
            common[f"smoke {a} args = G1 + arm flags only (sphere on)"] = bool(ref) and not bad
            if bad:
                print(a, "args differ:", bad)
            common[f"smoke {a} centroid provenance (sha) and sphere metadata (scale sqrt(768))"] = B.provenance_ok(d, "flickr25k_base") and sphere_meta_ok(d)
            rs = B.rows(d)
            common[f"smoke {a} three finite epochs (0-2)"] = len(rs) == 3 and B.finite(rs)
            common[f"smoke {a} train_loss_text_code_kl > 0 every epoch"] = len(rs) == 3 and all(float(r["train_loss_text_code_kl"]) > 0 for r in rs)
            ui, us = B.jl(os.path.join(B.U2O, f"usage_init_{a}.json")), B.jl(os.path.join(B.U2O, f"usage_smoke_{a}.json"))
            common[f"smoke {a} usage files: rigid + sphere on, 1000 rows, 4 local slots"] = bool(ui) and bool(us) and all(
                x.get("rigid_local") is True and (x.get("u2_meta") or {}).get("sphere_local") is True and x.get("rows") == 1000 and len(x.get("slots", {})) == 4 for x in (ui, us))
            use[a] = {"init": ui and ui.get("slots"), "smoke_end": us and us.get("slots")}
        arms[a] = {"usage_ok": bool(us) and len(us.get("slots", {})) == 4 and all(v["used"] >= 32 for v in us["slots"].values())}
    common_ok = bool(common) and all(common.values())
    for a in ARMS:
        arms[a]["admitted"] = bool(common_ok and arms[a]["usage_ok"])
    admitted_arms = [a for a in ARMS if arms[a]["admitted"]]
    print(json.dumps(use))
    for k, v in common.items():
        print(f"[{'PASS' if v else 'FAIL'}] common: {k}")
    for a in ARMS:
        print(f"[{'PASS' if arms[a]['usage_ok'] else 'FAIL'}] {a} smoke end: every local slot uses >= 32 of 64 -> {'ADMITTED' if arms[a]['admitted'] else 'not admitted'}")
    rep = {"version": "v3", "rule": "armwise", "common": common, "common_ok": common_ok, "arms": arms, "admitted": admitted_arms, "usage": use,
           "g1_reference_args_from": d1}
    os.makedirs(B.OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(B.OUT, "gates_report.json"), "w"), indent=1)
    if admitted_arms:
        json.dump(rep, open(os.path.join(B.OUT, "gates_ok.json"), "w"), indent=1)
    return 0 if admitted_arms else 1


def admitted():
    """The admitted arms of a valid v3 gates_ok.json, in ARMS order; None if the file is missing or not a passed armwise v3 gate."""
    g = B.jl(os.path.join(B.OUT, "gates_ok.json"))
    if not isinstance(g, dict) or g.get("version") != "v3" or g.get("rule") != "armwise":
        return None
    adm, common, arms = g.get("admitted"), g.get("common"), g.get("arms")
    if not isinstance(adm, list) or not adm or not isinstance(common, dict) or not common or not isinstance(arms, dict):
        return None
    if g.get("common_ok") is not True or not all(v is True for v in common.values()) or any(a not in ARMS for a in adm) or len(set(adm)) != len(adm):
        return None
    for a in ARMS:
        st = arms.get(a)
        if not isinstance(st, dict) or (st.get("admitted") is True) != (a in adm) or (a in adm and st.get("usage_ok") is not True):
            return None
    return [a for a in ARMS if a in adm]


def check_cells():
    adm = admitted()
    if adm is None:
        print("no valid out_v3/gates_ok.json"); return 1
    ok = {}; rc = B.cells_rc(); ref = B.args_of(B.rdir(B.G1T))
    for g in GROUPS:
        cur = B.args_of(B.rdir(B.tag(g, "CURRENT", 42)))
        extras = {k: ref[k] for k in ref if k not in cur}       # parser additions after this dataset's CURRENT ran, at their defaults (from G1)
        for a in ARMS:
            t = B.tag(g, a, 42)
            if a not in adm:
                ok[f"{t} never launched (arm not admitted)"] = t not in rc and not glob.glob(os.path.join(B.RR, f"*_{t}{B.SUF}"))
                continue
            d = B.rdir(t)
            ok[f"{t} rc 0"] = rc.get(t) == 0 and d is not None
            if not d:
                continue
            want = dict(cur); want.update(extras)
            bad = args_check(d, want, arm_flags(g, a)); ok[f"{t} args = CURRENT + parser additions + arm flags (sphere on)"] = not bad
            if bad:
                print(t, bad)
            ok[f"{t} provenance and sphere metadata"] = B.provenance_ok(d, g) and sphere_meta_ok(d)
            ok[f"{t} checkpoint {B.EPOCH[g]}"] = os.path.isfile(os.path.join(d, "epoch_ckpt", B.EPOCH[g], "model_state_dict.pth"))
            ok[f"{t} finite log"] = B.finite(B.rows(d))
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    return 0 if ok and all(ok.values()) else 1


def absent_clean(a):
    return not any(os.path.exists(os.path.join(B.OUT, a, k)) for k in READINGS)


def summary():
    adm = admitted()
    if adm is None:
        print("no valid out_v3/gates_ok.json (v3, armwise, at least one admitted arm): nothing is summarised"); return 1
    absent = [a for a in ARMS if a not in adm]
    pcs = B.positive_controls(); miss = []
    dirty = [a for a in absent if not absent_clean(a)]
    R = {}
    for g in GROUPS:
        R[g] = {}
        for arm, seeds in [("CURRENT", SEEDS)] + [(a, (42,)) for a in adm]:
            for s in seeds:
                r = {"near": B.near(arm, g, s), "dec": B.dec(arm, g, s), "coll": B.coll(arm, g, s), "mAP": B.mid(arm, g, s), "S4": B.s4(arm, g, s)}
                for k, v in r.items():
                    if v is None and k != "S4":
                        miss.append(f"{arm} {g} s{s} {k}")
                R[g][(arm, s)] = r
        R[g]["usage"] = usage(g, adm)
        for a in adm:
            if not R[g]["usage"][a]:
                miss.append(f"{a} {g} usage")
    complete = not miss and all(pcs.values()) and not dirty
    L = ["# Stage V7 U2 v3 (U2S: spherical local quantisation) — seed-42 screen (PREREGISTRATION_U2.md + PREREGISTRATION_U2_V3.md)", "",
         "Arms: U2T = U2ST, U2TP = U2STP (both with --u2_sphere_local). Armwise admission (prospective v3 rule): admitted "
         + (", ".join(adm)) + ("; NOT ADMITTED (usage gate at the Flickr smoke end): " + ", ".join(absent) if absent else "") + ".",
         "Final global-first BIOG, existing scorers (CURRENT re-scored in this run). Rows per reading: E1 / N1 / U1 / S4 = held-out validation rows "
         "(+ non-training caption-file rows on Flickr), all pairs; decoding = fitted on opt_train, read on held-out rows, PYTHONHASHSEED 0; "
         "U/N, pair and no-label collisions = opt_train retrieval DB; mAP@R = validation queries vs opt_train DB. One seed; a screen, not adoption; no test.",
         "Verdicts below are the PREREGISTRATION_U2 screen rules. They are NOT the original r2 contribution criteria (U1 here is empty-inclusive, "
         "decoding is AP + support coverage, harm items with < 50 reference pairs are untestable, not passed). Index usage is a floor, not a contribution.", "",
         "## Positive controls", ""] + [f"- [{'PASS' if v else 'FAIL'}] {k}" for k, v in pcs.items()]
    if miss:
        L += ["", "Missing: " + ", ".join(miss)]
    if dirty:
        L += ["", "Inconsistent: reading outputs exist for an arm that was not admitted: " + ", ".join(dirty)]
    if not complete:
        open(os.path.join(B.OUT, "SUMMARY_U2.md"), "w").write("\n".join(L) + "\n\nINCOMPLETE: no reading is interpreted.\n")
        print("\n".join(L)); return 1
    verdict = {}; out = {"version": "v3", "admitted": adm, "not_admitted": absent, "positive_controls": pcs, "groups": {}}
    for g in GROUPS:
        C = [R[g][("CURRENT", s)] for s in SEEDS]; c42 = R[g][("CURRENT", 42)]
        dg = {}
        for rd in ("E1", "N1", "U1"):
            dg[rd] = [max(.02, max(c["near"][i][rd] for c in C) - min(c["near"][i][rd] for c in C)) for i in range(4)]
        dg["AP"] = [max(.02, max(c["dec"]["AP"][i] for c in C) - min(c["dec"]["AP"][i] for c in C)) for i in range(4)]
        out["groups"][g] = {"delta_gain": dg, "arms": {}}
        L += ["", f"## {g}", "", f"Delta_gain (max(.02, CURRENT 42-44 range)) E1 {['%.4f' % x for x in dg['E1']]}, N1 {['%.4f' % x for x in dg['N1']]}, AP {['%.4f' % x for x in dg['AP']]}", "",
              "| reading | CURRENT s42 | U2T (U2ST) | U2TP (U2STP) | CURRENT range 42-44 |", "|---|---|---|---|---|"]

        def row(name, f, fmt="{:.4f}"):
            cells = [fmt.format(f(c42))] + [fmt.format(f(R[g][(a, 42)])) if a in adm else "not admitted" for a in ARMS]; rng = [f(c) for c in C]
            L.append(f"| {name} | " + " | ".join(cells) + f" | {fmt.format(min(rng))} – {fmt.format(max(rng))} |")
        row("mAP@R", lambda r: r["mAP"]); row("U/N", lambda r: r["coll"]["U_over_N"]); row("pair collision", lambda r: r["coll"]["pair_collision"], "{:.3e}")
        row("P(collision | no shared label)", lambda r: r["coll"]["unrelated_pair_collision"], "{:.3e}"); row("S4 (reported)", lambda r: r["S4"] if r["S4"] is not None else float("nan"))
        for i in range(4):
            for rd in ("E1", "N1", "U1"):
                row(f"{rd} {AXN[i]}", lambda r, i=i, rd=rd: r["near"][i][rd], "{:.4f}" if rd != "U1" else "{:.3e}")
            row(f"decoding AP {AXN[i]}", lambda r, i=i: r["dec"]["AP"][i]); row(f"decoding coverage {AXN[i]}", lambda r, i=i: r["dec"]["cov"][i])
        for a in adm:
            u = R[g]["usage"][a]["slots"]; L.append(f"| usage {a} (used of 64, slots 1-4) | | {' / '.join(str(v['used']) for v in u.values())} | | |")
        for a in adm:
            A = R[g][(a, 42)]; v = {}
            v["a_E1_up_axes"] = sum(1 for i in range(4) if A["near"][i]["E1"] - c42["near"][i]["E1"] >= dg["E1"][i])
            v["b_N1_ok"] = all(A["near"][i]["N1"] - c42["near"][i]["N1"] >= -dg["N1"][i] for i in range(4))
            v["c_dec_ok"] = all(A["dec"]["AP"][i] - c42["dec"]["AP"][i] >= -.02 and A["dec"]["cov"][i] - c42["dec"]["cov"][i] >= -.05 for i in range(4))
            u1, nl, hs = B.harm(A, c42)
            v["d_harm_ok"] = hs == "ok"
            v["d_harm_state"] = hs; v["d_U1_ratio"] = u1; v["d_nolabel_ratio"] = nl
            v["e_floor_ok"] = A["mAP"] >= c42["mAP"] - .02 and all(x["used"] >= 32 for x in R[g]["usage"][a]["slots"].values())
            out["groups"][g]["arms"][a] = v
            L.append(f"- {a}: (a) E1 up >= Delta_gain on {v['a_E1_up_axes']} / 4 axes; (b) N1 {'ok' if v['b_N1_ok'] else 'FAIL'}; (c) decoding {'ok' if v['c_dec_ok'] else 'FAIL'}; "
                     f"(d) harm {v['d_harm_state']} (U1 ratios {['-' if x is None else '%.3f' % x for x in u1]}, no-label ratio {'-' if nl is None else '%.3f' % nl}); (e) floors {'ok' if v['e_floor_ok'] else 'FAIL'}")
    for a in adm:
        n_a = sum(1 for g in GROUPS if out["groups"][g]["arms"][a]["a_E1_up_axes"] >= 3)
        arm = [out["groups"][g]["arms"][a] for g in GROUPS]
        failed = n_a < 2 or not all(v[k] for v in arm for k in ("b_N1_ok", "c_dec_ok", "e_floor_ok")) or any(v["d_harm_state"] == "FAIL" for v in arm)
        unknown = any(v["d_harm_state"] == "untestable" for v in arm)
        state = "FAIL" if failed else "NOT ESTABLISHED" if unknown else "PASS"      # a real failure wins; only a verified PASS can be a candidate
        verdict[a] = {"a_datasets": n_a, "state": state, "pass": state == "PASS"}
    for a in absent:
        verdict[a] = {"a_datasets": None, "state": "NOT ADMITTED", "pass": False}   # no reading exists; never PASS, never a zero gain
    passing = [a for a in adm if verdict[a]["pass"]]
    DG = {g: out["groups"][g]["delta_gain"] for g in GROUPS}
    if len(adm) == len(ARMS):
        cand, why = B.select(passing, R, DG); added = dict(B.added_effect(R, DG)); added["state"] = "shown" if added["shown"] else "not shown"
    else:
        cand, why = ((passing[0], f"only admitted arm, with a verified PASS; {', '.join(absent)} was not admitted and its results are NOT ESTABLISHED")
                     if passing else (None, "no admitted arm has a verified PASS"))
        added = {"a_datasets": None, "rest_ok": None, "shown": None, "state": "NOT ESTABLISHED (an arm was not admitted)"}
    out["verdict"] = verdict; out["candidate"] = cand; out["candidate_reason"] = why; out["added_effect_U2TP_minus_U2T"] = added
    L += ["", "## Verdict (PREREGISTRATION_U2 screen vs CURRENT, seed 42; not the original r2 contribution criteria)", ""]
    for a in ARMS:
        if a in absent:
            L.append(f"- {a}: NOT ADMITTED (usage gate at the Flickr smoke end); no cell ran; its readings are NOT ESTABLISHED, neither a pass nor a zero gain")
            continue
        unt = [g for g in GROUPS if out["groups"][g]["arms"][a]["d_harm_state"] == "untestable"]
        L.append(f"- {a}: (a) met on {verdict[a]['a_datasets']} / 3 datasets; screen {verdict[a]['state']}" + ("; harm items untestable (< 50 reference pairs): " + ", ".join(unt) if unt else ""))
    ne = [a for a in adm if verdict[a]["state"] == "NOT ESTABLISHED"]
    L += [f"- Candidate: {cand} ({why})" if cand else
          f"- Candidate: none ({why}" + (f"; NOT ESTABLISHED: {', '.join(ne)} -- harm untestable, not a pass and not a fail)" if ne else ")")]
    if len(adm) == len(ARMS):
        L += [f"- Added effect U2TP - U2T: E1 up >= Delta_gain on >= 3 / 4 axes in {added['a_datasets']} / 3 datasets; "
              f"N1 / decoding / harm (relative to U2T) within tolerance: {added['rest_ok']}; 'the fixed target adds' {added['state']}"]
    else:
        L += ["- Added effect U2TP - U2T: NOT ESTABLISHED (an arm was not admitted); not a zero gain and not a passed control"]
    json.dump(out, open(os.path.join(B.OUT, "summary_u2.json"), "w"), indent=1, default=str)
    open(os.path.join(B.OUT, "SUMMARY_U2.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--admitted"]:
        adm = admitted()
        if adm:
            print(" ".join(adm))
        sys.exit(0 if adm else 1)
    sys.exit(check_gates() if a == ["--check-gates"] else check_cells() if a == ["--check-cells"] else summary() if not a else 2)
