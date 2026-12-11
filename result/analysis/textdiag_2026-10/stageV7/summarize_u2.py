"""Stage V7 U2 summary (2026-11-13; PREREGISTRATION_U2.md here).
  summarize_u2.py --check-gates   G1 default-off identity, the two Flickr smokes, index usage -> out/gates_ok.json (exit 0) or exit 1
  summarize_u2.py --check-cells   the six cells: rc 0, args (= G1-derived reference + arm flags), checkpoints, centroid provenance, finite logs
  summarize_u2.py                 positive controls on the re-scored CURRENT, readings, Delta_gain, rules (a)-(e), candidate selection
                                  -> out/SUMMARY_U2.md, out/summary_u2.json. Exit 0 = complete, 1 = incomplete or a positive control failed."""
import csv, glob, hashlib, json, math, os, re, sys
V = os.environ.get("U2_VERSION", "v1"); assert V in ("v1", "v2"), V     # v2 (2026-11-13): corrected source, new tags / route / outputs; v1 kept
VS = "" if V == "v1" else "v2"
HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE); OUT = os.path.join(HERE, "out" if V == "v1" else "out_v2"); U2O = os.path.join(OUT, "u2")
RR = "/data/yschoi/gdna_fixedh_route/u2/result" if V == "v1" else "/data/yschoi/gdna_fixedh_route/u2v2/result"; RES = "/home/yschoi/GroundedDNA/result"; SUF = "+bs+64+e+60+proj_lr+0.001"
GROUPS = ("coco_T10W15", "nus_base", "flickr25k_base"); DSN = {"coco_T10W15": "coco", "nus_base": "nus", "flickr25k_base": "flickr"}
AXN = ("primary", "slot 2", "action", "scene"); SEEDS = (42, 43, 44); ARMS = ("U2T", "U2TP")
def tag(g, arm, s):
    a = "" if arm == "CURRENT" else arm + VS
    return {"coco_T10W15": f"td1_coco_V6c1fK64apG0PSLT10W15{a}_N44_s{s}", "nus_base": f"td1_nus_V6fK64apG0PS{a}_N9_s{s}", "flickr25k_base": f"td1_flickr_V6fK64apG0PS{a}_N9_s{s}"}[g]
NPZ = {g: os.path.join(HERE, "u2_E", DSN[g] + ".npz") for g in GROUPS}
EPOCH = {"coco_T10W15": "e044", "nus_base": "e009", "flickr25k_base": "e009"}
G1T, SMK = f"td1_flickr_V6fK64apG0PSG1U2{VS}_s42", {a: f"td1_flickr_V6fK64apG0PS{a}{VS}SMK_s42" for a in ARMS}
PATHS = {"date", "save_result_path", "save_log_path", "save_model_state_path", "tag"}
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
jl = lambda p: json.load(open(p)) if p and os.path.isfile(p) and os.path.getsize(p) > 0 else None


def rdir(t):
    m = glob.glob(os.path.join(RR, f"*_{t}{SUF}")) + glob.glob(os.path.join(RES, f"*_{t}{SUF}"))
    return m[0] if len(m) == 1 else None


def args_of(d):
    a = {}
    for line in open(os.path.join(d, "args.txt")):
        mm = re.match(r"^([A-Za-z0-9_]+)-+(.*)$", line.strip())
        if mm:
            a[mm.group(1)] = mm.group(2)
    return a


def rows(d):
    return list(csv.DictReader(open(os.path.join(d, "log.csv"))))


def finite(rs):
    return bool(rs) and all(math.isfinite(float(v)) for r in rs for k, v in r.items() if k.startswith("train_") and v not in ("", None))


def cells_rc():
    p = os.path.join(U2O, "cells.txt")
    return {l.strip().split("|")[1]: int(l.split("|")[0]) for l in open(p)} if os.path.isfile(p) else {}


def arm_flags(g, arm):
    f = {"u2_local_codebook_npz": NPZ[g], "text_code_kl_target": "caption_centroid" if arm == "U2TP" else "own_text"}
    return f


def args_check(d, ref, flags, allow_stop=False):
    a = args_of(d); bad = {}
    for k in set(a) | set(ref):
        if k in PATHS or (allow_stop and k == "stop_after_epoch"):
            continue
        want = flags.get(k, ref.get(k))
        if k in flags:
            want = flags[k]
        if a.get(k) != want:
            bad[k] = (want, a.get(k))
    return bad


def provenance_ok(d, g):
    u = jl(os.path.join(d, "u2_codebook.json")); meta = jl(NPZ[g].replace(".npz", ".json"))
    return bool(u) and bool(meta) and u.get("sha256") == sha(NPZ[g]) == meta.get("npz_sha256") and os.path.realpath(u.get("path", "")) == os.path.realpath(NPZ[g])


def check_gates():
    ok = {}; rc = cells_rc()
    d1, base = rdir(G1T), rdir(tag("flickr25k_base", "CURRENT", 42))
    ok["G1 run rc 0"] = rc.get(G1T) == 0 and d1 is not None
    if d1 and base:
        r1, rb = rows(d1), rows(base)
        tr = [k for k in rb[0] if k.startswith("train_")]
        diff = [(e, k, r1[e].get(k), rb[e][k]) for e in (0, 1) for k in tr if len(r1) > e and r1[e].get(k) != rb[e][k]]
        ok[f"G1: {len(tr)} train columns x epochs 0-1 equal to stored CURRENT Flickr s42"] = len(r1) >= 2 and len(tr) >= 20 and not diff
        if diff:
            print("G1 differences (first 3):", diff[:3])
        ref = args_of(d1)
        ok["G1 args: u2 off, target own_text"] = ref.get("u2_local_codebook_npz") == "None" and ref.get("text_code_kl_target") == "own_text"
    else:
        ref = {}
    use = {}
    for a in ARMS:
        d = rdir(SMK[a]); ok[f"smoke {a} rc 0"] = rc.get(SMK[a]) == 0 and d is not None
        if not d:
            continue
        bad = args_check(d, ref, arm_flags("flickr25k_base", a), allow_stop=False)
        ok[f"smoke {a} args = G1 + arm flags only"] = not bad
        if bad:
            print(a, "args differ:", bad)
        ok[f"smoke {a} centroid provenance (sha)"] = provenance_ok(d, "flickr25k_base")
        rs = rows(d); ok[f"smoke {a} two finite epochs"] = len(rs) >= 2 and finite(rs)
        ok[f"smoke {a} train_loss_text_code_kl > 0 both epochs"] = len(rs) >= 2 and all(float(r["train_loss_text_code_kl"]) > 0 for r in rs[:2])
        ui, us = jl(os.path.join(U2O, f"usage_init_{a}.json")), jl(os.path.join(U2O, f"usage_smoke_{a}.json"))
        ok[f"smoke {a} usage files present, rigid banks on"] = bool(ui) and bool(us) and ui["rigid_local"] and us["rigid_local"]
        if us:
            ok[f"smoke {a} end: every local slot uses >= 32 of 64"] = all(v["used"] >= 32 for v in us["slots"].values())
        use[a] = {"init": ui and ui["slots"], "smoke_end": us and us["slots"]}
    print(json.dumps(use)); passed = all(ok.values())
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    if passed:
        json.dump({"checks": ok, "usage": use, "g1_reference_args_from": d1}, open(os.path.join(OUT, "gates_ok.json"), "w"), indent=1)
    return 0 if passed else 1


def check_cells():
    ok = {}; rc = cells_rc(); ref = args_of(rdir(G1T))
    for g in GROUPS:
        cur = args_of(rdir(tag(g, "CURRENT", 42)))
        extras = {k: ref[k] for k in ref if k not in cur}       # parser additions after this dataset's CURRENT ran, at their defaults (from G1)
        for a in ARMS:
            t = tag(g, a, 42); d = rdir(t)
            ok[f"{t} rc 0"] = rc.get(t) == 0 and d is not None
            if not d:
                continue
            want = dict(cur); want.update(extras)
            bad = args_check(d, want, arm_flags(g, a)); ok[f"{t} args = CURRENT + parser additions + arm flags"] = not bad
            if bad:
                print(t, bad)
            ok[f"{t} provenance"] = provenance_ok(d, g)
            ok[f"{t} checkpoint {EPOCH[g]}"] = os.path.isfile(os.path.join(d, "epoch_ckpt", EPOCH[g], "model_state_dict.pth"))
            ok[f"{t} finite log"] = finite(rows(d))
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    return 0 if all(ok.values()) else 1


def near(arm, g, s):
    r = jl(os.path.join(OUT, arm, "near", f"{g}_s{s}.json"))
    if not r:
        return None
    o = {}
    for i, (ax, v) in enumerate(r["per_axis"].items()):
        a = v["all_pairs"]; bd = a["by_distance"]; s0, s1, n0 = bd["0"]["share"], bd["1"]["share"], bd["0"]["n"]
        o[i] = {"axis": ax, "E1": s0 / a["share_pairs"], "N1": (s0 + s1) / a["share_pairs"], "U1": (n0 - s0) / (a["pairs"] - a["share_pairs"]),
                "U1_count": n0 - s0, "share_pairs": a["share_pairs"], "pairs": a["pairs"], "bd": bd}
    return o


def dec(arm, g, s):
    r = jl(os.path.join(OUT, arm, "decoding", f"{g}_s{s}.json"))
    return None if not r else {"AP": [r["codon"]["D_slot_by_axis"][j][j] for j in range(4)], "cov": [r["codon"]["coverage"][j][j] for j in range(4)], "raw": r}


def coll(arm, g, s):
    r = jl(os.path.join(OUT, arm, "collision", f"{g}_s{s}.json"))
    return None if not r else r["BIOG"]


def mid(arm, g, s):
    r = jl(os.path.join(OUT, arm, "mideval", f"{g}_s{s}.json"))
    return None if not r else r["eval_mAP_at_R"]


def s4(arm, g, s):
    r = jl(os.path.join(OUT, arm, "near", "gstrat", f"{g}_s{s}.json"))
    return None if not r else r["codon"]["lexical"]["S"]["value"]


def usage(g):
    return {a: jl(os.path.join(OUT, a, "usage", f"{g}_s42.json")) for a in ARMS}


def positive_controls():
    res = {}
    stored = {("coco_T10W15", 42): "stageV1/out/hs0/CURRENT/decoding/coco_T10W15_s42.json", ("nus_base", 42): "stageV1/out/hs0/CURRENT/decoding/nus_base_s42.json",
              ("flickr25k_base", 42): "stageV6/fixed_sgp_lr05/out/hs0/B0/decoding/flickr25k_base_s42.json"}
    for g in GROUPS:
        for s in (43, 44):
            stored[(g, s)] = f"stagePCR/out/hs0/CURRENT/decoding/{g}_s{s}.json"
    for (g, s), p in stored.items():
        a, b = dec("CURRENT", g, s), jl(os.path.join(TD, p))
        good = bool(a and b)
        if good:
            for lvl in ("codon", "codeword"):
                for key in ("D_slot_by_axis", "coverage"):
                    x, y = a["raw"][lvl][key], b[lvl][key]
                    good &= all(abs(x[i][j] - y[i][j]) <= 1e-9 for i in range(len(y)) for j in range(len(y[i])))
        res[f"decoding {g} s{s} = stored hash-0 file"] = good
    for s in SEEDS:
        a, b = jl(os.path.join(OUT, "CURRENT", "near", f"coco_T10W15_s{s}.json")), jl(os.path.join(TD, "stageRA", "rcd", "out", "curnear", f"coco_T10W15_s{s}.json"))
        good = bool(a and b)
        if good:
            for ax in b["per_axis"]:
                x, y = a["per_axis"][ax]["all_pairs"], b["per_axis"][ax]["all_pairs"]
                good &= x["pairs"] == y["pairs"] and x["share_pairs"] == y["share_pairs"] and all(x["by_distance"][d]["n"] == y["by_distance"][d]["n"] and x["by_distance"][d]["share"] == y["by_distance"][d]["share"] for d in y["by_distance"])
        res[f"near coco s{s} = stored curnear"] = good
    rec = {"coco_T10W15": (.6260, .464, 1.47e-3, 9.94e-5), "nus_base": (.6929, .548, 1.33e-3, 1.99e-4), "flickr25k_base": (.7425, .536, 1.96e-3, 1.50e-4)}
    for g, (m, u, p, q) in rec.items():
        c = coll("CURRENT", g, 42); mm = mid("CURRENT", g, 42)
        res[f"{g} s42 printed values (mAP .4f, U/N .3f, pair / no-label 3 s.f.)"] = bool(c) and mm is not None and round(mm, 4) == m and round(c["U_over_N"], 3) == u \
            and float(f"{c['pair_collision']:.2e}") == p and float(f"{c['unrelated_pair_collision']:.2e}") == q
    return res


def harm(A, B):
    """Rule (d) of arm A against reference B (CURRENT, or U2T for the selection check): U1 per axis and P(collision | no shared label),
    ratio <= 1.10 applied only when the reference count is >= 50 pairs. State: FAIL if any applied ratio exceeds 1.10, else 'untestable'
    if any item had < 50 reference pairs (reported only, never counted as verified), else 'ok'."""
    u1 = [(A["near"][i]["U1"] / B["near"][i]["U1"]) if B["near"][i]["U1_count"] >= 50 and B["near"][i]["U1"] > 0 else None for i in range(4)]
    nl = (A["coll"]["unrelated_pair_collision"] / B["coll"]["unrelated_pair_collision"]) if B["coll"]["unrelated_colliding_pairs"] >= 50 else None
    items = u1 + [nl]
    return u1, nl, ("FAIL" if any(x is not None and x > 1.10 for x in items) else "untestable" if any(x is None for x in items) else "ok")


def select(passing, R, DG):
    """R2_AMEND1 section 1.2. Both pass -> U2TP, unless U2T beats U2TP on E1 by >= Delta_gain on >= 3 / 4 axes in >= 2 / 3 datasets, or U2TP
    fails rule (d) taken relative to U2T in any dataset. A relative-harm item that is untestable (< 50 U2T pairs) is not shown safe, so it
    also selects U2T (fixed 2026-11-13 before any U2 reading)."""
    if not passing:
        return None, "no arm has a verified PASS"
    if len(passing) == 1:
        return passing[0], "only this arm passes"
    tbeats = sum(1 for g in GROUPS if sum(1 for i in range(4) if R[g][("U2T", 42)]["near"][i]["E1"] - R[g][("U2TP", 42)]["near"][i]["E1"] >= DG[g]["E1"][i]) >= 3) >= 2
    rel = {g: harm(R[g][("U2TP", 42)], R[g][("U2T", 42)])[2] for g in GROUPS}
    if tbeats:
        return "U2T", "both pass; U2T exceeds U2TP on E1"
    if any(h != "ok" for h in rel.values()):
        return "U2T", "both pass; U2TP harm relative to U2T: " + ", ".join(f"{g} {h}" for g, h in rel.items() if h != "ok")
    return "U2TP", "both pass; U2TP by design preference, not an empirical claim"


def added_effect(R, DG):
    """R2_AMEND1 section 1.3, reported only: U2TP vs U2T with the same readings and tolerances; never removes a passing arm."""
    n_a = sum(1 for g in GROUPS if sum(1 for i in range(4) if R[g][("U2TP", 42)]["near"][i]["E1"] - R[g][("U2T", 42)]["near"][i]["E1"] >= DG[g]["E1"][i]) >= 3)
    rest = all(all(R[g][("U2TP", 42)]["near"][i]["N1"] - R[g][("U2T", 42)]["near"][i]["N1"] >= -DG[g]["N1"][i]
                   and R[g][("U2TP", 42)]["dec"]["AP"][i] - R[g][("U2T", 42)]["dec"]["AP"][i] >= -.02
                   and R[g][("U2TP", 42)]["dec"]["cov"][i] - R[g][("U2T", 42)]["dec"]["cov"][i] >= -.05 for i in range(4))
               and harm(R[g][("U2TP", 42)], R[g][("U2T", 42)])[2] == "ok" for g in GROUPS)
    return {"a_datasets": n_a, "rest_ok": rest, "shown": n_a >= 2 and rest}


def summary():
    pcs = positive_controls(); miss = []
    R = {}
    for g in GROUPS:
        R[g] = {}
        for arm, seeds in (("CURRENT", SEEDS), ("U2T", (42,)), ("U2TP", (42,))):
            for s in seeds:
                r = {"near": near(arm, g, s), "dec": dec(arm, g, s), "coll": coll(arm, g, s), "mAP": mid(arm, g, s), "S4": s4(arm, g, s)}
                for k, v in r.items():
                    if v is None and k != "S4":
                        miss.append(f"{arm} {g} s{s} {k}")
                R[g][(arm, s)] = r
        R[g]["usage"] = usage(g)
        for a in ARMS:
            if not R[g]["usage"][a]:
                miss.append(f"{a} {g} usage")
    complete = not miss and all(pcs.values())
    L = [f"# Stage V7 U2 {V} — seed-42 screen (PREREGISTRATION_U2.md" + (" + PREREGISTRATION_U2_V2.md)" if V == "v2" else ")"), "",
         "Final global-first BIOG, existing scorers (CURRENT re-scored in this run). Rows per reading: E1 / N1 / U1 / S4 = held-out validation rows "
         "(+ non-training caption-file rows on Flickr), all pairs; decoding = fitted on opt_train, read on held-out rows, PYTHONHASHSEED 0; "
         "U/N, pair and no-label collisions = opt_train retrieval DB; mAP@R = validation queries vs opt_train DB. One seed; a screen, not adoption; no test.",
         "Verdicts below are the PREREGISTRATION_U2 screen rules. They are NOT the original r2 contribution criteria (U1 here is empty-inclusive, "
         "decoding is AP + support coverage, harm items with < 50 reference pairs are untestable, not passed).", "",
         "## Positive controls", ""] + [f"- [{'PASS' if v else 'FAIL'}] {k}" for k, v in pcs.items()]
    if miss:
        L += ["", "Missing: " + ", ".join(miss)]
    if not complete:
        open(os.path.join(OUT, "SUMMARY_U2.md"), "w").write("\n".join(L) + "\n\nINCOMPLETE: no reading is interpreted.\n")
        print("\n".join(L)); return 1
    verdict = {}; out = {"positive_controls": pcs, "groups": {}}
    for g in GROUPS:
        C = [R[g][("CURRENT", s)] for s in SEEDS]; c42 = R[g][("CURRENT", 42)]
        dg = {}
        for rd in ("E1", "N1", "U1"):
            dg[rd] = [max(.02, max(c["near"][i][rd] for c in C) - min(c["near"][i][rd] for c in C)) for i in range(4)]
        dg["AP"] = [max(.02, max(c["dec"]["AP"][i] for c in C) - min(c["dec"]["AP"][i] for c in C)) for i in range(4)]
        out["groups"][g] = {"delta_gain": dg, "arms": {}}
        L += ["", f"## {g}", "", f"Delta_gain (max(.02, CURRENT 42-44 range)) E1 {['%.4f' % x for x in dg['E1']]}, N1 {['%.4f' % x for x in dg['N1']]}, AP {['%.4f' % x for x in dg['AP']]}", "",
              "| reading | CURRENT s42 | U2T | U2TP | CURRENT range 42-44 |", "|---|---|---|---|---|"]
        def row(name, f, fmt="{:.4f}"):
            vals = [f(R[g][("CURRENT", 42)])] + [f(R[g][(a, 42)]) for a in ARMS]; rng = [f(c) for c in C]
            L.append(f"| {name} | " + " | ".join(fmt.format(v) if v is not None else "-" for v in vals) + f" | {fmt.format(min(rng))} – {fmt.format(max(rng))} |")
        row("mAP@R", lambda r: r["mAP"]); row("U/N", lambda r: r["coll"]["U_over_N"]); row("pair collision", lambda r: r["coll"]["pair_collision"], "{:.3e}")
        row("P(collision | no shared label)", lambda r: r["coll"]["unrelated_pair_collision"], "{:.3e}"); row("S4 (reported)", lambda r: r["S4"] if r["S4"] is not None else float("nan"))
        for i in range(4):
            for rd in ("E1", "N1", "U1"):
                row(f"{rd} {AXN[i]}", lambda r, i=i, rd=rd: r["near"][i][rd], "{:.4f}" if rd != "U1" else "{:.3e}")
            row(f"decoding AP {AXN[i]}", lambda r, i=i: r["dec"]["AP"][i]); row(f"decoding coverage {AXN[i]}", lambda r, i=i: r["dec"]["cov"][i])
        for a in ARMS:
            u = R[g]["usage"][a]["slots"]; L.append(f"| usage {a} (used of 64, slots 1-4) | | {' / '.join(str(v['used']) for v in u.values())} | | |")
        for a in ARMS:
            A = R[g][(a, 42)]; v = {}
            v["a_E1_up_axes"] = sum(1 for i in range(4) if A["near"][i]["E1"] - c42["near"][i]["E1"] >= dg["E1"][i])
            v["b_N1_ok"] = all(A["near"][i]["N1"] - c42["near"][i]["N1"] >= -dg["N1"][i] for i in range(4))
            v["c_dec_ok"] = all(A["dec"]["AP"][i] - c42["dec"]["AP"][i] >= -.02 and A["dec"]["cov"][i] - c42["dec"]["cov"][i] >= -.05 for i in range(4))
            u1, nl, hs = harm(A, c42)
            v["d_harm_ok"] = hs == "ok"                             # untestable is never ok (audit_u2_gate_followup_20261113)
            v["d_harm_state"] = hs; v["d_U1_ratio"] = u1; v["d_nolabel_ratio"] = nl
            v["e_floor_ok"] = A["mAP"] >= c42["mAP"] - .02 and all(x["used"] >= 32 for x in R[g]["usage"][a]["slots"].values())
            out["groups"][g]["arms"][a] = v
            L.append(f"- {a}: (a) E1 up >= Delta_gain on {v['a_E1_up_axes']} / 4 axes; (b) N1 {'ok' if v['b_N1_ok'] else 'FAIL'}; (c) decoding {'ok' if v['c_dec_ok'] else 'FAIL'}; "
                     f"(d) harm {v['d_harm_state']} (U1 ratios {['-' if x is None else '%.3f' % x for x in u1]}, no-label ratio {'-' if nl is None else '%.3f' % nl}); (e) floors {'ok' if v['e_floor_ok'] else 'FAIL'}")
    for a in ARMS:
        n_a = sum(1 for g in GROUPS if out["groups"][g]["arms"][a]["a_E1_up_axes"] >= 3)
        arm = [out["groups"][g]["arms"][a] for g in GROUPS]
        failed = n_a < 2 or not all(v[k] for v in arm for k in ("b_N1_ok", "c_dec_ok", "e_floor_ok")) or any(v["d_harm_state"] == "FAIL" for v in arm)
        unknown = any(v["d_harm_state"] == "untestable" for v in arm)
        state = "FAIL" if failed else "NOT ESTABLISHED" if unknown else "PASS"      # a real failure wins; only a verified PASS can be a candidate
        verdict[a] = {"a_datasets": n_a, "state": state, "pass": state == "PASS"}
    passing = [a for a in ARMS if verdict[a]["pass"]]
    cand, why = select(passing, R, {g: out["groups"][g]["delta_gain"] for g in GROUPS})
    added = added_effect(R, {g: out["groups"][g]["delta_gain"] for g in GROUPS})
    out["verdict"] = verdict; out["candidate"] = cand; out["candidate_reason"] = why; out["added_effect_U2TP_minus_U2T"] = added
    L += ["", "## Verdict (PREREGISTRATION_U2 screen vs CURRENT, seed 42; not the original r2 contribution criteria)", ""] + [
        f"- {a}: (a) met on {verdict[a]['a_datasets']} / 3 datasets; screen {verdict[a]['state']}"
        + ("; harm items untestable (< 50 reference pairs): " + ", ".join(g for g in GROUPS if out["groups"][g]["arms"][a]["d_harm_state"] == "untestable") if any(out["groups"][g]["arms"][a]["d_harm_state"] == "untestable" for g in GROUPS) else "")
        for a in ARMS]
    ne = [a for a in ARMS if verdict[a]["state"] == "NOT ESTABLISHED"]
    L += [f"- Candidate: {cand} ({why})" if cand else
          f"- Candidate: none ({why}; " + (f"NOT ESTABLISHED: {', '.join(ne)} -- harm untestable, not a pass and not a fail)" if ne else "stop the U2 line)")]
    L += [f"- Added effect U2TP - U2T: E1 up >= Delta_gain on >= 3 / 4 axes in {added['a_datasets']} / 3 datasets; "
          f"N1 / decoding / harm (relative to U2T) within tolerance: {added['rest_ok']}; 'the fixed target adds' {'shown' if added['shown'] else 'not shown'}"]
    json.dump(out, open(os.path.join(OUT, "summary_u2.json"), "w"), indent=1, default=str)
    open(os.path.join(OUT, "SUMMARY_U2.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(check_gates() if a == ["--check-gates"] else check_cells() if a == ["--check-cells"] else summary() if not a else 2)
