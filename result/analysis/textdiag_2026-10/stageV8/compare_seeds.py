"""Stage V8 round 3 (2026-11-18; PREREGISTRATION_R3.md section 1): an arm at seeds 43 / 44 against CURRENT of the same seed, and the
reproduction of its seed-42 pattern. Readers, validators, the screen items and the harm rule are those of compare_step.py / summarize_u2.py /
check_u2v4.py (imported, unchanged); the monotone count contract is check_step.check_file. Fail-closed: any problem gives INCOMPLETE.
  arm side:    seed 42 = out/<ARM>/{kind}/<group>_s42.json (round 2); seeds 43 / 44 = out/R3_<ARM>/{kind}/<group>_s4{3,4}.json
  before side: stageV7/out_v4/CURRENT (seeds 42-44) and out/CURRENT/usage/<group>_s{42,43,44}.json
  compare_seeds.py --check-smoke ARM | --check-cells ARM | ARM | --control"""
import contextlib, glob, importlib.machinery, importlib.util, io, json, math, os, re, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)


def _load(name, path):
    ld = importlib.machinery.SourceFileLoader(name, path); m = importlib.util.module_from_spec(importlib.util.spec_from_loader(ld.name, ld)); ld.exec_module(m); return m


CS = _load("compare_step_for_r3", os.path.join(HERE, "compare_step.py"))
CHK = _load("check_step_for_r3", os.path.join(HERE, "check_step.py"))
GS = _load("gen_seeds_for_r3", os.path.join(HERE, "gen_seeds.py"))
B, CK, G = CS.B, CS.CK, CS.G
GROUPS, AXN, num, cnt = B.GROUPS, B.AXN, CK.num, CK.cnt
DS = {"coco_T10W15": "coco", "nus_base": "nus", "flickr25k_base": "flickr"}
NEW = GS.SEEDS; ALL = (42,) + NEW
OUT = CS.OUT; CUR_OUT = CS.CUR_OUT


def want_args(g, s, arm):
    """CURRENT seed-s args + the parser keys of the G1V9 run (identity verified in round 2) that CURRENT lacks + the arm flags."""
    assert os.path.isfile(os.path.join(OUT, "G1V9_smoke", "smoke_ok.json")), "G1V9 has not passed"
    cur = B.args_of(B.rdir(B.tag(g, "CURRENT", s))); ref = B.args_of(B.rdir(G.smoke_tag("G1V9")))
    fl = CS.ARMFLAGS[arm][g] if g in CS.ARMFLAGS[arm] else CS.ARMFLAGS[arm]
    want = dict(cur); want.update({k: ref[k] for k in ref if k not in cur}); want.update(fl); return want


def cell_checks(arm, tag, g, s, rc, stop, logp):
    ok = {}; d = B.rdir(tag); ok[f"{tag} rc 0, one run dir"] = rc.get(tag) == 0 and d is not None
    if not d:
        return ok, None
    a = B.args_of(d); want = want_args(g, s, arm); want["stop_after_epoch"] = str(stop)
    bad = {k: (want.get(k), a.get(k)) for k in set(a) | set(want) if k not in B.PATHS and a.get(k) != want.get(k)}
    ok[f"{tag} args = CURRENT seed {s} + parser additions + arm flags (stop {stop})"] = not bad and a.get("random_seed") == str(s)
    if bad:
        print(tag, "args differ:", bad)
    ok[f"{tag} run dir is under the stage route"] = os.path.realpath(d).startswith(os.path.realpath(B.RR) + os.sep)
    rs = B.rows(d); ok[f"{tag} {stop + 1} finite epochs"] = len(rs) == stop + 1 and B.finite(rs)
    ok.update(CS.live_checks(arm, tag, g, rs))
    txt = open(logp).read() if os.path.isfile(logp) else ""
    for pat in CS.LOGLINES.get(arm, []):
        ok[f"{tag} log line /{pat[:40]}/"] = re.search(pat, txt) is not None
    return ok, d


def load(arm, arm_root, cur_root, usage_root, seeds, r3_dir=None, smoke=False, cur_seeds=None):
    """(problems, R). R[g] = {"C": {s: readings}, "A": {s: readings}, "rawA", "rawC", "uA", "uC": {s: record}}. Seed 42 of the arm is read
    from <arm_root>/<arm>, later seeds from <arm_root>/<r3_dir>."""
    P = []; R = {}; r3 = r3_dir or f"R3_{arm}"

    def take(label, f, check):
        try:
            v = f()
        except Exception as e:
            P.append(f"{label}: reader error {type(e).__name__}: {e}"); return None
        if v is None:
            P.append(f"{label}: missing"); return None
        bad = check(v); P.extend(f"{label}: {b}" for b in bad)
        return v if not bad else None

    def four(a, root, g, s):
        def rd(fn):
            B.OUT = root; return fn(a, g, s)
        lab = f"{a} {g} s{s}"
        try:
            s4v = rd(B.s4)
        except Exception:
            s4v = None
        return {"near": take(lab + " near", lambda: rd(B.near), CK.v_near), "dec": take(lab + " decoding", lambda: rd(B.dec), CK.v_dec),
                "coll": take(lab + " collision", lambda: rd(B.coll), CK.v_coll), "mAP": take(lab + " mAP@R", lambda: rd(B.mid), lambda x: [] if num(x) else ["not a finite value in [0, 1]"]),
                "S4": s4v if num(s4v, -10.0, 10.0) else None}

    def stages(path, n):
        bad = CHK.check_file(path, n)
        return bad, (B.jl(path) if not bad else None)

    groups = ("flickr25k_base",) if smoke else GROUPS
    for g in groups:
        R[g] = {"C": {}, "A": {}, "rawA": {}, "rawC": {}, "uA": {}, "uC": {}}
        for s in (cur_seeds or seeds):                 # CURRENT readings (Delta_gain needs all three seeds)
            R[g]["C"][s] = four("CURRENT", cur_root, g, s)
            p = os.path.join(cur_root, "CURRENT", "collision", f"{g}_s{s}.json"); bad, v = stages(p, CHK.GROUPS[g])
            P.extend(f"rawC {g} s{s} collision contract: {b}" for b in bad); R[g]["rawC"][s] = v
        for s in seeds:
            adir, aroot = (arm, arm_root) if s == 42 else (r3, arm_root)
            R[g]["A"][s] = four(adir, aroot, g, s)
            p = os.path.join(aroot, adir, "collision", f"{g}_s{s}.json"); bad, v = stages(p, CHK.GROUPS[g])
            P.extend(f"rawA {g} s{s} collision contract: {b}" for b in bad); R[g]["rawA"][s] = v
            atag = (GS.smoke_tag(arm) if smoke else (B.tag(g, arm, 42) if s == 42 else GS.tag(DS[g], arm, s)))
            ack = "model_state_dict.pth" if smoke else f"epoch_ckpt/{B.EPOCH[g]}/model_state_dict.pth"
            R[g]["uA"][s] = take(f"{arm} {g} s{s} usage", lambda: B.jl(os.path.join(aroot, adir, "usage", f"{g}_s{s}.json")), lambda u: CS.v_usage(u, atag, ack))
            if not smoke:
                R[g]["uC"][s] = take(f"CURRENT {g} s{s} usage", lambda: B.jl(os.path.join(usage_root, "CURRENT", "usage", f"{g}_s{s}.json")),
                                     lambda u: CS.v_usage(u, B.tag(g, "CURRENT", s), f"epoch_ckpt/{B.EPOCH[g]}/model_state_dict.pth"))
    if not P and not smoke:
        for g in groups:
            for s in seeds:
                u1, nl, _ = B.harm(R[g]["A"][s], R[g]["C"][s])
                P += [f"{arm} {g} s{s} harm ratio not finite" for x in u1 + [nl] if x is not None and not num(x, 0.0, float("inf"))]
    return P, R


def screen_seed(R, s):
    """compare_step.screen with the before side = CURRENT of seed s and the after side = the arm at seed s (Delta_gain from CURRENT 42-44)."""
    per = {}
    for g in GROUPS:
        C = [R[g]["C"][x] for x in ALL]; c, A = R[g]["C"][s], R[g]["A"][s]
        dg = {rd: [max(.02, max(x["near"][i][rd] for x in C) - min(x["near"][i][rd] for x in C)) for i in range(4)] for rd in ("E1", "N1")}
        u1, nl, hs = B.harm(A, c); used = [R[g]["uA"][s]["slots"][m]["used"] for m in CS.SLOTS]
        per[g] = {"delta_gain": dg, "a_E1_up_axes": sum(1 for i in range(4) if A["near"][i]["E1"] - c["near"][i]["E1"] >= dg["E1"][i]),
                  "b_N1_ok": all(A["near"][i]["N1"] - c["near"][i]["N1"] >= -dg["N1"][i] for i in range(4)),
                  "c_dec_ok": all(A["dec"]["AP"][i] - c["dec"]["AP"][i] >= -.02 and A["dec"]["cov"][i] - c["dec"]["cov"][i] >= -.05 for i in range(4)),
                  "d_harm_state": hs, "d_U1_ratio": u1, "d_nolabel_ratio": nl, "e_mAP_ok": bool(A["mAP"] >= c["mAP"] - .02), "e_usage_ok": len(used) == 4 and all(x >= 32 for x in used), "used": used}
        per[g]["e_floor_ok"] = per[g]["e_mAP_ok"] and per[g]["e_usage_ok"]

    def state(keys):
        n_a = sum(1 for g in GROUPS if per[g]["a_E1_up_axes"] >= 3)
        failed = n_a < 2 or not all(per[g][k] for g in GROUPS for k in keys) or any(per[g]["d_harm_state"] == "FAIL" for g in GROUPS)
        return "FAIL" if failed else "NOT ESTABLISHED" if any(per[g]["d_harm_state"] == "untestable" for g in GROUPS) else "PASS"

    return {"per_dataset": per, "a_datasets": sum(1 for g in GROUPS if per[g]["a_E1_up_axes"] >= 3), "state": state(("b_N1_ok", "c_dec_ok", "e_floor_ok")),
            "state_without_usage_floor": state(("b_N1_ok", "c_dec_ok", "e_mAP_ok"))}


def readings():
    """(name, f(readings) -> value, ratio?) of the named readings (PREREGISTRATION_R3 1.2)."""
    L = [("mAP@R", lambda r: r["mAP"], False), ("U/N final DNA", lambda r: r["coll"]["U_over_N"], False),
         ("P(collision | no shared label)", lambda r: r["coll"]["unrelated_pair_collision"], True)]
    for i in range(4):
        L += [(f"E1 {AXN[i]}", lambda r, i=i: r["near"][i]["E1"], False), (f"U1 {AXN[i]}", lambda r, i=i: r["near"][i]["U1"], True),
              (f"decoding AP {AXN[i]}", lambda r, i=i: r["dec"]["AP"][i], False)]
    return L


sgn = lambda x: (x > 0) - (x < 0)


def reproduction(R, SC):
    rows = {}
    for g in GROUPS:
        for name, f, ratio in readings():
            ch = {s: f(R[g]["A"][s]) - f(R[g]["C"][s]) for s in ALL}
            d42 = sgn(ch[42]); agree = [s for s in NEW if d42 != 0 and sgn(ch[s]) == d42]
            vals = [ch[s] for s in ALL]; rat = {s: (f(R[g]["A"][s]) / f(R[g]["C"][s]) if f(R[g]["C"][s]) > 0 else None) for s in ALL} if ratio else None
            rows[(g, name)] = {"change": ch, "dir42": d42, "agree": agree, "mean": sum(vals) / 3, "min": min(vals), "max": max(vals), "ratio": rat}
    H = {}
    for k in HEADLINES:
        at = {s: headlines_at(R, SC, s)[k] for s in ALL}; n = sum(at[s] for s in NEW)
        H[k] = {"by_seed": at, "seed42": at[42], "state": ("not applicable (false at seed 42)" if not at[42] else "reproduced" if n == 2 else "partly" if n == 1 else "not reproduced")}
    return rows, H


HEADLINES = ("H1 mAP@R up on NUS and Flickr, down on COCO", "H2 P(collision | no shared label) down on NUS and Flickr",
             "H3 item (a) holds on NUS and Flickr (E1 up >= Delta_gain on >= 3 / 4 axes)", "H4 item (c) decoding fails on all three",
             "H5 item (d) harm fails on all three")


def headlines_at(R, SC, s):
    sides = lambda s: {g: sgn(R[g]["A"][s]["mAP"] - R[g]["C"][s]["mAP"]) for g in GROUPS}
    want1 = {"coco_T10W15": -1, "nus_base": 1, "flickr25k_base": 1}
    nl = lambda s, g: R[g]["A"][s]["coll"]["unrelated_pair_collision"] < R[g]["C"][s]["coll"]["unrelated_pair_collision"]
    v = (sides(s) == want1, nl(s, "nus_base") and nl(s, "flickr25k_base"), all(SC[s]["per_dataset"][g]["a_E1_up_axes"] >= 3 for g in ("nus_base", "flickr25k_base")),
         not any(SC[s]["per_dataset"][g]["c_dec_ok"] for g in GROUPS), all(SC[s]["per_dataset"][g]["d_harm_state"] == "FAIL" for g in GROUPS))
    return {k: bool(x) for k, x in zip(HEADLINES, v)}


def table(arm, R, SC, rows, H):
    f4 = lambda v: "-" if v is None else f"{v:+.4f}"; L = []
    L += ["## Headline statements of the seed-42 report", "", "| statement | s42 | s43 | s44 | state |", "|---|---|---|---|---|"]
    for k, v in H.items():
        L.append(f"| {k} | {'yes' if v['by_seed'][42] else 'no'} | {'yes' if v['by_seed'][43] else 'no'} | {'yes' if v['by_seed'][44] else 'no'} | {v['state']} |")
    L += ["", "## Reference screen per seed (each seed against CURRENT of the same seed)", "", "| seed | state | without usage floor | (a) datasets |", "|---|---|---|---|"]
    for s in ALL:
        L.append(f"| {s} | {SC[s]['state']} | {SC[s]['state_without_usage_floor']} | {SC[s]['a_datasets']} / 3 |")
    for g in GROUPS:
        L += ["", f"## {g}: change = {arm} minus CURRENT, same seed", "",
              "| reading | s42 | s43 | s44 | 3-seed mean | seeds 43/44 in the s42 direction |", "|---|---|---|---|---|---|"]
        for name, _, ratio in readings():
            r = rows[(g, name)]
            if ratio:
                cell = lambda s: "-" if r["ratio"][s] is None else f"x{r['ratio'][s]:.2f}"
                L.append(f"| {name} (ratio) | {cell(42)} | {cell(43)} | {cell(44)} | {f4(r['mean'])} (diff) | {len(r['agree'])} / 2 |")
            else:
                L.append(f"| {name} | {f4(r['change'][42])} | {f4(r['change'][43])} | {f4(r['change'][44])} | {f4(r['mean'])} | {len(r['agree'])} / 2 |")
        p = {s: SC[s]["per_dataset"][g] for s in ALL}
        L.append("")
        for s in ALL:
            q = p[s]
            L.append(f"- s{s} screen items: (a) {q['a_E1_up_axes']} / 4 axes; (b) N1 {'ok' if q['b_N1_ok'] else 'FAIL'}; (c) decoding {'ok' if q['c_dec_ok'] else 'FAIL'}; "
                     f"(d) harm {q['d_harm_state']} (U1 ratios {['-' if x is None else '%.3f' % x for x in q['d_U1_ratio']]}, no-label {'-' if q['d_nolabel_ratio'] is None else '%.3f' % q['d_nolabel_ratio']}); "
                     f"(e) mAP floor {'ok' if q['e_mAP_ok'] else 'FAIL'}, usage {'ok' if q['e_usage_ok'] else 'FAIL'} {q['used']}; S4 CURRENT {R[g]['C'][s]['S4']} -> {arm} {R[g]['A'][s]['S4']}")
        rc, ra = R[g]["rawC"], R[g]["rawA"]
        L.append("- unique codes K -> RAW -> final (opt_train DB): " + "; ".join(f"s{s} CURRENT {rc[s]['K']['U']} -> {rc[s]['RAW']['U']} -> {rc[s]['BIOG']['U']}, {arm} {ra[s]['K']['U']} -> {ra[s]['RAW']['U']} -> {ra[s]['BIOG']['U']}" for s in ALL))
    return L


def compare(arm, arm_root=None, cur_root=None, usage_root=None, out_dir=None):
    arm_root, cur_root, usage_root = arm_root or OUT, cur_root or CUR_OUT, usage_root or OUT
    od = out_dir or os.path.join(OUT, f"R3_{arm}"); mp, jp = os.path.join(od, "COMPARE_SEEDS.md"), os.path.join(od, "compare_seeds.json")
    if os.path.exists(mp) or os.path.exists(jp):
        print("refused: the comparison already exists; it is written once"); return 2
    os.makedirs(od, exist_ok=True)
    head = [f"# Stage V8 round 3 — {arm} at seeds 42-44: change against CURRENT of the same seed (PREREGISTRATION_R3.md section 1)", "",
            "Final global-first DNA, existing scorers and readers; validation rows only (no test). A reproduction count over three seeds, not a significance test, "
            "not an adoption.", ""]
    P, R = load(arm, arm_root, cur_root, usage_root, ALL)
    if P:
        L = head + ["INCOMPLETE: a required input is missing, malformed, non-finite or breaks the count contract. No reading is interpreted.", "", f"Problems ({len(P)}):"] + [f"- {p}" for p in P[:60]]
        json.dump({"arm": arm, "state": "INCOMPLETE", "problems": P}, open(jp, "w"), indent=1); open(mp, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 1
    SC = {s: screen_seed(R, s) for s in ALL}; rows, H = reproduction(R, SC)
    L = head + table(arm, R, SC, rows, H)
    json.dump({"arm": arm, "state": "COMPLETE", "headlines": H, "screen": SC, "rows": {f"{g} | {n}": v for (g, n), v in rows.items()}}, open(jp, "w"), indent=1, default=str)
    open(mp, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


def check_smoke(arm):
    so = os.path.join(OUT, f"R3_{arm}_smoke"); g = "flickr25k_base"; tag = GS.smoke_tag(arm)
    ok, d = cell_checks(arm, tag, g, GS.SMOKE_SEED, CS.cells_rc(os.path.join(so, "cells.txt")), G.SMOKE_STOP, os.path.join(so, tag + ".log"))
    P, R = load(arm, so, CUR_OUT, OUT, (GS.SMOKE_SEED,), r3_dir=f"R3_{arm}", smoke=True)
    ok["smoke readings (mideval, decoding, near, collision stages, usage) present, finite, correctly shaped"] = not P
    for p in P[:20]:
        print("  problem:", p)
    t = dict(l.split() for l in open(os.path.join(so, "times.txt"))) if os.path.isfile(os.path.join(so, "times.txt")) else {}
    wall = int(t["end"]) - int(t["start"]) if "start" in t and "end" in t else None
    ok["smoke cell wall time recorded (10 s .. 3,600 s)"] = wall is not None and 10 <= wall <= 3600
    good = CS.show(ok)
    if good:
        tf = wall / (G.SMOKE_STOP + 1)
        guards = {x: int(max(3600, math.ceil(3 * CS.NEPOCH[x] * tf * CS.ROWS_OPT[x] / 4500 / 600) * 600)) for x in GROUPS}
        json.dump({"arm": arm, "checks": ok, "smoke_wall_s": wall, "guards_s": guards}, open(os.path.join(so, "smoke_ok.json"), "w"), indent=1)
        print("guards (s):", guards)
    return 0 if good else 1


def check_cells(arm):
    ok = {}; od = os.path.join(OUT, f"R3_{arm}", "run"); rc = CS.cells_rc(os.path.join(od, "cells.txt"))
    for g in GROUPS:
        for s in NEW:
            tag = GS.tag(DS[g], arm, s); stop = CS.NEPOCH[g] - 1
            o, d = cell_checks(arm, tag, g, s, rc, stop, os.path.join(od, tag + ".log")); ok.update(o)
            if d:
                ok[f"{tag} checkpoint {B.EPOCH[g]}"] = os.path.isfile(os.path.join(d, "epoch_ckpt", B.EPOCH[g], "model_state_dict.pth"))
                last = B.rows(d)[-1].get("eval_mAP_at_R")
                ok[f"{tag} trainer evaluation at the last epoch is present and finite"] = last not in ("", None) and math.isfinite(float(last))
    return 0 if CS.show(ok) else 1


def control():
    """Known answers before any cell: (1) the seed-42 screen equals the stored round-2 RLA comparison; (2) seeds 43 / 44 built as exact copies
    of seed 42 (arm and CURRENT) reproduce every headline that holds at seed 42; (3) an arm equal to CURRENT at 43 / 44 reproduces nothing;
    (4) damaged inputs (a NaN E1, RAW.U > K.U) give INCOMPLETE. Temporary directories only."""
    ok = {}; arm = "RLA"; ref = json.load(open(os.path.join(OUT, arm, "compare.json")))
    P, R42 = load(arm, OUT, CUR_OUT, OUT, (42,), cur_seeds=ALL)
    ok["seed-42 inputs (and CURRENT 42-44) load with no problem"] = not P
    if not P:
        sc = screen_seed(R42, 42)
        ok["the seed-42 headlines H1-H5 (statements of the round-2 report) are all true under the real Delta_gain"] = all(headlines_at(R42, {42: sc}, 42).values())
        ok["seed-42 screen = stored round-2 RLA comparison (items (a)-(e), U1 ratios, state)"] = sc["state"] == ref["screen"]["state"] and all(
            sc["per_dataset"][g][k] == ref["screen"]["per_dataset"][g][k] for g in GROUPS for k in ("a_E1_up_axes", "b_N1_ok", "c_dec_ok", "d_harm_state", "e_mAP_ok", "e_usage_ok", "used")) \
            and all((x is None and y is None) or abs(x - y) < 1e-12 for g in GROUPS for x, y in zip(sc["per_dataset"][g]["d_U1_ratio"], ref["screen"]["per_dataset"][g]["d_U1_ratio"]))

    def build(root, arm_src_for_new, cur_src_for_new):
        """root/<arm> = round-2 seed-42 files; root/R3_<arm> = <arm_src_for_new> seed-42 files relabelled s43 / s44; root/CURRENT = out_v4 CURRENT with
        its s43 / s44 files replaced by <cur_src_for_new> seed-42 files; usage likewise (run / ckpt fields set to the seed's tag)."""
        shutil.copytree(os.path.join(OUT, arm), os.path.join(root, arm), ignore=shutil.ignore_patterns("run"))
        shutil.copytree(CUR_OUT + "/CURRENT", os.path.join(root, "CURRENT"))
        os.makedirs(os.path.join(root, "CURRENT", "usage"), exist_ok=True)
        for g in GROUPS:
            shutil.copy(os.path.join(OUT, "CURRENT", "usage", f"{g}_s42.json"), os.path.join(root, "CURRENT", "usage", f"{g}_s42.json"))
        srcdir = {"ARM": os.path.join(OUT, arm), "CURRENT": os.path.join(CUR_OUT, "CURRENT")}
        for kind in ("mideval", "decoding", "near", "near/gstrat", "collision", "usage"):
            for g in GROUPS:
                for s in NEW:
                    for dst, src in ((os.path.join(root, f"R3_{arm}"), arm_src_for_new), (os.path.join(root, "CURRENT"), cur_src_for_new)):
                        sp = os.path.join(srcdir[src], kind, f"{g}_s42.json") if kind != "usage" or src == "ARM" else os.path.join(OUT, "CURRENT", "usage", f"{g}_s42.json")
                        os.makedirs(os.path.join(dst, kind), exist_ok=True); dp = os.path.join(dst, kind, f"{g}_s{s}.json")
                        if kind == "usage":
                            j = json.load(open(sp)); t = GS.tag(DS[g], arm, s) if dst.endswith(f"R3_{arm}") else B.tag(g, "CURRENT", s)
                            j["run"] = "/x/" + t + B.SUF; json.dump(j, open(dp, "w"))
                        else:
                            shutil.copy(sp, dp)

    buf = io.StringIO()
    with tempfile.TemporaryDirectory() as d:
        build(d, "ARM", "CURRENT")
        with contextlib.redirect_stdout(buf):
            r = compare(arm, d, d, d, os.path.join(d, "o1"))
        js = json.load(open(os.path.join(d, "o1", "compare_seeds.json")))
        ok["copies of seed 42 at 43 / 44: COMPLETE, every headline true at seed 42 is 'reproduced', the others 'not applicable'"] = r == 0 and js["state"] == "COMPLETE" and all(
            v["state"] == ("reproduced" if v["seed42"] else "not applicable (false at seed 42)") for v in js["headlines"].values())
        ok["copies of seed 42: every reading with a non-zero seed-42 change agrees on 2 / 2 seeds"] = all(len(v["agree"]) == (2 if v["dir42"] != 0 else 0) for v in js["rows"].values())
        scr = [json.dumps(js["screen"][str(s)], sort_keys=True) for s in ALL]
        ok["copies of seed 42: the three per-seed screens are identical"] = len(set(scr)) == 1
        with contextlib.redirect_stdout(buf):
            r2 = compare(arm, d, d, d, os.path.join(d, "o1"))
        ok["a second call is refused (2)"] = r2 == 2
    with tempfile.TemporaryDirectory() as d:
        build(d, "CURRENT", "CURRENT")
        with contextlib.redirect_stdout(buf):
            r = compare(arm, d, d, d, os.path.join(d, "o2"))
        js = json.load(open(os.path.join(d, "o2", "compare_seeds.json"))) if os.path.isfile(os.path.join(d, "o2", "compare_seeds.json")) else {}
        ok["arm = CURRENT at 43 / 44: COMPLETE, no reading agrees, no headline reproduced"] = r == 0 and js.get("state") == "COMPLETE" and all(len(v["agree"]) == 0 for v in js["rows"].values()) \
            and all(v["state"] in ("not reproduced", "not applicable (false at seed 42)") for v in js["headlines"].values())
    for name, rel, edit, needle in (("NaN E1", "near/nus_base_s43.json", lambda j: j["per_axis"][next(iter(j["per_axis"]))]["all_pairs"]["by_distance"]["0"].__setitem__("share", float("nan")), "near"),
                                    ("RAW.U > K.U", "collision/coco_T10W15_s44.json", lambda j: j["RAW"].__setitem__("U", j["K"]["U"] + 1), "collision contract")):
        with tempfile.TemporaryDirectory() as d:
            build(d, "ARM", "CURRENT"); p = os.path.join(d, f"R3_{arm}", rel); j = json.load(open(p)); edit(j); json.dump(j, open(p, "w"))
            with contextlib.redirect_stdout(buf):
                r = compare(arm, d, d, d, os.path.join(d, "o3"))
            js = json.load(open(os.path.join(d, "o3", "compare_seeds.json")))
            ok[f"damaged seed-43/44 input ({name}) -> rc 1, INCOMPLETE naming it, no headline"] = r == 1 and js["state"] == "INCOMPLETE" and "headlines" not in js and any(needle in x for x in js["problems"])
    good = CS.show(ok); print("CONTROL", "PASS" if good else "FAIL"); return 0 if good else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--control"]:
        sys.exit(control())
    if len(a) == 2 and a[0] in ("--check-smoke", "--check-cells") and a[1] in GS.ALLOWED:
        sys.exit(check_smoke(a[1]) if a[0] == "--check-smoke" else check_cells(a[1]))
    if len(a) == 1 and a[0] in GS.ALLOWED:
        sys.exit(compare(a[0]))
    print(__doc__); sys.exit(2)
