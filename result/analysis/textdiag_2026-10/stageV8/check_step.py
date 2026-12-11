"""Stage V8 reporting check (amendment 1, 2026-11-17; supervision audit_v8_ccot_20261117: compare_step.v_rawcoll accepts impossible code
counts -- RAW.U > K.U, K.U > N, 65 RAW codons in a slot, more RAW codons than used codewords). New file, independent of compare_step.py
(which is pinned and called by the running chain): it reads the collision files itself and decides whether the chain's COMPARE.md may be
read. It runs AFTER the chain; it starts no forward, changes no threshold and rewrites no chain output.
Contract checked (valid only for arms listed in MONOTONE: global gate off, the codon head reads the quantised codeword only, no codon
residual, so codeword tuple -> RAW DNA -> final DNA are deterministic maps and counts cannot grow; an arm with a residual or another
codon input must NOT be listed):
  per file (CURRENT seeds 42-44 and the arm's seed 42, three datasets):
    N = the dataset's fixed opt_train cohort; 1 <= final.U <= RAW.U <= K.U <= N; U_over_N = U / N at each stage;
    decomposition = the three differences; slots 0-4: 1 <= RAW codons <= codewords used <= 64 and codewords_per_codon = their ratio;
    final DNA valid fraction 1 and length 15.
  A violation, a missing file or a missing / incomplete chain comparison gives INCOMPLETE: no reading is interpreted. Not a scientific FAIL.
Usage: check_step.py ARM       -> out/<ARM>/COMPARE_CHECKED.md + compare_checked.json (written once); exit 0 VALIDATED, 1 INCOMPLETE, 2 refused
       check_step.py --control known-valid stored files and deliberately impossible copies (temporary directory only)"""
import hashlib, json, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__)); TD = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out"); CUR = os.path.join(TD, "stageV7", "out_v4", "CURRENT", "collision")
GROUPS = {"coco_T10W15": 9000, "nus_base": 9450, "flickr25k_base": 4500}; SEEDS = (42, 43, 44); K = 64
MONOTONE = {"CCOT", "CMR", "CWQ", "RLA", "RLB", "RLC", "G0E", "BHC", "RBH", "RLX", "RLO", "CIR", "TXD", "TXS", "NUL", "NULG", "HPL", "SDC", "HPSD", "CPD", "WK3"}   # round 3 (2026-11-18): the head still reads the quantised codeword only; argmax at deployment   # round 2 (2026-11-17): gate off, head reads the quantised codeword, no residual (flags unchanged)          # CMR, CWQ (2026-11-17): global gate off, codon head reads the quantised codeword only, no codon residual (flags unchanged from CURRENT)
RUNS = "/data/yschoi/gdna_p3exec_authority/runs"
# (2026-11-23, R7, design Amendment 3) /data refuses writes, so the round-7 chains keep their tmux state files here (launch with
# GDNA_TMUX_STATE_DIR=<this> and the session name v8_<ARM>_cells). Earlier arms keep the default directory. The status check itself stays.
RUNS_R7 = os.path.join(HERE, "r7_checks", "tmux"); R7 = {"HPL", "SDC", "HPSD", "CPD", "WK3"}


def status_path(arm, runs=None):
    return os.path.join(runs or (RUNS_R7 if arm in R7 else RUNS), f"v8_{arm}_cells.status")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
cnt = lambda x: isinstance(x, int) and not isinstance(x, bool) and x >= 0
close = lambda a, b: isinstance(a, (int, float)) and not isinstance(a, bool) and abs(a - b) <= 1e-12


def check_file(path, n_want):
    """Problems of one collision file under the monotone contract."""
    if not os.path.isfile(path):
        return ["missing"]
    try:
        r = json.load(open(path))
    except Exception as e:
        return [f"unreadable ({type(e).__name__})"]
    P = []
    if not cnt(r.get("N")) or r.get("N") != n_want:          # an integer count only: 9000.0 == 9000 must not pass and then skip the N-based checks
        P.append(f"N {r.get('N')!r} is not the fixed cohort {n_want} (an integer count)")
    U = {}
    for st in ("K", "RAW", "BIOG"):
        s = r.get(st)
        if not (isinstance(s, dict) and cnt(s.get("U")) and s["U"] >= 1):
            P.append(f"{st}.U is not a count >= 1"); continue
        U[st] = s["U"]
        if cnt(r.get("N")) and r["N"] > 0 and not close(s.get("U_over_N"), s["U"] / r["N"]):
            P.append(f"{st}.U_over_N {s.get('U_over_N')} != U / N")
    if len(U) == 3:
        if not U["BIOG"] <= U["RAW"] <= U["K"]:
            P.append(f"unique counts not monotone: K {U['K']} -> RAW {U['RAW']} -> final {U['BIOG']}")
        if cnt(r.get("N")) and U["K"] > r["N"]:
            P.append(f"K.U {U['K']} > N {r['N']}")
        d = r.get("decomposition") or {}
        if cnt(r.get("N")) and (d.get("N_minus_UK"), d.get("UK_minus_UR"), d.get("UR_minus_UB")) != (r["N"] - U["K"], U["K"] - U["RAW"], U["RAW"] - U["BIOG"]):
            P.append("decomposition does not equal the differences of the unique counts")
    sl = r.get("slots")
    if not isinstance(sl, dict) or sorted(sl.keys()) != ["0", "1", "2", "3", "4"]:
        P.append("slots are not exactly 0-4")
    else:
        for m, v in sl.items():
            cw, cd = (v.get("codewords_used"), v.get("codons_used")) if isinstance(v, dict) else (None, None)
            if not (cnt(cw) and cnt(cd) and 1 <= cd <= cw <= K):
                P.append(f"slot {m}: not 1 <= RAW codons ({cd}) <= codewords used ({cw}) <= {K}")
            elif not close(v.get("codewords_per_codon"), cw / cd):
                P.append(f"slot {m}: codewords_per_codon != codewords used / RAW codons")
    if r.get("BIOG_valid_fraction") != 1.0 or r.get("BIOG_length") != 15:
        P.append(f"final DNA valid fraction {r.get('BIOG_valid_fraction')} / length {r.get('BIOG_length')} (want 1.0 / 15)")
    return P


def validate(arm, arm_dir, cur_dir=CUR):
    P = []
    for g, n in GROUPS.items():
        for s in SEEDS:
            P += [f"CURRENT {g} s{s}: {p}" for p in check_file(os.path.join(cur_dir, f"{g}_s{s}.json"), n)]
        P += [f"{arm} {g} s42: {p}" for p in check_file(os.path.join(arm_dir, f"{g}_s42.json"), n)]
    return P


def main(arm, out=None, need_status=True, runs=None):
    out = out or OUT; od = os.path.join(out, arm); mp, jp = os.path.join(od, "COMPARE.md"), os.path.join(od, "compare.json")
    cm, cj = os.path.join(od, "COMPARE_CHECKED.md"), os.path.join(od, "compare_checked.json")
    if arm not in MONOTONE:
        print(f"refused: {arm} is not registered for the monotone code-count contract"); return 2
    if need_status and not os.path.isfile(status_path(arm, runs)):
        print("refused: the chain has not finished (no status file)"); return 2
    if os.path.exists(cm) or os.path.exists(cj):
        print("refused: a checked report already exists; it is written once"); return 2
    P = validate(arm, os.path.join(od, "collision"))
    js = None
    if not (os.path.isfile(mp) and os.path.isfile(jp)):
        P.append("the chain comparison (COMPARE.md + compare.json) is missing")
    else:
        try:
            js = json.load(open(jp))
            if js.get("arm") != arm or js.get("state") != "COMPLETE":
                P.append(f"the chain comparison is not a COMPLETE comparison of {arm} (state {js.get('state')})")
        except Exception as e:
            P.append(f"the chain comparison cannot be read ({type(e).__name__})")
    head = [f"# Stage V8 — {arm}: checked report (PREREGISTRATION.md + amendment 1: code-count consistency)", ""]
    if P:
        L = head + ["INCOMPLETE: a collision file violates the code-count contract or is missing, or the chain comparison is missing / not complete. No reading is "
                    "interpreted. This is not a scientific FAIL and not a zero change; COMPARE.md (if present) must not be read as a result.", "", f"Problems ({len(P)}):"] + [f"- {p}" for p in P[:60]]
        json.dump({"arm": arm, "amendment": 1, "state": "INCOMPLETE", "problems": P}, open(cj, "w"), indent=1); open(cm, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 1
    L = head + ["VALIDATED: every collision file of CURRENT seeds 42-44 and of the arm satisfies the contract (fixed cohort N, 1 <= final <= RAW <= K <= N, U / N arithmetic, "
                "decomposition, per slot 1 <= RAW codons <= codewords used <= 64, valid 15-base final DNA). The chain comparison stands unchanged and may be read:",
                f"- COMPARE.md sha256 {sha(mp)}", f"- compare.json sha256 {sha(jp)}", "", f"- reference screen: {js['screen']['state']}; without the final-usage part of (e): {js['screen']['state_without_usage_floor']}",
                "", "VALIDATED is an input check, not a scientific pass. One seed, validation rows: a before / after measurement."]
    json.dump({"arm": arm, "amendment": 1, "state": "VALIDATED", "validated": {"COMPARE.md": sha(mp), "compare.json": sha(jp)}, "screen_state": js["screen"]["state"]}, open(cj, "w"), indent=1)
    open(cm, "w").write("\n".join(L) + "\n"); print("\n".join(L)); return 0


def control():
    ok = {}; u2 = os.path.join(TD, "stageV7", "out_v4", "U2T", "collision")
    ok["valid: the 9 stored CURRENT files and the 3 stored U2ST files satisfy the contract"] = validate("U2T", u2) == []
    with tempfile.TemporaryDirectory() as d:
        def bad(name, f, needle, g="flickr25k_base"):
            t = os.path.join(d, name); shutil.copytree(u2, t); p = os.path.join(t, f"{g}_s42.json"); j = json.load(open(p)); f(j); json.dump(j, open(p, "w"))
            P = validate("U2T", t); ok[f"impossible ({name}) -> a problem naming it"] = any(needle in x for x in P)

        bad("RAW.U above K.U", lambda j: j["RAW"].update(U=j["K"]["U"] + 1, U_over_N=(j["K"]["U"] + 1) / j["N"]), "not monotone")
        bad("K.U above N", lambda j: j["K"].update(U=j["N"] + 1, U_over_N=(j["N"] + 1) / j["N"]), "> N")
        bad("65 RAW codons in a slot", lambda j: j["slots"]["2"].update(codons_used=65), "slot 2")
        bad("more RAW codons than used codewords", lambda j: j["slots"]["3"].update(codons_used=j["slots"]["3"]["codewords_used"] + 1), "slot 3")
        bad("67 codewords used", lambda j: j["slots"]["1"].update(codewords_used=67), "slot 1")
        bad("U over N arithmetic", lambda j: j["BIOG"].update(U_over_N=j["BIOG"]["U_over_N"] + .01), "BIOG.U_over_N")
        bad("another cohort N", lambda j: j.update(N=j["N"] - 1), "fixed cohort")
        bad("float N hiding impossible counts", lambda j: (j.update(N=float(j["N"])), j["K"].update(U=j["N"] + 3000), j["RAW"].update(U=j["N"] + 2000), j["BIOG"].update(U=j["N"] + 1000, U_over_N=.2),
                                                           j["decomposition"].update(N_minus_UK=7, UK_minus_UR=7, UR_minus_UB=7)), "fixed cohort")
        bad("final U of 0", lambda j: j["BIOG"].update(U=0), "BIOG.U is not a count >= 1")
        bad("decomposition inconsistent", lambda j: j["decomposition"].update(UK_minus_UR=0), "decomposition")
        bad("slot 4 missing", lambda j: j["slots"].pop("4"), "slots are not exactly 0-4")
        bad("invalid final DNA", lambda j: j.update(BIOG_valid_fraction=.99), "valid fraction")
        os.makedirs(os.path.join(d, "miss")); ok["a missing arm file -> a problem"] = any("missing" in x for x in validate("U2T", os.path.join(d, "miss")))
        # whole path of main() in a temporary out root (the arm name is temporarily registered for the control only)
        import contextlib, io
        MONOTONE.add("U2T")
        try:
            for name, damage, want_rc, want_state in (("ok", None, 0, "VALIDATED"), ("bad", lambda j: j["RAW"].update(U=j["K"]["U"] + 1), 1, "INCOMPLETE"), ("nocmp", "nocmp", 1, "INCOMPLETE")):
                o = os.path.join(d, "out_" + name); od = os.path.join(o, "U2T"); shutil.copytree(u2, os.path.join(od, "collision"))
                if damage != "nocmp":
                    open(os.path.join(od, "COMPARE.md"), "w").write("synthetic\n"); json.dump({"arm": "U2T", "state": "COMPLETE", "screen": {"state": "FAIL", "state_without_usage_floor": "FAIL"}}, open(os.path.join(od, "compare.json"), "w"))
                if callable(damage):
                    p = os.path.join(od, "collision", "nus_base_s42.json"); j = json.load(open(p)); damage(j); json.dump(j, open(p, "w"))
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = main("U2T", out=o, need_status=False); rc2 = main("U2T", out=o, need_status=False)
                js = json.load(open(os.path.join(od, "compare_checked.json"))); md = open(os.path.join(od, "COMPARE_CHECKED.md")).read()
                ok[f"whole path ({name}): rc {want_rc}, {want_state}, second call refused"] = rc == want_rc and js["state"] == want_state and want_state in md and rc2 == 2 \
                    and (want_state == "INCOMPLETE") == ("VALIDATED" not in md) and (damage is None or "screen_state" not in js)
        finally:
            MONOTONE.discard("U2T")
        with contextlib.redirect_stdout(io.StringIO()):
            ok["an unregistered arm is refused (2)"] = main("U2T", out=d, need_status=False) == 2
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    good = all(ok.values()); print("CONTROL", "PASS" if good else "FAIL"); return 0 if good else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.exit(control() if a == ["--control"] else main(a[0]) if len(a) == 1 and not a[0].startswith("-") else 2)
