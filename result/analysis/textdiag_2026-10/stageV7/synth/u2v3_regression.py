"""Whole-path regression for summarize_u2v3.py (2026-11-14, supervision U2S design audit, section 5): the REAL check_gates(), admitted()
and summary() of the summariser given as argv[1], on synthetic run directories / readings inside temporary directories. No real run, cache,
checkpoint or reading is touched (the centroid-provenance helper of the unchanged v2 base is stubbed; the sphere-metadata check is real).
Gate cases   GA both arms use >= 32 -> both admitted            GB only U2TP -> admitted [U2TP], exit 0
             GC neither -> exit 1, no gates_ok.json             GD U2TP usage ok but the U2T smoke has rc 1 -> exit 1 (process failure is common)
             GE G1 identity differs -> exit 1                   GF sphere metadata missing in a smoke -> exit 1
             GG usage file measured without the sphere -> exit 1  GH a usage file with 3 local slots -> exit 1
             GI a smoke whose args.txt has no u2_sphere_local line at all (reference without it too) -> exit 1
             GT tampered gates_ok.json (common false / wrong version / admitted arm without usage_ok) -> admitted() is None
Summary      SA both admitted, both pass -> candidate U2TP, added effect evaluated
             SB only U2TP admitted and passing -> U2T NOT ADMITTED (never PASS), candidate U2TP, added effect NOT ESTABLISHED, no reader call for U2T
             SC only U2TP admitted, harm untestable -> NOT ESTABLISHED, no candidate
             SD only U2TP admitted but a reading directory exists for U2T -> INCOMPLETE (exit 1)
             SE only U2TP admitted, one of its readings missing -> INCOMPLETE (exit 1)
             SF no gates_ok.json -> exit 1, nothing written        SH only U2T admitted and failing -> FAIL, no candidate, U2TP NOT ADMITTED
Usage: u2v3_regression.py SUMMARIZER_V3.py     exit 0 only if every expectation holds."""
import contextlib, csv, importlib.machinery, importlib.util, io, json, os, sys, tempfile

_ld = importlib.machinery.SourceFileLoader("S3", sys.argv[1]); S = importlib.util.module_from_spec(importlib.util.spec_from_loader(_ld.name, _ld)); _ld.exec_module(S)
B = S.B; ok = True


def expect(name, cond):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name)


def quiet(f):
    with contextlib.redirect_stdout(io.StringIO()):
        return f()


# ------------------------------------------------------------------ gate fixtures
TR = [f"train_c{i}" for i in range(20)] + ["train_loss_text_code_kl"]


def write_run(d, args, rows):
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "args.txt"), "w").write("".join(f"{k}{'-' * 8}{v}\n" for k, v in args.items()))
    with open(os.path.join(d, "log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch"] + TR); w.writeheader()
        for e, r in enumerate(rows):
            w.writerow({"epoch": e, **r})


def usage_json(used, sphere=True, slots=4):
    return {"rows": 1000, "K": 64, "rigid_local": True, "u2_meta": ({"sphere_local": True, "scale": S.SCALE} if sphere else {"q_seed": 2026}),
            "slots": {str(m): {"used": used[m - 1], "perplexity": 9.0} for m in range(1, slots + 1)}}


def gate_case(name, used, rc_T=0, g1_diff=False, sphere_meta=True, usage_sphere=True, slots=4, drop_sphere_arg=False):
    d = tempfile.mkdtemp(prefix="u2v3_gate_"); B.OUT = os.path.join(d, "out_v3"); B.U2O = os.path.join(B.OUT, "u2"); os.makedirs(B.U2O)
    base_rows = [{k: f"{0.1 * (e + 1) + 0.001 * i:.6f}" for i, k in enumerate(TR)} for e in range(3)]
    g1_rows = [dict(r) for r in base_rows]
    if g1_diff:
        g1_rows[1]["train_c3"] = "9.000000"
    common_args = {"lambda_x": "1.0", "stop_after_epoch": "2", "u2_local_codebook_npz": "None", "u2_sphere_local": "False", "text_code_kl_target": "own_text"}
    dirs = {B.G1T: os.path.join(d, "g1"), B.tag("flickr25k_base", "CURRENT", 42): os.path.join(d, "cur")}
    g1_args = {**common_args, "tag": "g1"}
    if drop_sphere_arg:
        g1_args.pop("u2_sphere_local")                              # the reference has no such line either (the v2 situation)
    write_run(dirs[B.G1T], g1_args, g1_rows)
    write_run(dirs[B.tag("flickr25k_base", "CURRENT", 42)], {"lambda_x": "1.0", "tag": "cur"}, base_rows)
    cells = [f"0|{B.G1T}"]
    for a in S.ARMS:
        t = B.SMK[a]; dirs[t] = os.path.join(d, a)
        args = {**common_args, "tag": t, "u2_local_codebook_npz": B.NPZ["flickr25k_base"], "u2_sphere_local": "True",
                "text_code_kl_target": "caption_centroid" if a == "U2TP" else "own_text"}
        if drop_sphere_arg and a == "U2TP":
            args.pop("u2_sphere_local")
        write_run(dirs[t], args, base_rows)
        meta = {"sha256": "x", "path": B.NPZ["flickr25k_base"]}
        if sphere_meta or a != "U2TP":
            meta.update({"sphere_local": True, "scale": S.SCALE})
        json.dump(meta, open(os.path.join(dirs[t], "u2_codebook.json"), "w"))
        json.dump(usage_json([12, 14, 10, 16], usage_sphere, slots), open(os.path.join(B.U2O, f"usage_init_{a}.json"), "w"))
        json.dump(usage_json(used[a], usage_sphere, slots if a == "U2TP" else 4), open(os.path.join(B.U2O, f"usage_smoke_{a}.json"), "w"))
        cells.append(f"{rc_T if a == 'U2T' else 0}|{t}")
    open(os.path.join(B.U2O, "cells.txt"), "w").write("\n".join(cells) + "\n")
    B.rdir = lambda t: dirs.get(t); B.provenance_ok = lambda dd, g: True
    rc = quiet(S.check_gates)
    okf = os.path.isfile(os.path.join(B.OUT, "gates_ok.json")); rep = json.load(open(os.path.join(B.OUT, "gates_report.json")))
    print(f"case {name}: rc {rc} gates_ok {'written' if okf else 'absent'} admitted {rep['admitted']}")
    return rc, okf, rep


HI, LO = [40, 40, 40, 40], [10, 40, 40, 40]
rc, okf, rep = gate_case("GA", {"U2T": HI, "U2TP": HI}); expect("GA both admitted", rc == 0 and okf and rep["admitted"] == ["U2T", "U2TP"] and S.admitted() == ["U2T", "U2TP"])
rc, okf, rep = gate_case("GB", {"U2T": LO, "U2TP": HI})
expect("GB only U2TP admitted", rc == 0 and okf and rep["admitted"] == ["U2TP"] and S.admitted() == ["U2TP"] and rep["arms"]["U2T"] == {"usage_ok": False, "admitted": False})
gb_out = B.OUT
rc, okf, rep = gate_case("GC", {"U2T": LO, "U2TP": [31, 40, 40, 40]}); expect("GC none admitted: exit 1, no gates_ok.json", rc == 1 and not okf and rep["admitted"] == [] and S.admitted() is None)
rc, okf, rep = gate_case("GD", {"U2T": HI, "U2TP": HI}, rc_T=1); expect("GD a failed smoke process stops both arms", rc == 1 and not okf and rep["admitted"] == [] and rep["arms"]["U2TP"]["usage_ok"] is True)
rc, okf, rep = gate_case("GE", {"U2T": HI, "U2TP": HI}, g1_diff=True); expect("GE G1 identity difference stops both arms", rc == 1 and not okf)
rc, okf, rep = gate_case("GF", {"U2T": HI, "U2TP": HI}, sphere_meta=False); expect("GF missing sphere metadata stops both arms", rc == 1 and not okf)
rc, okf, rep = gate_case("GG", {"U2T": HI, "U2TP": HI}, usage_sphere=False); expect("GG usage measured without the sphere stops both arms", rc == 1 and not okf)
rc, okf, rep = gate_case("GH", {"U2T": HI, "U2TP": HI}, slots=3); expect("GH a usage file with 3 local slots stops both arms", rc == 1 and not okf)
rc, okf, rep = gate_case("GI", {"U2T": HI, "U2TP": HI}, drop_sphere_arg=True)
expect("GI a smoke without the u2_sphere_local argument is refused", rc == 1 and not okf and rep["common"]["smoke U2TP args = G1 + arm flags only (sphere on)"] is False)
B.OUT = gb_out; good = json.load(open(os.path.join(gb_out, "gates_ok.json")))
for label, mut in (("a common check false", lambda g: g["common"].__setitem__(next(iter(g["common"])), False)), ("common_ok false", lambda g: g.__setitem__("common_ok", False)),
                   ("version v2", lambda g: g.__setitem__("version", "v2")), ("admitted arm without usage_ok", lambda g: (g["admitted"].insert(0, "U2T"), g["arms"]["U2T"].__setitem__("admitted", True))),
                   ("empty admitted", lambda g: g.__setitem__("admitted", []))):
    g = json.loads(json.dumps(good)); mut(g); json.dump(g, open(os.path.join(gb_out, "gates_ok.json"), "w"))
    expect(f"GT tampered gates_ok.json ({label}) is refused", S.admitted() is None)
json.dump(good, open(os.path.join(gb_out, "gates_ok.json"), "w")); expect("GT the untampered file is accepted again", S.admitted() == ["U2TP"])


# ------------------------------------------------------------------ summary fixtures
def gates_ok(adm):
    return {"version": "v3", "rule": "armwise", "common": {"synthetic": True}, "common_ok": True, "admitted": adm,
            "arms": {a: {"usage_ok": a in adm, "admitted": a in adm} for a in S.ARMS}}


def readings(adm, cur_count=500, miss_near=None, t_e1=.30):
    called = []

    def near(arm, g, s):
        called.append(arm)
        if arm == miss_near:
            return None
        e1 = .20 if arm == "CURRENT" else (t_e1 if arm == "U2T" else .30)
        cnt = cur_count if arm == "CURRENT" else 10 ** 4
        return {i: {"axis": f"ax{i}", "E1": e1 + .001 * (s - 42), "N1": .60, "U1": .02, "U1_count": cnt, "share_pairs": 1000, "pairs": 10 ** 6, "bd": {}} for i in range(4)}

    def coll(arm, g, s):
        called.append(arm)
        return {"U_over_N": .5, "pair_collision": 1e-3, "unrelated_pair_collision": .010, "unrelated_colliding_pairs": cur_count if arm == "CURRENT" else 10 ** 4}

    B.near = near; B.coll = coll
    B.dec = lambda arm, g, s: (called.append(arm), {"AP": [.5] * 4, "cov": [.9] * 4, "raw": {}})[1]
    B.mid = lambda arm, g, s: (called.append(arm), .70)[1]
    B.s4 = lambda arm, g, s: (called.append(arm), .30)[1]
    S.usage = lambda g, arms: (called.extend(arms), {a: {"slots": {str(m): {"used": 40, "perplexity": 20.0} for m in range(1, 5)}} for a in arms})[1]
    B.positive_controls = lambda: {"synthetic readings (regression)": True}
    return called


def summ(name, adm, write_gate=True, dirty=None, **kw):
    called = readings(adm, **kw)
    with tempfile.TemporaryDirectory() as d:
        B.OUT = d
        if write_gate:
            json.dump(gates_ok(adm), open(os.path.join(d, "gates_ok.json"), "w"))
        if dirty:
            os.makedirs(os.path.join(d, dirty, "near"))
        rc = quiet(S.summary)
        md = open(os.path.join(d, "SUMMARY_U2.md")).read() if os.path.isfile(os.path.join(d, "SUMMARY_U2.md")) else None
        js = json.load(open(os.path.join(d, "summary_u2.json"))) if os.path.isfile(os.path.join(d, "summary_u2.json")) else None
    st = {a: js["verdict"][a]["state"] for a in S.ARMS} if js else None
    print(f"case {name}: rc {rc} states {st} candidate {js['candidate'] if js else None}")
    return rc, st, js, md, set(called)


rc, st, js, md, c = summ("SA", ["U2T", "U2TP"])
expect("SA both admitted and passing -> candidate U2TP, added effect evaluated", rc == 0 and st == {"U2T": "PASS", "U2TP": "PASS"} and js["candidate"] == "U2TP"
       and js["added_effect_U2TP_minus_U2T"]["state"] in ("shown", "not shown") and js["not_admitted"] == [])
rc, st, js, md, c = summ("SB", ["U2TP"])
expect("SB absent arm is NOT ADMITTED, never PASS; candidate is the admitted passing arm", rc == 0 and st == {"U2T": "NOT ADMITTED", "U2TP": "PASS"}
       and js["verdict"]["U2T"]["pass"] is False and js["candidate"] == "U2TP" and js["not_admitted"] == ["U2T"])
expect("SB added effect is NOT ESTABLISHED, not a value", js["added_effect_U2TP_minus_U2T"]["shown"] is None and "NOT ESTABLISHED" in js["added_effect_U2TP_minus_U2T"]["state"]
       and "Added effect U2TP - U2T: NOT ESTABLISHED" in md and "U2T: NOT ADMITTED" in md and "not admitted" in md)
expect("SB no reader is called for the absent arm; no reading of it in the json", "U2T" not in c and all("U2T" not in js["groups"][g]["arms"] for g in S.GROUPS))
rc, st, js, md, c = summ("SC", ["U2TP"], cur_count=10)
expect("SC harm untestable -> NOT ESTABLISHED, no candidate", rc == 0 and st == {"U2T": "NOT ADMITTED", "U2TP": "NOT ESTABLISHED"} and js["candidate"] is None)
rc, st, js, md, c = summ("SD", ["U2TP"], dirty="U2T")
expect("SD outputs of a non-admitted arm -> INCOMPLETE", rc == 1 and js is None and md is not None and "INCOMPLETE" in md and "not admitted" in md)
rc, st, js, md, c = summ("SE", ["U2TP"], miss_near="U2TP")
expect("SE a missing reading of an admitted arm -> INCOMPLETE", rc == 1 and js is None and "INCOMPLETE" in md and "Missing" in md)
rc, st, js, md, c = summ("SF", ["U2TP"], write_gate=False)
expect("SF no gates_ok.json -> exit 1, nothing written, no reader called", rc == 1 and js is None and md is None and not c)
rc, st, js, md, c = summ("SH", ["U2T"], t_e1=.20)
expect("SH only U2T admitted and failing -> FAIL, no candidate, U2TP NOT ADMITTED", rc == 0 and st == {"U2T": "FAIL", "U2TP": "NOT ADMITTED"} and js["candidate"] is None and "U2TP" not in c)
print("REGRESSION", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
