"""Stage-TE SR precheck (2026-12-12; PREREGISTRATION_TE.md section 6). CPU only; no training, no extraction, no new scoring. Read-only on
stageTE / stageTF / stageTW and the run dirs; every written file goes to a fresh scratch directory argv[1] (must not exist). Run inside
stageSR/v22_check/run_sandboxed.sh. Prints one line per expectation; exit 0 only if every expectation holds.
  S  source identity: every function of te_results.py that is not one of the declared changes (choose, score_p, md, main; new
     sparseness_key, tf_curve) has the same source text as stageTF/sr/tf_results.py v2; the shared constants are equal.
  W  whole-path replay on the REAL stage-TF SR outputs: te_results with NBS = (BU0TFS, BU0TFD), O = stageTF/sr/out, SCORE_TAG = TF and
     the layer-1 table TABLE_TF.json reproduces TF_RESULTS_20261211.json exactly (evidence, problems, decision incl. reasons and
     sensitivity, sparsity_layer1, response_curve_tw, bu0_cross_check, da); a perturbed copy is detected by the same comparison.
  A  four-neighbour alias on the real evidence: AD := BD := the TF S evidence, AU := BU := the TF D evidence; decide() with the four TE
     arms gives for every dataset / endpoint the rule record of the aliased TF arm, all four not admissible, choice retained with the four
     statuses named; md() renders the full report (TE arm names, TF curve columns) without an exception.
  C  choose() on synthetic four-neighbour evidence: none / one / clear at P / worst-axis = min over axes / P tie (within 1e-4) -> L /
     P and L tie -> lower k / full tie -> order AD, BD, AU, BU / narrowing (an arm dropped at P never wins at L or by k) / boundary
     9e-5 tie vs 1.1e-4 clear / missing P input -> retained / missing k -> retained; decide() wiring with rule stubbed (main choice and
     the 'P admission, P/L tie-break' sensitivity both go through the same choose).
  K  mutation battery (copies of te_results.py source executed in memory; the file is never written): each mutant must fail its
     declared case(s) in C: no narrowing, sparser reversed, order reversed, TIE 0, missing-k fall-through, worst = max.
  M  te_sr_manifest.build() with ARMS / WINDOW patched to the TF arms (module copy) on the real TF runs == the 54 entries of
     stageTF/sr/tf_sr_manifest.json; a TF run offered as a TE arm is refused on the window; the real TE build refuses now (no TE runs);
     the 90-entry count and the five-code scoring line are the declared ones.
  P  make_te_sr_pins.main() on a scratch B (own files copied, manifest = the replayed TF manifest with out_npz moved to scratch): writes
     PINS_TESR.json / .txt, the .txt verifies with sha256sum --check; tf_sr_check.py static on that manifest + PINS: all 54 entries ok;
     a wrong manifest sha is refused.
Usage: CUDA_VISIBLE_DEVICES= python -I -B precheck_te_sr.py <new scratch dir>"""
import contextlib
import copy
import hashlib
import importlib.util
import inspect
import io
import json
import os
import shutil
import subprocess
import sys
import types

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
B = os.path.join(TD, "stageTE", "sr")
FB = os.path.join(TD, "stageTF", "sr")
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
SCR = sys.argv[1]
os.makedirs(SCR, exist_ok=False)
res = []


def expect(name, cond):
    res.append(bool(cond))
    print(("OK  " if cond else "BAD ") + name, flush=True)


def mod(n, p):
    s = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def canon(x):
    return json.dumps(json.loads(json.dumps(x, allow_nan=True)), sort_keys=True, allow_nan=True)


TE_SRC = open(os.path.join(B, "te_results.py")).read()
TE = mod("te_results_pc", os.path.join(B, "te_results.py"))
TF = mod("tf_results_pc", os.path.join(FB, "tf_results.py"))
GF = mod("gen_tf_pc", os.path.join(TD, "stageTF", "gen_tf.py"))
GE = mod("gen_te_pc", os.path.join(TD, "stageTE", "gen_te.py"))
TE_ARMS = ("BU0TEAD", "BU0TEAU", "BU0TEBD", "BU0TEBU")

# ---------------------------------------------------------------- S source identity
fe = {n for n, v in vars(TE).items() if isinstance(v, types.FunctionType) and v.__module__ == TE.__name__}
ff = {n for n, v in vars(TF).items() if isinstance(v, types.FunctionType) and v.__module__ == TF.__name__}
differ = sorted(n for n in fe & ff if inspect.getsource(getattr(TE, n)) != inspect.getsource(getattr(TF, n)))
expect(f"S1 functions changed vs tf_results v2 = the declared ones: {differ}", differ == ["choose", "main", "md", "score_p"])
expect(f"S2 functions new in te_results = sparseness_key, tf_curve: {sorted(fe - ff)}; none dropped: {sorted(ff - fe)}",
       sorted(fe - ff) == ["sparseness_key", "tf_curve"] and not (ff - fe))
same_c = all(getattr(TE, c) == getattr(TF, c) for c in ("SEEDS", "DS", "EP", "OWN", "LOCAL", "TIE", "VARIANTS", "TWR", "Q2", "TABTW"))
expect("S3 shared constants equal (SEEDS DS EP OWN LOCAL TIE VARIANTS TWR Q2 TABTW)", same_c)
expect(f"S4 TE constants: NBS {TE.NBS}, ORDER {TE.ORDER}, SCORE_TAG {TE.SCORE_TAG}, O under stageTE/sr",
       TE.NBS == TE_ARMS and TE.ORDER == ("BU0TEAD", "BU0TEBD", "BU0TEAU", "BU0TEBU") and TE.SCORE_TAG == "TE"
       and TE.O == os.path.join(B, "out") and tuple(GE.ARMS) == TE_ARMS)

# ---------------------------------------------------------------- W whole-path replay on the real TF outputs
TFR = json.load(open(os.path.join(FB, "TF_RESULTS_20261211.json")))
TAB = json.load(open(os.path.join(TD, "stageTF", "out", "table", "TABLE_TF.json")))
TE.NBS, TE.O, TE.SCORE_TAG = ("BU0TFS", "BU0TFD"), os.path.join(FB, "out"), "TF"
ev, problems = TE.evidence(TAB)
rep = {"evidence": ev, "problems": problems, "decision": TE.decide(ev),
       "sparsity_layer1": {nb: {end: TAB["results"][nb][end]["sparsity"] for end in ("P", "L")} for nb in TE.NBS},
       "response_curve_tw": TE.tw_curve(), "bu0_cross_check": TE.bu0_cross_check(ev), "da": TE.da()}
for k, v in rep.items():
    expect(f"W1 replay on the real TF outputs: {k} == TF_RESULTS_20261211.json", canon(v) == canon(TFR[k]))
expect("W2 the replayed decisions are the recorded ones: COCO / NUS / Flickr retained",
       [rep["decision"][d]["choice"] for d in ("coco", "nus", "flickr")] == ["retained"] * 3)
pert = copy.deepcopy(rep["evidence"])
pert["flickr"]["L"]["axes"]["scene"]["own_ap_BU0TFD"][1] += 1e-12
expect("W3 the comparison detects a 1e-12 change in one stored value", canon(pert) != canon(TFR["evidence"]))
tfr_rule = {d: TFR["decision"][d]["rule"] for d in ("coco", "nus", "flickr")}
tfr_status = {d: TFR["decision"][d]["status"] for d in ("coco", "nus", "flickr")}

# ---------------------------------------------------------------- A four-neighbour alias on the real evidence
ALIAS = {"BU0TEAD": "BU0TFS", "BU0TEBD": "BU0TFS", "BU0TEAU": "BU0TFD", "BU0TEBU": "BU0TFD"}


def alias_ev(ev):
    out = copy.deepcopy(ev)
    for d in out:
        for end in out[d]:
            E = out[d][end]
            for ax in E["axes"].values():
                for key in list(ax):
                    for te_arm, tf_arm in ALIAS.items():
                        if key.endswith("_" + tf_arm):
                            ax[key[: -len(tf_arm)] + te_arm] = copy.deepcopy(ax[key])
            for part in ("retrieval_guard", "allocation", "legacy_biog"):
                for te_arm, tf_arm in ALIAS.items():
                    if tf_arm in E[part]:
                        E[part][te_arm] = copy.deepcopy(E[part][tf_arm])
    return out


TE.NBS = TE_ARMS
ev4 = alias_ev(ev)
dec4 = TE.decide(ev4)
ok_rec = all(canon(dec4[d]["rule"][a]) == canon(tfr_rule[d][ALIAS[a]]) for d in dec4 for a in TE_ARMS)
expect("A1 four aliased neighbours: every rule record (P and L) == the aliased TF arm's record", ok_rec)
ok_st = all(dec4[d]["status"][a] == tfr_status[d][ALIAS[a]] for d in dec4 for a in TE_ARMS)
expect(f"A2 statuses == the aliased TF statuses; choices {[dec4[d]['choice'] for d in dec4]}",
       ok_st and all(dec4[d]["choice"] == "retained" for d in dec4))
expect("A3 the retained reason names all four neighbours with their status",
       all(all(f"{a}: {dec4[d]['status'][a]}" in dec4[d]["why"] for a in TE_ARMS) for d in dec4))
sp4 = {a: {end: TAB["results"][ALIAS[a]][end]["sparsity"] for end in ("P", "L")} for a in TE_ARMS}
out4 = {"prereg": "stageTE/PREREGISTRATION_TE.md", "windows": {"BU0": GE.WINDOW, **GE.ARM_WINDOW}, "inputs": {}, "this_sha256": "x",
        "problems": problems, "evidence": ev4, "decision": dec4, "sparsity_layer1": sp4, "response_curve_tw": TE.tw_curve(),
        "response_curve_tf": TE.tf_curve(), "bu0_cross_check": TE.bu0_cross_check(ev4), "da": TE.da()}
try:
    md4 = TE.md(out4)
    md_ok = all(x in md4 for x in TE_ARMS) and "TF S" in md4 and "TF D" in md4
    md_err = ""
except Exception as ex:
    md_ok, md_err = False, f"{type(ex).__name__}: {ex}"
expect(f"A4 md() renders the four-neighbour report (arm names and TF curve columns present) {md_err}", md_ok)
if md_ok:
    open(os.path.join(SCR, "alias_report.md"), "w").write(md4)
tfc = TE.tf_curve()
expect("A5 tf_curve(): val k of TF S < BU0 < TF D at P on every dataset (the stored TF k ordering)",
       all(tfc[f"{d}|P"]["BU0TFS"]["val_mean_effective_k"] < TE.mean(TFR["evidence"][d]["P"]["allocation"]["BU0"]["val_routing_mean_effective_k"])
           < tfc[f"{d}|P"]["BU0TFD"]["val_mean_effective_k"] for d in ("coco", "nus", "flickr")))


# ---------------------------------------------------------------- C synthetic choose cases
def mk(P, L=None, k=None):
    """P / L: {arm: [delta per axis] or None}; k: {arm: k or None}. Two axes; BU0 own AP .5."""
    L = L if L is not None else {a: [0.0, 0.0] for a in P}
    k = k if k is not None else {a: 3.0 for a in P}
    ev = {}
    for end, D in (("P", P), ("L", L)):
        E = {"axes": {}, "allocation": {}}
        for i, ax in enumerate(("x", "y")):
            a = {"own_ap_BU0": [0.5, 0.5, 0.5]}
            for arm in TE_ARMS:
                d = D.get(arm)
                a[f"own_ap_{arm}"] = [None, None, None] if d is None else [0.5 + d[i]] * 3
            E["axes"][ax] = a
        for arm in TE_ARMS:
            E["allocation"][arm] = {"val_routing_mean_effective_k": [None] * 3 if k.get(arm) is None else [k[arm]] * 3}
        ev[end] = E
    return ev


Z = [0.0, 0.0]
CASES = {
    "none": ({}, mk({a: Z for a in TE_ARMS}), "retained"),
    "one": ({"BU0TEBU"}, mk({a: Z for a in TE_ARMS}), "BU0TEBU"),
    "clear_P": ({"BU0TEAD", "BU0TEAU"}, mk({"BU0TEAD": [0.01, 0.02], "BU0TEAU": [0.002, 0.003]}), "BU0TEAD"),
    "worst_is_min": ({"BU0TEAD", "BU0TEAU"}, mk({"BU0TEAD": [0.05, -0.01], "BU0TEAU": [0.003, 0.002]}), "BU0TEAU"),
    "P_tie_L": ({"BU0TEAD", "BU0TEBU"}, mk({"BU0TEAD": [0.00205, 0.01], "BU0TEBU": [0.002, 0.01]},
                                          {"BU0TEAD": [0.001, 0.01], "BU0TEBU": [0.004, 0.01]}), "BU0TEBU"),
    "PL_tie_k": ({"BU0TEAU", "BU0TEBU"}, mk({"BU0TEAU": [0.003, 0.01], "BU0TEBU": [0.003, 0.01]},
                                           {"BU0TEAU": [0.002, 0.01], "BU0TEBU": [0.002, 0.01]}, {"BU0TEAU": 2.9, "BU0TEBU": 3.1}), "BU0TEAU"),
    "full_tie_order_AU_BU": ({"BU0TEAU", "BU0TEBU"}, mk({"BU0TEAU": Z, "BU0TEBU": Z}, None, {"BU0TEAU": 3.0, "BU0TEBU": 3.0}), "BU0TEAU"),
    "full_tie_order_BD_BU": ({"BU0TEBD", "BU0TEBU"}, mk({"BU0TEBD": Z, "BU0TEBU": Z}, None, {"BU0TEBD": 3.0, "BU0TEBU": 3.0}), "BU0TEBD"),
    "full_tie_order_all": (set(TE_ARMS), mk({a: Z for a in TE_ARMS}, None, {a: 3.0 for a in TE_ARMS}), "BU0TEAD"),
    "narrow_P_then_L": ({"BU0TEAD", "BU0TEBD", "BU0TEAU"},
                        mk({"BU0TEAD": [0.005, 0.01], "BU0TEBD": [0.00505, 0.01], "BU0TEAU": [0.003, 0.01]},
                           {"BU0TEAD": [0.005, 0.01], "BU0TEBD": [0.006, 0.01], "BU0TEAU": [0.02, 0.03]}), "BU0TEBD"),
    "narrow_L_then_k": ({"BU0TEAD", "BU0TEAU", "BU0TEBU"},
                        mk({"BU0TEAD": [0.003, 0.01], "BU0TEAU": [0.003, 0.01], "BU0TEBU": [0.00302, 0.01]},
                           {"BU0TEAD": [0.001, 0.01], "BU0TEAU": [0.004, 0.01], "BU0TEBU": [0.00405, 0.01]},
                           {"BU0TEAD": 2.0, "BU0TEAU": 3.0, "BU0TEBU": 2.8}), "BU0TEBU"),
    "boundary_tie_9e-5": ({"BU0TEAD", "BU0TEBU"}, mk({"BU0TEAD": [0.0030, 0.01], "BU0TEBU": [0.00309, 0.01]},
                                                    {"BU0TEAD": [0.005, 0.01], "BU0TEBU": [0.001, 0.01]}), "BU0TEAD"),
    "boundary_clear_1.1e-4": ({"BU0TEAD", "BU0TEBU"}, mk({"BU0TEAD": [0.0030, 0.01], "BU0TEBU": [0.00311, 0.01]},
                                                        {"BU0TEAD": [0.005, 0.01], "BU0TEBU": [0.001, 0.01]}), "BU0TEBU"),
    "missing_P": ({"BU0TEAD", "BU0TEAU"}, mk({"BU0TEAD": [0.01, 0.01], "BU0TEAU": None}), "retained"),
    "missing_k": ({"BU0TEAD", "BU0TEAU"}, mk({"BU0TEAD": Z, "BU0TEAU": Z}, None, {"BU0TEAD": 3.0, "BU0TEAU": None}), "retained"),
}
WHY = {"none": "no neighbour satisfied", "one": "only admissible", "clear_P": "at P", "P_tie_L": "at L", "PL_tie_k": "sparser",
       "full_tie_order_all": "fixed order", "narrow_P_then_L": "at L", "narrow_L_then_k": "sparser", "missing_P": "missing at P",
       "missing_k": "sparseness step"}


def run_cases(M):
    M.NBS = TE_ARMS
    out = {}
    for name, (adm_set, evb, want) in CASES.items():
        try:
            ch, why = M.choose({a: a in adm_set for a in TE_ARMS}, evb)
            out[name] = (ch == want and (name not in WHY or WHY[name] in why), ch, why)
        except Exception as ex:
            out[name] = (False, f"{type(ex).__name__}", str(ex)[:120])
    return out


base = run_cases(TE)
for name, (ok, ch, why) in base.items():
    expect(f"C1 choose case {name}: {ch} ({why[:110]})", ok)

# decide() wiring with rule stubbed: all four pass at P and L -> the main choice and the P-admission sensitivity use the same choose
real_rule = TE.rule
TE.rule = lambda E, nb: {"R1": True, "R2": True, "R3": True, "R4": True, "R5": True, "not_established": [], "pass": True, "failing": []}
evw = CASES["narrow_P_then_L"][1]
evw_all = mk({"BU0TEAD": [0.005, 0.01], "BU0TEBD": [0.00505, 0.01], "BU0TEAU": [0.003, 0.01], "BU0TEBU": [0.001, 0.01]},
             {"BU0TEAD": [0.005, 0.01], "BU0TEBD": [0.006, 0.01], "BU0TEAU": [0.02, 0.03], "BU0TEBU": [0.05, 0.05]})
dw = TE.decide({"coco": evw_all, "nus": evw_all, "flickr": evw_all})
TE.rule = real_rule
expect(f"C2 decide() wiring (rule stubbed to pass): main {dw['coco']['choice']}, 'P admission, P/L tie-break' "
       f"{dw['coco']['sensitivity']['P admission, P/L tie-break']['choice']}, 'drop R3' {dw['coco']['sensitivity']['drop R3']['choice']}",
       all(dw[d]["choice"] == "BU0TEBD" and dw[d]["sensitivity"]["P admission, P/L tie-break"]["choice"] == "BU0TEBD"
           and dw[d]["sensitivity"]["drop R3"]["choice"] == "BU0TEBD" for d in dw))

# ---------------------------------------------------------------- K mutation battery (in-memory copies)
MUTANTS = {
    "no_narrowing": ("        cand = top\n", "        pass\n", {"narrow_P_then_L"}),
    "sparser_reversed": ("    lo = min(k.values())\n", "    lo = max(k.values())\n", {"PL_tie_k"}),
    "order_reversed": ("    for nb in ORDER:\n", "    for nb in reversed(ORDER):\n", {"full_tie_order_AU_BU", "full_tie_order_all"}),
    "tie_zero": ("TIE = 1e-4\n", "TIE = 0.0\n", {"P_tie_L", "boundary_tie_9e-5"}),
    "missing_k_falls_through": ('    if any(v is None for v in k.values()):\n        return "retained", "tie-break input missing at the sparseness step',
                                '    if False:\n        return "retained", "tie-break input missing at the sparseness step', {"missing_k"}),
    "worst_is_max": ("    return min(vals) if vals else None\n", "    return max(vals) if vals else None\n", {"worst_is_min"}),
}
for name, (old, new, must_fail) in MUTANTS.items():
    n_occ = TE_SRC.count(old)
    if n_occ != 1:
        expect(f"K mutant {name}: target text found exactly once (found {n_occ})", False)
        continue
    m = types.ModuleType(f"te_mut_{name}")
    m.__file__ = os.path.join(B, "te_results.py")
    exec(compile(TE_SRC.replace(old, new), m.__file__, "exec"), m.__dict__)
    r = run_cases(m)
    failed = {k for k, v in r.items() if not v[0]}
    expect(f"K mutant {name}: declared case(s) {sorted(must_fail)} fail (failing: {sorted(failed)})", must_fail <= failed)

# ---------------------------------------------------------------- M manifest replay on the real TF runs
MM = mod("te_sr_manifest_pc", os.path.join(B, "te_sr_manifest.py"))
expect(f"M1 TE manifest constants: ARMS {[a for a, _t, _m in MM.ARMS]}, N_ENTRIES {MM.N_ENTRIES}, families {sorted(MM.FAMILIES)}, "
       "windows = gen_te", [a for a, _t, _m in MM.ARMS] == ["BU0", *TE_ARMS] and MM.N_ENTRIES == 90 == 3 * 2 * 5 * 3
       and sorted(MM.FAMILIES) == ["AD", "AU", "BD", "BU"]
       and MM.WINDOW == {"BU0": dict(GE.WINDOW), **{a: dict(GE.ARM_WINDOW[a]) for a in TE_ARMS}})
try:
    with contextlib.redirect_stdout(io.StringIO()):
        MM.build()
    real_refused = False
    real_msg = "built"
except SystemExit as ex:
    real_refused, real_msg = True, str(ex)
expect(f"M2 the real TE build refuses now, before any TE run exists ({real_msg[:100]})", real_refused and "run dirs" in real_msg)
MM.ARMS = (("BU0", "BU0", "top1"), ("BU0TFS", "BU0TFS", "top1"), ("BU0TFD", "BU0TFD", "top1"))
MM.WINDOW = {"BU0": dict(GF.WINDOW), **{a: dict(GF.ARM_WINDOW[a]) for a in ("BU0TFS", "BU0TFD")}}
TFM = json.load(open(os.path.join(FB, "tf_sr_manifest.json")))
with contextlib.redirect_stdout(io.StringIO()):
    try:
        man = MM.build(out_codes=os.path.join(FB, "out", "codes"))
        merr = ""
    except (SystemExit, AssertionError) as ex:
        man, merr = None, f"{type(ex).__name__}: {ex}"
expect(f"M3 te_sr_manifest.build() with the TF arms on the real TF runs: entries == the 54 of tf_sr_manifest.json {merr}",
       man is not None and len(man["entries"]) == 54 and canon(man["entries"]) == canon(TFM["entries"]))
MM.WINDOW = {"BU0": dict(GE.WINDOW), **{a: dict(GE.ARM_WINDOW[a]) for a in TE_ARMS}}
d_tfs = MM.run_dir("flickr", "td1_flickr_V6fK64apG0PSBU0TFS_N59_s42")
try:
    MM.entry("flickr", "BU0TEAD", 42, 9, d_tfs, mix="top1")
    neg_ok, neg_msg = False, "accepted"
except SystemExit as ex:
    neg_ok, neg_msg = "window" in str(ex), str(ex)
expect(f"M4 the real TF S Flickr run offered as BU0TEAD is refused on the window ({neg_msg[-110:]})", neg_ok)
sh = open(os.path.join(B, "run_te_sr.sh")).read()
expect("M5 run_te_sr.sh scores five codes (BU0TEAD BU0TEAU BU0TEBD BU0TEBU BU0) into <ds>_TE_vs_BU0_s<seed>.json, the D-a loop covers "
       "BU0 + four arms, and the TF checker / pair tools are called from stageTF/sr",
       "BU0TEAD BU0TEAU BU0TEBD BU0TEBU BU0" in sh and "_TE_vs_BU0_s" in sh and '$TFB/tf_sr_check.py' in sh and "tf_pairs.py" in sh
       and "for arm in BU0 BU0TEAD BU0TEAU BU0TEBD BU0TEBU" in sh)

# ---------------------------------------------------------------- P pin builder on a scratch B + static identity
PB = mod("make_te_sr_pins_pc", os.path.join(B, "make_te_sr_pins.py"))
sB = os.path.join(SCR, "stageTE", "sr")
os.makedirs(os.path.join(sB, "precheck"))
for f in PB.OWN:
    src, dst = os.path.normpath(os.path.join(B, f)), os.path.normpath(os.path.join(sB, f))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if f == "precheck/precheck_te_sr.out":
        open(dst, "w").write("placeholder for the precheck replay (the real .out is written by this run)\n")
    else:
        shutil.copyfile(src, dst)
man_s = copy.deepcopy(man)
for e in man_s["entries"]:
    e["out_npz"] = e["out_npz"].replace(os.path.join(FB, "out"), os.path.join(sB, "out"))
mp = os.path.join(sB, "te_sr_manifest.json")
json.dump(man_s, open(mp, "x"), indent=1)
PB.B = sB
b = io.StringIO()
with contextlib.redirect_stdout(b), contextlib.redirect_stderr(b):
    prc = PB.main()
txt, js = os.path.join(sB, "PINS_TESR.txt"), os.path.join(sB, "PINS_TESR.json")
expect(f"P1 make_te_sr_pins.main() on the scratch B rc {prc} ({b.getvalue().strip().splitlines()[-1][:120] if b.getvalue() else ''})",
       prc == 0 and os.path.isfile(txt) and os.path.isfile(js))
if prc == 0:
    r = subprocess.run(["sha256sum", "--check", "--strict", "--quiet", txt], cwd="/", capture_output=True, text=True, timeout=1800)
    rec = json.load(open(js))
    expect(f"P2 scratch PINS_TESR.txt verifies (rc {r.returncode}); JSON: {rec['n_sources']} sources, {rec['n_data']} data, "
           f"{rec['fixed_cache_paths_from_bi']} fixed cache paths, manifest sha recorded, no source changed since PINS_TWSR",
           r.returncode == 0 and rec["manifest_sha256"] == sha(mp) and rec["fixed_cache_paths_from_bi"] == 48
           and rec["sources_changed_since_twsr_pins"] == [])
    r = subprocess.run([PY, "-I", os.path.join(FB, "tf_sr_check.py"), "static", mp, sha(mp), txt], capture_output=True, text=True, timeout=1800)
    expect(f"P3 tf_sr_check.py static on the replayed manifest + scratch PINS_TESR: rc {r.returncode} "
           f"({(r.stdout + r.stderr).strip().splitlines()[-1][:120]})", r.returncode == 0 and "all 54 entries ok" in r.stdout + r.stderr)
    r = subprocess.run([PY, "-I", os.path.join(FB, "tf_sr_check.py"), "static", mp, "0" * 64, txt], capture_output=True, text=True, timeout=600)
    expect(f"P4 the same static call with a wrong manifest sha is refused (rc {r.returncode})", r.returncode != 0)

print(f"[precheck-te-sr] {sum(res)}/{len(res)} expectations hold")
sys.exit(0 if all(res) else 1)
