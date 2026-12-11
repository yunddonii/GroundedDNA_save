"""Stage-TE precheck of the stage tools on REAL artifacts (2026-12-12; PREREGISTRATION_TE.md section 6). CPU only; no training, no
model forward, no metric verdict. Read-only on the real runs and on stageTE / stageTF; every written file goes to a fresh scratch
directory argv[1] (must not exist). Prints one line per expectation and exits 0 only if every expectation holds.
  G  gen_te.py: check() rc 0 on the real cmds/; a scratch copy of cmds/ (module HERE redirected) passes, and the same copy with one
     command's window end changed is refused; every arm window moves exactly its declared end; the arithmetic of section 1 (tau shift
     sign: AD / BD sparser, AU / BU denser for every s in (0, .75]; uniform row keeps 4 slots on COCO / Flickr, 3 on NUS).
  C  check_te.py on the stage-TF runs (real files): check_args of BU0TFS / BU0TFD Flickr s42 offered as each TE arm fails exactly the
     predicted items; scratch args copies rewritten to the TE window pass every item; a window with max 1.0 fails exactly the arm-end item
     and the mask item. check_log of the real TF logs passes; scratch log mutations fail exactly their one item (val k 4.0 passes and is
     reported in rows_at_4). entry() on the REAL TF cell (logdir stageTF/out/cells, checkpoints hashed) offered as a TE arm fails exactly
     the shared-keys args item. smoke and cells share one check_log / entry (AST).
  T  table_te.py replay: with the gen_te module patched in memory (ARMS = the TF arms, arm_tag = gen_tf.arm_tag, SPARSER = TF), cell /
     verdict / sparsity on the real TF runs equal stageTF/out/table/TABLE_TF.json exactly.
  R  run_te.sh: the SMOKE_OK gate heredoc (extracted) admits a positive scratch record and refuses 9 mutants; the record writer's arm list
     equals the gate's; lane i runs queue i then i + 6 with queues (arm, seed) in the order AD, AU, BD, BU x 42, 43, 44; bash -n of
     run_te.sh, chain_te.sh, make_pins_te.sh, sr/run_te_sr.sh; the chain's downstream outputs are absent now.
Usage: CUDA_VISIBLE_DEVICES= python -I -B precheck_te_stage.py <new scratch dir>"""
import ast
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import contextlib

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
L = os.path.join(TD, "stageTE")
F = os.path.join(TD, "stageTF")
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


GE = mod("gen_te_pc", os.path.join(L, "gen_te.py"))
GF = mod("gen_tf_pc", os.path.join(F, "gen_tf.py"))
C = mod("check_te_pc", os.path.join(L, "check_te.py"))

# ---------------------------------------------------------------- G gen_te
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = GE.check()
expect(f"G1 gen_te.check() on the real cmds/ rc 0 ({buf.getvalue().strip()})", rc == 0 and "check OK 40 commands" in buf.getvalue())
gscr = os.path.join(SCR, "gen")
shutil.copytree(os.path.join(L, "cmds"), os.path.join(gscr, "cmds"))
real_here = GE.HERE
GE.HERE = gscr
with contextlib.redirect_stdout(io.StringIO()):
    rc_pos = GE.check()
expect("G2 positive control: scratch copy of cmds/ (HERE redirected) passes", rc_pos == 0)
t = GE.arm_tag("BU0TEAD", "coco", 43)
p = os.path.join(gscr, "cmds", t + ".cmd")
txt = open(p).read()
assert txt.count("--routing_adaptive_topp_max 0.95") == 1
open(p, "w").write(txt.replace("--routing_adaptive_topp_max 0.95", "--routing_adaptive_topp_max 0.9"))
b2 = io.StringIO()
with contextlib.redirect_stdout(b2):
    rc_neg = GE.check()
expect(f"G3 negative: the same copy with {t} max .95 -> .9 is refused ({b2.getvalue().strip().splitlines()[0]})",
       rc_neg == 1 and f"differs from the generator: {t}" in b2.getvalue())
GE.HERE = real_here
ends = all(GE.one_end(a, ds) and len(GE.arm_shared_change(a, ds)) == 1 for a in GE.ARMS for ds in GE.STEM)
expect("G4 every arm window moves exactly its declared end (one_end, one shared change)", ends)
grid = [i / 100 for i in range(1, 76)]
sign_ok = True
keep = {}
for ds in GE.STEM:
    a0, b0 = (float(x) for x in GE.WINDOW[ds])
    for arm in GE.ARMS:
        a1, b1 = (float(x) for x in GE.ARM_WINDOW[arm][ds])
        sparser = arm in ("BU0TEAD", "BU0TEBD")
        for s in grid:
            d = (a1 + s * (b1 - a1)) - (a0 + s * (b0 - a0))
            if not ((d < 0) if sparser else (d > 0)):
                sign_ok = False
        tau_u = a1 + 0.75 * (b1 - a1)
        keep[(ds, arm)] = sum(1 for j in range(4) if j * 0.25 < tau_u)
    tau_u0 = a0 + 0.75 * (b0 - a0)
    keep[(ds, "BU0")] = sum(1 for j in range(4) if j * 0.25 < tau_u0)
expect("G5 tau shift sign over s in (0, .75]: AD / BD lower tau (sparser), AU / BU higher (denser), every dataset", sign_ok)
expect(f"G6 a uniform row keeps 4 slots on COCO / Flickr and 3 on NUS for BU0 and every TE arm ({sorted(set(keep.items()))[:3]} ...)",
       all(v == (3 if ds == "nus" else 4) for (ds, _a), v in keep.items()))

# ---------------------------------------------------------------- C check_te on the real stage-TF runs
ds, s = "flickr", 42
bu0 = C.bu0_dir(ds, s)
tf = {}
for arm in ("BU0TFS", "BU0TFD"):
    m, w = C.run_dirs(ds, GF.arm_tag(arm, ds, s))
    assert len(m) == 1 and not w, (arm, m, w)
    tf[arm] = m[0]
SH = "shared keys equal except paths / date / tag / stop (and the arm's allowed change)"
pred = {("BU0TFS", "BU0TEAD"): {SH}, ("BU0TFS", "BU0TEBD"): {SH},
        ("BU0TFS", "BU0TEAU"): {SH, "routing_adaptive_topp_min = 0.65 (BU0 0.6)"},
        ("BU0TFS", "BU0TEBU"): {SH, "routing_adaptive_topp_max = 0.99 (BU0 0.95)"},
        ("BU0TFD", "BU0TEAU"): {SH}, ("BU0TFD", "BU0TEBU"): {SH},
        ("BU0TFD", "BU0TEAD"): {SH, "routing_adaptive_topp_min = 0.55 (BU0 0.6)"},
        ("BU0TFD", "BU0TEBD"): {SH, "routing_adaptive_topp_max = 0.9 (BU0 0.95)"}}
for (src, arm), want in pred.items():
    ok, info = C.check_args(os.path.join(tf[src], "args.txt"), os.path.join(bu0, "args.txt"), True, 59, ds, arm)
    bad = {k for k, v in ok.items() if not v}
    expect(f"C1 real {src} args offered as {arm}: fails exactly {sorted(want)}", bad == want)


def rewrite_args(src, dst, repl):
    out = []
    for line in open(src):
        m = re.match(r"^([A-Za-z0-9_]+)(-+)(.*)$", line.rstrip("\n"))
        if m and m.group(1) in repl:
            line = m.group(1) + m.group(2) + repl[m.group(1)] + "\n"
        out.append(line)
    open(dst, "w").write("".join(out))


cscr = os.path.join(SCR, "check")
os.makedirs(cscr)
for src, arm, repl in (("BU0TFS", "BU0TEAD", {"routing_adaptive_topp_max": "0.95"}),
                       ("BU0TFS", "BU0TEBD", {"routing_adaptive_topp_min": "0.6"}),
                       ("BU0TFD", "BU0TEAU", {"routing_adaptive_topp_max": "0.95"}),
                       ("BU0TFD", "BU0TEBU", {"routing_adaptive_topp_min": "0.6"})):
    q = os.path.join(cscr, f"args_{src}_as_{arm}.txt")
    rewrite_args(os.path.join(tf[src], "args.txt"), q, repl)
    ok, _ = C.check_args(q, os.path.join(bu0, "args.txt"), True, 59, ds, arm)
    got = C.arg_values(q)
    expect(f"C2 scratch {src} args with the {arm} window {GE.ARM_WINDOW[arm][ds]} pass every item "
           f"(window read back {got['routing_adaptive_topp_min']}/{got['routing_adaptive_topp_max']})",
           all(ok.values()) and (got["routing_adaptive_topp_min"], got["routing_adaptive_topp_max"]) == GE.ARM_WINDOW[arm][ds])
q = os.path.join(cscr, "args_max1.txt")
rewrite_args(os.path.join(tf["BU0TFD"], "args.txt"), q, {"routing_adaptive_topp_min": "0.6", "routing_adaptive_topp_max": "1.0"})
ok, _ = C.check_args(q, os.path.join(bu0, "args.txt"), True, 59, ds, "BU0TEBU")
bad = {k for k, v in ok.items() if not v}
expect(f"C3 negative: window .6 / 1.0 offered as BU0TEBU fails exactly the arm-end and mask items: {sorted(bad)}",
       bad == {"routing_adaptive_topp_max = 0.99 (BU0 0.95)", "window 0 < min <= max < 1 (mask applied)"})
for arm in ("BU0TFS", "BU0TFD"):
    ok, info = C.check_log(os.path.join(tf[arm], "log.csv"), os.path.join(bu0, "log.csv"), True, 59)
    expect(f"C4 real {arm} log.csv vs BU0 passes every log item ({len(ok)} items)", ok and all(ok.values()))

src_log = os.path.join(tf["BU0TFS"], "log.csv")
hdr, body = C.read_rows(src_log)
col = {h: i for i, h in enumerate(hdr)}
b_hdr, b_body = C.read_rows(os.path.join(bu0, "log.csv"))
b0k = b_body[0][b_hdr.index("train_routing_mean_effective_k")]


def mutated(name, fn):
    rows = [list(r) for r in body]
    rows = fn(rows)
    p = os.path.join(cscr, f"log_{name}.csv")
    import csv
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        w.writerows(rows)
    return C.check_log(p, os.path.join(bu0, "log.csv"), True, 59)


VK = "mechanism: val_routing_mean_effective_k finite and within [1, 4] inclusive in every row (AMEND2)"
TK = "mechanism: train_routing_mean_effective_k finite, >= 1 and < 4 in every row (empirical gate)"
E0 = "mechanism: epoch-0 train_routing_mean_effective_k differs from BU0's"
ROWS = "rows = epochs 0..59 in order"


def setv(r, i, c, v):
    r[i][col[c]] = v
    return r


cases = [("val4", lambda r: setv(r, 7, "val_routing_mean_effective_k", "4.0"), set()),
         ("val4p", lambda r: setv(r, 7, "val_routing_mean_effective_k", "4.0001"), {VK}),
         ("valnan", lambda r: setv(r, 12, "val_routing_mean_effective_k", "nan"), {VK}),
         ("train4", lambda r: setv(r, 20, "train_routing_mean_effective_k", "4.0"), {TK}),
         ("e0eq", lambda r: setv(r, 0, "train_routing_mean_effective_k", b0k), {E0}),
         ("droplast", lambda r: r[:-1], {ROWS})]
for name, fn, want in cases:
    ok, info = mutated(name, fn)
    bad = {k for k, v in ok.items() if not v}
    extra = ""
    if name == "val4":
        rep = info["val_routing_mean_effective_k_report"]
        extra = f"; rows_at_4 {rep['rows_at_4']}, strict {rep['strict_below_4_every_row']}"
        good = bad == want and rep["rows_at_4"] == ["7"] and rep["strict_below_4_every_row"] is False
    else:
        good = bad == want
    expect(f"C5 scratch TFS log mutation {name}: fails exactly {sorted(want)}{extra}", good)

rcs = C.cells_rc(os.path.join(F, "out", "cells", "cells.txt"))
for arm_src, arm_te, dds in (("BU0TFS", "BU0TEAD", "flickr"), ("BU0TFD", "BU0TEBU", "coco")):
    tag = GF.arm_tag(arm_src, dds, 42)
    ok, info = C.entry(tag, arm_te, dds, C.bu0_dir(dds, 42), True, 59, os.path.join(F, "out", "cells"), rcs, True)
    bad = sorted(k for k, v in ok.items() if not v)
    expect(f"C6 entry() on the REAL {tag} cell (checkpoints hashed) offered as {arm_te}: fails exactly the shared-keys args item "
           f"({len(ok)} items; failing {bad})", bad == ["args: " + SH])
tree = ast.parse(open(os.path.join(L, "check_te.py")).read())
defs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
entry_src = ast.get_source_segment(open(os.path.join(L, "check_te.py")).read(),
                                   [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "entry"][0])
main_src = ast.get_source_segment(open(os.path.join(L, "check_te.py")).read(),
                                  [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"][0])
expect("C7 one check_log / check_args, called once from entry(); main calls entry() in both modes (smoke and cells share them)",
       defs.count("check_log") == 1 and defs.count("check_args") == 1 and entry_src.count("check_log(") == 1
       and entry_src.count("check_args(") == 1 and main_src.count("entry(") == 2)

# ---------------------------------------------------------------- T table_te replay on the TF runs
T = mod("table_te_pc", os.path.join(L, "table_te.py"))
T.G.ARMS = ("BU0TFS", "BU0TFD")
T.G.arm_tag = GF.arm_tag
T.SPARSER = {"BU0TFS": True, "BU0TFD": False}
ref = json.load(open(os.path.join(F, "out", "table", "TABLE_TF.json")))["results"]
rt = lambda x: json.loads(json.dumps(x, allow_nan=True))
nbad = 0
for arm in T.G.ARMS:
    for name, eps in (("P", T.P), ("L", {d: T.L for d in T.P})):
        cs = [T.cell(arm, d, eps[d]) for d in T.P]
        got = rt({"cells": cs, "verdict": T.verdict(cs), "sparsity": T.sparsity(cs)})
        want = rt(ref[arm][name])
        same = json.dumps(got, sort_keys=True) == json.dumps(want, sort_keys=True)
        nbad += 0 if same else 1
        expect(f"T1 table_te replay {arm} {name}: cells / verdict / sparsity == TABLE_TF.json ({want['verdict']})", same)
GE2 = mod("gen_te_pc2", os.path.join(L, "gen_te.py"))
expect("T2 the patch was in memory only: a fresh gen_te import still has the four TE arms",
       GE2.ARMS == ("BU0TEAD", "BU0TEAU", "BU0TEBD", "BU0TEBU"))

# ---------------------------------------------------------------- R run_te.sh / chain
run_txt = open(os.path.join(L, "run_te.sh")).read()
gate = re.search(r"<<'GATEEOF'[^\n]*\n(.*?)\nGATEEOF\n", run_txt, re.S).group(1)
rscr = os.path.join(SCR, "gate")
PIN = "a" * 64
TE_ARMS = ["BU0TEAD", "BU0TEAU", "BU0TEBD", "BU0TEBU"]


def gate_case(name, rec_mut=None, chk_mut=None):
    d = os.path.join(rscr, name)
    os.makedirs(os.path.join(d, "out", "smoke"))
    chk = {"mode": "smoke", "arms": TE_ARMS, "pass": True, "entries": {f"e{i}": {} for i in range(4)}}
    if chk_mut:
        chk_mut(chk)
    cp = os.path.join(d, "out", "smoke", "smoke_check.json")
    json.dump(chk, open(cp, "w"))
    rec = {"tf": "smoke", "arms": list(TE_ARMS), "pass": True, "pins_sha256": PIN, "check_sha256": sha(cp)}
    if rec_mut:
        rec_mut(rec, cp)
    json.dump(rec, open(os.path.join(d, "out", "smoke", "SMOKE_OK.json"), "w"))
    r = subprocess.run([PY, "-I", "-", d, PIN], input=gate, text=True, capture_output=True, timeout=120)
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()[-1:]


rc, tail = gate_case("positive")
expect(f"R1 SMOKE_OK gate admits the positive scratch record (rc {rc}, {tail})", rc == 0 and tail == ["[te] SMOKE_OK admitted"])
muts = {"mode_cells": (lambda r, c: r.update(tf="cells"), None),
        "pass_false": (lambda r, c: r.update(**{"pass": False}), None),
        "pass_string": (lambda r, c: r.update(**{"pass": "true"}), None),
        "other_pin": (lambda r, c: r.update(pins_sha256="b" * 64), None),
        "tf_arms": (lambda r, c: r.update(arms=["BU0TFS", "BU0TFD"]), None),
        "arm_order": (lambda r, c: r.update(arms=["BU0TEAD", "BU0TEBD", "BU0TEAU", "BU0TEBU"]), None),
        "check_changed": (lambda r, c: open(c, "a").write(" "), None),
        "check_fail": (None, lambda c: c.update(**{"pass": False})),
        "check_3_entries": (None, lambda c: c["entries"].pop("e3"))}
for name, (rm, cm) in muts.items():
    rc, tail = gate_case(name, rm, cm)
    expect(f"R2 SMOKE_OK gate refuses mutant {name} (rc {rc})", rc != 0)
m = re.search(r'"\$REC" "([A-Z0-9,]+)"', run_txt)
expect(f"R3 the record writer's arm list {m.group(1) if m else None} == the gate's", m and m.group(1).split(",") == TE_ARMS)
tags = []
for arm in TE_ARMS:
    for s in (42, 43, 44):
        tags += [GE.arm_tag(arm, d, s) for d in ("coco", "nus", "flickr")]
lanes = [[tags[3 * i], tags[3 * i + 1], tags[3 * i + 2], tags[3 * (i + 6)], tags[3 * (i + 6) + 1], tags[3 * (i + 6) + 2]] for i in range(6)]
want0 = [GE.arm_tag("BU0TEAD", d, 42) for d in ("coco", "nus", "flickr")] + [GE.arm_tag("BU0TEBD", d, 42) for d in ("coco", "nus", "flickr")]
want3 = [GE.arm_tag("BU0TEAU", d, 42) for d in ("coco", "nus", "flickr")] + [GE.arm_tag("BU0TEBU", d, 42) for d in ("coco", "nus", "flickr")]
loop = 'for arm in BU0TEAD BU0TEAU BU0TEBD BU0TEBU; do for s in 42 43 44; do TAGS+=(${FC}${arm}_N59_s$s ${FN}${arm}_N59_s$s ${FF}${arm}_N59_s$s)'
disp = '"${TAGS[$((3 * i))]}:7200" "${TAGS[$((3 * i + 1))]}:7200" "${TAGS[$((3 * i + 2))]}:3600"'
expect("R4 cells: the TAGS loop and the lane dispatch are the declared ones; lane 0 = AD s42 then BD s42, lane 3 = AU s42 then BU s42; "
       "36 distinct tags, each in exactly one lane", loop in run_txt and disp in run_txt and lanes[0] == want0 and lanes[3] == want3
       and sorted(t for ln in lanes for t in ln) == sorted(tags) and len(set(tags)) == 36
       and all(os.path.isfile(os.path.join(L, "cmds", t + ".cmd")) for t in tags))
for sh in ("run_te.sh", "chain_te.sh", "make_pins_te.sh", "sr/run_te_sr.sh"):
    r = subprocess.run(["bash", "-n", os.path.join(L, sh)], capture_output=True, text=True, timeout=60)
    expect(f"R5 bash -n {sh}", r.returncode == 0)
absent = [os.path.join(L, x) for x in ("out", "sr/out", "sr/te_sr_manifest.json", "sr/PINS_TESR.txt", "sr/PINS_TESR.json")]
expect(f"R6 the chain's downstream outputs are absent now ({[os.path.relpath(x, L) for x in absent if os.path.lexists(x)]})",
       not any(os.path.lexists(x) for x in absent))
ch = open(os.path.join(L, "chain_te.sh")).read()
expect("R7 chain_te.sh calls run_te.sh smoke / cells, te_sr_manifest.py, make_te_sr_pins.py, run_te_sr.sh, te_results.py",
       all(x in ch for x in ("run_te.sh smoke", "run_te.sh cells", "te_sr_manifest.py", "make_te_sr_pins.py", "run_te_sr.sh", "te_results.py")))

print(f"[precheck-te-stage] {sum(res)}/{len(res)} expectations hold")
sys.exit(0 if all(res) else 1)
