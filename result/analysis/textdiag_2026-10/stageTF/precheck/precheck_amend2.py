"""AMEND2 precheck (2026-12-11; PREREGISTRATION_TF_AMEND2.md B5). CPU only; no training, no full suite, no model checkpoint. Reads the
production sources and the PRESERVED smoke evidence; every output goes to a fresh scratch directory (argv[1], must not exist), never into
stageTF/out or a run dir. Prints one line per check and exits 0 only if every check passes.
  A  production block 4e (models/semantic_router.py, extracted by AST, executed on fixed rows): uniform -> k 4 under windows S and D
     (k 3 under the stage-TW window); q = (.7, .2, .05, .05) -> S k 1, D k 2; bypass (no window) -> k 4 (a gate on k separates it from D)
  B  the real SemanticSinkhornRouter forward on uniform rows (four identical text slots): windows S and D -> every row keeps 4
  C  scalar checker cases on scratch copies of the preserved D-smoke log.csv / args.txt (production check_tf.check_log / check_args)
  D  replay of the preserved smokes: v2 checker PASS (both entries); v1 checker (v1_preserved, 84f515d2) reproduces the original FAIL
     (same JSON as out/smoke/smoke_check.json)
  E  smoke and cells share one check_log (AST)
  F  the run_tf.sh SMOKE_OK_v2 gate (heredoc extracted, run on a scratch L): positive admitted, 9 mutated records / files refused
  G  smoke_recheck_v2.sh steps a / b (heredocs extracted) on the real preserved evidence (outputs in scratch) + one negative each
  H  chain_tf_cont.sh = chain_tf.sh steps 2-6 (same lines); downstream outputs and the key marker absent now; gen_tf.py --check rc 0
  I  read-only replay of the fixed inputs SR step 4 (make_tf_sr_pins.py) re-hashes: PINS_TWSR sources, attempt-2 data, the 48 PINS_BI
     cache paths, REFDATA / TOOLS / OWN present
Usage: CUDA_VISIBLE_DEVICES= python -I -B precheck_amend2.py <new scratch dir>"""
import ast
import builtins
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import textwrap

WT = "/home/yschoi/gdna_textdiag"
TD = f"{WT}/result/analysis/textdiag_2026-10"
L = f"{TD}/stageTF"
SM = f"{L}/out/smoke"
R = "/home/yschoi/GroundedDNA/result"
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
FF = "td1_flickr_V6fK64apG0PS"
S_TAG, D_TAG = FF + "BU0TFS_smoke1_s42", FF + "BU0TFD_smoke1_s42"
SUF = "+bs+64+e+60+proj_lr+0.001"
VAL_V1 = "log: mechanism: val_routing_mean_effective_k finite, >= 1 and < 4 in every row (mask active)"
VAL_V2 = "mechanism: val_routing_mean_effective_k finite and within [1, 4] inclusive in every row (AMEND2)"
TRAIN = "mechanism: train_routing_mean_effective_k finite, >= 1 and < 4 in every row (empirical gate)"
WIN = "window 0 < min <= max < 1 (mask applied)"
RESULTS = []


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run_dir(tag):
    m = [os.path.join(R, d) for d in os.listdir(R) if d.endswith("_" + tag + SUF)]
    assert len(m) == 1, (tag, m)
    return m[0]


def heredoc(path, marker):
    lines = open(path).read().split("\n")
    i = next(k for k, s in enumerate(lines) if s.rstrip().endswith(f"<<'{marker}'") or f"<<'{marker}' ||" in s)
    j = next(k for k in range(i + 1, len(lines)) if lines[k] == marker)
    return "\n".join(lines[i + 1:j]) + "\n"


def run_py(code, args, cwd="/"):
    p = subprocess.run([PY, "-I", "-"] + list(args), input=code, text=True, capture_output=True, cwd=cwd, timeout=1800)
    return p.returncode, p.stdout + p.stderr


def main(scratch):
    os.makedirs(scratch)                                  # refuses an existing scratch dir
    sys.path.insert(0, WT)
    import torch
    torch.set_num_threads(4)

    # ---------------------------------------------------------------- A  production block 4e
    rp = f"{WT}/models/semantic_router.py"
    src = open(rp).read()
    tree = ast.parse(src)
    TEST = "adaptive_topp_min is not None and adaptive_topp_max is not None"
    allb = [(c.name, n.lineno) for c in tree.body if isinstance(c, ast.ClassDef) for n in ast.walk(c)
            if isinstance(n, ast.If) and ast.unparse(n.test) == TEST]
    cls = next(c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "SemanticSinkhornRouter")
    fwd = next(f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "forward")
    cands = [n for n in ast.walk(fwd) if isinstance(n, ast.If) and ast.unparse(n.test) == TEST]
    check("A0 exactly one block-4e window branch in SemanticSinkhornRouter.forward (the router_type sinkhorn path of every TF run)",
          len(cands) == 1, f"router sha {sha(rp)[:12]}; all window branches in the file {allb} (SemanticAttentionRouter = router_type "
          f"cross_attn, not used: check_args requires router_type sinkhorn)")
    blk = textwrap.dedent(ast.get_source_segment(src, cands[0], padded=True))
    code = compile(blk, "<block4e>", "exec")
    btree = ast.parse(blk)
    stored = {n.id for n in ast.walk(btree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    loaded = {n.id for n in ast.walk(btree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    need = sorted(n for n in loaded - stored if n != "torch" and n not in dir(builtins))
    check("A1 block 4e free names = the ones supplied (P is read and re-assigned inside, so it is checked as read)",
          need == sorted(["M", "adaptive_topp_full_range", "adaptive_topp_max", "adaptive_topp_min", "adaptive_topp_use_entropy",
                          "target_row_sum"]) and "P" in loaded,
          f"block sha {hashlib.sha256(blk.encode()).hexdigest()[:12]}, free {need}")

    def k_of(row, lo, hi):
        P = torch.tensor([[row]], dtype=torch.float32)
        ns = {"torch": torch, "P": P, "M": 4, "target_row_sum": P.sum(dim=-1, keepdim=True).clamp_min(1e-12),
              "adaptive_topp_min": lo, "adaptive_topp_max": hi, "adaptive_topp_use_entropy": False, "adaptive_topp_full_range": False}
        exec(code, ns)
        return int((ns["P"] > 0).sum())

    U, Q = [0.25] * 4, [0.7, 0.2, 0.05, 0.05]
    S, D, TW, BU0 = (0.55, 0.90), (0.65, 0.99), (0.4, 0.8), (0.6, 0.95)
    check("A2 uniform row, window D (.65/.99) -> k 4", k_of(U, *D) == 4)
    check("A3 uniform row, window S (.55/.90) -> k 4", k_of(U, *S) == 4)
    check("A4 uniform row, stage-TW window (.4/.8) -> k 3 (why the inherited gate never fired in TW)", k_of(U, *TW) == 3)
    check("A5 q (.7,.2,.05,.05), window S -> k 1", k_of(Q, *S) == 1)
    check("A6 q (.7,.2,.05,.05), window D -> k 2", k_of(Q, *D) == 2)
    kb = k_of(Q, None, None)
    check("A7 bypass (no window) -> k 4, distinguishable from window D (k 2)", kb == 4 and kb != k_of(Q, *D))
    check("A8 max 1.0 (outside the mask condition) -> mask off, k 4", k_of(Q, 0.65, 1.0) == 4)
    nus = {w: k_of(U, *w) for w in [(0.35, 0.75), (0.45, 0.85), (0.4, 0.8)]}
    print(f"[info] uniform-row k under the NUS windows S / D / BU0: {nus} (D: tau = .75 = prev_cum, a float tie; not asserted)")
    print(f"[info] q-row k under the BU0 COCO/Flickr window (.6/.95): {k_of(Q, *BU0)}")

    # ---------------------------------------------------------------- B  real router forward, uniform rows
    import models.semantic_router as SR
    check("B0 router module is the production file", os.path.realpath(SR.__file__) == rp)
    KW = dict(epsilon_override=0.1, uot_lambda_a=1.0, uot_lambda_b=1.0)            # tests/test_stage_tk.py KW
    r = SR.SemanticSinkhornRouter(epsilon=0.05, num_iters=20)                     # tests/test_stage_tk.py _router()
    g = torch.Generator().manual_seed(0)                                         # tests/test_stage_tr.py _uniform_inputs()
    v = torch.randn(2, 10, 8, generator=g)
    t = torch.randn(2, 1, 8, generator=g).expand(2, 4, 8).contiguous()
    for lab, (lo, hi) in (("D", D), ("S", S)):
        o = r(visual_tokens=v, text_part_tokens=t, adaptive_topp_min=lo, adaptive_topp_max=hi, adaptive_topp_full_range=False, **KW)
        pre = o["routing_matrix_premask"]
        q = pre / pre.sum(-1, keepdim=True)
        k = (o["routing_matrix"] > 0).sum(-1)
        check(f"B1{lab} router forward, uniform rows, window {lab}: premask uniform and every row k 4",
              torch.allclose(q, torch.full_like(q, 0.25), atol=1e-5) and bool((k == 4).all()), f"{k.numel()} rows")
    o = r(visual_tokens=v, text_part_tokens=t, adaptive_topp_min=TW[0], adaptive_topp_max=TW[1], adaptive_topp_full_range=False, **KW)
    check("B2 router forward, uniform rows, stage-TW window: every row k 3", bool(((o["routing_matrix"] > 0).sum(-1) == 3).all()))

    # ---------------------------------------------------------------- C  scalar checker cases (scratch copies)
    CT = mod("check_tf_amend2_pre", f"{L}/check_tf.py")
    bu0 = CT.bu0_dir("flickr", 42)
    dd = run_dir(D_TAG)
    hdr, body = CT.read_rows(f"{dd}/log.csv")
    ci = {h: i for i, h in enumerate(hdr)}
    cdir = os.path.join(scratch, "C")
    os.makedirs(cdir)

    def log_case(name, edits):
        rows = [list(b) for b in body]
        for (ri, col, val) in edits:
            rows[ri][ci[col]] = val
        p = os.path.join(cdir, name + ".csv")
        with open(p, "x", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            w.writerows(rows)
        return CT.check_log(p, f"{bu0}/log.csv", True, 1)

    ok, info = log_case("base", [])
    check("C1 preserved D log (val 4.0 / 4.0): val item PASS, strict<4 reported false, rows at 4 = [0, 1]",
          ok[VAL_V2] and info["val_routing_mean_effective_k_report"]["strict_below_4_every_row"] is False
          and info["val_routing_mean_effective_k_report"]["rows_at_4"] == ["0", "1"])
    check("C2 preserved D log: every check_log item PASS", all(ok.values()), str([k for k, x in ok.items() if not x]))
    for nm, val in (("val45", "4.5"), ("val05", "0.5"), ("valnan", "nan"), ("valinf", "inf"), ("valempty", "")):
        ok, _ = log_case(nm, [(1, "val_routing_mean_effective_k", val)])
        check(f"C3 val k {val!r} in row 1 -> val item FAIL", ok[VAL_V2] is False)
    ok, _ = log_case("train4", [(1, "train_routing_mean_effective_k", "4.0")])
    check("C4 train k 4.0 in row 1 -> train (empirical) item FAIL", ok[TRAIN] is False)
    ok, _ = log_case("below", [(0, "val_routing_mean_effective_k", "3.99"), (1, "val_routing_mean_effective_k", "3.99")])
    check("C5 val k 3.99 -> val item PASS, strict<4 true", ok[VAL_V2])

    def args_case(name, sub):
        txt = open(f"{dd}/args.txt").read()
        for key, val in sub.items():
            txt, n = re.subn(rf"(?m)^({re.escape(key)}-+)[^\n]*$", lambda m: m.group(1) + val, txt)
            assert n == 1, key
        p = os.path.join(cdir, name + ".args.txt")
        with open(p, "x") as f:
            f.write(txt)
        return CT.check_args(p, f"{bu0}/args.txt", True, 1, "flickr", "BU0TFD")[0]

    ok = args_case("args_base", {})
    check("C6 preserved D args: every check_args item PASS", all(ok.values()), str([k for k, x in ok.items() if not x]))
    ok = args_case("args_swap", {"routing_adaptive_topp_min": "0.99", "routing_adaptive_topp_max": "0.65"})
    check("C7 window min > max -> window item FAIL", ok[WIN] is False)
    ok = args_case("args_max1", {"routing_adaptive_topp_max": "1.0"})
    check("C8 window max 1.0 -> window item FAIL", ok[WIN] is False)
    ok = args_case("args_off", {"routing_adaptive_topp": "False"})
    check("C9 routing_adaptive_topp False -> its item FAIL", ok["routing_adaptive_topp True in run and reference"] is False)

    # ---------------------------------------------------------------- D  replay of the preserved smokes
    rc2 = CT.main(["smoke", "--logdir", SM, "--out", os.path.join(scratch, "v2_smoke_check.json")])
    j2 = json.load(open(os.path.join(scratch, "v2_smoke_check.json")))
    check("D1 v2 checker on the preserved smokes: rc 0, pass, both entries every item true",
          rc2 == 0 and j2["pass"] is True and sorted(j2["entries"]) == sorted([S_TAG, D_TAG])
          and all(all(e["checks"].values()) for e in j2["entries"].values()))
    v1p = f"{L}/v1_preserved/check_tf_pre_amend2_84f515d2.py"
    check("D2 v1 checker copy is the pre-AMEND2 bytes (84f515d2)", sha(v1p).startswith("84f515d2"))
    V1 = mod("check_tf_v1_replay", v1p)
    rc1 = V1.main(["smoke", "--logdir", SM, "--out", os.path.join(scratch, "v1_smoke_check.json")])
    j1 = json.load(open(os.path.join(scratch, "v1_smoke_check.json")))
    check("D3 v1 checker reproduces the FAIL: rc 1, only the TFD v1 val item false",
          rc1 == 1 and j1["pass"] is False and [k for k, x in j1["entries"][D_TAG]["checks"].items() if not x] == [VAL_V1]
          and all(j1["entries"][S_TAG]["checks"].values()))
    check("D4 v1 replay JSON = the original out/smoke/smoke_check.json (parsed and bytes)",
          j1 == json.load(open(f"{SM}/smoke_check.json"))
          and sha(os.path.join(scratch, "v1_smoke_check.json")) == sha(f"{SM}/smoke_check.json"))

    # ---------------------------------------------------------------- E  one check_log for smoke and cells
    ct = ast.parse(open(f"{L}/check_tf.py").read())
    fn = {n.name: n for n in ct.body if isinstance(n, ast.FunctionDef)}
    calls = lambda f, name: sum(1 for n in ast.walk(fn[f]) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == name)
    check("E1 entry() calls check_log once; main() calls entry() for smoke and for cells (2 sites); check_log has no mode argument",
          calls("entry", "check_log") == 1 and calls("main", "entry") == 2
          and [a.arg for a in fn["check_log"].args.args] == ["new", "ref", "is_arm", "stop"])

    # ---------------------------------------------------------------- F  run_tf.sh SMOKE_OK_v2 gate
    gate = heredoc(f"{L}/run_tf.sh", "GATEEOF")
    check("F0 gate heredoc extracted from run_tf.sh", "SMOKE_OK_v2.json" in gate and "tf_smoke_ok_v2" in gate)
    fake_pin = "f" * 64

    def gate_dir(name, mutate=None):
        gl = os.path.join(scratch, "F", name)
        os.makedirs(os.path.join(gl, "out", "smoke"))
        os.makedirs(os.path.join(gl, "out", "smoke_recheck_v2"))
        for f in ("PINS_at_start.txt", "smoke_check.json", "cells.txt"):
            shutil.copy(f"{SM}/{f}", os.path.join(gl, "out", "smoke", f))
        shutil.copy(f"{L}/check_tf.py", os.path.join(gl, "check_tf.py"))
        shutil.copy(os.path.join(scratch, "v2_smoke_check.json"), os.path.join(gl, "out", "smoke_recheck_v2", "smoke_check.json"))
        rec = {"version": "tf_smoke_ok_v2", "pass": True, "new_pins_sha256": fake_pin,
               "original_pins_sha256": "2ab7e6226f734e1f8010e5134d1cc75d3b7e95de3285bf04d3800de651cd5645",
               "checker_sha256": sha(os.path.join(gl, "check_tf.py")),
               "recheck_check_sha256": sha(os.path.join(gl, "out", "smoke_recheck_v2", "smoke_check.json")),
               "original_fail_check_sha256": sha(os.path.join(gl, "out", "smoke", "smoke_check.json")),
               "original_cells_txt_sha256": sha(os.path.join(gl, "out", "smoke", "cells.txt")), "tags": [S_TAG, D_TAG]}
        if mutate:
            mutate(gl, rec)
        with open(os.path.join(gl, "out", "smoke_recheck_v2", "SMOKE_OK_v2.json"), "x") as f:
            json.dump(rec, f)
        return run_py(gate, [gl, fake_pin])[0]

    def touch(path, extra):
        with open(path, "a") as f:
            f.write(extra)

    def recheck_fail(gl, rec):
        p = os.path.join(gl, "out", "smoke_recheck_v2", "smoke_check.json")
        j = json.load(open(p))
        j["pass"] = False
        os.remove(p)
        json.dump(j, open(p, "x"))
        rec["recheck_check_sha256"] = sha(p)

    check("F1 valid record admitted (rc 0)", gate_dir("pos") == 0)
    negs = {
        "pin": lambda gl, rec: rec.update(new_pins_sha256="e" * 64),
        "version": lambda gl, rec: rec.update(version="tf_smoke_ok"),
        "passfalse": lambda gl, rec: rec.update(**{"pass": False}),
        "origpin": lambda gl, rec: rec.update(original_pins_sha256="0" * 64),
        "checker": lambda gl, rec: touch(os.path.join(gl, "check_tf.py"), "\n# changed\n"),
        "recheckjson": lambda gl, rec: touch(os.path.join(gl, "out", "smoke_recheck_v2", "smoke_check.json"), " "),
        "origfail": lambda gl, rec: touch(os.path.join(gl, "out", "smoke", "smoke_check.json"), " "),
        "cells": lambda gl, rec: touch(os.path.join(gl, "out", "smoke", "cells.txt"), "0|x\n"),
        "tags": lambda gl, rec: rec.update(tags=[D_TAG, S_TAG]),
        "recheckpassfalse": recheck_fail,
    }
    for nm, fn_ in negs.items():
        check(f"F2 mutated '{nm}' refused (rc != 0)", gate_dir("neg_" + nm, fn_) != 0)

    # ---------------------------------------------------------------- G  smoke_recheck_v2.sh steps a / b
    rs = f"{L}/smoke_recheck_v2.sh"
    orig = heredoc(rs, "ORIGEOF")
    old = heredoc(rs, "OLDEOF")
    rc, outp = run_py(orig, [SM, os.path.join(scratch, "G_orig.json")])
    check("G1 step a on the real preserved evidence: rc 0 (unchanged)", rc == 0, outp.strip()[-160:])
    gsm = os.path.join(scratch, "G_smoke_copy")
    shutil.copytree(SM, gsm)
    touch(os.path.join(gsm, "cells.txt"), "1|x\n")
    rc, _ = run_py(orig, [gsm, os.path.join(scratch, "G_orig_neg.json")])
    check("G2 step a on a copy with cells.txt changed: rc 1", rc == 1)
    rc, outp = run_py(old, [f"{SM}/PINS_at_start.txt", L, os.path.join(scratch, "G_old.json")])
    jo = json.load(open(os.path.join(scratch, "G_old.json")))
    check("G3 step b on the real original PIN: rc 0, differing paths only among the declared AMEND2 files, none missing",
          rc == 0 and not jo["differing_outside_allowed"] and not jo["missing"],
          f"differing {[os.path.basename(p) for p in jo['differing']]}; symlinks followed {len(jo['symlinks_followed'])}")
    neg_pin = os.path.join(scratch, "G_pin_neg.txt")
    lines = open(f"{SM}/PINS_at_start.txt").read().split("\n")
    i = next(k for k, s in enumerate(lines) if s.endswith("/stageTF/gen_tf.py"))
    lines[i] = "0" * 64 + lines[i][64:]
    open(neg_pin, "x").write("\n".join(lines))
    rc, _ = run_py(old, [neg_pin, L, os.path.join(scratch, "G_old_neg.json")])
    check("G4 step b with gen_tf.py's pinned hash altered: rc 1", rc == 1)

    # ---------------------------------------------------------------- H  continuation chain
    def steps(p, first):
        out = []
        for s in open(p).read().split("\n"):
            if re.match(r"^run [2-6] ", s) or (s.startswith(("echo \"[chain] step 5", "timeout --kill-after=120 36000", "echo \"$rc\" >",
                                                               "[ $rc -eq 0 ] || { echo \"[chain] stopped at step 5", "D=$(date"))):
                out.append(s)
        return out
    a, b = steps(f"{L}/chain_tf.sh", 2), steps(f"{L}/chain_tf_cont.sh", 2)
    check("H1 chain_tf_cont.sh steps 2-6 = chain_tf.sh steps 2-6 (identical lines)", a == b and len(a) == 10, f"{len(a)} lines")
    fnb = lambda q: (lambda t: t[t.index("run() {"):t.index("\n}\n", t.index("run() {"))])(open(q).read())
    check("H1b run() helper identical in both chains", fnb(f"{L}/chain_tf.sh") == fnb(f"{L}/chain_tf_cont.sh"))
    check("H2 chain_tf_cont.sh has no smoke step and no run_tf.sh smoke call", "run_tf.sh smoke" not in open(f"{L}/chain_tf_cont.sh").read()
          .split("set -uo pipefail", 1)[1])
    absent = [f"{L}/out/cells", f"{L}/out/table", f"{L}/sr/tf_sr_manifest.json", f"{L}/sr/PINS_TFSR.txt", f"{L}/sr/PINS_TFSR.json",
              f"{L}/sr/run_tf_sr.log", f"{L}/sr/run_tf_sr.rc", f"{L}/sr/out", f"{L}/out/continuation_key_consumed.json",
              f"{L}/out/smoke_recheck_v2"]
    present = [p for p in absent if os.path.lexists(p)]
    n59 = [d for root in (R, f"{WT}/result") for d in os.listdir(root) if re.search(r"BU0TF[SD]_N59_s", d)]
    tfr = [f for f in os.listdir(f"{L}/sr") if f.startswith("TF_RESULTS_")]
    check("H3 downstream outputs, key marker and recheck dir absent now; no BU0TFS / BU0TFD N59 run dir; no TF_RESULTS",
          not present and not n59 and not tfr, str(present + n59 + tfr))
    p = subprocess.run([PY, "-B", "-I", "gen_tf.py", "--check"], cwd=L, capture_output=True, text=True, timeout=600)
    check("H4 gen_tf.py --check rc 0 (the cells preflight construction check)", p.returncode == 0, (p.stdout + p.stderr).strip()[-160:])

    # ---------------------------------------------------------------- I  SR step-4 fixed inputs (read-only)
    MP = mod("make_tf_sr_pins_replay", f"{L}/sr/make_tf_sr_pins.py")
    tw = json.load(open(MP.TWJ))
    bad = [q for q, h in tw["sources"].items() if MP.sha(q) != h]
    check("I1 every PINS_TWSR source unchanged (step 4 refuses any change)", not bad, f"{len(tw['sources'])} sources; changed {bad}")
    a2 = json.load(open(MP.A2))
    bad = [q for q, h in a2["data"].items() if not os.path.isfile(q) or MP.sha(q) != h]
    check("I2 every attempt-2 data file present and unchanged", not bad, f"{len(a2['data'])} files; bad {bad[:5]}")
    fixed, bad = MP.fixed_cache_data(json.load(open(MP.BIJ)), {})
    check("I3 the 48 fixed PINS_BI cache paths re-hash to their record", not bad and len(fixed) == 48, f"{len(fixed)}; bad {bad[:3]}")
    miss = [q for q in MP.REFDATA + MP.TOOLS + [os.path.join(MP.B, f) for f in MP.OWN] if not os.path.isfile(q)]
    check("I4 REFDATA / TOOLS / OWN files present", not miss, str(miss))

    n_bad = sum(1 for _, x in RESULTS if not x)
    print(f"{'PASS' if n_bad == 0 else 'FAIL'}: {len(RESULTS) - n_bad} of {len(RESULTS)} checks passed; scratch {scratch}")
    return 0 if n_bad == 0 else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1]))
