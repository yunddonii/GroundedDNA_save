"""TCX smoke gate v2 (2026-11-28; supervision TCXI2 folded in before any smoke ran). The 18 cells may start only when the canonical
smoke finished normally and its success record is bound to the EXACT two smoke jobs. Reads files only (re-derives the checks from the
run dirs and records); writes OUT once.
  G1 the smoke's tmux status file says rc=0 (lowercase, as tmux_run.sh writes it) and the tmux log has "[tcx] smoke ok" and TMUX_RUN_RC=0;
  G2 smoke_ok.json names exactly gen_tcx.smoke_tags(); its tau / nest run dirs are DIFFERENT and each is the single run dir of its tag
     (main result only); its check set is EXACTLY the set check_tcx.py produces for these two runs plus the three smoke-level checks,
     all True, and re-deriving check_tcx.check_run on both runs NOW gives the same keys, all True; guard_s equals the value recomputed
     from times.txt;
  G2 tau: tau_evidence.json pass, its record is out/smoke/harness_e004.pt, the record's cmd_file is the tau command file, its ckpt_dir is
     <tau run>/epoch_ckpt/e004 and epoch 4, and tau_evidence.evaluate(record) re-run NOW is all True with the recorded check set;
  G2 nest: nest_smoke.json pass, new_run = the nest run, ref_run = the 11-24 CPD Flickr s42 run (check_tcx.REF_RUN), upto 9, and
     nest_gate.gate re-run NOW is all True with the recorded check set;
  G3 each smoke cell log's CMD= line equals the current command file and the log ends with rc=0; every command file has the same sha in
     the PIN list copied at smoke start (out/smoke/PINS_at_smoke.txt) and now;
  G4 PINS_at_smoke.txt has the sha recorded next to it; every entry outside the launcher set (run_tcx.sh, make_tcx_pins.sh, tests/*) is
     unchanged in the current PIN list; the current PIN list verifies against the files now.
(v1 accepted any non-empty all-True check dict and any two run dirs; preserved in PINS_TCX_v1_98c4fa57.txt by sha.)
Usage: smoke_gate_tcx.py --tcx DIR --status FILE --tmuxlog FILE --out OUT.json   (exit 0 pass, 1 fail, 2 refused)"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_tcx as G  # noqa: E402
import check_tcx as C  # noqa: E402
import nest_gate as N  # noqa: E402

TAU_PY = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/tcrt/tau_evidence.py"
LAUNCHER = re.compile(r"/stageTCX/(run_tcx\.sh|make_tcx_pins\.sh|tests/[^/]+)$")
SMOKE_LEVEL = ("smoke tau wall time recorded (10 .. 3,600 s)", "smoke nest wall time recorded (10 .. 3,600 s)",
               "tau_evidence.json pass (centered dynamic temperature live in the real first training step)",
               "nest_smoke.json pass (epochs 0-9 of the stop-14 Flickr base = the 11-24 CPD Flickr s42 run)")


def _tau_module():
    spec = importlib.util.spec_from_file_location("tau_evidence_tcx", TAU_PY)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pins(p):
    d = {}
    for line in open(p):
        line = line.rstrip("\n")
        if line:
            h, path = line.split("  ", 1)
            if path in d:
                raise ValueError(f"duplicate pin path {path}")
            d[path] = h
    return d


def _jl(p):
    try:
        return json.load(open(p)) if os.path.isfile(p) else {}
    except ValueError:
        return {}


def gate(tcx, status, tmuxlog, res=C.RES, wt_res=C.WT_RES):
    ok = {}
    sm = os.path.join(tcx, "out", "smoke")
    st = open(status).read().splitlines() if os.path.isfile(status) else []
    ok["G1 smoke tmux status rc=0"] = "rc=0" in st and not any(l.startswith("rc=") and l != "rc=0" for l in st)
    tl = open(tmuxlog, errors="replace").read().splitlines() if os.path.isfile(tmuxlog) else []
    tail = [l for l in tl if l.strip()]
    ok["G1 tmux log has '[tcx] smoke ok' and TMUX_RUN_RC=0"] = any(l.startswith("[tcx] smoke ok") for l in tail) and "TMUX_RUN_RC=0" in tail
    sj = _jl(os.path.join(sm, "smoke_ok.json"))
    tags = G.smoke_tags()
    ok["G2 smoke_ok.json names exactly the two smoke tags"] = sj.get("tags") == tags
    rds = sj.get("run_dirs") or {}
    specs = {"tau": G.SMOKE_TAU, "nest": G.SMOKE_NEST}
    bound = {}
    for k, (ds, s, arm, stop) in specs.items():
        main, wt = C.run_dirs(ds, tags[k], res, wt_res)
        bound[k] = len(main) == 1 and not wt and rds.get(k) == main[0]
        ok[f"G2 smoke {k} run dir is the single run dir of {tags[k]}"] = bound[k]
    ok["G2 tau and nest run dirs differ"] = bool(rds.get("tau")) and rds.get("tau") != rds.get("nest")
    derived = {}
    for k, (ds, s, arm, stop) in specs.items():
        if bound[k]:
            o, _, _ = C.check_run(ds, tags[k], s, arm, stop, sm, res, wt_res)
            derived.update(o)
    rec_checks = sj.get("checks") or {}
    want_keys = set(derived) | set(SMOKE_LEVEL)
    ok["G2 re-derived run checks all True now"] = bool(derived) and all(derived.values()) and all(bound.values())
    ok["G2 recorded check set = the exact expected set, all True"] = bool(derived) and set(rec_checks) == want_keys and \
        all(v is True for v in rec_checks.values())
    w = C.walls(sm)
    g = sj.get("guard_s")
    want_g = int(max(7200, math.ceil(3 * 60 * w["tau"] / (G.SMOKE_TAU[3] + 1) / 600) * 600)) if w["tau"] else None
    ok["G2 guard_s = the value recomputed from times.txt, in [7200, 43200]"] = isinstance(g, int) and not isinstance(g, bool) and \
        g == want_g and 7200 <= g <= 43200
    # tau evidence bound to the declared command, checkpoint and epoch, re-evaluated now
    tj = _jl(os.path.join(sm, "tau_evidence.json"))
    recp = os.path.abspath(os.path.join(sm, "harness_e004.pt"))
    good = tj.get("pass") is True and os.path.abspath(str(tj.get("record", ""))) == recp and os.path.isfile(recp) and bound["tau"]
    if good:
        import torch
        rec = torch.load(recp, map_location="cpu", weights_only=False)
        good = os.path.abspath(str(rec.get("cmd_file", ""))) == os.path.abspath(os.path.join(tcx, "cmds", tags["tau"] + ".cmd")) and \
            os.path.abspath(str(rec.get("ckpt_dir", ""))) == os.path.abspath(os.path.join(rds["tau"], "epoch_ckpt", "e004")) and \
            rec.get("epoch") == 4
        if good:
            te, _ = _tau_module().evaluate(rec)
            good = bool(te) and all(te.values()) and set(te) == set(tj.get("checks") or {})
    ok["G2 tau evidence bound to the tau command / e004 checkpoint / epoch 4 and re-evaluated all True"] = good
    nj = _jl(os.path.join(sm, "nest_smoke.json"))
    good = nj.get("pass") is True and bound["nest"] and nj.get("new_run") == os.path.abspath(rds["nest"]) and \
        nj.get("ref_run") == os.path.abspath(C.REF_RUN["flickr"]) and nj.get("upto") == 9
    if good:
        nc, _ = N.gate(rds["nest"], C.REF_RUN["flickr"], 9)
        good = bool(nc) and all(nc.values()) and set(nc) == set(nj.get("checks") or {})
    ok["G2 nest record bound to the nest run / 11-24 CPD Flickr s42 / upto 9 and re-run all True"] = good
    for k, t in tags.items():
        cmdf = os.path.join(tcx, "cmds", t + ".cmd")
        cl = os.path.join(sm, t + ".log")
        lines = open(cl, errors="replace").read().splitlines() if os.path.isfile(cl) else []
        cmdline = [l[4:] for l in lines if l.startswith("CMD=")]
        ok[f"G3 smoke {k} cell log CMD= line equals the current command file and the log records rc=0"] = len(cmdline) == 1 and \
            os.path.isfile(cmdf) and open(cmdf).read() == cmdline[0] + "\n" and "rc=0" in lines
    v1 = os.path.join(sm, "PINS_at_smoke.txt")
    v1s = os.path.join(sm, "PINS_at_smoke.sha256")
    v1ok = os.path.isfile(v1) and os.path.isfile(v1s) and open(v1s).read().split()[:1] == [sha(v1)]
    ok["G4 PINS_at_smoke.txt has its recorded sha"] = v1ok
    cur_p = os.path.join(tcx, "PINS_TCX.txt")
    if v1ok and os.path.isfile(cur_p):
        a, b = pins(v1), pins(cur_p)
        keep = [p for p in a if not LAUNCHER.search(p)]
        moved = [p for p in keep if b.get(p) != a[p]]
        ok["G4 every smoke-time entry outside the launcher set unchanged in the current PIN list"] = bool(keep) and not moved
        if moved:
            print("changed since the smoke:", moved[:10])
        cdir = os.path.join(os.path.abspath(tcx), "cmds") + os.sep
        cmds = [p for p in a if p.startswith(cdir) and p.endswith(".cmd")]
        ok["G3 every command file pinned identically at smoke time and now (20)"] = len(cmds) == 20 and all(b.get(p) == a[p] for p in cmds)
        ok["G4 current PIN list verifies against the files now"] = all(os.path.isfile(p) and sha(p) == h for p, h in b.items())
    else:
        ok["G4 PIN lists readable"] = False
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--tcx", "--status", "--tmuxlog", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing")
        return 2
    ok = gate(a.tcx, a.status, a.tmuxlog)
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    good = bool(ok) and all(ok.values())
    json.dump({"checks": ok, "pass": good}, open(a.out, "w"), indent=1)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
