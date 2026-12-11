"""TCRT v2 smoke gate (supervision audit_TCRT_smoke_clearance_20261127 26886a69, section 3): the six cells may start only when the
smoke finished normally, every smoke check passed, and the smoke's source / command / PIN identity is the one the cells will use.
Reads files only; writes OUT once.
  G1 the smoke's tmux status file says rc=0 (lowercase, as tmux_run.sh writes it) and the tmux log ends the chain with
     "[tcrt] smoke ok" and TMUX_RUN_RC=0 (so a smoke_ok.json left behind by a later failure, e.g. the post-run PIN check, is refused);
  G2 smoke_ok.json: every check True, guard_s an int in [7200, 43200]; tau_evidence.json pass True;
  G3 command identity: the smoke cell log's CMD= line equals the current smoke command file, and every command file has the same sha
     in the v1 PIN list (the one the smoke ran under) and in the current PIN list;
  G4 PIN identity: the v1 PIN list has its recorded sha; every v1 entry outside the launcher set (run_tcrt.sh, make_tcrt_pins.sh,
     run_tcrt_mutants.py, tests/*) is present in the current PIN list with the same sha, so no trainer source, data, command,
     generator, checker or tau tool changed since the smoke; the current PIN list verifies against the files now;
  G5 the smoke run dir is intact: its root and e004 checkpoints still equal their own runtime sidecar sha.
Usage: smoke_gate.py --tcrt DIR --status FILE --tmuxlog FILE --v1pins FILE --v1sha SHA --out OUT.json   (exit 0 pass, 1 fail, 2 refused)"""
import argparse
import hashlib
import json
import os
import re
import sys

SMOKE_TAG = "td1_coco_V6c1fK64apG0PSTC26SMK_s42"
LAUNCHER = re.compile(r"/(run_tcrt\.sh|make_tcrt_pins\.sh|run_tcrt_mutants\.py|tests/[^/]+)$")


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


def gate(tcrt, status, tmuxlog, v1pins, v1sha):
    ok = {}
    st = open(status).read().splitlines() if os.path.isfile(status) else []
    ok["G1 smoke tmux status rc=0"] = "rc=0" in st and not any(l.startswith("rc=") and l != "rc=0" for l in st)
    tl = open(tmuxlog, errors="replace").read().splitlines() if os.path.isfile(tmuxlog) else []
    tail = [l for l in tl if l.strip()]
    ok["G1 tmux log has '[tcrt] smoke ok' and TMUX_RUN_RC=0"] = any(l.startswith("[tcrt] smoke ok") for l in tail) and "TMUX_RUN_RC=0" in tail
    so = os.path.join(tcrt, "out", "smoke", "smoke_ok.json")
    sj = json.load(open(so)) if os.path.isfile(so) else {}
    checks = sj.get("checks") or {}
    g = sj.get("guard_s")
    ok["G2 smoke_ok.json every check True"] = bool(checks) and all(v is True for v in checks.values())
    ok["G2 guard_s int in [7200, 43200]"] = isinstance(g, int) and not isinstance(g, bool) and 7200 <= g <= 43200
    te = os.path.join(tcrt, "out", "smoke", "tau_evidence.json")
    ok["G2 tau_evidence.json pass"] = os.path.isfile(te) and json.load(open(te)).get("pass") is True
    cmdf = os.path.join(tcrt, "cmds", SMOKE_TAG + ".cmd")
    cl = os.path.join(tcrt, "out", "smoke", SMOKE_TAG + ".log")
    cmdline = [l[4:] for l in open(cl, errors="replace").read().splitlines() if l.startswith("CMD=")] if os.path.isfile(cl) else []
    ok["G3 smoke cell log CMD= line equals the current smoke command file"] = len(cmdline) == 1 and os.path.isfile(cmdf) and \
        open(cmdf).read() == cmdline[0] + "\n"
    v1ok = os.path.isfile(v1pins) and sha(v1pins) == v1sha
    ok["G4 v1 PIN list has its recorded sha"] = v1ok
    cur_p = os.path.join(tcrt, "PINS_TCRT.txt")
    if v1ok and os.path.isfile(cur_p):
        a, b = pins(v1pins), pins(cur_p)
        keep = [p for p in a if not LAUNCHER.search(p)]
        moved = [p for p in keep if b.get(p) != a[p]]
        ok["G4 every v1 entry outside the launcher set unchanged in the current PIN list"] = bool(keep) and not moved
        if moved:
            print("changed since the smoke:", moved[:10])
        cmds = [p for p in a if "/cmds/" in p]
        ok["G3 every command file pinned identically in v1 and now"] = len(cmds) == 7 and all(b.get(p) == a[p] for p in cmds)
        ok["G4 current PIN list verifies against the files now"] = all(os.path.isfile(p) and sha(p) == h for p, h in b.items())
    else:
        ok["G4 PIN lists readable"] = False
    rd = sj.get("run_dir")
    good = isinstance(rd, str) and os.path.isdir(rd)
    if good:
        for p in (os.path.join(rd, "model_state_dict.pth"), os.path.join(rd, "epoch_ckpt", "e004", "model_state_dict.pth")):
            rt = p + ".runtime.json"
            good = good and os.path.isfile(p) and os.path.isfile(rt) and json.load(open(rt)).get("checkpoint_sha256") == sha(p)
    ok["G5 smoke run dir root and e004 still equal their sidecars"] = good
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--tcrt", "--status", "--tmuxlog", "--v1pins", "--v1sha", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing")
        return 2
    ok = gate(a.tcrt, a.status, a.tmuxlog, a.v1pins, a.v1sha)
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    good = bool(ok) and all(ok.values())
    json.dump({"checks": ok, "pass": good}, open(a.out, "w"), indent=1)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
