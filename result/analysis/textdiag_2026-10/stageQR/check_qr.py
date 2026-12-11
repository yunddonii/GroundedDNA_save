"""QR checker (2026-12-06; PREREGISTRATION_QR.md section 4). Files only, no model forward, no metric verdict. Never overwrites OUT.
Derived from stageCJ/check_cj.py; the reference run of every entry is the BU0 run of the same dataset / seed.
  check_qr.py smoke --logdir out/smoke --out out/smoke/smoke_check.json
      Gate R2 binding: stageCJ/out/smoke/SMOKE_OK.json passes and its pins_sha256 = sha256(stageCJ/PINS_CJ.txt) now (same tree as CJ).
      The two arm smokes (Flickr s42, stop 1): runner rc 0, exactly one run dir (main result/, none in the worktree result/), route
      line, no Traceback, args = BU0 Flickr s42 args except paths / date / tag / stop / the arm weight (no key added or missing), the
      arm weight = 0.0 (reference 0.05), the other weight unchanged, lambda_bu 0.0, log header = BU0 header minus exactly the removed
      term's train_ / val_ columns, rows 0..stop in order, every train_* value finite.
  check_qr.py cells --arm BU0QU0|BU0DN0 --logdir out/cells_<arm> --out out/cells_<arm>/cells_check.json
      The 9 arm cells: the same per-run items, stop 59, rows 0..59, checkpoints e004..e059 with matching sidecars, final model present.
  exit 0 only if every item of every entry passes; an exception inside an entry is a failed item (never ignored)."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import sys

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
R = "/home/yschoi/GroundedDNA/result"
WR = "/home/yschoi/gdna_textdiag/result"
SUF = "+bs+64+e+60+proj_lr+0.001"
ROUTE_LINE = "[storage_entry] route=/home/yschoi/GroundedDNA;"
DSNAME = {"coco": "mscoco", "nus": "nuswide", "flickr": "flickr25k"}
PATHS = {"save_result_path", "save_log_path", "save_model_state_path", "date", "tag"}


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


G = _mod("gen_qr_for_check", os.path.join(TD, "stageQR", "gen_qr.py"))
NG = _mod("nest_gate_for_qr", os.path.join(TD, "stageTCX", "nest_gate.py"))
OTHER = {"--lambda_quant": "lambda_dna", "--lambda_dna": "lambda_quant"}


def arg_values(p):
    d = {}
    for line in open(p):
        m = re.match(r"^([A-Za-z0-9_]+)-", line.rstrip("\n"))
        if m:
            if m.group(1) in d:
                raise ValueError(f"duplicate key {m.group(1)} in {p}")
            d[m.group(1)] = line.rstrip("\n")[len(m.group(1)):].lstrip("-")
    return d


def finite(x):
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def run_dirs(ds, tag):
    pat = re.compile(r"^\d{6}\+" + DSNAME[ds] + "_setting1_" + re.escape(tag) + re.escape(SUF) + "$")
    main = sorted(os.path.join(R, d) for d in os.listdir(R) if pat.match(d))
    wt = sorted(os.path.join(WR, d) for d in os.listdir(WR) if pat.match(d)) if os.path.isdir(WR) else []
    return main, wt


def bu0_dir(ds, s):
    m, w = run_dirs(ds, G.bu0_tag(ds, s))
    assert len(m) == 1 and not w, ("BU0 run dir", ds, s, m, w)
    return m[0]


def cells_rc(p):
    d = {}
    for line in open(p):
        rc, t = line.rstrip("\n").split("|", 1)
        assert t not in d, f"tag twice in cells.txt: {t}"
        d[t] = int(rc)
    return d


def check_args(new, ref, arm, stop):
    ok, info = {}, {}
    a, r = arg_values(new), arg_values(ref)
    key = G.ARMS[arm].lstrip("-")
    other = OTHER[G.ARMS[arm]]
    allowed = PATHS | {"stop_after_epoch", key}
    ok["same key set as the BU0 reference"] = set(a) == set(r)
    if set(a) != set(r):
        info["key_set_diff"] = sorted(set(a) ^ set(r))
    differ = sorted(k for k in set(r) & set(a) if k not in allowed and a[k] != r[k])
    ok[f"shared keys equal except paths / date / tag / stop / {key}"] = not differ
    if differ:
        info["differing_keys"] = [(k, r[k], a[k]) for k in differ[:10]]
    ok[f"reference {key} = {G.BASE_VAL}"] = r.get(key) == G.BASE_VAL
    ok[f"{key} = {G.ARM_VAL}"] = a.get(key) == G.ARM_VAL
    ok[f"{other} unchanged = {G.BASE_VAL}"] = a.get(other) == G.BASE_VAL == r.get(other)
    ok["lambda_bu = 0.0 in run and reference"] = a.get("lambda_bu") == "0.0" == r.get("lambda_bu")
    ok[f"stop_after_epoch = {stop}"] = a.get("stop_after_epoch") == str(stop)
    ok["random_seed and val_split_seed equal the reference"] = a.get("random_seed") == r.get("random_seed") and \
        a.get("val_split_seed") == r.get("val_split_seed") == "42"
    return ok, info


def check_log(new, ref, arm, stop):
    ok = {}
    with open(ref, newline="") as f:
        href = next(csv.reader(f))
    with open(new, newline="") as f:
        rows = list(csv.reader(f))
    hn, body = rows[0], rows[1:]
    gone = [f"{p}_{c}" for c in G.REMOVED_COLS[arm] for p in ("train", "val")]
    ok["header = BU0 header minus exactly the removed term's columns"] = hn == [h for h in href if h not in gone] and \
        all(g in href for g in gone)
    ei = hn.index("epoch")
    ok[f"rows = epochs 0..{stop} in order"] = [r[ei] for r in body] == [str(e) for e in range(stop + 1)]
    tr = [i for i, h in enumerate(hn) if h.startswith("train_")]
    ok["every train_* value finite in every row"] = bool(body) and bool(tr) and all(finite(r[i]) for r in body for i in tr)
    return ok


def entry(tag, ds, ref_dir, arm, stop, logdir, rcs, ckpts):
    ok, info = {}, {}
    try:
        ok["runner rc 0"] = rcs.get(tag) == 0
        main, wt = run_dirs(ds, tag)
        ok["exactly one run dir in main result/, none in the worktree result/"] = len(main) == 1 and not wt
        lp = os.path.join(logdir, tag + ".log")
        txt = open(lp, errors="replace").read() if os.path.isfile(lp) else ""
        ok["cell log names the round-7 route"] = ROUTE_LINE in txt
        ok["cell log has no Traceback"] = bool(txt) and "Traceback" not in txt
        if len(main) == 1 and not wt:
            d = main[0]
            info["run_dir"] = d
            a_ok, a_info = check_args(os.path.join(d, "args.txt"), os.path.join(ref_dir, "args.txt"), arm, stop)
            ok.update({f"args: {k}": v for k, v in a_ok.items()})
            info.update(a_info)
            ok.update({f"log: {k}": v for k, v in check_log(os.path.join(d, "log.csv"), os.path.join(ref_dir, "log.csv"),
                                                             arm, stop).items()})
            if ckpts:
                for e in range(4, stop + 1, 5):
                    p = os.path.join(d, "epoch_ckpt", f"e{e:03d}", "model_state_dict.pth")
                    ok[f"e{e:03d} checkpoint present, bytes = its sidecar sha"] = NG.sidecar_ok(p)
                ok["final model_state_dict.pth present"] = os.path.isfile(os.path.join(d, "model_state_dict.pth"))
    except Exception as ex:
        ok["entry evaluated without an exception"] = False
        info["error"] = {"type": type(ex).__name__, "message": str(ex)[:2000]}
    return ok, info


def gate_r2_binding():
    ok, info = {}, {}
    try:
        so = json.load(open(os.path.join(TD, "stageCJ", "out", "smoke", "SMOKE_OK.json")))
        pin = hashlib.sha256(open(os.path.join(TD, "stageCJ", "PINS_CJ.txt"), "rb").read()).hexdigest()
        ok["CJ SMOKE_OK.json pass"] = so.get("pass") is True
        ok["CJ SMOKE_OK pins_sha256 = sha256(PINS_CJ.txt) now"] = so.get("pins_sha256") == pin
        info["pins_cj_sha256"] = pin
    except Exception as ex:
        ok["gate R2 binding evaluated without an exception"] = False
        info["error"] = repr(ex)
    return ok, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "cells"])
    ap.add_argument("--arm", choices=sorted(G.ARMS))
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing")
        return 2
    res = {}
    try:
        rcs = cells_rc(os.path.join(a.logdir, "cells.txt"))
    except Exception as ex:
        rcs = {}
        res["cells.txt"] = ({"cells.txt readable": False}, {"error": repr(ex)})
    if a.mode == "smoke":
        if a.arm is not None:
            print("smoke checks both arms; --arm not allowed")
            return 2
        fl = bu0_dir("flickr", 42)
        res["gate_R2_binding"] = gate_r2_binding()
        for arm in sorted(G.ARMS):
            res[G.smoke_tag(arm)] = entry(G.smoke_tag(arm), "flickr", fl, arm, 1, a.logdir, rcs, False)
        want = 3
    else:
        if a.arm is None:
            print("cells needs --arm")
            return 2
        for ds in G.STEM:
            for s in G.SEEDS:
                t = G.arm_tag(a.arm, ds, s)
                res[t] = entry(t, ds, bu0_dir(ds, s), a.arm, 59, a.logdir, rcs, True)
        want = 9
    entries = {k: v for k, v in res.items() if k != "cells.txt"}
    good = "cells.txt" not in res and len(entries) == want and all(v[0] and all(v[0].values()) for v in entries.values())
    for t, (ok, _i) in res.items():
        bad = [k for k, v in ok.items() if not v]
        print(f"[{'PASS' if ok and not bad else 'FAIL'}] {t}" + (f"  failed: {bad}" if bad else ""))
    with open(a.out, "x") as f:
        json.dump({"mode": a.mode, "arm": a.arm, "pass": good, "entries": {t: {"checks": ok, "info": i} for t, (ok, i) in res.items()}},
                  f, indent=1)
    print("PASS" if good else "FAIL", a.out)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
