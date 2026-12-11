"""LRM checker (2026-12-04; PREREGISTRATION_LRM.md section 2 / 5). Files only, no model forward, no metric verdict. Never overwrites OUT.
  check_lrm.py smoke --logdir out/smoke --out out/smoke/smoke_check.json
      Gate R: stageTCX/nest_gate.gate(new = CUR-B Flickr s42, ref = replay, upto 9), every item PASS, and the replay's own e004 / e009
      sidecars match. Replay + the two arm smokes: runner rc 0, exactly one run dir (main result/, none in the worktree result/), route
      line, no Traceback, args = CUR-B Flickr s42 args except the allowed keys, the log header = CUR-B header minus exactly the removed
      term's columns, rows 0..stop in order with every train_* value finite.
  check_lrm.py cells --logdir out/cells --out out/cells/cells_check.json
      The 18 arm cells: the same per-run items, stop 59, rows 0..59, epoch checkpoints e004..e059 present with matching sidecars, final
      model_state_dict.pth present.
  exit 0 only if every item of every entry passes; an exception inside an entry is a failed item (never ignored)."""
import argparse
import csv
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
RO_DEFAULTS = {"free_router_readout": "shared", "free_router_readout_rank": "192", "routing_sparse_ot_teacher_only": "False"}
REMOVED = {"BU0": ("lambda_bu", ["loss_bu", "loss_cb_balance", "loss_cb_uncorr"]), "QU0": ("lambda_quant", ["loss_quant"]),
           "RPL": (None, [])}


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


G = _mod("gen_lrm_for_check", os.path.join(TD, "stageLRM", "gen_lrm.py"))
NG = _mod("nest_gate_for_lrm", os.path.join(TD, "stageTCX", "nest_gate.py"))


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


def curb_dir(ds, s):
    m, w = run_dirs(ds, G.curb_tag(ds, s))
    assert len(m) == 1 and not w, ("CUR-B run dir", ds, s, m, w)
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
    key = REMOVED[arm][0]
    allowed = PATHS | {"stop_after_epoch"} | ({key} if key else set())
    ok["no reference key missing"] = not (set(r) - set(a))
    differ = sorted(k for k in set(r) & set(a) if k not in allowed and a[k] != r[k])
    ok["shared keys equal except paths / date / tag / stop / the arm lambda"] = not differ
    if differ:
        info["differing_keys"] = [(k, r[k], a[k]) for k in differ[:10]]
    new_keys = {k: a[k] for k in set(a) - set(r)}
    ok["new keys = exactly the three RO/TSOT keys at their defaults"] = new_keys == RO_DEFAULTS
    if new_keys != RO_DEFAULTS:
        info["new_keys"] = new_keys
    if key:
        ok[f"{key} = 0.0 (reference {r.get(key)})"] = a.get(key) == "0.0" and finite(r.get(key)) and float(r[key]) > 0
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
    gone = [f"{p}_{c}" for c in REMOVED[arm][1] for p in ("train", "val")]
    ok["header = CUR-B header minus exactly the removed term's columns"] = hn == [h for h in href if h not in gone] and \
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
            ok.update({f"log: {k}": v for k, v in check_log(os.path.join(d, "log.csv"), os.path.join(ref_dir, "log.csv"), arm,
                                                             stop).items()})
            if ckpts:
                for e in range(4, stop + 1, 5):
                    p = os.path.join(d, "epoch_ckpt", f"e{e:03d}", "model_state_dict.pth")
                    ok[f"e{e:03d} checkpoint present, bytes = its sidecar sha"] = NG.sidecar_ok(p)
                ok["final model_state_dict.pth present"] = os.path.isfile(os.path.join(d, "model_state_dict.pth"))
    except Exception as ex:
        ok["entry evaluated without an exception"] = False
        info["error"] = {"type": type(ex).__name__, "message": str(ex)[:2000]}
    return ok, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "cells"])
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
        fl = curb_dir("flickr", 42)
        res[G.REPLAY] = entry(G.REPLAY, "flickr", fl, "RPL", 9, a.logdir, rcs, True)
        main_, wt = run_dirs("flickr", G.REPLAY)
        if len(main_) == 1 and not wt:
            try:
                n_ok, n_info = NG.gate(fl, main_[0], 9)
                res[G.REPLAY][0].update({f"gate R: {k}": v for k, v in n_ok.items()})
                for e in (4, 9):
                    res[G.REPLAY][0][f"gate R: replay e{e:03d} bytes = its sidecar sha"] = n_info.get(f"ref_e{e:03d}_sidecar_match") is True
                res[G.REPLAY][1]["gate_R_info"] = n_info
            except Exception as ex:
                res[G.REPLAY][0]["gate R evaluated without an exception"] = False
                res[G.REPLAY][1]["gate_R_error"] = repr(ex)
        else:
            res[G.REPLAY][0]["gate R: replay run dir unique"] = False
        for arm, tag in G.SMOKES.items():
            res[tag] = entry(tag, "flickr", fl, arm, 1, a.logdir, rcs, False)
        want = 3
    else:
        for ds in G.STEM:
            for s in G.SEEDS:
                ref = curb_dir(ds, s)
                for arm in G.ARMS:
                    t = G.arm_tag(ds, arm, s)
                    res[t] = entry(t, ds, ref, arm, 59, a.logdir, rcs, True)
        want = 18
    entries = {k: v for k, v in res.items() if k != "cells.txt"}
    good = "cells.txt" not in res and len(entries) == want and all(v[0] and all(v[0].values()) for v in entries.values())
    for t, (ok, _i) in res.items():
        bad = [k for k, v in ok.items() if not v]
        print(f"[{'PASS' if ok and not bad else 'FAIL'}] {t}" + (f"  failed: {bad}" if bad else ""))
    with open(a.out, "x") as f:
        json.dump({"mode": a.mode, "pass": good, "entries": {t: {"checks": ok, "info": i} for t, (ok, i) in res.items()}}, f, indent=1)
    print("PASS" if good else "FAIL", a.out)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
