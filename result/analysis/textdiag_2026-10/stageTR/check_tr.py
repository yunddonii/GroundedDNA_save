"""TR checker (2026-12-09; PREREGISTRATION_TR.md section 4). Files only, no model forward, no metric verdict. Never overwrites OUT.
Derived from stageTK/check_tk.py; the reference run of every entry is the BU0 run of the same dataset / seed.
  check_tr.py smoke --logdir out/smoke --out out/smoke/smoke_check.json
      Gate R2: the BU0RPLTR replay (BU0 Flickr s42 command, stop 9, TR tree, new flag off): per-run items +
      stageTCX/nest_gate.gate(new = BU0 Flickr s42, ref = replay, 9) every item PASS and replay e004 / e009 sidecars match.
      The arm smoke (BU0TPR Flickr s42, stop 1): per-run items + the mechanism items.
  check_tr.py cells --logdir out/cells --out out/cells/cells_check.json
      The 9 BU0TPR cells: per-run items, stop 59, rows 0..59, checkpoints e004..e059 with matching sidecars, final model present,
      mechanism items.
Per-run items: runner rc 0; exactly one run dir (main result/, none in the worktree result/); route line; no Traceback; args = BU0 args
plus exactly the new keys of gen_tr.NEW_KEYS (replay values for the replay, arm values for the arm); shared keys equal except paths /
date / tag / stop (no other shared change: the arm keeps the top-p mask and its window); routing_adaptive_topp True, router_type
sinkhorn, plan_distill_target postmask and lambda_bu 0.0 as in BU0; log header = BU0 header (replay) or BU0 header with exactly
train_ / val_routing_fraction_all_slots inserted after the matching routing_fraction_top1 column (arm); rows 0..stop in order; every
train_* value finite.
Mechanism items (arm only): epoch-0 train_routing_mean_effective_k finite, within [1, 4] and != BU0's epoch-0 value;
val_routing_mean_effective_k finite and within [1, 4] in every row; train_ / val_routing_fraction_all_slots finite and within [0, 1]
in every row.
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
M_LOCAL = 4


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


G = _mod("gen_tr_for_check", os.path.join(TD, "stageTR", "gen_tr.py"))
NG = _mod("nest_gate_for_tr", os.path.join(TD, "stageTCX", "nest_gate.py"))
NEW_COLS = ("routing_fraction_all_slots",)   # logged only with the arm flag, right after routing_fraction_top1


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


def in_k_range(x):
    return finite(x) and 1.0 <= float(x) <= float(M_LOCAL)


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


def check_args(new, ref, is_arm, stop):
    """is_arm False = the Gate-R2 replay (new flag off, top-p mask on as in BU0)."""
    ok, info = {}, {}
    a, r = arg_values(new), arg_values(ref)
    nk = set(G.NEW_KEYS)
    ok["the BU0 reference has none of the new keys"] = not (nk & set(r))
    ok["key set = BU0 keys + exactly the new keys"] = set(a) == set(r) | nk
    if set(a) != set(r) | nk:
        info["key_set_diff"] = sorted(set(a) ^ (set(r) | nk))
    allowed = PATHS | {"stop_after_epoch"} | (set(G.ARM_SHARED_CHANGE) if is_arm else set())
    differ = sorted(k for k in set(r) & set(a) if k not in allowed and a[k] != r[k])
    ok["shared keys equal except paths / date / tag / stop (and the arm's allowed change)"] = not differ
    if differ:
        info["differing_keys"] = [(k, r[k], a[k]) for k in differ[:10]]
    for k, (v_ref, v_arm) in G.ARM_SHARED_CHANGE.items():
        want = v_arm if is_arm else v_ref
        ok[f"{k} = {want} (BU0 {v_ref})"] = a.get(k) == want and r.get(k) == v_ref
    for k, (v_rep, v_arm) in G.NEW_KEYS.items():
        want = v_arm if is_arm else v_rep
        ok[f"{k} = {want}"] = a.get(k) == want
    ok["routing_adaptive_topp True in run and reference"] = a.get("routing_adaptive_topp") == "True" == r.get("routing_adaptive_topp")
    ok["router_type sinkhorn and plan_distill_target postmask (as BU0)"] = a.get("router_type") == "sinkhorn" == r.get("router_type") \
        and a.get("plan_distill_target") == "postmask" == r.get("plan_distill_target")
    ok["lambda_bu = 0.0 in run and reference"] = a.get("lambda_bu") == "0.0" == r.get("lambda_bu")
    ok[f"stop_after_epoch = {stop}"] = a.get("stop_after_epoch") == str(stop)
    ok["random_seed and val_split_seed equal the reference"] = a.get("random_seed") == r.get("random_seed") and \
        a.get("val_split_seed") == r.get("val_split_seed") == "42"
    return ok, info


def read_rows(p):
    with open(p, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def arm_header(href):
    """BU0 header with train_ / val_<NEW_COLS> inserted right after the matching routing_fraction_top1 column."""
    h = []
    for x in href:
        h.append(x)
        for p in ("train_", "val_"):
            if x == p + "routing_fraction_top1":
                h += [p + c for c in NEW_COLS]
    return h


def frac01(x):
    return finite(x) and 0.0 <= float(x) <= 1.0


def check_log(new, ref, is_arm, stop):
    ok, info = {}, {}
    href, bref = read_rows(ref)
    hn, body = read_rows(new)
    want = arm_header(href) if is_arm else href
    ok["header = BU0 header" + (" + train_ / val_routing_fraction_all_slots" if is_arm else "")] = hn == want and \
        (not is_arm or len(want) == len(href) + 2 * len(NEW_COLS))
    ei = hn.index("epoch")
    ok[f"rows = epochs 0..{stop} in order"] = [r[ei] for r in body] == [str(e) for e in range(stop + 1)]
    tr = [i for i, h in enumerate(hn) if h.startswith("train_")]
    ok["every train_* value finite in every row"] = bool(body) and bool(tr) and all(finite(r[i]) for r in body for i in tr)
    if is_arm:
        col = {h: i for i, h in enumerate(hn)}
        cref = {h: i for i, h in enumerate(href)}
        r0 = bref[0] if bref and bref[0][cref["epoch"]] == "0" else None
        v = body[0][col["train_routing_mean_effective_k"]] if body else None
        b = r0[cref["train_routing_mean_effective_k"]] if r0 else None
        ok["mechanism: epoch-0 train_routing_mean_effective_k finite and within [1, 4]"] = in_k_range(v)
        ok["mechanism: epoch-0 train_routing_mean_effective_k differs from BU0's"] = in_k_range(v) and finite(b) and \
            float(v) != float(b)
        ok["mechanism: val_routing_mean_effective_k finite and within [1, 4] in every row"] = bool(body) and \
            all(in_k_range(r[col["val_routing_mean_effective_k"]]) for r in body)
        for p in ("train_", "val_"):
            c = p + "routing_fraction_all_slots"
            ok[f"mechanism: {c} finite and within [0, 1] in every row"] = bool(body) and c in col and \
                all(frac01(r[col[c]]) for r in body)
        info["epoch0_train_routing_mean_effective_k"] = {"arm": v, "bu0": b}
    return ok, info


def entry(tag, ds, ref_dir, is_arm, stop, logdir, rcs, ckpts):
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
            a_ok, a_info = check_args(os.path.join(d, "args.txt"), os.path.join(ref_dir, "args.txt"), is_arm, stop)
            ok.update({f"args: {k}": v for k, v in a_ok.items()})
            info.update(a_info)
            l_ok, l_info = check_log(os.path.join(d, "log.csv"), os.path.join(ref_dir, "log.csv"), is_arm, stop)
            ok.update({f"log: {k}": v for k, v in l_ok.items()})
            info.update(l_info)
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
        fl = bu0_dir("flickr", 42)
        res[G.REPLAY] = entry(G.REPLAY, "flickr", fl, False, 9, a.logdir, rcs, True)
        main_, wt = run_dirs("flickr", G.REPLAY)
        if len(main_) == 1 and not wt:
            try:
                n_ok, n_info = NG.gate(fl, main_[0], 9)
                res[G.REPLAY][0].update({f"gate R2: {k}": v for k, v in n_ok.items()})
                for e in (4, 9):
                    res[G.REPLAY][0][f"gate R2: replay e{e:03d} bytes = its sidecar sha"] = n_info.get(f"ref_e{e:03d}_sidecar_match") is True
                res[G.REPLAY][1]["gate_R2_info"] = n_info
            except Exception as ex:
                res[G.REPLAY][0]["gate R2 evaluated without an exception"] = False
                res[G.REPLAY][1]["gate_R2_error"] = repr(ex)
        else:
            res[G.REPLAY][0]["gate R2: replay run dir unique"] = False
        res[G.smoke_tag()] = entry(G.smoke_tag(), "flickr", fl, True, 1, a.logdir, rcs, False)
        want = 2
    else:
        for ds in G.STEM:
            for s in G.SEEDS:
                t = G.arm_tag(ds, s)
                res[t] = entry(t, ds, bu0_dir(ds, s), True, 59, a.logdir, rcs, True)
        want = 9
    entries = {k: v for k, v in res.items() if k != "cells.txt"}
    good = "cells.txt" not in res and len(entries) == want and all(v[0] and all(v[0].values()) for v in entries.values())
    for t, (ok, _i) in res.items():
        bad = [k for k, v in ok.items() if not v]
        print(f"[{'PASS' if ok and not bad else 'FAIL'}] {t}" + (f"  failed: {bad}" if bad else ""))
    with open(a.out, "x") as f:
        json.dump({"mode": a.mode, "arm": G.ARM, "pass": good, "entries": {t: {"checks": ok, "info": i} for t, (ok, i) in res.items()}},
                  f, indent=1)
    print("PASS" if good else "FAIL", a.out)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
