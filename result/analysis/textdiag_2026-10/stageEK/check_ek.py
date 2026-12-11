"""EK checker (2026-12-08; PREREGISTRATION_EK.md section 4). Files only, no model forward, no metric verdict. Never overwrites OUT.
Derived from stageQR/check_qr.py and stageCJ/check_cj.py (Gate R2); the reference run of every entry is the BU0 run of the same
dataset / seed.
  check_ek.py smoke --logdir out/smoke --out out/smoke/smoke_check.json
      Gate R2: the BU0RPLEK replay (BU0 Flickr s42 command, stop 9, EK tree, both new flags at defaults): per-run items +
      stageTCX/nest_gate.gate(new = BU0 Flickr s42, ref = replay, 9) every item PASS and replay e004 / e009 sidecars match.
      The two arm smokes (Flickr s42, stop 1): per-run items + the arm's mechanism items.
  check_ek.py cells --arm BU0DE0|BU0TKE --logdir out/cells_<arm> --out out/cells_<arm>/cells_check.json
      The 9 arm cells: per-run items, stop 59, rows 0..59, checkpoints e004..e059 with matching sidecars, final model present, and the
      arm's mechanism items.
Per-run items: runner rc 0; exactly one run dir (main result/, none in the worktree result/); route line; no Traceback; args = BU0 args
plus exactly the two new keys (dna_entropy_weight, text_code_kl_geometry), shared keys equal except paths / date / tag / stop, new
keys at their defaults except the arm's own key = the arm value; lambda_bu 0.0; log header = BU0 header; rows 0..stop in order; every
train_* value finite.
Mechanism items: BU0DE0 - train_loss_dna = eta x train_loss_base_balance and val_loss_dna = eta x val_loss_base_balance in every row
(rel 1e-5, abs 1e-9), epoch-0 train_loss_dna differs from BU0's; BU0TKE - epoch-0 train_loss_text_code_kl finite, > 0 and differs from
BU0's.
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


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


G = _mod("gen_ek_for_check", os.path.join(TD, "stageEK", "gen_ek.py"))
NG = _mod("nest_gate_for_ek", os.path.join(TD, "stageTCX", "nest_gate.py"))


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


def close(a, b):
    a, b = float(a), float(b)
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= max(1e-9, 1e-5 * max(abs(a), abs(b)))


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
    """arm None = the Gate-R2 replay (both new keys at their defaults)."""
    ok, info = {}, {}
    a, r = arg_values(new), arg_values(ref)
    nk = set(G.NEW_KEYS)
    ok["the BU0 reference has neither new key"] = not (nk & set(r))
    ok["key set = BU0 keys + exactly the two new keys"] = set(a) == set(r) | nk
    if set(a) != set(r) | nk:
        info["key_set_diff"] = sorted(set(a) ^ (set(r) | nk))
    allowed = PATHS | {"stop_after_epoch"}
    differ = sorted(k for k in set(r) & set(a) if k not in allowed and a[k] != r[k])
    ok["shared keys equal except paths / date / tag / stop"] = not differ
    if differ:
        info["differing_keys"] = [(k, r[k], a[k]) for k in differ[:10]]
    want = dict(G.NEW_KEYS)
    if arm is not None:
        key, val = G.ARMS[arm]
        want[key.lstrip("-")] = val
    for k, v in want.items():
        ok[f"{k} = {v}"] = a.get(k) == v
    ok["lambda_bu = 0.0 in run and reference"] = a.get("lambda_bu") == "0.0" == r.get("lambda_bu")
    ok["lambda_dna = lambda_quant = 0.05 and eta_base_balance = 0.3 (as BU0)"] = \
        a.get("lambda_dna") == "0.05" == a.get("lambda_quant") and a.get("eta_base_balance") == "0.3"
    ok["lambda_text_code_kl > 0 and vq_distance_mode euclidean (as BU0)"] = finite(a.get("lambda_text_code_kl")) and \
        float(a.get("lambda_text_code_kl")) > 0 and a.get("vq_distance_mode") == "euclidean"
    ok[f"stop_after_epoch = {stop}"] = a.get("stop_after_epoch") == str(stop)
    ok["random_seed and val_split_seed equal the reference"] = a.get("random_seed") == r.get("random_seed") and \
        a.get("val_split_seed") == r.get("val_split_seed") == "42"
    return ok, info


def read_rows(p):
    with open(p, newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def check_log(new, ref, arm, stop, eta):
    ok, info = {}, {}
    href, bref = read_rows(ref)
    hn, body = read_rows(new)
    ok["header = BU0 header"] = hn == href
    ei = hn.index("epoch")
    ok[f"rows = epochs 0..{stop} in order"] = [r[ei] for r in body] == [str(e) for e in range(stop + 1)]
    tr = [i for i, h in enumerate(hn) if h.startswith("train_")]
    ok["every train_* value finite in every row"] = bool(body) and bool(tr) and all(finite(r[i]) for r in body for i in tr)
    col = {h: i for i, h in enumerate(hn)}
    cref = {h: i for i, h in enumerate(href)}
    r0 = bref[0] if bref and bref[0][cref["epoch"]] == "0" else None
    if arm == "BU0DE0":
        bad = []
        for r in body:
            for p in ("train", "val"):
                d, b = r[col[f"{p}_loss_dna"]], r[col[f"{p}_loss_base_balance"]]
                if not (finite(d) and finite(b) and close(d, eta * float(b))):
                    bad.append((r[ei], p, d, b))
        ok["mechanism: loss_dna = eta x loss_base_balance (train and val) in every row"] = bool(body) and not bad
        if bad:
            info["dna_identity_failures"] = bad[:5]
        ok["mechanism: epoch-0 train_loss_dna differs from BU0's"] = r0 is not None and bool(body) and \
            body[0][col["train_loss_dna"]] != r0[cref["train_loss_dna"]]
    elif arm == "BU0TKE":
        v = body[0][col["train_loss_text_code_kl"]] if body else None
        ok["mechanism: epoch-0 train_loss_text_code_kl finite and > 0"] = finite(v) and float(v) > 0
        ok["mechanism: epoch-0 train_loss_text_code_kl differs from BU0's"] = r0 is not None and v is not None and \
            v != r0[cref["train_loss_text_code_kl"]]
        info["epoch0_train_loss_text_code_kl"] = {"arm": v, "bu0": r0[cref["train_loss_text_code_kl"]] if r0 else None}
    return ok, info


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
            eta = float(arg_values(os.path.join(d, "args.txt"))["eta_base_balance"])
            l_ok, l_info = check_log(os.path.join(d, "log.csv"), os.path.join(ref_dir, "log.csv"), arm, stop, eta)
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
            print("smoke checks both arms and the replay; --arm not allowed")
            return 2
        fl = bu0_dir("flickr", 42)
        res[G.REPLAY] = entry(G.REPLAY, "flickr", fl, None, 9, a.logdir, rcs, True)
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
