"""Stage BB decay-0 contrast (2026-11-27): checks of arm VB2D0 (= VB2 with suffix weight decay 0). A NEW file: the pinned D-a checker
stageBB/check_bb.py is imported and reused, never edited. Outputs are read under BB_OUT_ROOT (the runner sets stageBB/d0/out).
  check_vb2d0.py --check-smoke VB2D0     one Flickr smoke (epochs 0-1) -> out/VB2D0_smoke/smoke_ok.json (written once) with the guards
  check_vb2d0.py --check-cells VB2D0     the three seed-42 cells
  check_vb2d0.py --check-scoring VB2D0   the fifteen scorer outputs
  check_vb2d0.py --resolve-smoke-ok STATUS   prints the smoke_ok path only if: smoke_ok.json exists, arm VB2D0, every check True, guards
                                             are ints in [3600, 43200]; the smoke tmux STATUS file says rc=0 (and no other rc= line); the
                                             smoke cell log's CMD= line equals the current smoke command file. Exit 1 otherwise.
On top of check_bb's VB2 checks (run presence, run-location keys, args vs the CPD run with the arm keys, vision-suffix log lines, 32 suffix
tensors with the pretrained shapes that differ from the verified pretrained blocks, no backbone tensor, scorer outputs + suffix lines):
  args  weight_decay = 0.0 (an arm key; the CPD reference holds 0.06) and the three VB2 suffix keys; nothing else differs from CPD except
        run-location keys and the _pfx10 cache paths (check_bb.args_ok);
  log   the ONE vision optimizer-group line says weight_decay=0.0; "[clip-suffix] epoch e: effective lr 1.000e-05, weight_decay 0.0" is
        printed exactly once for every epoch 0..n-1; no [clip-text-suffix] line;
  csv   log.csv = epochs 0..n-1 exactly, full rows, every train_* / val_* cell finite (copy of check_bb_db.csv_ok, v2 rule);
  ckpt  every clip_vision_suffix.* tensor finite and no clip_text_suffix.* tensor, checked before the "differs from pretrained" verdict."""
import argparse
import importlib.util
import json
import math
import os
import re
import sys

BB = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB"
D0 = os.path.join(BB, "d0")
os.environ.setdefault("BB_OUT_ROOT", os.path.join(D0, "out"))
spec = importlib.util.spec_from_file_location("check_bb_pinned", os.path.join(BB, "check_bb.py"))
CB = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CB)
ARM = "VB2D0"
CB.ARMVAL[ARM] = dict(CB.ARMVAL["VB2"], weight_decay="0.0")
SMOKE_CMD = os.path.join(D0, "cmds", "td1_flickr_V6fK64apG0PSVB2D0SMK_s42.cmd")
REQUIRED, OPTIONAL = ("train_", "val_"), ("eval_",)


def _finite(v):
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def csv_ok(d, n_epochs):
    """(copied from check_bb_db.csv_ok v2) problems of one run's log.csv; empty list = valid."""
    import csv
    p = os.path.join(d, "log.csv")
    if not os.path.isfile(p):
        return ["log.csv missing"]
    rows = list(csv.reader(open(p)))
    if not rows or not rows[0] or rows[0][0] != "epoch":
        return ["no header starting with 'epoch'"]
    h = rows[0]
    probs = []
    if "train_loss" not in h:
        probs.append("no train_loss column")
    unknown = [c for c in h[1:] if not c.startswith(REQUIRED + OPTIONAL)]
    if unknown:
        probs.append(f"unknown columns {unknown[:5]}")
    ep = [r[0] if r else None for r in rows[1:]]
    if ep != [str(i) for i in range(n_epochs)]:
        probs.append(f"epochs {ep[:12]} are not exactly 0..{n_epochs - 1}")
    if any(len(r) != len(h) for r in rows[1:]):
        probs.append("a row is not as wide as the header")
    bad = sorted({c for r in rows[1:] for c, v in zip(h, r) if c.startswith(REQUIRED) and not _finite(v)})
    if bad:
        probs.append(f"non-finite or empty required cells in {bad[:5]}")
    return probs


def wd_log_checks(txt, n_epochs):
    grp = re.findall(r"\[clip-suffix\] optimizer group: (\d+) tensors, ([\d,]+) params @ lr=([0-9.e-]+) weight_decay=([0-9.e+-]+)", txt)
    eps = re.findall(r"\[clip-suffix\] epoch (\d+): effective lr ([0-9.e+-]+), weight_decay ([0-9.e+-]+)", txt)
    ok = {"VB2D0: the one vision optimizer-group line says weight_decay=0.0": len(grp) == 1 and float(grp[0][3]) == 0.0,
          f"VB2D0: 'effective lr 1.000e-05, weight_decay 0.0' printed once for each epoch 0..{n_epochs - 1}":
              sorted(int(e) for e, _, _ in eps) == list(range(n_epochs)) and all(float(l) == 1e-5 and float(w) == 0.0 for _, l, w in eps),
          "VB2D0: no [clip-text-suffix] line (no text suffix)": "[clip-text-suffix]" not in txt}
    return ok


def vision_finite(path, label):
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=False)
    v = [k for k in sd if k.startswith("clip_vision_suffix.")]
    t = [k for k in sd if k.startswith("clip_text_suffix.")]
    bad = sorted(k for k in v if not bool(torch.isfinite(sd[k].float()).all()))
    return {f"{label}: {len(v)} vision suffix tensors all finite, no text suffix tensor": bool(v) and not bad and not t}


def run_checks(d, ref, tag, reftag, log_txt, n_epochs, ckpts):
    ok = {}
    probs = CB.args_ok(d, ref, ARM, tag, reftag)
    ok[f"{tag} args = CPD + _pfx10 paths + VB2 suffix keys + weight_decay 0.0"] = not probs
    for p in probs[:20]:
        print("  args:", p)
    cp = csv_ok(d, n_epochs)
    ok[f"{tag} log.csv: exactly epochs 0..{n_epochs - 1}, full rows, train_* / val_* finite"] = not cp
    for p in cp:
        print("  csv:", p)
    ok.update({f"{tag} {k}": v for k, v in CB.log_checks(log_txt, "VB2", n_epochs).items()})
    ok.update({f"{tag} {k}": v for k, v in wd_log_checks(log_txt, n_epochs).items()})
    for path, label in ckpts:
        fin = vision_finite(path, label)
        ok.update(fin)
        if all(fin.values()):
            ok.update(CB.ckpt_checks(path, "VB2", label, d))
        else:
            ok[f"{label}: 'differs from pretrained' not counted (non-finite or missing suffix tensors)"] = False
    return ok


def check_smoke():
    so = os.path.join(CB.OUT_ROOT, f"{ARM}_smoke")
    tag = CB.tagof("flickr25k", ARM, smoke=True)
    reftag = "td1_flickr_V6fK64apG0PSCPDSMK_s42"
    out = os.path.join(so, "smoke_ok.json")
    if os.path.exists(out):
        print(f"{out} exists; refusing")
        return 2
    ok = {}
    rc = open(os.path.join(so, "cells.txt")).read().split() if os.path.exists(os.path.join(so, "cells.txt")) else []
    d, ref = CB.rdir(tag), CB.rdir(reftag)
    ok[f"{tag} rc 0"] = rc == [f"0|{tag}"]
    ok.update(CB.presence(tag, reftag, "smoke"))
    ok["smoke: args / epoch / log / checkpoint checks ran (both run dirs unique)"] = bool(d and ref)
    if d and ref:
        ok.update(run_checks(d, ref, tag, reftag, CB.run_log(os.path.join(so, f"{tag}.log")), 2,
                             [(os.path.join(d, "model_state_dict.pth"), "final checkpoint")]))
    ok.update(CB.scorer_checks(so, ARM, ("flickr25k_base",), None))
    t = dict(l.split() for l in open(os.path.join(so, "times.txt"))) if os.path.exists(os.path.join(so, "times.txt")) else {}
    try:
        wall = int(t["end"]) - int(t["start"])
    except (KeyError, ValueError):
        wall = None
    ok["smoke cell wall time recorded (10 s .. 3,600 s)"] = wall is not None and 10 <= wall <= 3600
    good = CB.show(ok)
    if good:
        tf = wall / 2.0
        guards = {x: int(max(3600, math.ceil(3 * CB.NEPOCH[x] * tf * CB.ROWS_OPT[x] / 4500 / 600) * 600)) for x in CB.ROWS_OPT}
        sz = os.path.getsize(os.path.join(d, "model_state_dict.pth"))
        json.dump({"arm": ARM, "checks": ok, "smoke_wall_s": wall, "guards_s": guards, "final_checkpoint_bytes": sz}, open(out, "x"), indent=1)
        print("guards (s):", guards, "final checkpoint bytes:", sz)
    return 0 if good else 1


def check_cells():
    ov = os.path.join(CB.OUT_ROOT, ARM)
    rc = open(os.path.join(ov, "run", "cells.txt")).read().split() if os.path.exists(os.path.join(ov, "run", "cells.txt")) else []
    ok = {}
    for ds in CB.DS:
        tag = CB.tagof(ds, ARM)
        reftag = tag.replace(ARM, "CPD", 1)
        d, ref = CB.rdir(tag), CB.rdir(reftag)
        ok[f"{tag} rc 0"] = f"0|{tag}" in rc
        ok.update(CB.presence(tag, reftag, tag))
        ok[f"{tag}: args / epoch / log / checkpoint checks ran (both run dirs unique)"] = bool(d and ref)
        if not (d and ref):
            continue
        ne = 45 if ds == "coco" else 10
        ok.update(run_checks(d, ref, tag, reftag, CB.run_log(os.path.join(ov, "run", f"{tag}.log")), ne,
                             [(os.path.join(d, "model_state_dict.pth"), f"{tag} final"),
                              (os.path.join(d, "epoch_ckpt", CB.EPOCH[ds], "model_state_dict.pth"), f"{tag} {CB.EPOCH[ds]}")]))
    return 0 if CB.show(ok) else 1


def check_scoring():
    return 0 if CB.show(CB.scorer_checks(CB.OUT_ROOT, ARM, tuple(CB.GROUP.values()), None)) else 1


def resolve_smoke_ok(status, out_root=None, smoke_cmd=SMOKE_CMD):
    """returns (path or None, problems)."""
    so = os.path.join(out_root or CB.OUT_ROOT, f"{ARM}_smoke")
    p = os.path.join(so, "smoke_ok.json")
    probs = []
    j = {}
    if not os.path.isfile(p):
        probs.append("no smoke_ok.json")
    else:
        try:
            j = json.load(open(p))
        except ValueError:
            probs.append("smoke_ok.json unreadable")
    if j:
        if j.get("arm") != ARM:
            probs.append(f"arm {j.get('arm')!r}")
        c = j.get("checks") or {}
        if not c or not all(v is True for v in c.values()):
            probs.append("not every smoke check is True")
        g = j.get("guards_s") or {}
        if set(g) != set(CB.ROWS_OPT) or not all(isinstance(v, int) and not isinstance(v, bool) and 3600 <= v <= 43200 for v in g.values()):
            probs.append(f"guards {g}")
    st = open(status).read().splitlines() if os.path.isfile(status) else []
    if "rc=0" not in st or any(l.startswith("rc=") and l != "rc=0" for l in st):
        probs.append(f"smoke tmux status is not rc=0 ({status})")
    tag = CB.tagof("flickr25k", ARM, smoke=True)
    cl = os.path.join(so, f"{tag}.log")
    cmd = [l[4:] for l in open(cl, errors="replace").read().splitlines() if l.startswith("CMD=")] if os.path.isfile(cl) else []
    if not (len(cmd) == 1 and os.path.isfile(smoke_cmd) and open(smoke_cmd).read() == cmd[0] + "\n"):
        probs.append("the smoke cell log's CMD= line differs from the current smoke command file")
    return (None if probs else p), probs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for opt in ("--check-smoke", "--check-cells", "--check-scoring"):
        g.add_argument(opt, choices=[ARM], metavar="ARM")
    g.add_argument("--resolve-smoke-ok", metavar="STATUS")
    a = ap.parse_args()
    if a.resolve_smoke_ok:
        path, probs = resolve_smoke_ok(a.resolve_smoke_ok)
        if path is None:
            for p in probs:
                print("[resolve] refused:", p, file=sys.stderr)
            sys.exit(1)
        print(path)
        sys.exit(0)
    sys.exit(check_smoke() if a.check_smoke else check_cells() if a.check_cells else check_scoring())
