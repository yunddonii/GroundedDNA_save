"""TCX run checks (written before any TCX run exists; adapted from stageSR/tcrt/check_tcrt.py, dataset-aware). Reads finished run
directories only; starts nothing, changes nothing.

  check_tcx.py smoke DIR     -> DIR/smoke_ok.json once, when every check passes; exit 0 pass, 1 fail, 2 refused
  check_tcx.py cells DIR     -> DIR/cells_ok.json once; exit 0 / 1 / 2

Per run (tag from gen_tcx):
  - the runner recorded rc 0; exactly one run dir YYMMDD+<dsname>_setting1_<tag>+bs+64+e+60+proj_lr+0.001 under
    /home/yschoi/GroundedDNA/result and none in the worktree result/; the cell log names the round-7 route and has no "Traceback";
  - args.txt as RAW LINES per key vs the 11-24 CPD s42 run of the same dataset: no reference key missing; every shared key identical
    except path / date / tag keys, stop_after_epoch, random_seed and cibhash_dynamic_tau_space; keys new since 11-24 are listed;
    explicit values: use_gumbel_softmax False, hash_target_mode siglip_cos, num_semantic_parts 5, num_codebooks 5, random_seed,
    epoch_checkpoint_every 5, stop_after_epoch, epoch 60, lr_schedule_horizon 60, sinkhorn_schedule_horizon 45 (COCO) / 10,
    routing_plan_detach_pool True, cibhash_dynamic_tau_space raw (XB) / centered (XT);
  - log.csv: epochs 0..stop in order; (v2, TCXI1) the train_* columns equal the 11-24 reference run's train_* columns (train_loss
    included) and every row holds a non-empty finite value in each; eval_mAP_at_R finite at the last epoch;
  - checkpoints from their BYTES: root and every epoch_ckpt/eXXX (e004, e009, ... up to stop) exist; each runtime record names epoch
    XXX and a checkpoint_sha256 equal to the file's own sha256; root vs the last epoch checkpoint: compact_save.check_equal.
cells additionally: per dataset and seed, XB and XT carry the same args keys and differ only in path / date / tag + the flag key.
smoke: the tau smoke (COCO XT s42, stop 4) and the nest smoke (Flickr XB s42, stop 14) both pass the per-run checks; wall times from
times.txt (10 .. 3,600 s each); tau_evidence.json pass with its record inside DIR; nest_smoke.json (nest_gate.py on the nest smoke
vs the 11-24 CPD Flickr s42 run, epochs 0..9) pass and names that run dir. guard per 60-epoch cell = max(7,200,
ceil(3 x 60 x tau_wall / 5 / 600) x 600) s (COCO per-epoch wall; NUS per-epoch is about the same, Flickr about half).
"""
import csv
import hashlib
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_tcx as G  # noqa: E402
sys.path.insert(0, "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCK")
import compact_save as CS  # noqa: E402  (check_equal only)

RES = "/home/yschoi/GroundedDNA/result"
WT_RES = "/home/yschoi/gdna_textdiag/result"
SUF = "+bs+64+e+60+proj_lr+0.001"
IGNORE = {"date", "save_result_path", "save_log_path", "save_model_state_path", "tag"}
FLAGKEY = "cibhash_dynamic_tau_space"
REF_RUN = {ds: os.path.join(RES, f"261124+{G.DSNAME[ds]}_setting1_td1_{ds}_{G.RECIPE[ds]}CPD_N{G.PRIMARY[ds]}_s42{SUF}") for ds in G.DATASETS}
ROUTE_LINE = "[storage_entry] route=/home/yschoi/GroundedDNA;"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def arg_lines(p):
    d = {}
    for line in open(p):
        m = re.match(r"^([A-Za-z0-9_]+)-", line.rstrip("\n"))
        if m:
            if m.group(1) in d:
                raise ValueError(f"duplicate key {m.group(1)} in {p}")
            d[m.group(1)] = line.rstrip("\n")
    return d


def value(line, key):
    """Value of a raw args.txt line for keys whose values never start with '-'."""
    return line[len(key):].lstrip("-")


def run_dirs(ds, tag, res=RES, wt_res=WT_RES):
    pat = re.compile(r"^\d{6}\+" + G.DSNAME[ds] + "_setting1_" + re.escape(tag) + re.escape(SUF) + "$")
    main = sorted(os.path.join(res, d) for d in os.listdir(res) if pat.match(d))
    wt = sorted(os.path.join(wt_res, d) for d in os.listdir(wt_res) if pat.match(d)) if os.path.isdir(wt_res) else []
    return main, wt


def cells_rc(p):
    out = {}
    if os.path.isfile(p):
        for line in open(p):
            line = line.strip()
            if line:
                rc, t = line.split("|", 1)
                out[t] = int(rc)
    return out


def finite(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v)


def check_run(ds, tag, seed, arm, stop, logdir, res=RES, wt_res=WT_RES, ref=None, ref_log=None):
    """arm in {'XB', 'XT'}; returns (ok dict, run dir or None, new keys list)."""
    ok = {}
    rc = cells_rc(os.path.join(logdir, "cells.txt"))
    ok[f"{tag} runner rc 0"] = rc.get(tag) == 0
    main, wt = run_dirs(ds, tag, res, wt_res)
    ok[f"{tag} exactly one run dir under {res}, none in the worktree result/"] = len(main) == 1 and not wt
    logp = os.path.join(logdir, tag + ".log")
    txt = open(logp, errors="replace").read() if os.path.isfile(logp) else ""
    ok[f"{tag} cell log names the round-7 route"] = ROUTE_LINE in txt
    ok[f"{tag} cell log has no Traceback"] = bool(txt) and "Traceback" not in txt
    if len(main) != 1:
        return ok, None, []
    d = main[0]
    a = arg_lines(os.path.join(d, "args.txt"))
    r = arg_lines(ref or os.path.join(REF_RUN[ds], "args.txt"))
    missing = sorted(set(r) - set(a))
    ok[f"{tag} no 11-24 CPD reference key missing"] = not missing
    allowed = IGNORE | {"stop_after_epoch", "random_seed", FLAGKEY}
    differ = sorted(k for k in set(r) & set(a) if k not in allowed and a[k] != r[k])
    ok[f"{tag} every shared key equal to the 11-24 CPD line except path / date / tag / stop / seed / {FLAGKEY}"] = not differ
    if differ:
        print(f"{tag} differing keys: {[(k, r[k], a[k]) for k in differ[:10]]}")
    new = sorted(set(a) - set(r))
    want = {"use_gumbel_softmax": "False", "hash_target_mode": "siglip_cos", "num_semantic_parts": "5", "num_codebooks": "5",
            "random_seed": str(seed), "epoch_checkpoint_every": "5", "stop_after_epoch": str(stop), "epoch": "60",
            "lr_schedule_horizon": "60", "sinkhorn_schedule_horizon": str(G.SKH[ds]), "routing_plan_detach_pool": "True",
            FLAGKEY: "centered" if arm == "XT" else "raw"}
    for k, v in want.items():
        ok[f"{tag} args {k} = {v}"] = k in a and value(a[k], k) == v
    ok[f"{tag} tag line names the tag"] = "tag" in a and f"['{tag}']" in a["tag"]
    lp = os.path.join(d, "log.csv")
    rows = list(csv.DictReader(open(lp))) if os.path.isfile(lp) else []
    ok[f"{tag} log.csv epochs 0..{stop} in order"] = [r_.get("epoch") for r_ in rows] == [str(e) for e in range(stop + 1)]
    # (v2, supervision TCXI1) the active training fields are the reference run's train_* columns (train_loss included); every epoch row
    # must carry a non-empty finite value in each of them (a missing column, a blank or a non-finite value fails)
    with open(ref_log or os.path.join(REF_RUN[ds], "log.csv"), newline="") as f:
        ref_train = [h for h in next(csv.reader(f)) if h.startswith("train_")]
    with open(lp, newline="") if os.path.isfile(lp) else open(os.devnull) as f:
        head = next(csv.reader(f), [])
    got_train = [h for h in head if h.startswith("train_")]
    ok[f"{tag} log.csv train_* columns = the 11-24 reference set, train_loss included"] = got_train == ref_train and "train_loss" in ref_train
    ok[f"{tag} every train_* value present and finite in every row"] = bool(rows) and bool(ref_train) and \
        all(finite(r_.get(k)) for r_ in rows for k in ref_train)
    ok[f"{tag} eval_mAP_at_R finite at epoch {stop}"] = bool(rows) and finite(rows[-1].get("eval_mAP_at_R"))
    cks = [("root", os.path.join(d, "model_state_dict.pth"))] + \
          [(f"e{e:03d}", os.path.join(d, "epoch_ckpt", f"e{e:03d}", "model_state_dict.pth")) for e in range(4, stop + 1, 5)]
    for name, p in cks:
        rt_p = p + ".runtime.json"
        good = os.path.isfile(p) and os.path.isfile(rt_p)
        if good:
            rt = json.load(open(rt_p))
            want_ep = stop if name == "root" else int(name[1:])
            good = rt.get("checkpoint_epoch_zero_based") == want_ep and rt.get("checkpoint_sha256") == sha(p)
        ok[f"{tag} checkpoint {name}: file bytes = runtime record sha, epoch right"] = good
    root, last = cks[0][1], os.path.join(d, "epoch_ckpt", f"e{stop:03d}", "model_state_dict.pth")
    try:
        same = os.path.isfile(root) and os.path.isfile(last) and bool(CS.check_equal(root, last))
    except Exception as ex:                                     # an unreadable file is a failed check, not a crash
        print(f"{tag} check_equal error: {ex!r}")
        same = False
    ok[f"{tag} root and e{stop:03d} hold the same keys and bit-identical tensors (compact_save.check_equal)"] = same
    return ok, d, new


def show(ok):
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    return bool(ok) and all(ok.values())


def walls(logdir):
    t = {}
    tp = os.path.join(logdir, "times.txt")
    if os.path.isfile(tp):
        for line in open(tp):
            p = line.split()
            if len(p) == 2:
                t[p[0]] = p[1]
    out = {}
    for k in ("tau", "nest"):
        try:
            out[k] = int(t[f"end_{k}"]) - int(t[f"start_{k}"])
        except (KeyError, ValueError):
            out[k] = None
    return out


def _inside(rec, logdir):
    return os.path.dirname(os.path.abspath(str(rec or ""))) == os.path.abspath(logdir)


def smoke(logdir, res=RES, wt_res=WT_RES, refs=None):
    out = os.path.join(logdir, "smoke_ok.json")
    if os.path.exists(out):
        print(f"{out} exists; refusing")
        return 2
    st = G.smoke_tags()
    ok, dirs, news = {}, {}, {}
    for k, (ds, s, arm, stop) in (("tau", G.SMOKE_TAU), ("nest", G.SMOKE_NEST)):
        o, d, new = check_run(ds, st[k], s, arm, stop, logdir, res, wt_res, (refs or {}).get(ds))
        ok.update(o)
        dirs[k], news[k] = d, new
    w = walls(logdir)
    for k in ("tau", "nest"):
        ok[f"smoke {k} wall time recorded (10 .. 3,600 s)"] = w[k] is not None and 10 <= w[k] <= 3600
    te = os.path.join(logdir, "tau_evidence.json")
    tj = json.load(open(te)) if os.path.isfile(te) else {}
    ok["tau_evidence.json pass (centered dynamic temperature live in the real first training step)"] = tj.get("pass") is True and \
        _inside(tj.get("record"), logdir)
    ng = os.path.join(logdir, "nest_smoke.json")
    nj = json.load(open(ng)) if os.path.isfile(ng) else {}
    ok["nest_smoke.json pass (epochs 0-9 of the stop-14 Flickr base = the 11-24 CPD Flickr s42 run)"] = nj.get("pass") is True and \
        nj.get("new_run") == dirs.get("nest") and nj.get("upto") == 9
    good = show(ok)
    print("keys new since 11-24:", news)
    if not good:
        return 1
    guard = int(max(7200, math.ceil(3 * 60 * w["tau"] / (G.SMOKE_TAU[3] + 1) / 600) * 600))
    json.dump({"tags": st, "run_dirs": dirs, "checks": ok, "new_keys_since_1124": news, "smoke_wall_s": w, "guard_s": guard},
              open(out, "w"), indent=1)
    print("guard per cell (s):", guard)
    return 0


def cells(logdir, res=RES, wt_res=WT_RES, refs=None):
    out = os.path.join(logdir, "cells_ok.json")
    if os.path.exists(out):
        print(f"{out} exists; refusing")
        return 2
    ok, dirs, news = {}, {}, {}
    for ds in G.DATASETS:
        for seed in G.SEEDS:
            for arm in G.ARMS:
                t = G.tag(ds, arm, seed)
                o, d, new = check_run(ds, t, seed, arm, G.STOP, logdir, res, wt_res, (refs or {}).get(ds))
                ok.update(o)
                dirs[t], news[t] = d, new
            b, c = dirs[G.tag(ds, "XB", seed)], dirs[G.tag(ds, "XT", seed)]
            if b and c:
                A, C = arg_lines(os.path.join(b, "args.txt")), arg_lines(os.path.join(c, "args.txt"))
                ok[f"{ds} s{seed} XB and XT carry the same args keys"] = set(A) == set(C)
                diff = sorted(k for k in set(A) & set(C) if A[k] != C[k])
                ok[f"{ds} s{seed} XB vs XT args differ only in path / date / tag keys + {FLAGKEY}"] = set(diff) <= IGNORE | {FLAGKEY} and FLAGKEY in diff
            else:
                ok[f"{ds} s{seed} both arms have a run dir"] = False
    good = show(ok)
    if good:
        json.dump({"checks": ok, "run_dirs": dirs, "new_keys_since_1124": news}, open(out, "w"), indent=1)
    return 0 if good else 1


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("smoke", "cells"):
        print(__doc__)
        sys.exit(2)
    sys.exit(smoke(sys.argv[2]) if sys.argv[1] == "smoke" else cells(sys.argv[2]))
