"""TCRT run checks (written before any TCRT run exists). Reads finished run directories only; starts nothing, changes nothing.

  check_tcrt.py smoke DIR     -> DIR/smoke_ok.json once, when every check passes (DIR = the runner's smoke log dir with cells.txt,
                                 times.txt and <tag>.log); exit 0 pass, 1 fail, 2 refused
  check_tcrt.py cells DIR     -> DIR/cells_ok.json once (DIR = the runner's cells log dir); exit 0 / 1 / 2

Per run (tag from gen_tcrt):
  - the runner recorded rc 0 for the tag; exactly one run dir YYMMDD+mscoco_setting1_<tag>+bs+64+e+60+proj_lr+0.001 under
    /home/yschoi/GroundedDNA/result and none in the worktree result/; the cell log names the round-7 route and has no "Traceback";
  - args.txt, compared as RAW LINES per key (no value parsing, so a leading minus sign cannot be misread) with the 10-22 base run of the
    same seed: no key of the reference is missing; every shared key has the identical line except the path / date / tag keys, the
    expected --stop_after_epoch and, for TC, cibhash_dynamic_tau_space; keys new since 10-22 are listed in the output;
    explicit values: use_gumbel_softmax False, hash_target_mode siglip_cos, num_semantic_parts 5, num_codebooks 5, random_seed,
    epoch_checkpoint_every 5, cibhash_dynamic_tau_space raw (B26) / centered (TC26 and smoke);
  - log.csv: epochs 0..stop in order, every train_* value finite, eval_mAP_at_R present and finite at the last epoch;
  - checkpoints hashed from their BYTES: the root model_state_dict.pth and every epoch_ckpt/eXXX (e004, e009, ... up to stop) exist, their
    runtime record names epoch XXX and a checkpoint_sha256 equal to the file's own sha256.
cells additionally: for each seed, B26 and TC26 args differ in exactly path / date / tag keys + cibhash_dynamic_tau_space, and carry the
same set of keys (so every parser addition has the same value in both arms).
root vs last epoch checkpoint: compact_save.check_equal (same keys, bit-identical tensors); each file is hashed against its own sidecar,
two files are never required to share a serialization hash.
smoke additionally: wall time from times.txt (10 .. 3,600 s) -> guard per 45-epoch cell = max(7,200, ceil(3 x 45 x wall / 5 / 600) x 600) s;
tau_evidence.json (tau_evidence.py on the harness record inside DIR) must say pass.
"""
import hashlib
import json
import math
import os
import re
import sys
import csv

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_tcrt as G  # noqa: E402
sys.path.insert(0, "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCK")
import compact_save as CS  # noqa: E402  (check_equal only; install() is never called here)

RES = "/home/yschoi/GroundedDNA/result"
WT_RES = "/home/yschoi/gdna_textdiag/result"
SUF = "+bs+64+e+60+proj_lr+0.001"
IGNORE = {"date", "save_result_path", "save_log_path", "save_model_state_path", "tag"}
FLAGKEY = "cibhash_dynamic_tau_space"
REF = {s: os.path.join(RES, f"261022+mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44_s{s}{SUF}", "args.txt") for s in G.SEEDS}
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
    """Value of a raw args.txt line for keys whose values never start with '-' (used only for the explicit checks)."""
    return line[len(key):].lstrip("-")


def run_dirs(tag, res=RES, wt_res=WT_RES):
    pat = re.compile(r"^\d{6}\+mscoco_setting1_" + re.escape(tag) + re.escape(SUF) + "$")
    main = sorted(os.path.join(res, d) for d in os.listdir(res) if pat.match(d))
    wt = sorted(os.path.join(wt_res, d) for d in os.listdir(wt_res) if pat.match(d)) if os.path.isdir(wt_res) else []
    return main, wt


def cells_rc(p):
    out = {}
    if os.path.isfile(p):
        for l in open(p):
            l = l.strip()
            if l:
                rc, t = l.split("|", 1)
                out[t] = int(rc)
    return out


def finite(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v)


def check_run(tag, seed, arm, stop, logdir, res=RES, wt_res=WT_RES, ref=None):
    """arm in {'B26', 'TC26'}; returns (ok dict, run dir or None, new keys list)."""
    ok = {}
    rc = cells_rc(os.path.join(logdir, "cells.txt"))
    ok[f"{tag} runner rc 0"] = rc.get(tag) == 0
    main, wt = run_dirs(tag, res, wt_res)
    ok[f"{tag} exactly one run dir under {res}, none in the worktree result/"] = len(main) == 1 and not wt
    logp = os.path.join(logdir, tag + ".log")
    txt = open(logp, errors="replace").read() if os.path.isfile(logp) else ""
    ok[f"{tag} cell log names the round-7 route"] = ROUTE_LINE in txt
    ok[f"{tag} cell log has no Traceback"] = bool(txt) and "Traceback" not in txt
    if len(main) != 1:
        return ok, None, []
    d = main[0]
    a = arg_lines(os.path.join(d, "args.txt"))
    r = arg_lines(ref or REF[seed])
    missing = sorted(set(r) - set(a))
    ok[f"{tag} no 10-22 reference key missing"] = not missing
    allowed = IGNORE | {"stop_after_epoch", FLAGKEY}
    differ = sorted(k for k in set(r) & set(a) if k not in allowed and a[k] != r[k])
    ok[f"{tag} every shared key equal to the 10-22 base line except path / date / tag / stop / {FLAGKEY}"] = not differ
    if differ:
        print(f"{tag} differing keys: {[(k, r[k], a[k]) for k in differ[:10]]}")
    new = sorted(set(a) - set(r))
    want = {"use_gumbel_softmax": "False", "hash_target_mode": "siglip_cos", "num_semantic_parts": "5", "num_codebooks": "5",
            "random_seed": str(seed), "epoch_checkpoint_every": "5", "stop_after_epoch": str(stop),
            FLAGKEY: "centered" if arm == "TC26" else "raw"}
    for k, v in want.items():
        ok[f"{tag} args {k} = {v}"] = k in a and value(a[k], k) == v
    ok[f"{tag} tag line names the tag"] = "tag" in a and f"['{tag}']" in a["tag"]
    rows = list(csv.DictReader(open(os.path.join(d, "log.csv")))) if os.path.isfile(os.path.join(d, "log.csv")) else []
    ok[f"{tag} log.csv epochs 0..{stop} in order"] = [r_.get("epoch") for r_ in rows] == [str(e) for e in range(stop + 1)]
    ok[f"{tag} every train_* value finite"] = bool(rows) and all(finite(v) for r_ in rows for k, v in r_.items()
                                                                 if k.startswith("train_") and v not in ("", None))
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
    # contents, not serialization: the root (compact_save) and the last epoch checkpoint hold the same keys and bit-identical tensors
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


def smoke(logdir, res=RES, wt_res=WT_RES, ref=None):
    out = os.path.join(logdir, "smoke_ok.json")
    if os.path.exists(out):
        print(f"{out} exists; refusing")
        return 2
    tag = G.smoke_tag()
    ok, d, new = check_run(tag, 42, "TC26", G.SMOKE_STOP, logdir, res, wt_res, ref)
    t = {}
    tp = os.path.join(logdir, "times.txt")
    if os.path.isfile(tp):
        for l in open(tp):
            p = l.split()
            if len(p) == 2:
                t[p[0]] = p[1]
    try:
        wall = int(t["end"]) - int(t["start"])
    except (KeyError, ValueError):
        wall = None
    ok["smoke wall time recorded (10 .. 3,600 s)"] = wall is not None and 10 <= wall <= 3600
    te = os.path.join(logdir, "tau_evidence.json")
    tj = json.load(open(te)) if os.path.isfile(te) else {}
    ok["tau_evidence.json pass (centered dynamic temperature live in the real first training step)"] = tj.get("pass") is True and \
        os.path.dirname(os.path.abspath(str(tj.get("record", "")))) == os.path.abspath(logdir)
    good = show(ok)
    print("keys new since 10-22:", new)
    if not good:
        return 1
    guard = int(max(7200, math.ceil(3 * 45 * wall / (G.SMOKE_STOP + 1) / 600) * 600))
    json.dump({"tag": tag, "run_dir": d, "checks": ok, "new_keys_since_1022": new, "smoke_wall_s": wall, "guard_s": guard},
              open(out, "w"), indent=1)
    print("guard per cell (s):", guard)
    return 0


def cells(logdir, res=RES, wt_res=WT_RES, refs=None):
    out = os.path.join(logdir, "cells_ok.json")
    if os.path.exists(out):
        print(f"{out} exists; refusing")
        return 2
    ok, dirs, news = {}, {}, {}
    for seed in G.SEEDS:
        for arm in ("B26", "TC26"):
            tag = G.tag(arm, seed)
            o, d, new = check_run(tag, seed, arm, 44, logdir, res, wt_res, (refs or {}).get(seed))
            ok.update(o)
            dirs[tag], news[tag] = d, new
        b, t = dirs[G.tag("B26", seed)], dirs[G.tag("TC26", seed)]
        if b and t:
            A, C = arg_lines(os.path.join(b, "args.txt")), arg_lines(os.path.join(t, "args.txt"))
            ok[f"s{seed} B26 and TC26 carry the same args keys"] = set(A) == set(C)
            diff = sorted(k for k in set(A) & set(C) if A[k] != C[k])
            ok[f"s{seed} B26 vs TC26 args differ only in path / date / tag keys + {FLAGKEY}"] = set(diff) <= IGNORE | {FLAGKEY} and FLAGKEY in diff
        else:
            ok[f"s{seed} both arms have a run dir"] = False
    good = show(ok)
    if good:
        json.dump({"checks": ok, "run_dirs": dirs, "new_keys_since_1022": news}, open(out, "w"), indent=1)
    return 0 if good else 1


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("smoke", "cells"):
        print(__doc__)
        sys.exit(2)
    sys.exit(smoke(sys.argv[2]) if sys.argv[1] == "smoke" else cells(sys.argv[2]))
