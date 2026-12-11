"""T2CT G-nest checker (2026-11-29; PREREGISTRATION_T2CT §3 G-nest + AMEND1 F2 + AMEND2 G2; manifests/GNEST_REF_MANIFEST_v2.json).
Files only, no model forward. Never overwrites OUT.

  check_t2ct_gnest.py preflight --manifest M --manifest_sha SHA --out OUT.json
      BEFORE the first training dispatch: the manifest bytes = SHA, version 2, complete, exactly the 9 (dataset, seed) entries
      (coco / nus / flickr x 42 / 43 / 44, each once, P = 44 / 9 / 9), and every reference file it lists exists with the recorded sha
      (args.txt, log.csv, config.pt, epoch checkpoints e004..eP and their runtime sidecars) plus the XB args.txt the new-key values
      came from. Any miss = refuse (exit 1): no cell may start.
  check_t2ct_gnest.py gate --manifest M --manifest_sha SHA --logdir OUT --res RES --wt_res WT_RES --out OUT.json
      AFTER the 9 cells: EVERY entry is evaluated (one failing entry does not hide the others). Per entry:
        reference files still = the manifest sha; runner rc 0; exactly one run dir under RES and none under WT_RES; route line; no
        Traceback; args (AMEND1 F2 + AMEND2 G2: no reference key missing; shared keys equal except save paths / date / tag /
        stop_after_epoch; random_seed = s and val_split_seed = 42 in BOTH files; the new keys = EXACTLY the entry's expected_new_keys
        with EXACTLY those values -- the gate-1 '6 + 1' rule is NOT used; stop_after_epoch = 59; tag line); log rows 0..59 with every
        reference train_* value finite; the TCX nest gate N1-N5 up to P (stageTCX/nest_gate.gate, unchanged).
      An entry that fails any item is NOT ESTABLISHED (its CURRENT comparison at P and at L); the JSON keeps every failed item.
      (2026-11-29, supervision 4e CURB-ENTRY-ERROR-REPORT) A file or check error inside one entry (missing / unreadable args.txt, a
      duplicate args key, a broken runtime sidecar JSON, a malformed cells.txt line, ...) is caught PER STAGE: the stage is recorded as
      the failed item '<stage>: evaluated without an exception' with the exception type, message and file in info.errors, that entry is
      NOT ESTABLISHED, and the remaining stages and entries are still evaluated; an error outside the stages is caught per entry the same
      way. Errors are never ignored: any of them makes pass false and the exit 1. A manifest that cannot be read is a manifest failure.
      exit 0 only when all 9 entries pass, 1 otherwise."""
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
ROUTE_LINE = "[storage_entry] route=/home/yschoi/GroundedDNA;"
ALLOWED_DIFF = {"save_result_path", "save_log_path", "save_model_state_path", "date", "tag", "stop_after_epoch"}
STOP = 59
GRID = {("coco", 44), ("nus", 9), ("flickr", 9)}
SEEDS = (42, 43, 44)
DSNAME = {"coco": "mscoco", "nus": "nuswide", "flickr": "flickr25k"}
SUF = "+bs+64+e+60+proj_lr+0.001"


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


NG = _mod("nest_gate_for_gnest", os.path.join(TD, "stageTCX", "nest_gate.py"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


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


def load_manifest(path, want_sha):
    ok = {}
    got = sha(path) if os.path.isfile(path) else None
    ok["manifest bytes = the fixed sha"] = got == want_sha
    try:
        m = json.load(open(path)) if os.path.isfile(path) else {}
        ok["manifest readable as a JSON object"] = isinstance(m, dict)
    except Exception as ex:                                             # an unreadable manifest is a manifest failure, never an entry
        m, ok["manifest readable as a JSON object"] = {}, False
        ok["manifest error: " + type(ex).__name__ + ": " + str(ex)[:300]] = False
    m = m if isinstance(m, dict) else {}
    ok["manifest version 2 and complete"] = m.get("version") == 2 and m.get("complete") is True and not m.get("missing")
    ents = m.get("entries", [])
    keys = [(e.get("dataset"), e.get("seed")) for e in ents]
    ok["exactly the 9 (dataset, seed) entries, each once"] = sorted(keys) == sorted((d, s) for d, _ in GRID for s in SEEDS)
    ok["P = 44 / 9 / 9 by dataset"] = all((e.get("dataset"), e.get("upto")) in GRID for e in ents)
    ok["every entry expects random_seed = s and val_split_seed = 42"] = all(
        e.get("expect") == {"random_seed": str(e.get("seed")), "val_split_seed": "42"} for e in ents)
    ok["every entry expects codon_input_mix = top1 among its new keys"] = all(
        (e.get("expected_new_keys") or {}).get("codon_input_mix") == "top1" for e in ents)
    return m, ok


def ref_files_ok(e):
    bad = []
    for k, r in e["files"].items():
        if not (r.get("exists") and os.path.isfile(r["path"]) and sha(r["path"]) == r["sha256"]):
            bad.append(k)
    src = e.get("expected_new_keys_source") or {}
    if not (src.get("exists") and os.path.isfile(src.get("path", "")) and sha(src["path"]) == src.get("sha256")):
        bad.append("expected_new_keys_source")
    return bad


def cells_rc(p):
    out = {}
    if os.path.isfile(p):
        for line in open(p):
            line = line.strip()
            if line:
                rc, t = line.split("|", 1)
                out[t] = int(rc)
    return out


def run_dirs(ds, tag, res, wt_res):
    pat = re.compile(r"^\d{6}\+" + DSNAME[ds] + "_setting1_" + re.escape(tag) + re.escape(SUF) + "$")
    main = sorted(os.path.join(res, d) for d in os.listdir(res) if pat.match(d)) if os.path.isdir(res) else []
    wt = sorted(os.path.join(wt_res, d) for d in os.listdir(wt_res) if pat.match(d)) if os.path.isdir(wt_res) else []
    return main, wt


def check_args(new_args, ref_args, e):
    ok, info = {}, {}
    a, r = arg_values(new_args), arg_values(ref_args)
    s = str(e["seed"])
    ok["no reference key missing"] = not sorted(set(r) - set(a))
    differ = sorted(k for k in set(r) & set(a) if k not in ALLOWED_DIFF and a[k] != r[k])
    ok["shared keys equal except save paths / date / tag / stop_after_epoch"] = not differ
    if differ:
        info["differing_keys"] = [(k, r[k], a[k]) for k in differ[:10]]
    ok[f"random_seed = {s} in both"] = a.get("random_seed") == s and r.get("random_seed") == s
    ok["val_split_seed = 42 in both"] = a.get("val_split_seed") == "42" and r.get("val_split_seed") == "42"
    exp = e["expected_new_keys"]
    new = {k: a[k] for k in set(a) - set(r)}
    ok["new keys = exactly the manifest's expected_new_keys (AMEND2)"] = set(new) == set(exp)
    ok["every new key carries exactly the expected value"] = set(new) == set(exp) and all(new[k] == exp[k] for k in exp)
    if set(new) != set(exp) or any(new.get(k) != v for k, v in exp.items()):
        info["new_key_diff"] = {"unexpected": sorted(set(new) - set(exp)), "missing": sorted(set(exp) - set(new)),
                                "wrong_value": sorted(k for k in set(new) & set(exp) if new[k] != exp[k])[:10]}
    ok[f"stop_after_epoch = {STOP}"] = a.get("stop_after_epoch") == str(STOP)
    ok["tag line names the CUR-B tag"] = f"['{e['curb_tag']}']" in a.get("tag", "")
    return ok, info


def check_log(new_log, ref_log):
    ok = {}
    rows = list(csv.DictReader(open(new_log))) if os.path.isfile(new_log) else []
    ok[f"log.csv epochs 0..{STOP} in order"] = [r.get("epoch") for r in rows] == [str(i) for i in range(STOP + 1)]
    with open(ref_log, newline="") as f:
        ref_train = [h for h in next(csv.reader(f)) if h.startswith("train_")]
    ok["every reference train_* value present and finite in every row"] = bool(rows) and bool(ref_train) and \
        all(finite(r.get(h)) for r in rows for h in ref_train)
    return ok


def _stage(ok, info, name, fn, *a):
    """Run one check stage; an exception is recorded as the failed item '<name>: evaluated without an exception' (never ignored)."""
    try:
        return fn(*a)
    except Exception as ex:
        ok[f"{name}: evaluated without an exception"] = False
        info.setdefault("errors", []).append({"stage": name, "type": type(ex).__name__, "message": str(ex)[:2000],
                                              "file": getattr(ex, "filename", None)})
        return None


def _read(p):
    return open(p, errors="replace").read() if os.path.isfile(p) else ""


def entry_gate(e, logdir, res, wt_res):
    ok, info = {}, {}
    bad = _stage(ok, info, "reference files", ref_files_ok, e)
    ok["reference files still = the manifest sha"] = bad == []
    if bad:
        info["reference_files_changed_or_missing"] = bad
    t, ds = e["curb_tag"], e["dataset"]
    rcs = _stage(ok, info, "runner rc", cells_rc, os.path.join(logdir, "cells.txt"))
    ok["runner rc 0"] = rcs is not None and rcs.get(t) == 0
    dirs = _stage(ok, info, "run dirs", run_dirs, ds, t, res, wt_res)
    main, wt = dirs if dirs is not None else ([], ["<run-dir listing failed>"])
    ok[f"exactly one run dir under {res}, none in the worktree result/"] = len(main) == 1 and not wt
    txt = _stage(ok, info, "cell log", _read, os.path.join(logdir, t + ".log"))
    txt = txt or ""
    ok["cell log names the round-7 route"] = ROUTE_LINE in txt
    ok["cell log has no Traceback"] = bool(txt) and "Traceback" not in txt
    if len(main) == 1 and not wt and bad == []:                      # an ambiguous or changed entry is not read further
        d, ref = main[0], e["reference_run"]
        r = _stage(ok, info, "args", check_args, os.path.join(d, "args.txt"), os.path.join(ref, "args.txt"), e)
        if r is not None:
            ok.update({f"args: {k}": v for k, v in r[0].items()})
            info.update(r[1])
        r = _stage(ok, info, "log", check_log, os.path.join(d, "log.csv"), os.path.join(ref, "log.csv"))
        if r is not None:
            ok.update({f"log: {k}": v for k, v in r.items()})
        r = _stage(ok, info, "nest", NG.gate, d, ref, int(e["upto"]))
        if r is not None:
            ok.update({f"nest: {k}": v for k, v in r[0].items()})
            info["nest_info"] = r[1]
        info["run_dir"] = d
    elif len(main) == 1:
        info["run_dir"] = main[0]
    return ok, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("preflight", "gate"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", required=True)
        p.add_argument("--manifest_sha", required=True)
        p.add_argument("--out", required=True)
        if name == "gate":
            p.add_argument("--logdir", required=True)
            p.add_argument("--res", required=True)
            p.add_argument("--wt_res", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        print(f"{a.out} exists; refusing")
        return 2
    m, mok = load_manifest(a.manifest, a.manifest_sha)
    rec = {"gate": f"G-nest {a.cmd}", "manifest": [a.manifest, a.manifest_sha], "manifest_checks": mok}
    if not all(mok.values()):
        rec["pass"] = False
        json.dump(rec, open(a.out, "x"), indent=1)
        for k, v in mok.items():
            print(f"[{'PASS' if v else 'FAIL'}] {k}")
        print("FAIL (manifest)")
        return 1
    if a.cmd == "preflight":
        missing = {}
        for e in m["entries"]:
            pok, pinfo = {}, {}
            b = _stage(pok, pinfo, "reference files", ref_files_ok, e)
            missing[f"{e.get('dataset')}_s{e.get('seed')}"] = b if b is not None else ["<exception> " + json.dumps(pinfo["errors"])]
        missing = {k: v for k, v in missing.items() if v}
        rec["reference_problems"] = missing
        rec["pass"] = not missing
        for k, v in mok.items():
            print(f"[PASS] {k}")
        print(f"[{'PASS' if not missing else 'FAIL'}] every reference file exists with the manifest sha ({len(m['entries'])} entries)")
        for k, v in missing.items():
            print(f"  {k}: {v[:6]}")
    else:
        ents = {}
        for e in m["entries"]:
            try:
                ok, info = entry_gate(e, a.logdir, a.res, a.wt_res)
            except Exception as ex:                                     # outside the stages: the entry fails, the loop goes on
                ok = {"entry: evaluated without an exception": False}
                info = {"errors": [{"stage": "entry", "type": type(ex).__name__, "message": str(ex)[:2000],
                                    "file": getattr(ex, "filename", None)}]}
            key = f"{e.get('dataset')}_s{e.get('seed')}"
            good = bool(ok) and all(ok.values())
            ents[key] = {"status": "PASS" if good else "NOT ESTABLISHED", "checks": ok, "failed": [k for k, v in ok.items() if not v],
                         "info": info}
            print(f"{key}: {ents[key]['status']} ({sum(ok.values())}/{len(ok)})" + (f" failed: {ents[key]['failed'][:4]}" if not good else ""))
        rec["entries"] = ents
        rec["pass"] = all(v["status"] == "PASS" for v in ents.values()) and len(ents) == 9
    json.dump(rec, open(a.out, "x"), indent=1)
    print("PASS" if rec["pass"] else "FAIL", a.out)
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
