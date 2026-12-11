"""Stage BB decay-0 contrast (VB2D0): checker v3 = recovery of the failed smoke (2026-11-27; supervision fa18c088 F1 + F2).
(v3, 2026-11-27 17:4x, supervision review of package 0f02e20a; check_vb2d0_v2.py 6add58c9 stays unchanged and is not used by runner v3)
  (1) --recover-smoke stops right after the preflight unless the preflight check set is non-empty and every value is literal True:
      the result is printed, rc 1, only attempt.json exists; smoke_checks_v2 (V1 checks, checkpoint load) is never called.
  (2) the exact completion check set = the 5 preflight labels + the 28 recorded [PASS] labels + the F1 args label + the recheck label,
      computed from the failed smoke tmux log (not from smoke_ok_v2). The writer requires it before writing; resolve refuses an
      all-True subset, an unexpected label or a renamed label.
A NEW file. The v1 checker check_vb2d0.py, run_vb2d0.sh, PINS_BB_VB2D0.txt (a62b73ac), the failed smoke's outputs and its tmux log /
status are preserved and only READ. The v1 checker is imported from its pinned path (not by module name) and reused as it is.

The failed smoke (tmux v8bb_VB2D0_smoke, 16:38:57-16:44:03, rc 1): training rc 0, 5/5 scorers rc 0, checker 28 of 29 checks; the one FAIL
was the args line, with exactly three details: the D-b parser (applied 2026-11-25 14:14) writes clip_text_suffix=False,
clip_text_suffix_lr=1e-05 and train_clip_text_blocks='' into every args.txt, and the pre-D-b CPD reference run has none of them.

F1  args_ok_v2: the arm must hold each of the three keys explicitly at that default. ONLY when the CPD reference lacks a key is the
    reference filled with the default for the comparison. Refused: a key missing in the arm, an arm value other than the default, a
    reference value that conflicts with the default; every other difference is refused exactly as check_bb.args_ok refuses it (an
    unrelated new key included). No ignore list. Used by the recovery, the cells and the scoring paths.
F2  --recover-preflight          static recovery checks (no checkpoint load, no write): failure identity, output links, PIN, recovery inputs,
                                 args (F1). Prints PASS / FAIL lines; exit 0 only if all pass.
    --recover-smoke              ONE attempt: refuses if the recovery folder exists; creates it with an attempt marker first (so a failed
                                 attempt cannot be repeated by rerunning); runs the preflight + the v1 smoke checks with the F1 args rule on
                                 the PRESERVED outputs (no retraining) + "the recheck is the original check set"; on all PASS writes
                                 recovery_manifest.json and smoke_ok_v2.json (each opened with mode "x"). Nothing is written in the original
                                 smoke folder.
    --resolve-smoke-ok-v2 STATUS prints the smoke_ok_v2 path only if every resolve check holds (see resolve_smoke_ok_v2); exit 1 otherwise.
    --check-cells-v2 VB2D0       the three seed-42 cells with the F1 args rule (v1 check_cells otherwise unchanged).
    --check-scoring VB2D0        the fifteen scorer outputs (v1 check_scoring, which has no args check).
    --replay-args ARMTAG REFTAG  prints args_ok_v2 problems of two existing runs (owner replay on real args.txt; exit 0 iff none).
Digests first computed at package or recovery time are a RECOVERY SNAPSHOT: they bind the files from then on and do not by themselves prove
identity at smoke time. The one smoke-time record is the trainer's runtime sidecar (checkpoint_sha256, written 16:40)."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import sys

BB = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB"
D0 = os.path.join(BB, "d0")
os.environ.setdefault("BB_OUT_ROOT", os.path.join(D0, "out"))
_spec = importlib.util.spec_from_file_location("check_vb2d0_v1_pinned", os.path.join(D0, "check_vb2d0.py"))
V1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V1)
CB = V1.CB
ARM = V1.ARM
SMOKE_CMD = V1.SMOKE_CMD
TAG = CB.tagof("flickr25k", ARM, smoke=True)
REFTAG = "td1_flickr_V6fK64apG0PSCPDSMK_s42"
SCHEMA_OK, SCHEMA_MAN = "vb2d0_smoke_ok/2", "vb2d0_recovery_manifest/1"

# ---------------- F1 ----------------
DB_DEFAULTS = (("clip_text_suffix", "False"), ("clip_text_suffix_lr", "1e-05"), ("train_clip_text_blocks", ""))
V1_ARGS_LABEL = "args = CPD + _pfx10 paths + VB2 suffix keys + weight_decay 0.0"
ARGS_LABEL = "args = CPD (3 D-b default-off keys filled only where CPD lacks them) + _pfx10 paths + VB2 suffix keys + weight_decay 0.0"


def compare_args(a, b, d, ref, arm, tag, reftag):
    """(a copy of check_bb.args_ok's comparison that takes the two parsed dicts) problems of arm args a against reference args b."""
    probs = []
    pa, sa = CB.run_location(a, d, tag, "arm")
    pb, sb = CB.run_location(b, ref, reftag, "CPD")
    probs += pa + pb
    if sa is not None and sb is not None and sa != sb:
        probs.append(f"run directory segment: arm {sa!r} vs CPD {sb!r}")
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k), b.get(k)
        if k in CB.LOC_KEYS:
            continue
        if k in CB.ARMVAL[arm]:
            if va != CB.ARMVAL[arm][k]:
                probs.append(f"{k}={va!r}, expected {CB.ARMVAL[arm][k]!r}")
            continue
        if k in CB.PATH_KEYS:
            if va is None or vb is None or not va.replace("_pfx10", "", 1) == vb or "_pfx10" not in va:
                probs.append(f"{k}: {va!r} is not the _pfx10 counterpart of {vb!r}")
            continue
        if va != vb:
            probs.append(f"{k}: arm {va!r} vs CPD {vb!r}")
    for k, v in CB.FIXED.items():
        if a.get(k) != v:
            probs.append(f"{k}={a.get(k)!r}, expected {v!r}")
    return probs


def args_ok_v2(d, ref, arm, tag, reftag):
    """F1. Returns (problems, keys filled into the reference)."""
    a, b = CB.args_raw(d), dict(CB.args_raw(ref))
    probs, filled = [], []
    for k, v in DB_DEFAULTS:
        if k in CB.ARMVAL[arm] or k in CB.PATH_KEYS or k in CB.LOC_KEYS or k in CB.FIXED:
            raise AssertionError(f"{k} is also a check_bb key; the F1 rule does not apply")
        if k not in a:
            probs.append(f"{k}: missing in the arm's args.txt (the current parser writes it)")
        elif a[k] != v:
            probs.append(f"{k}={a[k]!r} in the arm, expected the default-off value {v!r}")
        if k in b:
            if b[k] != v:
                probs.append(f"{k}: the CPD reference holds {b[k]!r}, which conflicts with the default-off value {v!r}")
        else:
            b[k] = v
            filled.append(k)
    return probs + compare_args(a, b, d, ref, arm, tag, reftag), filled


def run_checks_v2(d, ref, tag, reftag, log_txt, n_epochs, ckpts):
    """V1.run_checks with its args check replaced by F1 (every other check is V1's own code). CB.args_ok is swapped only for this
    call and always restored; the v1 args label is renamed to ARGS_LABEL."""
    probs, filled = args_ok_v2(d, ref, ARM, tag, reftag)
    print(f"  args v2: D-b defaults filled into the CPD reference (absent there): {filled}")
    orig = CB.args_ok
    CB.args_ok = lambda *_a: list(probs)
    try:
        ok1 = V1.run_checks(d, ref, tag, reftag, log_txt, n_epochs, ckpts)
    finally:
        CB.args_ok = orig
    old = f"{tag} {V1_ARGS_LABEL}"
    if old not in ok1:
        raise AssertionError("the v1 args label is not in V1.run_checks' output")
    return {(f"{tag} {ARGS_LABEL}" if k == old else k): v for k, v in ok1.items()}


def check_cells_v2():
    """(copy of V1.check_cells with run_checks_v2)"""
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
        ok.update(run_checks_v2(d, ref, tag, reftag, CB.run_log(os.path.join(ov, "run", f"{tag}.log")), ne,
                                [(os.path.join(d, "model_state_dict.pth"), f"{tag} final"),
                                 (os.path.join(d, "epoch_ckpt", CB.EPOCH[ds], "model_state_dict.pth"), f"{tag} {CB.EPOCH[ds]}")]))
    return 0 if CB.show(ok) else 1


# ---------------- F2: the failed smoke, as recorded ----------------
ST_DIR = os.path.join(os.path.dirname(BB), "stageV8", "r7_checks", "tmux")
SESSION = "v8bb_VB2D0_smoke"
P = dict(status=os.path.join(ST_DIR, SESSION + ".status"), tmux_log=os.path.join(ST_DIR, SESSION + ".log"),
         so=os.path.join(D0, "out", ARM + "_smoke"), smoke_cmd=SMOKE_CMD, pins_v1=os.path.join(D0, "PINS_BB_VB2D0.txt"),
         pin_logs=(os.path.join(D0, "pins_logs", "smoke_pre_20261127_163834.log"), os.path.join(D0, "pins_logs", "smoke_post_20261127_164513.log")),
         inputs=os.path.join(D0, "RECOVERY_INPUTS_VB2D0.txt"), rec=os.path.join(D0, "out_recovery_VB2D0_smoke_v2"))
PINS_V1_SHA = "a62b73aca20400c859ad38c28971c1529ca4c409e17efac4bee0200dee1a623d"
N_PINS_V1 = 209
FAILED = dict(
    status=["rc=1", "seconds=306", "end=2026-11-27 16:44:03"],
    head=[f"TMUX_RUN_START=2026-11-27 16:38:57  SESSION={SESSION}", f"TMUX_RUN_CMD=bash {D0}/run_vb2d0.sh smoke {ARM} 0 "],
    cell_line=f"=== {TAG} rc=0 2026-11-27 16:40:30",
    fail=[f"[FAIL] {TAG} {V1_ARGS_LABEL}"],
    details=["  args: clip_text_suffix: arm 'False' vs CPD None", "  args: clip_text_suffix_lr: arm '1e-05' vs CPD None",
             "  args: train_clip_text_blocks: arm '' vs CPD None"],
    n_pass=28,
    tail=[f"run_vb2d0 smoke {ARM} rc=1 2026-11-27 16:44:03", "TMUX_RUN_RC=1", "TMUX_RUN_SECONDS=306", "TMUX_RUN_END=2026-11-27 16:44:03"],
    gpu="0")
SCORERS = CB.SCORERS
_SHA = {}
PRE_LABELS = (
    "failure identity: status rc=1 / 306 s / end 16:44:03; one [FAIL] = the args line; its details = exactly the three D-b keys; 28 [PASS]",
    "output link: cells / cell log (GPU, CMD = current command, rc 0) / times / 5 jobs rc 0 / decoder call / scorer outputs name this run / no v1 smoke_ok / checkpoint = sidecar",
    f"PIN v1 {PINS_V1_SHA[:8]} ({N_PINS_V1}) unchanged now; pre and post smoke logs = its {N_PINS_V1} OK lines",
    "recovery inputs (frozen list) = the required files, all unchanged",
    f"F1 args: no problem; filled = the three D-b keys ({[k for k, _ in DB_DEFAULTS]})")
CONSIST_LABEL = "recheck = the original check set (the 28 recorded [PASS] labels + the args label)"


def expected_checks(passes):
    """(v3 (2)) the exact completion check set, from the recorded [PASS] labels of the failed smoke log."""
    return set(PRE_LABELS) | set(passes) | {f"{TAG} {ARGS_LABEL}", CONSIST_LABEL}


def all_literal_true(ok):
    return isinstance(ok, dict) and bool(ok) and all(v is True for v in ok.values())


def sha(p):
    st = os.stat(p)
    key = (os.path.realpath(p), st.st_size, st.st_mtime_ns)
    if key not in _SHA:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        _SHA[key] = h.hexdigest()
    return _SHA[key]


def _lines(p):
    return open(p, errors="replace").read().splitlines() if os.path.isfile(p) else None


def failure_identity(status, tmux_log, exp=FAILED):
    """The status and tmux log are THE failed smoke's: exact status lines; the log is head + the one cell line + the three args details
    + 28 [PASS] + the one args [FAIL] + the runner's rc=1 tail, and nothing else. Returns (problems, the [PASS] labels)."""
    probs = []
    st = _lines(status)
    if st != exp["status"]:
        probs.append(f"status {status}: {st!r} is not {exp['status']!r}")
    L = _lines(tmux_log)
    if L is None:
        return probs + [f"tmux log {tmux_log} missing"], []
    if L[:2] != exp["head"]:
        probs.append(f"tmux log head {L[:2]!r}")
    if L[-4:] != exp["tail"]:
        probs.append(f"tmux log tail {L[-4:]!r}")
    if L.count(exp["cell_line"]) != 1:
        probs.append(f"the cell line {exp['cell_line']!r} is not there exactly once")
    fails = [l for l in L if l.startswith("[FAIL] ")]
    if fails != exp["fail"]:
        probs.append(f"[FAIL] lines {fails!r} are not exactly the one args line")
    det = [l for l in L if l.startswith("  ")]
    if det != exp["details"]:
        probs.append(f"detail lines {det!r} are not exactly the three D-b default keys")
    passes = [l[len("[PASS] "):] for l in L if l.startswith("[PASS] ")]
    if len(passes) != exp["n_pass"] or len(set(passes)) != len(passes):
        probs.append(f"{len(passes)} [PASS] lines ({len(set(passes))} distinct), expected {exp['n_pass']}")
    n_known = 2 + 1 + len(det) + len(passes) + len(fails) + 4
    if len(L) != n_known:
        probs.append(f"the tmux log has {len(L) - n_known} unexpected line(s)")
    return probs, passes


def outputs_link(so, rd, smoke_cmd, exp=FAILED):
    """The preserved smoke folder belongs to this smoke and run: cells, cell log (GPU / CMD = the current command file / rc 0), times,
    jobs, the 5 scorer rcs, the decoder call, every scorer output naming this run, no v1 smoke_ok.json; the run's checkpoint bytes equal
    the trainer's runtime sidecar. Returns problems."""
    probs = []
    rd = os.path.normpath(rd) if rd else rd
    if not rd or not os.path.isdir(rd):
        return [f"run dir {rd!r} missing"]
    f = lambda n: os.path.join(so, n)  # noqa: E731
    if (open(f("cells.txt")).read() if os.path.isfile(f("cells.txt")) else None) != f"0|{TAG}\n":
        probs.append("cells.txt is not exactly '0|<tag>'")
    cl = _lines(f(f"{TAG}.log")) or []
    cmd = open(smoke_cmd).read() if os.path.isfile(smoke_cmd) else None
    if not cl or cl[0] != f"GPU={exp['gpu']}":
        probs.append("cell log first line is not the smoke GPU")
    cmds = [l for l in cl if l.startswith("CMD=")]
    if not (cmd is not None and len(cmds) == 1 and cmds[0][4:] + "\n" == cmd):
        probs.append("cell log CMD= line differs from the current smoke command file")
    rcs = [l for l in cl if re.fullmatch(r"rc=-?\d+", l)]
    if rcs != ["rc=0"]:
        probs.append(f"cell log rc lines {rcs!r}")
    t = _lines(f("times.txt")) or []
    m = [re.fullmatch(r"(start|end) (\d+)", l) for l in t]
    if not (len(t) == 2 and all(m) and [x.group(1) for x in m] == ["start", "end"] and 10 <= int(m[1].group(2)) - int(m[0].group(2)) <= 3600):
        probs.append(f"times.txt {t!r}")
    exp_jobs = [f"flickr25k {k} {rd} {so}/{ARM}/{k} flickr25k_base_s42 {so}/decoder_calls.txt" for k in SCORERS]
    if _lines(f("jobs.txt")) != exp_jobs:
        probs.append("jobs.txt is not the five scorer jobs of this run")
    jr = _lines(f("job_rc.txt")) or []
    mm = [re.fullmatch(r"(-?\d+)\|(\w+) \d\d:\d\d:\d\d", l) for l in jr]
    if not (len(jr) == 5 and all(mm) and all(x.group(1) == "0" for x in mm) and sorted(x.group(2) for x in mm) == sorted(SCORERS)):
        probs.append(f"job_rc.txt {jr!r} is not 5 scorer jobs with rc 0")
    if (open(f("decoder_calls.txt")).read() if os.path.isfile(f("decoder_calls.txt")) else None) != f"0|{rd}\n":
        probs.append("decoder_calls.txt is not exactly '0|<run dir>'")
    links = {"mideval": ("result_dir",), "decoding": ("result_dir",), "collision": ("result_dir",), "usage": ("run",)}
    for k in SCORERS:
        j = os.path.join(so, ARM, k, "flickr25k_base_s42.json")
        sub = os.path.join(so, ARM, "near", "gstrat", "flickr25k_base_s42.json") if k == "near" else j
        try:
            jj = json.load(open(sub))
        except (OSError, ValueError):
            probs.append(f"{k}: output missing or unreadable")
            continue
        if not os.path.isfile(j) or not os.path.isfile(j[:-5] + ".log"):
            probs.append(f"{k}: json or log missing")
        key = links.get(k, ("result_dir",))[0]
        if not isinstance(jj, dict) or jj.get(key) != rd:
            probs.append(f"{k}: output does not name this run ({key})")
        if k == "usage" and jj.get("ckpt") != "model_state_dict.pth":
            probs.append("usage: not the final checkpoint")
    if os.path.lexists(f("smoke_ok.json")):
        probs.append("a v1 smoke_ok.json exists in the original smoke folder")
    ck = os.path.join(rd, "model_state_dict.pth")
    try:
        rt = json.load(open(ck + ".runtime.json"))
    except (OSError, ValueError):
        return probs + ["runtime sidecar missing or unreadable"]
    if not os.path.isfile(ck) or rt.get("checkpoint_sha256") != sha(ck):
        probs.append("checkpoint bytes differ from the trainer's runtime sidecar")
    if os.path.normpath(str(rt.get("checkpoint_path"))) != ck or (rt.get("extra") or {}).get("tag") != TAG:
        probs.append("runtime sidecar names another checkpoint or tag")
    if rt.get("checkpoint_epoch_zero_based") != 1 or rt.get("stop_after_epoch") != 1:
        probs.append("runtime sidecar epoch is not the smoke's epoch 1")
    return probs


def _sha_list(p):
    """parse a sha256sum file -> list of (sha, path); None if malformed."""
    out = []
    for l in _lines(p) or [None]:
        m = re.fullmatch(r"([0-9a-f]{64})  (/\S.*)", l or "")
        if not m:
            return None
        out.append((m.group(1), m.group(2)))
    return out


def pins_check(pins_v1, pin_logs):
    probs = []
    if not os.path.isfile(pins_v1) or sha(pins_v1) != PINS_V1_SHA:
        return [f"PIN {pins_v1} is not {PINS_V1_SHA[:8]}"]
    ent = _sha_list(pins_v1)
    if not ent or len(ent) != N_PINS_V1:
        return [f"PIN has {len(ent) if ent else 'no'} entries, expected {N_PINS_V1}"]
    bad = [p for s, p in ent if not os.path.isfile(p) or sha(p) != s]
    if bad:
        probs.append(f"{len(bad)} pinned file(s) changed or missing, e.g. {bad[:3]}")
    exp = [f"{p}: OK" for _, p in ent]
    logs = [_lines(x) for x in pin_logs]
    if len(logs) != 2 or any(l != exp for l in logs):
        probs.append("the pre / post pin logs are not both the 209 'OK' lines of this PIN")
    return probs


def required_inputs(paths, rd, ref_rd):
    """the files the recovery reads or binds: status, tmux log, every file of the smoke folder and of the run dir, the CPD reference
    args.txt, the v1 PIN and its two smoke logs."""
    walk = lambda r: sorted(os.path.join(a, n) for a, _, fs in os.walk(r) for n in fs)  # noqa: E731
    req = [paths["status"], paths["tmux_log"], paths["pins_v1"], *paths["pin_logs"], *walk(paths["so"])]
    if rd:
        req += walk(rd)
    if ref_rd:
        req.append(os.path.join(ref_rd, "args.txt"))
    return [os.path.normpath(x) for x in req]


def inputs_check(paths, rd, ref_rd):
    """the frozen RECOVERY_INPUTS list (sha256sum format, written once at package time): every entry unchanged now, and the entries are
    exactly the required set (a file added to the smoke folder or the run dir afterwards is refused)."""
    ent = _sha_list(paths["inputs"])
    if not ent:
        return [f"recovery inputs list {paths['inputs']} missing or malformed"]
    probs = []
    listed = [os.path.normpath(p) for _, p in ent]
    req = required_inputs(paths, rd, ref_rd)
    if sorted(listed) != sorted(req) or len(set(listed)) != len(listed):
        probs.append(f"recovery inputs list != required set (unlisted {sorted(set(req) - set(listed))[:3]}, extra {sorted(set(listed) - set(req))[:3]})")
    bad = [p for s, p in ent if not os.path.isfile(p) or sha(p) != s]
    if bad:
        probs.append(f"{len(bad)} recovery input(s) changed or missing, e.g. {bad[:3]}")
    return probs


def preflight(paths=P, exp=FAILED):
    """static recovery checks (reads files, hashes bytes; no torch load, no write)."""
    ok = {}
    fi, passes = failure_identity(paths["status"], paths["tmux_log"], exp)
    ok[PRE_LABELS[0]] = not fi
    rd, ref = CB.rdir(TAG), CB.rdir(REFTAG)
    ol = outputs_link(paths["so"], rd, paths["smoke_cmd"], exp)
    ok[PRE_LABELS[1]] = not ol
    pc = pins_check(paths["pins_v1"], paths["pin_logs"])
    ok[PRE_LABELS[2]] = not pc
    ic = inputs_check(paths, rd, ref)
    ok[PRE_LABELS[3]] = not ic
    ap, filled = (args_ok_v2(rd, ref, ARM, TAG, REFTAG) if rd and ref else (["run dirs not unique"], []))
    ok[PRE_LABELS[4]] = not ap and filled == [k for k, _ in DB_DEFAULTS]
    for p in fi + ol + pc + ic + ap:
        print("  preflight:", p)
    return ok, passes


def smoke_checks_v2(so):
    """(V1.check_smoke's checks on the preserved folder, with run_checks_v2; nothing written) -> (checks, wall seconds, run dir)."""
    ok = {}
    rc = open(os.path.join(so, "cells.txt")).read().split() if os.path.exists(os.path.join(so, "cells.txt")) else []
    d, ref = CB.rdir(TAG), CB.rdir(REFTAG)
    ok[f"{TAG} rc 0"] = rc == [f"0|{TAG}"]
    ok.update(CB.presence(TAG, REFTAG, "smoke"))
    ok["smoke: args / epoch / log / checkpoint checks ran (both run dirs unique)"] = bool(d and ref)
    if d and ref:
        ok.update(run_checks_v2(d, ref, TAG, REFTAG, CB.run_log(os.path.join(so, f"{TAG}.log")), 2,
                                [(os.path.join(d, "model_state_dict.pth"), "final checkpoint")]))
    ok.update(CB.scorer_checks(so, ARM, ("flickr25k_base",), None))
    t = dict(l.split() for l in open(os.path.join(so, "times.txt"))) if os.path.exists(os.path.join(so, "times.txt")) else {}
    try:
        wall = int(t["end"]) - int(t["start"])
    except (KeyError, ValueError):
        wall = None
    ok["smoke cell wall time recorded (10 s .. 3,600 s)"] = wall is not None and 10 <= wall <= 3600
    return ok, wall, d


def guards_of(wall):
    tf = wall / 2.0
    return {x: int(max(3600, math.ceil(3 * CB.NEPOCH[x] * tf * CB.ROWS_OPT[x] / 4500 / 600) * 600)) for x in CB.ROWS_OPT}


def _ts():
    import datetime
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def recover_smoke(paths=P, exp=FAILED):
    rec = paths["rec"]
    if os.path.lexists(rec):
        print(f"{rec} exists; the recovery runs once")
        return 2
    os.makedirs(rec)
    json.dump({"attempt_started": _ts(), "note": "one recovery attempt of the failed VB2D0 smoke; never rerun"}, open(os.path.join(rec, "attempt.json"), "x"))
    ok, passes = preflight(paths, exp)
    if not all_literal_true(ok):                                             # (v3 (1)) stop before any checkpoint load
        CB.show(ok) if isinstance(ok, dict) else print(f"preflight returned {ok!r}")
        print("recovery FAILED at the preflight; the smoke checks were not run; nothing but attempt.json written")
        return 1
    v2, wall, d = smoke_checks_v2(paths["so"])
    ok.update(v2)
    back = {(V1_ARGS_LABEL.join(k.rsplit(ARGS_LABEL, 1)) if k.endswith(ARGS_LABEL) else k) for k in v2}
    ok[CONSIST_LABEL] = back == set(passes) | {f"{TAG} {V1_ARGS_LABEL}"}
    good = CB.show(ok)
    if set(ok) != expected_checks(passes):                                   # (v3 (2)) writer side
        print(f"the check set is not the exact completion set (missing {sorted(expected_checks(passes) - set(ok))[:3]}, unexpected {sorted(set(ok) - expected_checks(passes))[:3]})")
        good = False
    if not good:
        print("recovery FAILED; nothing but attempt.json written")
        return 1
    rd = os.path.normpath(d)
    ref = CB.rdir(REFTAG)
    req = required_inputs(paths, rd, ref)
    man = {"schema": SCHEMA_MAN, "written": _ts(), "arm": ARM, "tag": TAG, "session": SESSION,
           "failed_smoke": {"status": paths["status"], "status_lines": exp["status"], "tmux_log": paths["tmux_log"],
                            "the_one_fail": exp["fail"][0], "its_details": exp["details"], "n_pass_recorded": exp["n_pass"],
                            "stays_recorded_as_failed": True},
           "source_status_sha256": sha(paths["status"]), "tmux_log_sha256": sha(paths["tmux_log"]),
           "pins_v1": paths["pins_v1"], "pins_v1_sha256": PINS_V1_SHA, "pin_logs": list(paths["pin_logs"]),
           "recovery_inputs": paths["inputs"], "recovery_inputs_sha256": sha(paths["inputs"]),
           "files_sha256": {p: sha(p) for p in req},
           "run_dir": rd, "checkpoint_sha256_bytes": sha(os.path.join(rd, "model_state_dict.pth")),
           "checkpoint_sidecar_sha256": json.load(open(os.path.join(rd, "model_state_dict.pth.runtime.json")))["checkpoint_sha256"],
           "digest_scope": ("files_sha256 and the list are a RECOVERY SNAPSHOT (first computed at package / recovery time); they bind the "
                            "files from then on and do not by themselves prove identity at smoke time. The smoke-time record is the "
                            "trainer's runtime sidecar checkpoint_sha256."),
           "checker_v2": os.path.abspath(__file__), "checker_v2_sha256": sha(os.path.abspath(__file__)),
           "checker_v1_sha256": sha(os.path.join(D0, "check_vb2d0.py")), "f1_rule": dict(DB_DEFAULTS)}
    mp = os.path.join(rec, "recovery_manifest.json")
    json.dump(man, open(mp, "x"), indent=1)
    sz = os.path.getsize(os.path.join(rd, "model_state_dict.pth"))
    so2 = {"schema": SCHEMA_OK, "arm": ARM, "recovery": True, "checks": ok, "smoke_wall_s": wall, "guards_s": guards_of(wall),
           "final_checkpoint_bytes": sz, "recovery_manifest": mp, "recovery_manifest_sha256": sha(mp),
           "checker_v2_sha256": man["checker_v2_sha256"], "pins_v1_sha256": PINS_V1_SHA, "recovery_inputs_sha256": man["recovery_inputs_sha256"]}
    json.dump(so2, open(os.path.join(rec, "smoke_ok_v2.json"), "x"), indent=1)
    print("guards (s):", so2["guards_s"], "final checkpoint bytes:", sz)
    return 0


def _load_obj(p):
    try:
        j = json.load(open(p))
    except (OSError, ValueError):
        return None
    return j if isinstance(j, dict) and j else None


def resolve_smoke_ok_v2(status, paths=P, exp=FAILED):
    """returns (smoke_ok_v2 path or None, problems). Refuses: a missing, empty or falsy JSON; a wrong schema / arm / recovery flag; any
    check not True; bad guards; a manifest that is missing or not the one smoke_ok_v2 names; a STATUS that is not the failed smoke's status
    file or whose content is not THE recorded failure (an unrelated rc=1 or another failure cause); a changed recovery input (incomplete or
    altered outputs); another checker, PIN or recovery-input list than the ones recorded."""
    rec = paths["rec"]
    p, mp = os.path.join(rec, "smoke_ok_v2.json"), os.path.join(rec, "recovery_manifest.json")
    probs = []
    j = _load_obj(p)
    if j is None:
        return None, ["smoke_ok_v2.json missing, unreadable, empty or not an object"]
    if j.get("schema") != SCHEMA_OK or j.get("arm") != ARM or j.get("recovery") is not True:
        probs.append(f"schema / arm / recovery: {j.get('schema')!r} {j.get('arm')!r} {j.get('recovery')!r}")
    c = j.get("checks")
    if not isinstance(c, dict) or not c or not all(v is True for v in c.values()):
        probs.append("not every check is True")
    g = j.get("guards_s")
    if not isinstance(g, dict) or set(g) != set(CB.ROWS_OPT) or not all(isinstance(v, int) and not isinstance(v, bool) and 3600 <= v <= 43200 for v in g.values()):
        probs.append(f"guards {g!r}")
    m = _load_obj(mp)
    if m is None or not os.path.isfile(mp) or sha(mp) != j.get("recovery_manifest_sha256") or j.get("recovery_manifest") != mp:
        probs.append("recovery_manifest.json missing, unreadable or not the one smoke_ok_v2 names")
        m = {}
    if m and m.get("schema") != SCHEMA_MAN:
        probs.append(f"manifest schema {m.get('schema')!r}")
    me = os.path.abspath(__file__)
    if j.get("checker_v2_sha256") != sha(me) or m.get("checker_v2_sha256") != sha(me):
        probs.append("smoke_ok_v2 was written by another checker version")
    if j.get("pins_v1_sha256") != PINS_V1_SHA or m.get("pins_v1_sha256") != PINS_V1_SHA:
        probs.append("another PIN recorded")
    if not os.path.isfile(paths["inputs"]) or j.get("recovery_inputs_sha256") != sha(paths["inputs"]) or m.get("recovery_inputs_sha256") != sha(paths["inputs"]):
        probs.append("another recovery-input list recorded")
    if not os.path.isfile(status) or os.path.realpath(status) != os.path.realpath(paths["status"]):
        probs.append(f"STATUS {status} is not the failed smoke's status file")
    fi, passes = failure_identity(paths["status"], paths["tmux_log"], exp)
    probs += [f"failure identity: {x}" for x in fi]
    if isinstance(c, dict) and set(c) != expected_checks(passes):            # (v3 (2)) consumer side, computed from the log
        probs.append(f"check set is not the exact completion set (missing {sorted(expected_checks(passes) - set(c))[:3]}, unexpected {sorted(set(c) - expected_checks(passes))[:3]})")
    if m and (m.get("source_status_sha256") != (sha(paths["status"]) if os.path.isfile(paths["status"]) else None)
              or m.get("tmux_log_sha256") != (sha(paths["tmux_log"]) if os.path.isfile(paths["tmux_log"]) else None)):
        probs.append("status or tmux log changed since the recovery")
    rd, ref = CB.rdir(TAG), CB.rdir(REFTAG)
    probs += [f"output link: {x}" for x in outputs_link(paths["so"], rd, paths["smoke_cmd"], exp)]
    probs += [f"PIN: {x}" for x in pins_check(paths["pins_v1"], paths["pin_logs"])]
    probs += [f"recovery inputs: {x}" for x in inputs_check(paths, rd, ref)]
    if m and m.get("files_sha256") != {q: (sha(q) if os.path.isfile(q) else None) for q in required_inputs(paths, os.path.normpath(rd) if rd else rd, ref)}:
        probs.append("the manifest's file digests differ from the files now")
    return (None if probs else p), probs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    gx = ap.add_mutually_exclusive_group(required=True)
    gx.add_argument("--recover-preflight", action="store_true")
    gx.add_argument("--recover-smoke", action="store_true")
    gx.add_argument("--resolve-smoke-ok-v2", metavar="STATUS")
    gx.add_argument("--check-cells-v2", choices=[ARM], metavar="ARM")
    gx.add_argument("--check-scoring", choices=[ARM], metavar="ARM")
    gx.add_argument("--replay-args", nargs=2, metavar=("ARMTAG", "REFTAG"))
    a = ap.parse_args()
    if a.recover_preflight:
        sys.exit(0 if CB.show(preflight()[0]) else 1)
    if a.recover_smoke:
        sys.exit(recover_smoke())
    if a.resolve_smoke_ok_v2:
        path, probs = resolve_smoke_ok_v2(a.resolve_smoke_ok_v2)
        if path is None:
            for x in probs:
                print("[resolve v2] refused:", x, file=sys.stderr)
            sys.exit(1)
        print(path)
        sys.exit(0)
    if a.replay_args:
        d, ref = CB.rdir(a.replay_args[0]), CB.rdir(a.replay_args[1])
        if not (d and ref):
            print("run dirs not unique")
            sys.exit(2)
        probs, filled = args_ok_v2(d, ref, ARM, a.replay_args[0], a.replay_args[1])
        print(f"filled: {filled}")
        for x in probs:
            print("  args v2:", x)
        print(f"{len(probs)} problem(s)")
        sys.exit(0 if not probs else 1)
    sys.exit(check_cells_v2() if a.check_cells_v2 else V1.check_scoring())
