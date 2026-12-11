"""(2026-12-03, f6 correction 2) The ONE shared training-completion check of the CPD + RO seed lanes, used twice:
  (a) score_seeds/make_roscore_seed_pins.py imports it before the scoring PIN is built (verify; refused -> no PIN), and
  (b) score_seeds/run_roscore_seeds.sh runs it at scoring entry (verify against the PIN; refused -> exit 6, zero extractions).
Inputs, all under the seeds directory (formats as written by launch_seed_lanes.sh / run_ro_seed_lane.sh / tmux_local_run.sh):
  cmdgen_seeds_20261203/RO_SEED_CMD_MANIFEST.json   fixed sha 32394330...; its six tags are the expected cells
  SEED_LAUNCH_PLAN.json        the stored launch plan, written by launch_seed_lanes.sh before the first lane starts: k = 1..6 lanes
                               (cells may share a lane), each lane's GPU, name seedlane<i>, session ro_seed_l<i>, outer timeout, cells
  SEED_EXEC_MANIFEST.json      its sha and file count must be the plan's
  lanes/seedlane<i>.status     run_ro_seed_lane.sh log: "<%Y-%m-%d %H:%M:%S %Z> <body>" per line
  tmux/ro_seed_l<i>.cmd/.status  tmux_local_run.sh records (.status: lowercase "rc=<n>" first line)
COMPLETE only when no problem is found. Problem codes (each is a refusal condition):
  plan             the plan is missing / malformed, or does not match the command manifest or the current exec manifest
  missing_cell     one of the six tags is not planned, or has no start / no rc record
  duplicate_cell   a tag is planned more than once, or has more than one start / rc record
  extra_cell       a planned or recorded cell is not one of the six tags
  extra_record     a lane status or tmux record of a lane that is not in the plan
  nonzero_rc       a cell rc is not 0 (including "rc=2 (no cmd)")
  exec_start       a lane's start EXEC check is not exactly "OK files=<n> bad=[]"
  ineligible       a lane's end EXEC check is not exactly OK, or the lane logged lane_results=INELIGIBLE
  not_terminal     a planned lane has no status, did not end "lane done rc=0" with failed_cells=none, or its tmux status is not rc=0
  launch_mismatch  a lane's start line (GPU, cells) or its tmux command file differs from the plan
  sequence         a lane status is not exactly the expected line sequence (unknown, extra, reordered or unstamped line)
File or checkpoint existence alone is never evidence. A refusal is a TECHNICAL failure: NOT ESTABLISHED, not a scientific result; nothing
is deleted; no complete 3-seed summary may be built.
Commands:
  check  [--seeds-dir D]                 print the result; exit 0 COMPLETE, 1 NOT ESTABLISHED
  write  [--seeds-dir D] [--out REC]     check, then write the completion record once (exclusive; default completion/SEED_COMPLETION.json):
                                         status, problems, this checker's sha and the sha256 of every evidence file (plan, exec / cmd
                                         manifests, each planned lane's status and tmux cmd / status). exit 0 COMPLETE, 1 NOT ESTABLISHED
                                         (the record is still written and kept), 2 record exists
  verify --record REC [--seeds-dir D] [--pins-json PJ]
                                         the record is COMPLETE, written by this checker (same path and sha) for this seeds directory,
                                         every bound sha is unchanged, and the check recomputed now is COMPLETE with the same evidence; with
                                         PJ, the PIN's "completion" section names this record (path, sha) and the same evidence.
                                         Verify problem codes: record, record_pin, record_status, checker_changed, evidence_changed,
                                         recheck. exit 0 ok, 1 refused"""
import sys
sys.dont_write_bytecode = True     # imported by make_roscore_seed_pins.py; run with -I by run_roscore_seeds.sh
import argparse  # noqa: E402
import collections  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import shlex  # noqa: E402
import subprocess  # noqa: E402

SD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageRO/seeds"
LANE_RUNNER = SD + "/run_ro_seed_lane.sh"           # the lane runner every tmux command file must name
CMD_MAN_REL = os.path.join("cmdgen_seeds_20261203", "RO_SEED_CMD_MANIFEST.json")
CMD_MAN_SHA = "323943300d1e772772cb47faf004d74a58d621a91d85de2116292fcd551ffdfe"
EXEC_REL = "SEED_EXEC_MANIFEST.json"
PLAN_REL = "SEED_LAUNCH_PLAN.json"
PLAN_SCHEMA = "ro_seed_launch_plan/1"
RECORD_REL = os.path.join("completion", "SEED_COMPLETION.json")
SCHEMA = "ro_seed_completion/1"
TMO = {"coco": 9000, "nus": 9000, "flickr": 4500}    # the s42 RO cell timeouts the launcher uses
LANE_PAD = 500                                        # lane outer timeout = sum of cell timeouts + 500 s
MAX_LANES = 6
TS = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \S+ (.*)$")
START = re.compile(r"^(\S+) start timeout=(\d+)s$")
RC = re.compile(r"^(\S+) rc=(\d+)( \(no cmd\))?$")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_or_none(p):
    return sha(p) if os.path.isfile(p) else None


def record_path(seeds_dir=SD):
    return os.path.join(os.path.abspath(seeds_dir), RECORD_REL)


def now():
    return subprocess.run(["date", "+%F %T %Z"], capture_output=True, text=True, timeout=30).stdout.strip()


def expected_tags(seeds_dir):
    p = os.path.join(seeds_dir, CMD_MAN_REL)
    if sha(p) != CMD_MAN_SHA:
        raise ValueError("RO_SEED_CMD_MANIFEST.json is not the fixed file")
    tags = [e["tag"] for e in json.load(open(p))["entries"]]
    if len(tags) != 6 or len(set(tags)) != 6:
        raise ValueError(f"the command manifest does not hold six distinct tags: {tags}")
    return tags


def dataset(tag):
    parts = tag.split("_")
    return parts[1] if len(parts) > 1 else None


def lane_files(seeds_dir, lane):
    return (os.path.join(seeds_dir, "lanes", f"{lane['name']}.status"), os.path.join(seeds_dir, "tmux", f"{lane['session']}.cmd"),
            os.path.join(seeds_dir, "tmux", f"{lane['session']}.status"))


def check(seeds_dir=SD):
    """-> {"status", "problems": [[code, detail]], "k", "expected_tags", "evidence": {abs path: sha or None}}"""
    seeds_dir = os.path.abspath(seeds_dir)
    probs = []

    def add(code, detail):
        probs.append([code, detail])

    em_p, cm_p, plan_p = (os.path.join(seeds_dir, x) for x in (EXEC_REL, CMD_MAN_REL, PLAN_REL))
    try:
        tags = expected_tags(seeds_dir)
    except (OSError, ValueError, KeyError, TypeError) as ex:
        add("plan", f"command manifest: {type(ex).__name__}: {ex}")
        tags = []
    try:
        n_exec = len(json.load(open(em_p))["files"])
    except (OSError, ValueError, KeyError, TypeError) as ex:
        add("plan", f"exec manifest unreadable: {type(ex).__name__}: {ex}")
        n_exec = None
    # ---- the stored launch plan
    lanes = []
    try:
        plan = json.load(open(plan_p))
    except (OSError, ValueError) as ex:
        add("plan", f"launch plan unreadable: {type(ex).__name__}: {ex}")
        plan = None
    if plan is not None:
        try:
            if plan.get("schema") != PLAN_SCHEMA:
                add("plan", f"schema {plan.get('schema')!r}")
            if plan["cmd_manifest"][1] != CMD_MAN_SHA:
                add("plan", "the plan names another command manifest")
            if plan["exec_manifest"][1] != sha_or_none(em_p) or plan["exec_manifest"][2] != n_exec:
                add("plan", "the plan's exec manifest (sha, file count) is not the current SEED_EXEC_MANIFEST.json")
            raw = plan["lanes"]
            if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_LANES:
                add("plan", f"k = {len(raw) if isinstance(raw, list) else raw!r} lanes, expected 1..{MAX_LANES}")
                raw = raw if isinstance(raw, list) else []
            for i, ln in enumerate(raw):
                cells = [(c["tag"], c["timeout_s"]) for c in ln["cells"]]
                lanes.append({"lane": ln["lane"], "gpu": ln["gpu"], "name": ln["name"], "session": ln["session"],
                              "outer": ln["outer_timeout_s"], "cells": cells})
                if (ln["lane"], ln["name"], ln["session"]) != (i, f"seedlane{i}", f"ro_seed_l{i}"):
                    add("plan", f"lane {i}: numbering / name / session {(ln['lane'], ln['name'], ln['session'])}")
                if not isinstance(ln["gpu"], str) or not re.fullmatch(r"\d+", ln["gpu"]) or not cells:
                    add("plan", f"lane {i}: bad GPU {ln['gpu']!r} or no cells")
                if any(dataset(t) in TMO and m != TMO[dataset(t)] for t, m in cells) or not all(isinstance(m, int) for _, m in cells):
                    add("plan", f"lane {i}: a cell timeout is not the fixed one")
                if ln["outer_timeout_s"] != sum(m for _, m in cells if isinstance(m, int)) + LANE_PAD:
                    add("plan", f"lane {i}: outer timeout {ln['outer_timeout_s']} != sum + {LANE_PAD}")
            gl = [x["gpu"] for x in lanes]
            if len(set(gl)) != len(gl) or gl != list(plan.get("gpus") or [])[:len(gl)]:
                add("plan", f"lane GPUs {gl} are duplicated or not the first k of the plan's GPU list {plan.get('gpus')}")
        except (KeyError, TypeError, IndexError, AttributeError) as ex:
            add("plan", f"launch plan malformed: {type(ex).__name__}: {ex}")
            lanes = []
    planned = collections.Counter(t for x in lanes for t, _ in x["cells"])
    for t in tags:
        if planned[t] == 0:
            add("missing_cell", f"{t}: not in the launch plan")
    for t, n in sorted(planned.items()):
        if n > 1:
            add("duplicate_cell", f"{t}: planned {n} times")
        if t not in tags:
            add("extra_cell", f"{t}: planned but not one of the six command-manifest tags")
    # ---- records of lanes that are not in the plan
    names = {x["name"] for x in lanes}
    allowed_tmux = {f"{x['session']}.{s}" for x in lanes for s in ("cmd", "log", "status")}
    if os.path.isdir(os.path.join(seeds_dir, "lanes")):
        for f in sorted(os.listdir(os.path.join(seeds_dir, "lanes"))):
            if f.endswith(".status") and f[:-len(".status")] not in names:
                add("extra_record", f"lanes/{f}: a lane status of a lane not in the plan")
    if os.path.isdir(os.path.join(seeds_dir, "tmux")):
        for f in sorted(os.listdir(os.path.join(seeds_dir, "tmux"))):
            if "ro_seed_l" in f and f not in allowed_tmux:
                add("extra_record", f"tmux/{f}: a tmux record of a lane not in the plan")
    # ---- each planned lane's records
    starts, rcs = collections.defaultdict(list), collections.defaultdict(list)
    ok_line = f"OK files={n_exec} bad=[]"
    for x in lanes:
        st, wc, ws = lane_files(seeds_dir, x)
        cells_txt = " ".join(f"{t}:{m}" for t, m in x["cells"])
        if not os.path.isfile(st):
            add("not_terminal", f"{x['name']}: no lane status (the lane never ran)")
            continue
        bodies = []
        for raw_line in open(st, encoding="utf-8", errors="replace").read().splitlines():
            m = TS.match(raw_line)
            bodies.append(m.group(1) if m else None)
        for b in bodies:
            m = START.match(b or "")
            if m:
                starts[m.group(1)].append(x["name"])
            m = RC.match(b or "")
            if m:
                rcs[m.group(1)].append((x["name"], int(m.group(2))))
        first = f"lane start gpu={x['gpu']} cells={cells_txt}"
        if not bodies or bodies[0] != first:
            add("launch_mismatch", f"{x['name']}: start line {bodies[0] if bodies else None!r} != {first!r}")
        if [b for b in bodies if (b or "").startswith("exec_manifest_start=")] != [f"exec_manifest_start={ok_line}"]:
            add("exec_start", f"{x['name']}: start EXEC check not exactly {ok_line!r}")
        if [b for b in bodies if (b or "").startswith("exec_manifest_end=")] != [f"exec_manifest_end={ok_line}"] \
                or "lane_results=INELIGIBLE" in bodies:
            add("ineligible", f"{x['name']}: end EXEC check not exactly {ok_line!r} or lane_results=INELIGIBLE")
        if not bodies or bodies[-1] != "lane done rc=0" or [b for b in bodies if (b or "").startswith("lane done")] != ["lane done rc=0"] \
                or [b for b in bodies if (b or "").startswith("failed_cells=")] != ["failed_cells=none"]:
            add("not_terminal", f"{x['name']}: did not end 'lane done rc=0' with failed_cells=none")
        wst = open(ws).read().splitlines() if os.path.isfile(ws) else None
        if not wst or wst[0] != "rc=0":
            add("not_terminal", f"{x['session']}: tmux wrapper status {wst[:1] if wst else 'missing'} (not rc=0)")
        want = ["timeout", "--kill-after=120", str(x["outer"]), "bash", LANE_RUNNER, x["gpu"], x["name"]] + cells_txt.split()
        wcl = open(wc).read().splitlines() if os.path.isfile(wc) else []
        try:
            got = shlex.split(wcl[2]) if len(wcl) == 3 and wcl[:2] == ["#!/usr/bin/env bash", "set -uo pipefail"] else None
        except ValueError:
            got = None
        if got != want:
            add("launch_mismatch", f"{x['session']}: tmux command file is not the plan's command")
        seq = [first, f"exec_manifest_start={ok_line}"] + [y for t, m in x["cells"] for y in (f"{t} start timeout={m}s", f"{t} rc=0")] \
            + [f"exec_manifest_end={ok_line}", "failed_cells=none", "lane done rc=0"]
        if bodies != seq:
            add("sequence", f"{x['name']}: the status lines are not exactly the expected sequence ({len(bodies)} lines, {len(seq)} expected)")
    for t in sorted(set(starts) | set(rcs)):
        if t not in tags:
            add("extra_cell", f"{t}: recorded in a lane status but not one of the six command-manifest tags")
    for t in tags:
        if t in planned and (not starts[t] or not rcs[t]):
            add("missing_cell", f"{t}: {len(starts[t])} start / {len(rcs[t])} rc records")
        if len(starts[t]) > 1 or len(rcs[t]) > 1:
            add("duplicate_cell", f"{t}: {len(starts[t])} start / {len(rcs[t])} rc records")
        for lane, rc in rcs[t]:
            if rc != 0:
                add("nonzero_rc", f"{t}: rc={rc} in {lane}")
    ev_paths = [plan_p, em_p, cm_p] + [p for x in lanes for p in lane_files(seeds_dir, x)]
    return {"status": "COMPLETE" if not probs else "NOT_ESTABLISHED", "problems": probs, "k": len(lanes), "expected_tags": tags,
            "evidence": {p: sha_or_none(p) for p in ev_paths}}


def write(seeds_dir=SD, out=None):
    seeds_dir = os.path.abspath(seeds_dir)
    out = os.path.abspath(out or record_path(seeds_dir))
    if os.path.exists(out):
        print(f"[seed-completion] {out} exists; refusing to overwrite", file=sys.stderr)
        return 2
    res = check(seeds_dir)
    me = os.path.abspath(__file__)
    rec = {"schema": SCHEMA, "written": now(), "seeds_dir": seeds_dir, "checker": [me, sha(me)], **res,
           "note": "COMPLETE = every one of the six command-manifest cells planned once, run once with rc 0 in its planned lane, every "
                   "planned lane terminal (lane done rc=0, tmux rc=0), start and end EXEC checks OK, no INELIGIBLE / failed / partial / "
                   "extra / duplicate cell. NOT_ESTABLISHED is a technical failure (not a scientific result); partial artifacts are kept."}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "x") as f:
        json.dump(rec, f, indent=1)
    print(f"[seed-completion] {res['status']} k={res['k']} problems={len(res['problems'])} -> {out} sha256 {sha(out)}")
    for c, d in res["problems"]:
        print(f"[seed-completion]   {c}: {d}")
    return 0 if res["status"] == "COMPLETE" else 1


def verify(record, seeds_dir=SD, pins_json=None):
    """-> [[code, detail]]; empty = the record may be used."""
    seeds_dir, record = os.path.abspath(seeds_dir), os.path.abspath(record)
    bad = []

    def add(code, detail):
        bad.append([code, detail])

    try:
        rec = json.load(open(record))
        if not isinstance(rec, dict):
            raise ValueError("not a JSON object")
        if rec.get("schema") != SCHEMA or rec.get("seeds_dir") != seeds_dir or not isinstance(rec.get("evidence"), dict):
            add("record", "not a completion record of this seeds directory")
    except (OSError, ValueError) as ex:
        add("record", f"completion record unreadable: {type(ex).__name__}: {ex}")
        return bad
    if pins_json is not None:
        try:
            c = json.load(open(pins_json))["completion"]
            if c.get("record") != [record, sha(record)] or c.get("evidence") != rec.get("evidence"):
                add("record_pin", "the PIN's completion section does not name this record (path, sha) and its evidence")
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as ex:
            add("record_pin", f"PIN completion section unreadable: {type(ex).__name__}: {ex}")
    if rec.get("status") != "COMPLETE" or rec.get("problems"):
        add("record_status", f"record status {rec.get('status')!r} with {len(rec.get('problems') or [])} problems")
    me = os.path.abspath(__file__)
    if rec.get("checker") != [me, sha(me)]:
        add("checker_changed", "the record was not written by this checker file (path / sha)")
    ev = rec.get("evidence") if isinstance(rec.get("evidence"), dict) else {}
    cur = check(seeds_dir)
    changed = sorted(p for p, h in ev.items() if sha_or_none(p) != h)
    if changed or set(cur["evidence"]) != set(ev):
        add("evidence_changed", f"bound files changed since the record: {changed}; "
                                f"evidence set now {'differs' if set(cur['evidence']) != set(ev) else 'same'}")
    if cur["status"] != "COMPLETE":
        add("recheck", f"the check recomputed now is {cur['status']}: {cur['problems']}")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "write", "verify"))
    ap.add_argument("--seeds-dir", default=SD)
    ap.add_argument("--out")
    ap.add_argument("--record")
    ap.add_argument("--pins-json")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            res = check(a.seeds_dir)
            print(f"[seed-completion] {res['status']} k={res['k']} problems={len(res['problems'])}")
            for c, d in res["problems"]:
                print(f"[seed-completion]   {c}: {d}")
            return 0 if res["status"] == "COMPLETE" else 1
        if a.cmd == "write":
            return write(a.seeds_dir, a.out)
        bad = verify(a.record or record_path(a.seeds_dir), a.seeds_dir, a.pins_json)
        for c, d in bad:
            print(f"[seed-completion] verify REFUSED {c}: {d}", file=sys.stderr)
        if bad:
            print("[seed-completion] training completion NOT ESTABLISHED for scoring (technical, not scientific)", file=sys.stderr)
            return 1
        print("[seed-completion] verify ok: record COMPLETE, evidence unchanged, recomputed COMPLETE")
        return 0
    except (OSError, ValueError) as ex:
        print(f"[seed-completion] refused: {type(ex).__name__}: {ex}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
