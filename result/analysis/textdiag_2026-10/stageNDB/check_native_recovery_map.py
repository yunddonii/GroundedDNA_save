"""Focused synthetic checks of native_score.py v3's Amendment-2 recovery mapping (2026-12-03). CPU only, FIXTURES only:
no real lane, recovery root or result value is read. Usage: check_native_recovery_map.py WORK_DIR   (WORK_DIR must not exist)

Builds in WORK_DIR:
  old/   a synthetic original lane: lane.status (real exec-manifest verification lines, '<cell> start', '<cell> rc=124',
         'lane done rc=124') and the exact preserved jsonl record {rc 124, selection / audit / best epoch null};
  new/   a FULL-HORIZON replacement for bee2018:MSCOCO built like a lane cell: make_fixture_stage1.py (the real trainer
         main(), training step replaced) for 65 epochs, the SEALED audit path (--smoke-horizon -), the extractor and
         apply_gf under run_traced.py, check_imports.py; lane.status / jsonl in the lane format;
  smoke/ a 10-epoch smoke replacement (make_fixture_lane.py), to show a smoke is not accepted as the replacement;
  x1/ .. x4/  synthetic lanes holding extra / duplicate records (status + jsonl only).
The pinned mapping's old_record / old_status_rc are used as they are; only its two roots are pointed at old/ and new/.
Each case mutates exactly one input, runs native_score.read_lanes + classify (+ check_cell without --allow-smoke-cells
where a cell is accepted), compares with the expected outcome, and restores the bytes. Exit 0 only if every case matches.
"""
import copy
import json
import os
import subprocess
import sys
import time

ND = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ND)
import native_score as NSC  # noqa: E402

NS = NSC.NS
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
NAT = "/home/yschoi/gdna_native_dev/native"
MANIFEST = f"{NAT}/EXEC_MANIFEST.json"
DS_ROOT = "/home/yschoi/GroundedDNA/dataset"
COCO = "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f"
CELL = "bee2018:MSCOCO"
TAG = "bee2018_mscoco"


def stamp():
    return time.strftime("%F %T %Z")


def env():
    return dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", GDNA_NATIVE_DNA_BASES="15")


def run(args, log):
    with open(log, "a") as h:
        rc = subprocess.run([PY, "-W", "ignore", *args], env=env(), cwd="/tmp", stdout=h, stderr=subprocess.STDOUT,
                            timeout=7200).returncode
    if rc:
        raise SystemExit(f"fixture step failed rc {rc}: {args[:2]} (see {log})")


def manifest_line(label):
    p = subprocess.run([PY, "-I", f"{NAT}/verify_exec_manifest.py", MANIFEST], capture_output=True, text=True)
    msha = NS.sha(MANIFEST)
    return f"{stamp()} exec_manifest_{label}={'OK' if p.returncode == 0 else 'MISMATCH'} manifest_sha256={msha} {p.stdout.strip()}"


def write_lane(root, cell_lines, records, lane_rc):
    os.makedirs(f"{root}/logs", exist_ok=True)
    lines = [f"{stamp()} lane start gpu=none root={root} smoke_epochs=- (SYNTHETIC FIXTURE LANE -- NOT A RESULT)",
             manifest_line("start")] + cell_lines + [manifest_line("end"), f"{stamp()} lane done rc={lane_rc} reason=completed"]
    with open(f"{root}/logs/lane.status", "x") as h:
        h.write("\n".join(lines) + "\n")
    with open(f"{root}/logs/lane_selection.jsonl", "x") as h:
        for r in records:
            h.write(json.dumps(r) + "\n")


def build_full_replacement(root):
    for d in ("logs", "codes", "cells"):
        os.makedirs(f"{root}/{d}")
    log, imp = f"{root}/logs/{TAG}.log", f"{root}/logs/{TAG}.imports"
    stage1 = f"{root}/cells/{TAG}_15nt_s42/stage1"
    audit, raw = f"{root}/codes/{TAG}_s42_selection_audit.json", f"{root}/codes/{TAG}_s42.npz"
    start = stamp()
    run([f"{NAT}/tests/make_fixture_stage1.py", "--method", "bee2018", "--dataset", "MSCOCO", "--cache-dir", COCO,
         "--dataset-root", DS_ROOT, "--out", stage1, "--epochs", "65"], log)
    run([f"{NAT}/run_traced.py", f"{imp}.audit.json", f"{NAT}/native_select_audit.py", "--stage1-dir", stage1, "--method",
         "bee2018", "--dataset", "MSCOCO", "--cache-dir", COCO, "--dataset-root", DS_ROOT, "--smoke-horizon", "-",
         "--out", audit], log)
    run([f"{NAT}/run_traced.py", f"{imp}.extract.json", f"{NAT}/native_extract_estar.py", "--selection-audit", audit,
         "--cache-dir", COCO, "--dataset-root", DS_ROOT, "--out", raw], log)
    run([f"{NAT}/run_traced.py", f"{imp}.gf.json", f"{NAT}/apply_gf.py", "--codes", raw, "--out", f"{root}/codes/{TAG}_s42_gf.npz"], log)
    recs = sorted(f"{root}/logs/{x}" for x in os.listdir(f"{root}/logs") if x.startswith(f"{TAG}.imports."))
    p = subprocess.run([PY, "-I", f"{NAT}/check_imports.py", MANIFEST, *recs], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout
    best = json.load(open(audit))["audit"]["best_epoch_zero_based"]
    write_lane(root, [f"{start} {CELL} start epochs=65", f"{stamp()} {CELL} {p.stdout.strip()}", f"{stamp()} {CELL} rc=0",
                      f"{stamp()} failed_cells=none", f"{stamp()} not_started_cells=none"],
               [{"cell": CELL, "rc": 0, "selection_json": f"{stage1}/selection.json", "selection_audit": audit,
                 "best_epoch": best}], 0)


class Restore:
    def __init__(self, *paths):
        self.saved = {p: open(p, "rb").read() for p in paths if os.path.exists(p)}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for p, b in self.saved.items():
            with open(p, "wb") as h:
                h.write(b)


def sub(path, old, new, count=1):
    s = open(path).read()
    assert s.count(old) >= 1, (path, old)
    open(path, "w").write(s.replace(old, new, count))


def drop_lines(path, needle):
    """Remove the lines containing needle; read first, then write (never open(p, 'w') before reading p)."""
    lines = open(path).read().splitlines(True)
    kept = [x for x in lines if needle not in x]
    assert len(kept) == len(lines) - 1, (path, needle)
    with open(path, "w") as h:
        h.write("".join(kept))


def set_jsonl(path, records):
    open(path, "w").write("".join(json.dumps(r) + "\n" for r in records))


def main():
    work = os.path.abspath(sys.argv[1])
    os.makedirs(work)
    W = {k: f"{work}/{k}" for k in ("old", "new", "smoke", "x1", "x2", "x3", "x4")}
    pinned = NSC.RECOVERY_MAP[CELL]
    old_rec = copy.deepcopy(pinned["old_record"])
    # ---- fixtures
    write_lane(W["old"], [f"{stamp()} {CELL} start epochs=65", f"{stamp()} {CELL} rc=124", f"{stamp()} failed_cells={CELL}",
                          f"{stamp()} not_started_cells=none"], [old_rec], 124)
    build_full_replacement(W["new"])
    p = subprocess.run([PY, "-W", "ignore", f"{NAT}/tests/make_fixture_lane.py", W["smoke"], CELL], env=env(), cwd="/tmp",
                       capture_output=True, text=True, timeout=3600)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    write_lane(W["x1"], [f"{stamp()} {CELL} rc=0"], [{"cell": CELL, "rc": 0, "selection_json": None, "selection_audit": None,
                                                       "best_epoch": None}], 0)
    flk = {"cell": "bee2018:Flickr25k", "rc": 0, "selection_json": None, "selection_audit": None, "best_epoch": None}
    write_lane(W["x2"], [f"{stamp()} bee2018:Flickr25k rc=0"], [flk], 0)
    write_lane(W["x3"], [f"{stamp()} bee2018:Flickr25k rc=124"], [dict(flk, rc=124)], 124)
    write_lane(W["x4"], [f"{stamp()} bee2018:Flickr25k rc=0"], [flk], 0)
    test_map = {CELL: dict(copy.deepcopy(pinned), old_root=W["old"], new_root=W["new"])}
    smoke_map = {CELL: dict(copy.deepcopy(pinned), old_root=W["old"], new_root=W["smoke"])}
    ctx = NS.Ctx("coco", axes=NS.AX.build_axes("coco"), emb=NS.EMB)
    oj, os_, nj, ns_ = (f"{W['old']}/logs/lane_selection.jsonl", f"{W['old']}/logs/lane.status",
                        f"{W['new']}/logs/lane_selection.jsonl", f"{W['new']}/logs/lane.status")
    new_rec = json.loads(open(nj).read().splitlines()[0])
    gf_file = f"{W['new']}/codes/{TAG}_s42_gf.npz"

    def judge(roots, rmap, cell=CELL, full_check=False):
        lanes, records = NS.read_lanes(roots)
        accepted, refused, _ = NSC.classify(records, lanes, recovery_map=rmap)
        if cell in refused:
            return "refused", refused[cell], None
        if cell not in accepted:
            return "absent", "", None
        c = accepted[cell]
        if full_check:
            _, errs = NSC.check_cell(c, ctx, False)        # no --allow-smoke-cells: every existing check, no relaxation
            if errs:
                return "refused_by_check_cell", "; ".join(errs), c
        return "accepted", c["lane"], c

    cases = []

    def case(name, expect, marker, roots, rmap, mutate=None, restore=(), cell=CELL, full_check=False, extra=None):
        with Restore(*restore):
            if mutate:
                mutate()
            outcome, detail, c = judge(roots, rmap, cell, full_check)
        ok = outcome == expect and marker in detail
        if ok and extra:
            ok = extra(c)
        cases.append({"case": name, "expected": [expect, marker], "got": [outcome, detail[:300]], "pass": bool(ok)})

    base = [W["old"], W["new"]]
    # valid exact mapping
    case("V1 exact mapping: preserved original + one full-horizon replacement -> accepted from the new root, all checks pass",
         "accepted", os.path.realpath(W["new"]), base, test_map, full_check=True,
         extra=lambda c: (len(c["superseded_attempts"]) == 1 and c["superseded_attempts"][0]["record"] == old_rec
                          and c["superseded_attempts"][0]["status_rc"] == ["124"] and c["superseded_attempts"][0]["scored"] is False))
    case("V2 pinned (real) roots are not the fixture roots -> the pinned map refuses the fixture (no record in its roots)",
         "refused", "outside the pinned old / new roots", base, None)
    # altered original failure
    for nm, mut in (("rc 1", dict(old_rec, rc=1)), ("selection_json set", dict(old_rec, selection_json=f"{W['new']}/x.json")),
                    ("selection_audit set", dict(old_rec, selection_audit=f"{W['new']}/a.json")), ("best_epoch 64", dict(old_rec, best_epoch=64)),
                    ("extra key", dict(old_rec, note="x")), ("rc string", dict(old_rec, rc="124"))):
        case(f"A original altered ({nm}) -> refused", "refused", "original record", base, test_map,
             mutate=lambda m=mut: set_jsonl(oj, [m]), restore=[oj])
    case("A original lane-status rc changed to 1 -> refused", "refused", "original lane-status rc", base, test_map,
         mutate=lambda: sub(os_, f"{CELL} rc=124", f"{CELL} rc=1"), restore=[os_])
    case("A original lane without exec_manifest_end=OK -> refused", "refused", "original lane fails the normal lane checks",
         base, test_map, mutate=lambda: sub(os_, "exec_manifest_end=OK", "exec_manifest_end=MISMATCH"), restore=[os_])
    case("A original absent (old root not given) -> refused", "refused", "0 records in the old root", [W["new"]], test_map)
    # duplicates
    case("D third attempt of the mapped cell in another lane -> refused", "refused", "outside the pinned old / new roots",
         base + [W["x1"]], test_map)
    case("D second record of the mapped cell in the old root -> refused", "refused", "2 records in the old root", base, test_map,
         mutate=lambda: set_jsonl(oj, [old_rec, old_rec]), restore=[oj])
    case("D second record of the mapped cell in the new root -> refused", "refused", "2 records in the new root", base, test_map,
         mutate=lambda: set_jsonl(nj, [new_rec, new_rec]), restore=[nj])
    case("D unmapped cell twice (both rc 0) -> refused (unchanged rule)", "refused", "2 records across lanes", base + [W["x2"], W["x4"]],
         test_map, cell="bee2018:Flickr25k")
    case("D unmapped cell failed + succeeded -> refused (no success-wins)", "refused", "2 records across lanes",
         base + [W["x2"], W["x3"]], test_map, cell="bee2018:Flickr25k")
    # failed / incomplete replacement
    case("F replacement rc 124 -> refused", "refused", "rc != 0", base, test_map,
         mutate=lambda: (set_jsonl(nj, [dict(new_rec, rc=124)]), sub(ns_, f"{CELL} rc=0", f"{CELL} rc=124")), restore=[nj, ns_])
    case("F replacement without its imports=OK line -> refused", "refused", "no 'imports=OK' status line", base, test_map,
         mutate=lambda: drop_lines(ns_, f" {CELL} imports=OK "), restore=[ns_])
    case("F replacement GF file missing -> refused", "refused", "code files missing", base, test_map,
         mutate=lambda: os.rename(gf_file, gf_file + ".hidden"), restore=[])
    if os.path.exists(gf_file + ".hidden"):
        os.rename(gf_file + ".hidden", gf_file)
    case("F replacement lane without exec_manifest_end=OK -> refused", "refused", "lane ineligible", base, test_map,
         mutate=lambda: sub(ns_, "exec_manifest_end=OK", "exec_manifest_end=MISMATCH"), restore=[ns_])
    case("F replacement absent (new root not given) -> refused", "refused", "0 records in the new root", [W["old"]], test_map)
    case("F smoke replacement (not E*) -> refused by the unchanged check_cell", "refused_by_check_cell", "smoke selection (not E*)",
         [W["old"], W["smoke"]], smoke_map, full_check=True)
    case("V1 again after all restores -> accepted", "accepted", os.path.realpath(W["new"]), base, test_map, full_check=True)
    out = {"tool": "stageNDB/check_native_recovery_map.py", "sha256": NS.sha(os.path.abspath(__file__)),
           "native_score_sha256": NS.sha(NSC.__file__), "created": stamp(), "work_dir": work,
           "n_cases": len(cases), "n_pass": sum(c["pass"] for c in cases), "cases": cases}
    json.dump(out, open(f"{work}/RECOVERY_MAP_CHECKS.json", "x"), indent=1)
    for c in cases:
        print(("PASS " if c["pass"] else "FAIL ") + c["case"] + ("" if c["pass"] else f"  got {c['got']}"))
    print(f"{out['n_pass']}/{out['n_cases']} cases as expected; native_score {out['native_score_sha256'][:12]}")
    return 0 if out["n_pass"] == out["n_cases"] else 1


if __name__ == "__main__":
    sys.exit(main())
