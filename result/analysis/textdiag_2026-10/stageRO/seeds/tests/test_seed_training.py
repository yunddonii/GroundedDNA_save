"""Focused tests of the CPD + RO seed-expansion TRAINING package (stageRO/seeds). Files only: no training, no GPU use (nvidia-smi and
lslocks are stubbed), nothing launched (the launcher runs in --dry-run, or (f6) NON-dry-run only with tmux stubbed on PATH, GPU ids that
do not exist and a test state directory: completion_fixture.launch).
Run: python -m pytest -p no:cacheprovider tests/test_seed_training.py --basetemp <scratch>"""
import json
import os
import re
import shlex
import subprocess

import importlib.util
import sys

import pytest

sys.dont_write_bytecode = True
SD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RO = os.path.dirname(SD)
TD = os.path.dirname(RO)
CM = os.path.join(SD, "cmdgen_seeds_20261203", "RO_SEED_CMD_MANIFEST.json")
LAUNCH = os.path.join(SD, "launch_seed_lanes.sh")
RO_FLAGS = ["--free_router_readout", "per_slot_lowrank", "--free_router_readout_rank", "192"]
RECIPE = {"coco": "V6c1fK64apG0PSLT10W15", "nus": "V6fK64apG0PS", "flickr": "V6fK64apG0PS"}
_spec = importlib.util.spec_from_file_location("roseed_completion_fixture_tr", os.path.join(SD, "tests", "completion_fixture.py"))
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)


def toks(p):
    return shlex.split(open(p).read())


def diff_positions(a, b):
    """independent check: b = a with exactly one token replaced (returned) and RO_FLAGS appended"""
    assert len(b) == len(a) + len(RO_FLAGS) and b[len(a):] == RO_FLAGS
    return [(i, a[i], b[i]) for i in range(len(a)) if a[i] != b[i]]


def test_six_cells_exact_token_diff_and_same_as_s42():
    m = json.load(open(CM))
    assert m["n_cells"] == 6 and m["all_negatives_refused"] and len(m["negative_controls"]) == 4
    assert {(e["dataset"], e["seed"]) for e in m["entries"]} == {(d, s) for d in RECIPE for s in (43, 44)}
    for e in m["entries"]:
        ds, s = e["dataset"], e["seed"]
        base = os.path.join(TD, "stageTCX", "cmds", f"td1_{ds}_{RECIPE[ds]}CPDXB_N59_s{s}.cmd")
        assert e["base_cmd"]["path"] == base
        d = diff_positions(toks(base), toks(e["cmd"]["path"]))
        assert d == [(toks(base).index("--tag") + 1, f"td1_{ds}_{RECIPE[ds]}CPDXB_N59_s{s}", f"td1_{ds}_{RECIPE[ds]}CPDXBRO_N59_s{s}")]
        a = toks(e["cmd"]["path"])
        assert a[a.index("--random_seed") + 1] == str(s) and a[a.index("--stop_after_epoch") + 1] == "59"
        b42 = os.path.join(TD, "stageTCX", "cmds", f"td1_{ds}_{RECIPE[ds]}CPDXB_N59_s42.cmd")
        r42 = os.path.join(RO, "cmdgen_20261203", "cmds", f"td1_{ds}_{RECIPE[ds]}CPDXBRO_N59_s42.cmd")
        d42 = diff_positions(toks(b42), toks(r42))                      # the s42 RO cell actually run differs in the same way
        assert [(i, x.replace("_s42", f"_s{s}"), y.replace("_s42", f"_s{s}")) for i, x, y in d42] == d
        bd = [(i, x, y) for i, (x, y) in enumerate(zip(toks(b42), toks(base))) if x != y]
        assert [(x, y) for _, x, y in bd] == [(f"td1_{ds}_{RECIPE[ds]}CPDXB_N59_s42", f"td1_{ds}_{RECIPE[ds]}CPDXB_N59_s{s}"), ("42", str(s))]


def test_lane_runner_differs_only_in_paths():
    old = open(os.path.join(RO, "run_ro_lane.sh")).read().splitlines()
    new = open(os.path.join(SD, "run_ro_seed_lane.sh")).read().splitlines()
    code = lambda L: [x for x in L if x.strip() and not x.lstrip().startswith("#")]  # noqa: E731
    changed = [(a, b) for a, b in zip(code(old), code(new)) if a != b]
    assert len(code(old)) == len(code(new)) and len(changed) == 4
    f6 = ('m1=$(man); log "exec_manifest_end=$m1"; [[ $m1 == OK* ]] || log "lane_results=INELIGIBLE"',
          'm1=$(man); log "exec_manifest_end=$m1"; [[ $m1 == OK* ]] || { log "lane_results=INELIGIBLE"; lane_rc=8; }')
    assert f6 in changed                                                    # (f6 correction 2) INELIGIBLE -> lane rc 8
    assert all(("stageRO" in b and "seeds" in b) or "SEED_EXEC_MANIFEST" in b or "cmdgen_seeds_20261203" in b for a, b in changed if (a, b) != f6)
    ex = [x for x in new if 'timeout --kill-after=60 "$TMO"' in x]
    assert ex and ex == [x for x in old if 'timeout --kill-after=60 "$TMO"' in x]            # the cell execution line is byte-identical


def test_exec_manifest_is_the_s42_set_plus_seed_files():
    s42 = json.load(open(os.path.join(RO, "RO_EXEC_MANIFEST.json")))["files"]
    m = json.load(open(os.path.join(SD, "SEED_EXEC_MANIFEST.json")))["files"]
    assert {p: h for p, h in s42.items() if not p.endswith("/run_ro_lane.sh")} == {p: h for p, h in m.items() if p in s42}
    extra = sorted(set(m) - set(s42))
    six = {"/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageCK/compact_save.py": "d40a2b85446960a215351d4af3a9e8f598955582ef61fda9e168fd6db8dd81f7",
           "/home/yschoi/gdna_textdiag/dna_utils/cache_provenance.py": "144f6c0e51517010898ab4d43cea1d0a06d6ca375d55e5e721550dd06453c73b",
           "/home/yschoi/gdna_textdiag/dna_utils/run_identity.py": "1ffc4e6b29f372e0b249325ad92bc67065069d7ca04af47748e925d9698f186d",
           "/home/yschoi/gdna_textdiag/p0_protocol.py": "da9aee20f221e896ca2cec3371bb1568568ec831b2c7eaf4f2b0f5f68fade399",
           "/home/yschoi/gdna_textdiag/val_split.py": "95e415c6f43b714fc349c44c5d449e667429bc0f15fb4af9c4389e82ca9eecc2",
           "/home/yschoi/gdna_textdiag/evaluation_siglip2.py": "72b4d24de0175b3c3c9b72f44c1040681c59134c9443c3762e770400adf505a0"}
    assert {p: m[p] for p in six if p in m} == six                         # (f6 correction 1) exactly these shas
    rotrf = dict(reversed(ln.rstrip("\n").split("  ", 1)) for ln in open(os.path.join(TD, "stageROT", "refit", "PINS_ROTRF.txt")) if ln.strip())
    assert all(rotrf[p] == h for p, h in six.items())                     # = the approved refit PIN (read only)
    frozen = {os.path.join(SD, "launch_seed_lanes.sh"), os.path.join(SD, "seed_completion.py")}
    assert len(extra) == 16 and sum(p.endswith(".cmd") for p in extra) == 6 and set(six) | frozen <= set(extra)
    assert any(p.endswith("/run_ro_seed_lane.sh") for p in extra) and any(p.endswith("RO_SEED_CMD_MANIFEST.json") for p in extra)
    r = subprocess.run(["/home/yschoi/.conda/envs/dna_hashing/bin/python", "-I", os.path.join(RO, "verify_ro_manifest.py"),
                        os.path.join(SD, "SEED_EXEC_MANIFEST.json")], capture_output=True, text=True, timeout=300)
    assert r.stdout.startswith("OK files=56 bad=[]")


def stubs(tmp_path, busy=(), mem=None, leases=()):
    uuids = {i: f"GPU-0000000{i}-aaaa-bbbb-cccc-00000000000{i}" for i in range(6)}
    gq = "\\n".join(f"{i}, {uuids[i]}, {(mem or {}).get(i, 11)}" for i in range(6))
    aq = "\\n".join(f"{uuids[i]}, 12345" for i in busy)
    nv = tmp_path / "nvsmi.sh"
    nv.write_text("#!/usr/bin/env bash\ncase \"$1\" in --query-gpu*) printf '" + gq + "\\n' ;; --query-compute-apps*) printf '" + aq + "' ;; esac\n")
    nv.chmod(0o755)
    lk = tmp_path / "lslocks.sh"
    lines = "\\n".join(f"/tmp/groundeddna-d6-gpu-leases-{os.getuid()}/{uuids[i]}.lock" for i in leases)
    lk.write_text("#!/usr/bin/env bash\nprintf '" + lines + "\\n'\n")
    lk.chmod(0o755)
    res = tmp_path / "result"
    res.mkdir(exist_ok=True)
    (tmp_path / "state").mkdir(exist_ok=True)
    return {**os.environ, "ROSEED_NVSMI": str(nv), "ROSEED_LSLOCKS": str(lk), "ROSEED_RESULT": str(res), "ROSEED_STATE_DIR": str(tmp_path / "state")}


def dry(tmp_path, gpus, **kw):
    env = stubs(tmp_path, **kw)
    r = subprocess.run(["bash", LAUNCH, gpus, "--dry-run"], capture_output=True, text=True, timeout=600, env=env)
    return r.returncode, r.stdout, env


@pytest.mark.parametrize("gpus", ["2", "2,3", "0,1,2", "2,3,4,5", "1,2,3,4,5", "0,1,2,3,4,5"])
def test_launcher_plan_every_cell_once(tmp_path, gpus):
    rc, out, _ = dry(tmp_path, gpus)
    assert rc == 0, out
    lanes = [ln.split() for ln in out.splitlines() if ln.startswith("LANE ")]
    k = len(gpus.split(","))
    assert len(lanes) == min(k, 6) and [ln[2] for ln in lanes] == gpus.split(",")[:len(lanes)]
    cells = [c for ln in lanes for c in ln[4:]]
    assert sorted(c.split(":")[0] for c in cells) == sorted(f"td1_{d}_{RECIPE[d]}CPDXBRO_N59_s{s}" for d in RECIPE for s in (43, 44))
    for ln in lanes:
        assert int(ln[3]) == sum(int(c.split(":")[1]) for c in ln[4:]) + 500
        assert all(c.split(":")[1] == ("4500" if "flickr" in c else "9000") for c in ln[4:])
    dl = [x for x in out.splitlines() if x.startswith("DRY: ")]
    assert len(dl) == len(lanes) and all("run_ro_seed_lane.sh" in x and "tmux_local_run.sh ro_seed_l" in x for x in dl)
    assert not os.path.exists(os.path.join(SD, "lanes"))                       # nothing started


@pytest.mark.parametrize("case,code", [("busy", 5), ("memory", 5), ("lease", 5), ("dup", 5), ("unknown", 5), ("armdir", 4), ("usage", 2)])
def test_launcher_refuses(tmp_path, case, code):
    kw, gpus = {}, "2,3"
    if case == "busy":
        kw = dict(busy=(3,))
    elif case == "memory":
        kw = dict(mem={2: 2671})
    elif case == "lease":
        kw = dict(leases=(2,))
    elif case == "dup":
        gpus = "2,2"
    elif case == "unknown":
        gpus = "2,9"
    elif case == "usage":
        gpus = "2;3"
    env = stubs(tmp_path, **kw)
    if case == "armdir":
        (tmp_path / "result" / "261204+nuswide_setting1_td1_nus_V6fK64apG0PSCPDXBRO_N59_s43+bs+64+e+60+proj_lr+0.001").mkdir()
    r = subprocess.run(["bash", LAUNCH, gpus, "--dry-run"], capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == code and "DRY:" not in r.stdout, (case, r.returncode, r.stdout)


# ------------------------------------------------------------------ (f6 correction 3) a failed lease query stops the launch
@pytest.mark.parametrize("how", ["rc1", "missing_binary"])
@pytest.mark.parametrize("dry", [False, True])
def test_launcher_lslocks_failure_exit5_nothing_started(tmp_path, how, dry):
    rc, out, env, calls = F.launch(str(tmp_path), "70,71", dry=dry, lslocks_rc=1 if how == "rc1" else 0, lslocks_missing=how == "missing_binary")
    st = env["ROSEED_STATE_DIR"]
    assert rc == 5 and "lslocks failed" in out, (rc, out)
    assert "plan:" not in out and "DRY:" not in out and "STARTED" not in out
    tm = open(calls).read() if os.path.exists(calls) else ""
    assert "new-session" not in tm and "has-session" not in tm                  # the (stubbed) launch command was never reached
    assert not os.path.exists(os.path.join(st, "SEED_LAUNCH_PLAN.json")) and not os.listdir(st)


def test_launcher_lslocks_ok_still_checks_leases(tmp_path):
    """positive control of the same path: lslocks rc 0 with a live lease on a listed GPU is still refused by the unchanged lease check"""
    env, calls = F.stub_env(str(tmp_path))
    open(env["ROSEED_LSLOCKS"], "w").write("#!/usr/bin/env bash\nprintf '/tmp/groundeddna-d6-gpu-leases-" + str(os.getuid())
                                           + "/GPU-00000071-aaaa-bbbb-cccc-000000000071.lock\\n'\n")
    r = subprocess.run(["bash", LAUNCH, "70,71", "--dry-run"], capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 5 and "live lease True" in r.stdout, r.stdout


# ------------------------------------------------------------------ (f6 correction 2) the stored launch plan
def test_launcher_stores_plan_before_any_launch(tmp_path):
    rc, out, env, calls = F.launch(str(tmp_path), "70,71,72")
    assert rc == 0, out
    p = json.load(open(os.path.join(env["ROSEED_STATE_DIR"], "SEED_LAUNCH_PLAN.json")))
    lanes = [ln.split() for ln in out.splitlines() if ln.startswith("LANE ")]
    assert p["schema"] == "ro_seed_launch_plan/1" and p["k"] == 3 == len(lanes) and p["gpus"] == ["70", "71", "72"]
    assert [[str(x["lane"]), x["gpu"], str(x["outer_timeout_s"])] + [f"{c['tag']}:{c['timeout_s']}" for c in x["cells"]] for x in p["lanes"]] \
        == [ln[1:] for ln in lanes]                                              # the plan = the lines the launch loop reads
    assert [(x["name"], x["session"]) for x in p["lanes"]] == [(f"seedlane{i}", f"ro_seed_l{i}") for i in range(3)]
    import hashlib
    em = os.path.join(F.REAL_SD, "SEED_EXEC_MANIFEST.json")              # the launcher's own (hardcoded) seeds dir
    assert p["exec_manifest"] == [em, hashlib.sha256(open(em, "rb").read()).hexdigest(), 56]
    tm = [ln for ln in open(calls).read().splitlines() if ln.startswith(("new-session", "has-session"))]
    assert len([x for x in tm if x.startswith("new-session")]) == 3 and all(" plan_exists=1 " in x for x in tm)
    assert sorted(os.listdir(os.path.join(env["ROSEED_STATE_DIR"], "tmux"))) == [f"ro_seed_l{i}.cmd" for i in range(3)]
    assert not os.path.exists(os.path.join(F.REAL_SD, "lanes")) and not os.path.exists(os.path.join(F.REAL_SD, "SEED_LAUNCH_PLAN.json"))


def test_launcher_refuses_existing_plan_and_dry_run_stores_none(tmp_path):
    rc, out, env, calls = F.launch(str(tmp_path / "a"), "70,71", dry=True)
    assert rc == 0 and not os.path.exists(os.path.join(env["ROSEED_STATE_DIR"], "SEED_LAUNCH_PLAN.json"))
    open(os.path.join(env["ROSEED_STATE_DIR"], "SEED_LAUNCH_PLAN.json"), "w").write("{}")
    F.guard(env, "70,71")                                                       # non-dry-run: tmux stubbed, GPU ids absent, test state dir
    r = subprocess.run(["bash", LAUNCH, "70,71"], capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 4 and "stored launch plan exists" in r.stdout and "new-session" not in (open(calls).read() if os.path.exists(calls) else "")


# ------------------------------------------------------------------ (f6 correction 2) INELIGIBLE exits nonzero, record kept
@pytest.mark.parametrize("end_ok", [True, False])
def test_lane_runner_ineligible_exits_nonzero_and_keeps_record(tmp_path, end_ok):
    base, seeds = str(tmp_path), str(tmp_path / "seeds")
    os.makedirs(seeds)
    runner = F.lane_runner_copy(base, seeds)
    src, cp = open(os.path.join(SD, "run_ro_seed_lane.sh")).read().splitlines(), open(runner).read().splitlines()
    assert len(src) == len(cp) and sum(a != b for a, b in zip(src, cp)) == 1   # the copy differs only in its WT / D line
    tracked = tmp_path / "tracked.txt"
    tracked.write_text("x\n")
    import hashlib
    json.dump({"files": {str(tracked): hashlib.sha256(b"x\n").hexdigest()}}, open(os.path.join(seeds, "SEED_EXEC_MANIFEST.json"), "w"))
    tag = F.TAGS[0]
    # the fake cell changes a manifest-tracked file when end_ok is False -> the end EXEC check fails
    F.fake_cells(base, seeds, [tag], "" if end_ok else f"open({str(tracked)!r}, 'a').write('changed')\n")
    rc, out = F.run_lane(runner, "70", "seedlane0", [f"{tag}:9000"])
    stp = os.path.join(seeds, "lanes", "seedlane0.status")
    L = [x.split(" ", 3)[3] for x in open(stp).read().splitlines()]
    assert f"{tag} rc=0" in L and os.path.exists(os.path.join(seeds, "lanes", f"{tag}.log"))
    if end_ok:
        assert rc == 0 and L[-3:] == ["exec_manifest_end=OK files=1 bad=[]", "failed_cells=none", "lane done rc=0"], (rc, L)
    else:
        assert rc == 8 and "lane_results=INELIGIBLE" in L and L[-1] == "lane done rc=8", (rc, L)
        assert L[-4].startswith("exec_manifest_end=MISMATCH")                  # the failed record is on disk
