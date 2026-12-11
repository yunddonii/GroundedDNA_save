"""Focused tests of the CPD + RO seed-expansion TRAINING package (stageRO/seeds). Files only: no training, no GPU use (nvidia-smi and
lslocks are stubbed), nothing launched (the launcher runs in --dry-run only).
Run: python -m pytest -p no:cacheprovider tests/test_seed_training.py --basetemp <scratch>"""
import json
import os
import re
import shlex
import subprocess

import pytest

SD = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RO = os.path.dirname(SD)
TD = os.path.dirname(RO)
CM = os.path.join(SD, "cmdgen_seeds_20261203", "RO_SEED_CMD_MANIFEST.json")
LAUNCH = os.path.join(SD, "launch_seed_lanes.sh")
RO_FLAGS = ["--free_router_readout", "per_slot_lowrank", "--free_router_readout_rank", "192"]
RECIPE = {"coco": "V6c1fK64apG0PSLT10W15", "nus": "V6fK64apG0PS", "flickr": "V6fK64apG0PS"}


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
    assert len(code(old)) == len(code(new)) and len(changed) == 3
    assert all(("stageRO" in b and "seeds" in b) or "SEED_EXEC_MANIFEST" in b or "cmdgen_seeds_20261203" in b for _, b in changed)
    ex = [x for x in new if 'timeout --kill-after=60 "$TMO"' in x]
    assert ex and ex == [x for x in old if 'timeout --kill-after=60 "$TMO"' in x]            # the cell execution line is byte-identical


def test_exec_manifest_is_the_s42_set_plus_seed_files():
    s42 = json.load(open(os.path.join(RO, "RO_EXEC_MANIFEST.json")))["files"]
    m = json.load(open(os.path.join(SD, "SEED_EXEC_MANIFEST.json")))["files"]
    assert {p: h for p, h in s42.items() if not p.endswith("/run_ro_lane.sh")} == {p: h for p, h in m.items() if p in s42}
    extra = sorted(set(m) - set(s42))
    assert len(extra) == 8 and sum(p.endswith(".cmd") for p in extra) == 6
    assert any(p.endswith("/run_ro_seed_lane.sh") for p in extra) and any(p.endswith("RO_SEED_CMD_MANIFEST.json") for p in extra)
    r = subprocess.run(["/home/yschoi/.conda/envs/dna_hashing/bin/python", "-I", os.path.join(RO, "verify_ro_manifest.py"),
                        os.path.join(SD, "SEED_EXEC_MANIFEST.json")], capture_output=True, text=True, timeout=300)
    assert r.stdout.startswith("OK files=48")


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
    return {**os.environ, "ROSEED_NVSMI": str(nv), "ROSEED_LSLOCKS": str(lk), "ROSEED_RESULT": str(res)}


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
