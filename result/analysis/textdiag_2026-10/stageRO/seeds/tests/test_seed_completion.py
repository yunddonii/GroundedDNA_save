"""(f6 correction 2, 2026-12-03) Focused tests of the ONE shared completion check (seed_completion.py) and of its use at scoring entry
(the run_roscore_seeds.sh verify line). Fake / synthetic fixtures only (completion_fixture.py: the real launcher with stubbed nvidia-smi /
lslocks / tmux, a path-only copy of the real lane runner with trivial cells); nothing trains, no GPU, nothing launched.
Each refusal test asserts NOT_ESTABLISHED AND its own problem code, so a checker with that condition disabled fails the test.
Run: python -B -m pytest -p no:cacheprovider tests/test_seed_completion.py --basetemp <scratch>"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)                                          # seeds/ (or its scratch copy)
RUNNER = os.path.join(os.path.dirname(PKG), "score_seeds", "run_roscore_seeds.sh")
sys.dont_write_bytecode = True


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


F = _load("roseed_completion_fixture", os.path.join(HERE, "completion_fixture.py"))
SC = _load("roseed_seed_completion_t", os.path.join(PKG, "seed_completion.py"))
L0, L1 = "seedlane0", "seedlane1"


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    return F.build(str(tmp_path_factory.mktemp("fx2")), "70,71")


def clone(fx, tmp_path):
    d = str(tmp_path / "seeds")
    shutil.copytree(fx, d)
    return d


def codes(res):
    return {c for c, _ in res["problems"]}


def st(d, lane):
    return os.path.join(d, "lanes", f"{lane}.status")


def plan_of(d):
    return json.load(open(os.path.join(d, "SEED_LAUNCH_PLAN.json")))


def put_plan(d, p):
    json.dump(p, open(os.path.join(d, "SEED_LAUNCH_PLAN.json"), "w"), indent=1)


def edit(d, lane, fn):
    p = st(d, lane)
    F.write_lines(p, fn(F.read_lines(p)))


def refused(d, code):
    r = SC.check(d)
    assert r["status"] == "NOT_ESTABLISHED" and code in codes(r), (code, r["problems"])
    return r


# ------------------------------------------------------------------ valid completion, any k in 1..6
@pytest.mark.parametrize("gpus", ["70", "70,71", "70,71,72", "70,71,72,73,74,75"])
def test_valid_completion_passes(tmp_path, gpus):
    d = F.build(str(tmp_path), gpus)
    r = SC.check(d)
    k = len(gpus.split(","))
    assert r["status"] == "COMPLETE" and r["problems"] == [] and r["k"] == k, r["problems"]
    assert len(r["evidence"]) == 3 + 3 * k and all(r["evidence"].values())
    assert sorted(c["tag"] for ln in plan_of(d)["lanes"] for c in ln["cells"]) == sorted(F.TAGS)


# ------------------------------------------------------------------ refusals (each with its own code)
def _drop_cell(tag):
    return lambda L: [x for x in L if f" {tag} start " not in x and f" {tag} rc=" not in x]


def _first_tag(d, lane=0):
    return plan_of(d)["lanes"][lane]["cells"][0]["tag"]


@pytest.mark.parametrize("where", ["status", "plan"])
def test_missing_cell_refused(fx, tmp_path, where):
    d = clone(fx, tmp_path)
    t = _first_tag(d)
    if where == "status":
        edit(d, L0, _drop_cell(t))
    else:
        p = plan_of(d)
        p["lanes"][0]["cells"] = p["lanes"][0]["cells"][1:]
        p["lanes"][0]["outer_timeout_s"] = sum(c["timeout_s"] for c in p["lanes"][0]["cells"]) + 500
        put_plan(d, p)
    refused(d, "missing_cell")


@pytest.mark.parametrize("where", ["status", "plan"])
def test_duplicate_cell_refused(fx, tmp_path, where):
    d = clone(fx, tmp_path)
    t = _first_tag(d)
    if where == "status":                       # the lane-0 cell also ran in lane 1
        L = F.read_lines(st(d, L0))
        rows = [x for x in L if f" {t} start " in x or f" {t} rc=" in x]
        edit(d, L1, lambda M: M[:2] + rows + M[2:])
    else:                                       # planned twice
        p = plan_of(d)
        p["lanes"][1]["cells"].append(dict(p["lanes"][0]["cells"][0]))
        p["lanes"][1]["outer_timeout_s"] = sum(c["timeout_s"] for c in p["lanes"][1]["cells"]) + 500
        put_plan(d, p)
    refused(d, "duplicate_cell")


def test_nonzero_rc_refused(fx, tmp_path):
    d = clone(fx, tmp_path)
    t = _first_tag(d)
    edit(d, L0, lambda L: [x.replace(f" {t} rc=0", f" {t} rc=1").replace("failed_cells=none", f"failed_cells={t}")
                           .replace("lane done rc=0", "lane done rc=1") for x in L])
    refused(d, "nonzero_rc")


@pytest.mark.parametrize("where", ["status", "plan"])
def test_extra_cell_refused(fx, tmp_path, where):
    d = clone(fx, tmp_path)
    x = "td1_nus_V6fK64apG0PSCPDXBTSOT_N59_s43"
    if where == "status":
        edit(d, L1, lambda L: L[:2] + [L[2].split(" td1_")[0] + f" {x} start timeout=9000s", L[3].split(" td1_")[0] + f" {x} rc=0"] + L[2:])
    else:
        p = plan_of(d)
        p["lanes"][1]["cells"].append({"tag": x, "timeout_s": 9000})
        p["lanes"][1]["outer_timeout_s"] += 9000
        put_plan(d, p)
    refused(d, "extra_cell")


@pytest.mark.parametrize("what", ["lane_status", "tmux_record"])
def test_extra_record_refused(fx, tmp_path, what):
    d = clone(fx, tmp_path)
    if what == "lane_status":
        shutil.copy2(st(d, L1), st(d, "seedlane9"))
    else:
        shutil.copy2(os.path.join(d, "tmux", "ro_seed_l1.cmd"), os.path.join(d, "tmux", "ro_seed_l9.cmd"))
    refused(d, "extra_record")


@pytest.mark.parametrize("how", ["mismatch_logged", "end_check_missing"])
def test_ineligible_end_manifest_refused(fx, tmp_path, how):
    d = clone(fx, tmp_path)
    if how == "mismatch_logged":                # what run_ro_seed_lane.sh now writes for a failed end EXEC check (rc 8)
        def f(L):
            stamp = L[-1].split(" lane done")[0]
            i = next(k for k, x in enumerate(L) if "exec_manifest_end=" in x)
            return L[:i] + [f"{stamp} exec_manifest_end=MISMATCH files=56 bad=['/x']", f"{stamp} lane_results=INELIGIBLE",
                            f"{stamp} failed_cells=none", f"{stamp} lane done rc=8"]
        edit(d, L1, f)
    else:
        edit(d, L1, lambda L: [x for x in L if "exec_manifest_end=" not in x])
    refused(d, "ineligible")


def test_exec_start_failed_refused(fx, tmp_path):
    d = clone(fx, tmp_path)
    edit(d, L0, lambda L: [L[0], L[1].replace("exec_manifest_start=OK files=56 bad=[]", "exec_manifest_start=MISMATCH files=56 bad=['/x']"),
                           L[1].split(" exec_manifest_start")[0] + " lane done rc=7 reason=manifest_start"])
    refused(d, "exec_start")


@pytest.mark.parametrize("how", ["wrapper_rc124", "wrapper_status_missing", "lane_status_missing", "no_lane_done"])
def test_not_terminal_refused(fx, tmp_path, how):
    d = clone(fx, tmp_path)
    if how == "wrapper_rc124":
        F.wrapper_status(d, "ro_seed_l1", 124)
    elif how == "wrapper_status_missing":
        os.remove(os.path.join(d, "tmux", "ro_seed_l1.status"))
    elif how == "lane_status_missing":
        os.remove(st(d, L1))
    else:
        edit(d, L1, lambda L: L[:-1])
    refused(d, "not_terminal")


@pytest.mark.parametrize("how", ["gpu", "tmux_cmd"])
def test_launch_mismatch_refused(fx, tmp_path, how):
    d = clone(fx, tmp_path)
    if how == "gpu":
        edit(d, L0, lambda L: [L[0].replace("gpu=70 ", "gpu=72 ")] + L[1:])
    else:
        p = os.path.join(d, "tmux", "ro_seed_l0.cmd")
        txt = open(p).read()
        open(p, "w").write(txt.replace(" 70 seedlane0 ", " 72 seedlane0 "))
    refused(d, "launch_mismatch")


@pytest.mark.parametrize("how", ["reordered", "unstamped_line"])
def test_sequence_refused_alone(fx, tmp_path, how):
    d = clone(fx, tmp_path)
    if how == "reordered":                      # lane 0 ran its first two cells in the other order (start line unchanged)
        edit(d, L0, lambda L: L[:2] + L[4:6] + L[2:4] + L[6:])
    else:
        edit(d, L0, lambda L: L[:3] + ["garbage without a timestamp"] + L[3:])
    r = refused(d, "sequence")
    assert codes(r) == {"sequence"}, r["problems"]


@pytest.mark.parametrize("how", ["exec_sha", "no_plan", "k0"])
def test_plan_problem_refused(fx, tmp_path, how):
    d = clone(fx, tmp_path)
    p = plan_of(d)
    if how == "exec_sha":
        p["exec_manifest"][1] = "0" * 64
        put_plan(d, p)
    elif how == "no_plan":
        os.remove(os.path.join(d, "SEED_LAUNCH_PLAN.json"))
    else:
        p["lanes"] = []
        put_plan(d, p)
    r = refused(d, "plan")
    if how == "exec_sha":
        assert codes(r) == {"plan"}, r["problems"]


# ------------------------------------------------------------------ the record: write once, verify, refuse changed evidence
def write(d):
    return SC.main(["write", "--seeds-dir", d])


def vcodes(d, pins=None):
    return {c for c, _ in SC.verify(SC.record_path(d), d, pins)}


def test_write_then_verify_ok_and_write_once(fx, tmp_path):
    d = clone(fx, tmp_path)
    assert write(d) == 0
    rec = json.load(open(SC.record_path(d)))
    assert rec["status"] == "COMPLETE" and rec["k"] == 2 and len(rec["evidence"]) == 9
    assert vcodes(d) == set()
    assert write(d) == 2                                                          # never overwritten


def test_not_established_record_kept_partial_artifacts_kept(fx, tmp_path):
    d = clone(fx, tmp_path)
    t = _first_tag(d)
    edit(d, L0, lambda L: [x.replace(f" {t} rc=0", f" {t} rc=1") for x in L])
    before = {p: SC.sha(p) for p in (st(d, L0), st(d, L1), os.path.join(d, "SEED_LAUNCH_PLAN.json"))}
    assert write(d) == 1
    rec = json.load(open(SC.record_path(d)))
    assert rec["status"] == "NOT_ESTABLISHED" and "nonzero_rc" in {c for c, _ in rec["problems"]}
    assert {p: SC.sha(p) for p in before} == before                               # nothing deleted or rewritten
    assert "record_status" in vcodes(d)


@pytest.mark.parametrize("what", ["lane_status_timestamp", "plan_whitespace", "wrapper_status", "wrapper_cmd"])
def test_evidence_edited_after_record_refused(fx, tmp_path, what):
    d = clone(fx, tmp_path)
    assert write(d) == 0 and vcodes(d) == set()
    if what == "lane_status_timestamp":         # content still a valid lane record: only the binding can see it
        edit(d, L1, lambda L: [L[0].replace(L[0][:19], "2026-12-04 00:00:00", 1)] + L[1:])
    elif what == "plan_whitespace":
        p = os.path.join(d, "SEED_LAUNCH_PLAN.json")
        open(p, "a").write("\n")
    elif what == "wrapper_status":
        p = os.path.join(d, "tmux", "ro_seed_l0.status")
        txt = open(p).read()
        open(p, "w").write(txt.replace("seconds=3", "seconds=4"))
    else:
        p = os.path.join(d, "tmux", "ro_seed_l0.cmd")
        open(p, "a").write("\n")
    assert "evidence_changed" in vcodes(d)


def test_forged_complete_record_refused_by_recheck(fx, tmp_path):
    d = clone(fx, tmp_path)
    edit(d, L1, lambda L: L[:-1])                                                 # lane 1 not terminal
    assert write(d) == 1
    p = SC.record_path(d)
    rec = json.load(open(p))
    rec["status"], rec["problems"] = "COMPLETE", []
    json.dump(rec, open(p, "w"))
    assert vcodes(d) == {"recheck"}


def test_record_missing_or_other_checker_refused(fx, tmp_path):
    d = clone(fx, tmp_path)
    assert vcodes(d) == {"record"}
    assert write(d) == 0
    p = SC.record_path(d)
    rec = json.load(open(p))
    rec["checker"][1] = "0" * 64
    json.dump(rec, open(p, "w"))
    assert vcodes(d) == {"checker_changed"}


def pins_for(d, path):
    """the PIN's completion section exactly as make_roscore_seed_pins.completion_section writes it (format test in test_roscore_seeds)"""
    rec_p = SC.record_path(d)
    json.dump({"completion": {"record": [rec_p, SC.sha(rec_p)], "evidence": json.load(open(rec_p))["evidence"],
                              "checker": [SC.__file__, SC.sha(SC.__file__)]}}, open(path, "w"))
    return path


def test_record_edited_after_pin_refused(fx, tmp_path):
    d = clone(fx, tmp_path)
    assert write(d) == 0
    pj = pins_for(d, str(tmp_path / "pins.json"))
    assert vcodes(d, pj) == set()
    open(SC.record_path(d), "a").write("\n")
    assert vcodes(d, pj) == {"record_pin"}


# ------------------------------------------------------------------ scoring entry: the runner's own verify line
def runner_line():
    lines = [x for x in open(RUNNER).read().splitlines() if '"$SC" verify' in x]
    assert len(lines) == 1
    return lines[0]


def run_entry(tmp_path, d, pj):
    out = tmp_path / "out"
    sh = tmp_path / "entry.sh"
    sh.write_text("set -u\nPY=" + F.PY + "\nSC=" + os.path.join(PKG, "seed_completion.py") + "\nSEEDS=" + d + "\nCOMP=" + SC.record_path(d)
                  + "\nPINSJ=" + pj + "\nOUT=" + str(out) + "\n" + runner_line() + "\nmkdir -p \"$OUT\"\necho ENTRY_PASSED\n")
    r = subprocess.run(["bash", str(sh)], capture_output=True, text=True, timeout=600)
    return r.returncode, r.stdout + r.stderr, out.exists()


def test_runner_entry_line_position():
    src = open(RUNNER).read()
    i = src.index(runner_line())
    assert src.index('[ ! -e "$OUT" ]') < i < src.index('"$R/ro_seed_check.py" static') < src.index('mkdir -p "$OUT" || exit 2')
    assert "exit 6; }" in runner_line() and "timeout 600" in runner_line() and '--pins-json "$PINSJ"' in runner_line()


@pytest.mark.parametrize("case", ["ok", "lane_status_edited", "plan_edited", "record_not_established"])
def test_runner_entry_refuses_changed_completion(fx, tmp_path, case):
    d = clone(fx, tmp_path)
    if case == "record_not_established":
        edit(d, L1, lambda L: L[:-1])
        assert write(d) == 1
    else:
        assert write(d) == 0
    pj = pins_for(d, str(tmp_path / "pins.json"))
    if case == "lane_status_edited":
        edit(d, L0, lambda L: [L[0].replace(L[0][:19], "2026-12-04 00:00:00", 1)] + L[1:])
    elif case == "plan_edited":
        open(os.path.join(d, "SEED_LAUNCH_PLAN.json"), "a").write(" ")
    rc, out, made = run_entry(tmp_path, d, pj)
    if case == "ok":
        assert rc == 0 and "ENTRY_PASSED" in out and made, out
    else:
        assert rc == 6 and "NOT ESTABLISHED" in out and "ENTRY_PASSED" not in out and not made, (rc, out)
