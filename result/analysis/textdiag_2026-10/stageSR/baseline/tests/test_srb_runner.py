"""run_srb.sh v2 on a fake tree: a COPY of the real runner with only B= and PY= rewritten. The fake interpreter records
each tool call (and its SR_SRC / PYTHONPATH), writes linked fake outputs (npz bytes + sidecar npz_sha256, anchor json
naming the npz it compared, regress PASS json), and hands srb_stage.py (a copy of the real one) to the real python.
Injection: FAIL_AT=<substring> -> that call exits 1; BIG_AT=<substring> -> large output; REGRESS_FAIL=1 -> regress writes
pass=false and exits 1; FEATURE_SWAP=<name> -> that extraction claims another feature sha256. Inconsistent-tool switches
(the stage record must catch them although the step itself exits 0): REGRESS_FALSE_RC0=1 -> pass=false with rc 0;
SIDECAR_BAD=<name> -> that sidecar names a wrong npz sha256; EXTRA_NPZ=<name> -> that extraction also leaves an
unexpected npz; ANCHOR_WRONG=1 -> the anchor json names another npz."""
import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest

SRB_DIR = os.environ.get("SRB_SRC", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REAL = os.environ.get("RUN_SRB", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "run_srb.sh"))
PILOT_FEAT = "a" * 64
FAKE_PY = r'''#!/usr/bin/env bash
script=$(basename "$2")
if [ "$script" = srb_stage.py ]; then exec "$REALPY" "$@"; fi
shift 2
echo "SR_SRC=${SR_SRC-<unset>} PYTHONPATH=${PYTHONPATH-<unset>} $script $*" >> "$CALLS"
out=""; method=""; role=""; feat=""; new=""; prev=""
for a in "$@"; do
  case "$prev" in --out) out="$a";; --method) method="$a";; --role) role="$a";; --expect_features_sha) feat="$a";; --new) new="$a";; esac
  prev="$a"
done
if [ -n "${FAIL_AT:-}" ] && [[ "$script $*" == *"$FAIL_AT"* ]]; then exit 1; fi
case "$script" in
  srb_extract.py)
    if [ -n "${BIG_AT:-}" ] && [[ "$script $*" == *"$BIG_AT"* ]]; then head -c 300000000 /dev/zero > "$out"; else printf "fake-%s-%s" "$method" "$role" > "$out"; fi
    [ -z "$feat" ] && feat="$PILOT_FEAT"
    [ "${FEATURE_SWAP:-}" = "${method}_${role}" ] && feat="bbbb"
    h=$(sha256sum "$out" | cut -d' ' -f1)
    [ "${SIDECAR_BAD:-}" = "${method}_${role}" ] && h=0000000000000000000000000000000000000000000000000000000000000000
    printf '{"method": "%s", "role": "%s", "npz_sha256": "%s", "features_sha256": "%s"}' "$method" "$role" "$h" "$feat" > "${out%.npz}.json"
    [ "${EXTRA_NPZ:-}" = "${method}_${role}" ] && printf "x" > "$(dirname "$out")/dpsh_estar.npz" ;;
  srb_anchor.py)
    h=$(sha256sum "$new" | cut -d' ' -f1); [ -n "${ANCHOR_WRONG:-}" ] && h=1111111111111111111111111111111111111111111111111111111111111111
    printf '{"inputs": {"new": {"sha256": "%s"}}}' "$h" > "$out" ;;
  srb_regress.py)
    if [ -n "${REGRESS_FAIL:-}" ]; then printf '{"pass": false}' > "$out"; exit 1; fi
    if [ -n "${REGRESS_FALSE_RC0:-}" ]; then printf '{"pass": false}' > "$out"; exit 0; fi
    printf '{"pass": true}' > "$out" ;;
  srb_score.py) printf '{}' > "$out" ;;
esac
exit 0
'''


def make_tree(tmp_path):
    B = tmp_path / "stageSR" / "baseline"
    (B / "manifest").mkdir(parents=True)
    (B / "manifest" / "SRB_MANIFEST_s42_v2.json").write_text("{}")
    shutil.copy2(os.path.join(SRB_DIR, "srb_stage.py"), B / "srb_stage.py")
    pinned = B / "pinned.txt"
    pinned.write_text("x")
    (B / "PINS_SRB_s42_v2.txt").write_text(f"{hashlib.sha256(b'x').hexdigest()}  {pinned}\n")
    py = tmp_path / "fakepy"
    py.write_text(FAKE_PY)
    py.chmod(0o755)
    src = open(REAL).read()
    real_b = "B=/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR/baseline\n"
    real_py = "PY=/home/yschoi/.conda/envs/dna_hashing/bin/python\n"
    assert src.count(real_b) == 1 and src.count(real_py) == 1
    runner = tmp_path / "run_srb_copy.sh"
    runner.write_text(src.replace(real_b, f"B={B}\n").replace(real_py, f"PY={py}\n"))
    return B, runner


def run(runner, stage, tmp_path, **env):
    e = {**os.environ, "CALLS": str(tmp_path / "calls.txt"), "REALPY": sys.executable, "PILOT_FEAT": PILOT_FEAT,
         "SR_SRC": "/tmp/evil_sr", "PYTHONPATH": "/tmp/evil_pp", **env}
    return subprocess.run(["bash", str(runner), stage], capture_output=True, text=True, env=e, timeout=300)


def calls(tmp_path):
    p = tmp_path / "calls.txt"
    return p.read_text().splitlines() if p.exists() else []


def full(B, runner, tmp_path, upto="score", **env):
    for st in ("anchor", "regress", "extract14", "score"):
        r = run(runner, st, tmp_path, **env)
        assert r.returncode == 0, (st, r.stdout, r.stderr)
        if st == upto:
            return


def test_copy_differs_from_the_real_runner_only_in_two_lines(tmp_path):
    B, runner = make_tree(tmp_path)
    a, b = open(REAL).read().splitlines(), runner.read_text().splitlines()
    assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 2


def test_runner_roster_equals_the_stage_roster():
    sys.path.insert(0, SRB_DIR)
    import srb_stage
    line = [x for x in open(REAL).read().splitlines() if x.startswith("ROSTER14=")][0]
    assert line.split("=", 1)[1].strip('"').split() == srb_stage.ROSTER14


def test_usage_and_broken_pins(tmp_path):
    B, runner = make_tree(tmp_path)
    assert run(runner, "bogus", tmp_path).returncode == 2
    (B / "pinned.txt").write_text("tampered")
    r = run(runner, "anchor", tmp_path)
    assert r.returncode == 3 and not (B / "out_s42").exists() and calls(tmp_path) == []


def test_normal_path_links_every_stage(tmp_path):
    B, runner = make_tree(tmp_path)
    full(B, runner, tmp_path)
    c = calls(tmp_path)
    ex = [x for x in c if "srb_extract.py" in x]
    pilot = [x for x in ex if "--method oh --role final" in x]
    rest = [x for x in ex if "--method oh --role final" not in x]
    assert len(ex) == 15 and len(pilot) == 1 and len(rest) == 14
    assert "--expect_features_sha" not in pilot[0]
    assert all(f"--expect_features_sha {PILOT_FEAT}" in x for x in rest)
    score = [x for x in c if "srb_score.py" in x]
    assert len(score) == 1 and score[0].count("--baseline") == 15
    assert all("SR_SRC=<unset> PYTHONPATH=<unset>" in x for x in c)
    for st in ("anchor", "regress", "extract14"):
        assert (B / "out_s42" / st / "COMPLETE.json").exists()


def test_failed_anchor_residual_blocks_all_later_tool_calls(tmp_path):
    B, runner = make_tree(tmp_path)
    r = run(runner, "anchor", tmp_path, FAIL_AT="srb_anchor.py")
    assert r.returncode == 10 and (B / "out_s42/anchor/oh_final.npz").exists()
    assert not (B / "out_s42/anchor/COMPLETE.json").exists()
    assert run(runner, "regress", tmp_path).returncode == 0
    n = len(calls(tmp_path))
    for st in ("extract14", "score"):
        assert run(runner, st, tmp_path).returncode == 13
        assert not (B / "out_s42" / st).exists()
    assert len(calls(tmp_path)) == n


@pytest.mark.parametrize("case", ["regress_missing", "regress_fail"])
def test_regress_missing_or_failed_blocks_extract14(tmp_path, case):
    B, runner = make_tree(tmp_path)
    assert run(runner, "anchor", tmp_path).returncode == 0
    if case == "regress_fail":
        assert run(runner, "regress", tmp_path, REGRESS_FAIL="1").returncode == 10
        assert not (B / "out_s42/regress/COMPLETE.json").exists()
    n = len(calls(tmp_path))
    assert run(runner, "extract14", tmp_path).returncode == 13
    assert len(calls(tmp_path)) == n and not (B / "out_s42/extract14").exists()


@pytest.mark.parametrize("which", ["extract14/cimon_final.npz", "anchor/oh_final.npz", "regress/regress_current_s42.json",
                                   "extract14/cimon_final.json"])
def test_one_replaced_file_blocks_score(tmp_path, which):
    B, runner = make_tree(tmp_path)
    full(B, runner, tmp_path, upto="extract14")
    p = B / "out_s42" / which
    p.write_bytes(p.read_bytes() + b"x")
    n = len(calls(tmp_path))
    assert run(runner, "score", tmp_path).returncode == 13
    assert len(calls(tmp_path)) == n and not (B / "out_s42/score").exists()


@pytest.mark.parametrize("case", ["extra_npz", "record_roster", "record_stage"])
def test_wrong_roster_or_record_blocks_score(tmp_path, case):
    B, runner = make_tree(tmp_path)
    full(B, runner, tmp_path, upto="extract14")
    d = B / "out_s42/extract14"
    if case == "extra_npz":
        (d / "dpsh_estar.npz").write_bytes(b"x")
    else:
        rec = json.loads((d / "COMPLETE.json").read_text())
        if case == "record_roster":
            rec["roster"] = rec["roster"][:-1]
        else:
            rec["stage"] = "anchor"
        (d / "COMPLETE.json").write_text(json.dumps(rec))
    n = len(calls(tmp_path))
    assert run(runner, "score", tmp_path).returncode == 13 and len(calls(tmp_path)) == n


def test_stale_record_after_pin_change_blocks_score(tmp_path):
    B, runner = make_tree(tmp_path)
    full(B, runner, tmp_path, upto="extract14")
    other = B / "pinned2.txt"
    other.write_text("y")
    with open(B / "PINS_SRB_s42_v2.txt", "a") as f:                  # still a valid pin file, but a different one
        f.write(f"{hashlib.sha256(b'y').hexdigest()}  {other}\n")
    n = len(calls(tmp_path))
    r = run(runner, "score", tmp_path)
    assert r.returncode == 13 and len(calls(tmp_path)) == n and "stale" in r.stderr


def test_feature_identity_mismatch_refuses_the_extract14_record(tmp_path):
    B, runner = make_tree(tmp_path)
    full(B, runner, tmp_path, upto="regress")
    r = run(runner, "extract14", tmp_path, FEATURE_SWAP="cimon_final")
    assert r.returncode == 14 and not (B / "out_s42/extract14/COMPLETE.json").exists()
    assert run(runner, "score", tmp_path).returncode == 13


def test_stop_at_first_failure_and_output_cap(tmp_path):
    B, runner = make_tree(tmp_path)
    full(B, runner, tmp_path, upto="regress")
    n = len(calls(tmp_path))
    assert run(runner, "extract14", tmp_path, FAIL_AT="--method mls3rduh").returncode == 10
    assert len(calls(tmp_path)) - n == 5 and not (B / "out_s42/extract14/COMPLETE.json").exists()
    B2, runner2 = make_tree(tmp_path / "t2")
    r = run(runner2, "anchor", tmp_path / "t2", BIG_AT="--method oh --role final", CALLS=str(tmp_path / "t2" / "calls.txt"))
    assert r.returncode == 11 and not (B2 / "out_s42/anchor/COMPLETE.json").exists()


def test_existing_stage_dir_refused(tmp_path):
    B, runner = make_tree(tmp_path)
    (B / "out_s42" / "regress").mkdir(parents=True)
    assert run(runner, "regress", tmp_path).returncode == 4 and calls(tmp_path) == []


@pytest.mark.parametrize("case", ["outputs_missing", "outputs_empty", "one_key_deleted"])
@pytest.mark.parametrize("stage", ["anchor", "regress", "extract14"])
def test_record_outputs_must_be_the_exact_required_set(tmp_path, case, stage):
    B, runner = make_tree(tmp_path)
    full(B, runner, tmp_path, upto="extract14")
    p = B / "out_s42" / stage / "COMPLETE.json"
    rec = json.loads(p.read_text())
    if case == "outputs_missing":
        del rec["outputs"]
    elif case == "outputs_empty":
        rec["outputs"] = {}
    else:
        rec["outputs"].pop(sorted(rec["outputs"])[0])
    p.write_text(json.dumps(rec))
    n = len(calls(tmp_path))
    assert run(runner, "score", tmp_path).returncode == 13 and len(calls(tmp_path)) == n


# ----------------------------------------------------------------------------------------------- inconsistent tools (record must refuse)
def test_regress_json_fail_with_rc0_is_not_recorded(tmp_path):
    B, runner = make_tree(tmp_path)
    assert run(runner, "anchor", tmp_path).returncode == 0
    r = run(runner, "regress", tmp_path, REGRESS_FALSE_RC0="1")
    assert r.returncode == 14 and not (B / "out_s42/regress/COMPLETE.json").exists()
    n = len(calls(tmp_path))
    assert run(runner, "extract14", tmp_path).returncode == 13 and len(calls(tmp_path)) == n


def test_regress_record_tampered_to_fail_blocks_later_stages(tmp_path):
    B, runner = make_tree(tmp_path)
    full(B, runner, tmp_path, upto="extract14")
    p = B / "out_s42/regress/COMPLETE.json"
    rec = json.loads(p.read_text())
    rec["pass"] = False
    p.write_text(json.dumps(rec))
    n = len(calls(tmp_path))
    assert run(runner, "score", tmp_path).returncode == 13 and len(calls(tmp_path)) == n


@pytest.mark.parametrize("stage,name", [("anchor", "oh_final"), ("extract14", "cimon_final")])
def test_sidecar_naming_another_npz_is_not_recorded(tmp_path, stage, name):
    B, runner = make_tree(tmp_path)
    if stage == "extract14":
        full(B, runner, tmp_path, upto="regress")
    r = run(runner, stage, tmp_path, SIDECAR_BAD=name)
    assert r.returncode == 14 and not (B / "out_s42" / stage / "COMPLETE.json").exists()


def test_unexpected_extra_npz_is_not_recorded(tmp_path):
    B, runner = make_tree(tmp_path)
    full(B, runner, tmp_path, upto="regress")
    r = run(runner, "extract14", tmp_path, EXTRA_NPZ="cimon_final")
    assert r.returncode == 14 and not (B / "out_s42/extract14/COMPLETE.json").exists()


def test_anchor_json_naming_another_npz_is_not_recorded(tmp_path):
    B, runner = make_tree(tmp_path)
    r = run(runner, "anchor", tmp_path, ANCHOR_WRONG="1")
    assert r.returncode == 14 and not (B / "out_s42/anchor/COMPLETE.json").exists()
