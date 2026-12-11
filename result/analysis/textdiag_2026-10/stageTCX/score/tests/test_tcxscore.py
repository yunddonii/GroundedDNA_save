"""TCX scoring tool tests (2026-11-28). Real TCRTSR outputs are only READ (regression of the table); everything else is synthetic in tmp_path.
Run: python -m pytest -q stageTCX/score/tests/test_tcxscore.py"""
import copy
import json
import os
import subprocess
import sys

import numpy as np
import pytest

H = os.environ.get("TCXSCORE_DIR", "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTCX/score")
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
sys.path.insert(0, H)
import tcx_table as TB  # noqa: E402
import tcx_verdict as V  # noqa: E402
import tcxsr_check as CK  # noqa: E402


# ---------- table: regression on the real TCRTSR e044 outputs ----------
def test_table_reproduces_the_tcrtsr_e044_rows(tmp_path):
    out = tmp_path / "t.md"
    assert TB.main(["--dataset", "coco", "--epoch", "44", "--score_dir", f"{TD}/stageSR/tcrtsr/out/score/e044",
                    "--verify_dir", f"{TD}/stageSR/tcrtsr/out/verify/e044", "--out", str(out)]) == 0
    a = json.load(open(tmp_path / "t.json"))["rows"]
    b = json.load(open(f"{TD}/stageSR/tcrtsr/out/TCRTSR_TABLE_e044.json"))["rows"]
    assert a == b


def test_table_axes_are_dataset_aware():
    assert TB.A_AXES["nus"] == ("object", "scene") and TB.OWN["nus"] == (("slot1", "object"), ("slot4", "scene"))
    assert TB.OWN["coco"] == (("slot1", "O"), ("slot3", "A"), ("slot4", "L"))


# ---------- checker: dataset-aware verify ----------
def _entry(ds="nus", nq=1050, ng=9450, ref="new_run"):
    return {"name": f"TC_{ds}_s42_e009", "epoch": 9, "dataset": ds, "epoch_dir": f"/r/261128+nuswide_setting1_td1_x+bs+64/epoch_ckpt/e009",
            "checkpoint_sha256": "a" * 64, "n_query": nq, "n_gallery": ng, "reference": {"kind": ref}}


def _side(**over):
    s = {"wrapper": {"mode": "BIOG"}, "device": "cpu", "result_dir": "/x/261128+nuswide_setting1_td1_x+bs+64/epoch_ckpt/e009",
         "checkpoint_sha256": "a" * 64, "epoch": 9, "n_query": 1050, "n_gallery": 9450, "dataset": "NUSWIDE", "legacy_mAP_at_R": 0.7,
         "imported_sources": {"/p": "h"}}
    s.update(over)
    return s


def test_verify_passes_on_matching_nus_records():
    r = CK.verify(_entry(), _side(), {"compat": {"legacy_mAP_at_R": 0.7}}, {"/p": "h"})
    assert r["pass"], r["gate"]


@pytest.mark.parametrize("over", [{"n_query": 1000}, {"n_gallery": 9000}, {"dataset": "MSCOCO"}, {"device": "cuda"},
                                  {"wrapper": {"mode": "BIO"}}, {"epoch": 59}, {"checkpoint_sha256": "b" * 64}])
def test_verify_refuses_a_mismatch(over):
    r = CK.verify(_entry(), _side(**over), {"compat": {"legacy_mAP_at_R": 0.7}}, {"/p": "h"})
    assert not r["pass"]


def test_verify_refuses_compat_drift_and_unpinned_imports():
    assert not CK.verify(_entry(), _side(), {"compat": {"legacy_mAP_at_R": 0.7 + 1e-8}}, {"/p": "h"})["pass"]
    assert not CK.verify(_entry(), _side(), {"compat": {"legacy_mAP_at_R": 0.7}}, {"/p": "other"})["pass"]


def test_ctrl_arrays_must_equal_attempt2():
    e = _entry(ref="attempt2_code_gate")
    e["reference"] = {"kind": "attempt2_code_gate", "legacy_mAP_at_R": 0.7}
    a = {"q_dna": np.zeros((2, 15), np.int8)}
    assert CK.verify(e, _side(), {"compat": {"legacy_mAP_at_R": 0.7}}, {"/p": "h"}, a, copy.deepcopy(a))["pass"]
    b = {"q_dna": np.ones((2, 15), np.int8)}
    assert not CK.verify(e, _side(), {"compat": {"legacy_mAP_at_R": 0.7}}, {"/p": "h"}, a, b)["pass"]


# ---------- verdict on synthetic tables ----------
def _row(e1, u1, pr, mark="○"):
    return {"E1": {"diff": e1}, "U1": {"diff": u1}, "precision": {"diff": pr}, "counts": {}}, {"mark": mark}


def _write(tmp_path, spec, coll=None, maps=None, ver_fail=()):
    """spec[ds][ep] = {axis: (e1_list, u1_list, pr_list, marks)}"""
    tdir, ddir = tmp_path / "t", tmp_path / "d"
    tdir.mkdir(exist_ok=True)
    ddir.mkdir(exist_ok=True)
    for ds in V.DATASETS:
        for ep in (V.PRIMARY[ds], 59):
            rows = {"P": {}, "B": {}}
            for k in V.OWN[ds]:
                e1, u1, pr, marks = spec.get(ds, {}).get(ep, {}).get(k, ([.01] * 3, [-.01] * 3, [.01] * 3, ["○"] * 3))
                rows["P"][k] = [{"E1": {"diff": e1[i]}, "U1": {"diff": u1[i]}, "precision": {"diff": pr[i]}, "counts": {}} for i in range(3)]
                rows["B"][k] = [{"mark": marks[i]} for i in range(3)]
            ver = {}
            for arm in ("TC", "BASE"):
                for s in V.SEEDS:
                    val = (maps or {}).get((ds, ep, arm), 0.60)
                    ver[f"{arm}_{ds}_s{s}_e{ep:03d}"] = {"pass": (ds, ep, arm, s) not in ver_fail, "values": {"legacy_in_extraction": val}}
            json.dump({"rows": rows, "verify": ver}, open(tdir / f"TCX_TABLE_{ds}_e{ep:03d}.json", "w"))
            for arm in ("TC", "BASE"):
                for s in V.SEEDS:
                    c, n = (coll or {}).get((ds, ep, arm), (100 if arm == "BASE" else 90, 1000))
                    json.dump({"BIOG": {"unrelated_colliding_pairs": c, "unrelated_pairs": n}},
                              open(ddir / f"collision_{ds}_e{ep:03d}_{arm}_s{s}.json", "w"))
    return str(tdir), str(ddir)


def _run(tmp_path, *a, **k):
    tdir, ddir = _write(tmp_path, *a, **k)
    out = tmp_path / "v.json"
    assert V.main(["--tables", tdir, "--da", ddir, "--out", str(out)]) == 0
    return json.load(open(out))


def test_verdict_pass_both(tmp_path):
    r = _run(tmp_path, {})
    assert r["judged"]["P"]["_verdict"]["na_pass"] and r["judged"]["L"]["_verdict"]["na_pass"]
    assert r["judged"]["P"]["_verdict"]["label"] == "공유 개선 조건 충족(사전 등록 screen 기준)"


def test_verdict_selectivity_only(tmp_path):
    flat = ([.01, -.01, .01], [-.01] * 3, [.01] * 3, ["○"] * 3)
    spec = {"coco": {44: {k: flat for k in V.OWN["coco"]}}}
    r = _run(tmp_path, spec)
    v = r["judged"]["P"]["_verdict"]
    assert not v["na_pass"] and v["ga_pass"] and v["label"] == "선택성 조건 충족, 공유 개선 조건 미충족"
    assert r["combination"]["na"].startswith("긴 길이에서만")


def test_verdict_na_on_a_judged_axis_is_not_established(tmp_path):
    spec = {"nus": {9: {"slot4/scene": ([.01] * 3, [None, -.01, -.01], [.01] * 3, ["○"] * 3)}}}
    r = _run(tmp_path, spec)
    assert r["judged"]["P"]["nus"]["items"]["C1"] == V.NE and not r["judged"]["P"]["_verdict"]["na_pass"]


def test_verdict_u1_up3_and_ap_down3_fail(tmp_path):
    spec = {"coco": {44: {"slot3/A": ([.01] * 3, [.01] * 3, [.01] * 3, ["○"] * 3), "slot4/L": ([.01] * 3, [-.01] * 3, [.01] * 3, ["▼"] * 3)}}}
    r = _run(tmp_path, spec)
    it = r["judged"]["P"]["coco"]["items"]
    assert it["C1"] is False and it["C2"] is False


def test_verdict_map_guard_and_failed_verify(tmp_path):
    r = _run(tmp_path, {}, maps={("nus", 9, "TC"): 0.59, ("nus", 9, "BASE"): 0.60})
    assert r["judged"]["P"]["nus"]["items"]["C3"] is False
    (tmp_path / "b").mkdir()
    r = _run(tmp_path / "b", {}, ver_fail={("coco", 59, "TC", 43)})
    assert r["judged"]["L"]["coco"]["items"]["C3"] == V.NE


@pytest.mark.parametrize("tc,base,want", [((90, 1000), (100, 1000), True), ((101, 1000), (100, 1000), False), ((0, 1000), (0, 1000), True),
                                          ((1, 1000), (0, 1000), False), ((90, 0), (100, 1000), V.NE)])
def test_verdict_collision_rule(tmp_path, tc, base, want):
    coll = {("coco", 44, "TC"): tc, ("coco", 44, "BASE"): base}
    r = _run(tmp_path, {}, coll=coll)
    assert r["judged"]["P"]["coco"]["items"]["C4"] == want


def test_verdict_flickr_is_never_judged(tmp_path):
    bad = ([-.01] * 3, [.01] * 3, [-.01] * 3, ["▼"] * 3)
    r = _run(tmp_path, {"flickr": {9: {k: bad for k in V.OWN["flickr"]}}})
    assert r["judged"]["P"]["_verdict"]["na_pass"] and not r["reported_flickr"]["P"]["na_pass"]


# ---------- runner: environment and placeholder ----------
def test_runner_environment_and_model_calls():
    txt = open(os.path.join(H, "run_tcxscore.sh")).read()
    exp = [l for l in txt.splitlines() if l.startswith("export ")]
    assert len(exp) == 1 and all(x in exp[0] for x in ("CUDA_VISIBLE_DEVICES= ", "GDNA_NUM_SEMANTIC_PARTS=5", "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1"))
    lines = txt.splitlines()
    for script in ("postbio_score.py --mode BIOG", "collision_decomp.py", "u2_usage.py"):
        idx = [i for i, l in enumerate(lines) if script in l and not l.lstrip().startswith("#")]
        assert len(idx) == 1, (script, idx)
        ctx = " ".join(lines[max(0, idx[0] - 1): idx[0] + 1])
        assert "timeout --kill-after=60" in ctx and "-u PYTHONPATH -u POSTBIO_DUMP" in ctx, (script, ctx)


def test_runner_refuses_an_unfilled_manifest_sha(tmp_path):
    txt = open(os.path.join(H, "run_tcxscore.sh")).read()
    if "@MAN_SHA@" not in txt:
        pytest.skip("manifest sha already filled")
    r = subprocess.run(["bash", os.path.join(H, "run_tcxscore.sh")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "placeholder" in r.stdout and not os.path.exists(os.path.join(H, "out"))


def test_verdict_b2_e1_down3_on_one_axis_fails_while_b1_holds(tmp_path):
    spec = {"coco": {44: {"slot4/L": ([-.01] * 3, [-.01] * 3, [.01] * 3, ["○"] * 3)}}}
    r = _run(tmp_path, spec)
    it = r["judged"]["P"]["coco"]["items"]
    assert it["B1"] is True and it["B2"] is False and not r["judged"]["P"]["coco"]["na_pass"] and r["judged"]["P"]["coco"]["ga_pass"]


def test_verdict_b2_na_e1_is_not_established(tmp_path):
    spec = {"nus": {9: {"slot1/object": ([.01, None, .01], [-.01] * 3, [.01] * 3, ["○"] * 3)}}}
    r = _run(tmp_path, spec)
    assert r["judged"]["P"]["nus"]["items"]["B2"] == V.NE


# ---------- (S1) the usage scorer reads the pinned endpoint args; changed args are refused ----------
def test_usage_call_uses_the_pinned_endpoint_dir():
    txt = open(os.path.join(H, "run_tcxscore.sh")).read()
    lines = txt.splitlines()
    i = [k for k, l in enumerate(lines) if "u2_usage.py" in l and not l.lstrip().startswith("#")][0]
    assert '--run "$epd" --ckpt "model_state_dict.pth"' in lines[i + 1]


def _entry_files(tmp_path):
    import hashlib
    d = tmp_path / "run" / "epoch_ckpt" / "e009"
    d.mkdir(parents=True)
    (d / "model_state_dict.pth").write_bytes(b"w")
    h = hashlib.sha256(b"w").hexdigest()
    (d / "model_state_dict.pth.runtime.json").write_text(json.dumps({"checkpoint_sha256": h, "checkpoint_epoch_zero_based": 9}))
    (d / "args.txt").write_text("a-----1\n")
    (tmp_path / "run" / "config.pt").write_bytes(b"c")
    e = {"name": "TC_nus_s42_e009", "epoch": 9, "checkpoint": str(d / "model_state_dict.pth"), "checkpoint_sha256": h,
         "runtime": str(d / "model_state_dict.pth.runtime.json"), "args": str(d / "args.txt"), "config": str(tmp_path / "run" / "config.pt"),
         "reference": {"kind": "new_run"}, "out_npz": str(tmp_path / "out.npz")}
    for k in ("runtime", "args", "config"):
        e[f"{k}_sha256"] = CK.sha(e[k])
    return e


def test_entry_check_passes_then_refuses_changed_endpoint_args(tmp_path):
    e = _entry_files(tmp_path)
    assert CK.entry_check(e) == []
    open(e["args"], "a").write("b-----2\n")
    assert "args changed" in CK.entry_check(e)


# ---------- (S2) the two output caps ----------
def _files(tmp_path, name, sizes):
    d = tmp_path / name
    d.mkdir()
    for i, n in enumerate(sizes):
        (d / f"f{i}").write_bytes(b"x" * n)
    return str(d)


@pytest.mark.parametrize("sizes,cap,rc", [([10, 20], 100, 0), ([50, 50], 100, 0), ([50, 51], 100, 1)])
def test_cap_normal_boundary_over(tmp_path, sizes, cap, rc):
    import tcx_output_cap as OC
    d = _files(tmp_path, "a", sizes)
    out = tmp_path / "c.json"
    assert OC.main(["--cap", str(cap), "--out", str(out), "--dir", d]) == rc
    j = json.load(open(out))
    assert j["total_bytes"] == sum(sizes) and j["pass"] is (rc == 0) and len(os.listdir(d)) == len(sizes)


def test_cap_missing_dir_or_file_fails(tmp_path):
    import tcx_output_cap as OC
    d = _files(tmp_path, "a", [1])
    assert OC.main(["--cap", "100", "--out", str(tmp_path / "c1.json"), "--dir", d, "--dir", str(tmp_path / "nope")]) == 1
    assert OC.main(["--cap", "100", "--out", str(tmp_path / "c2.json"), "--dir", d, "--file", str(tmp_path / "nofile")]) == 1


def test_runner_checks_both_preregistered_caps():
    txt = open(os.path.join(H, "run_tcxscore.sh")).read()
    sr = [l for l in txt.splitlines() if "tcx_output_cap.py" in l and "--cap 2147483648" in l]
    da = [l for l in txt.splitlines() if "tcx_output_cap.py" in l and "--cap 209715200" in l]
    assert len(sr) == 1 and all(x in sr[0] for x in ('--dir "$OUT/codes"', '--dir "$OUT/verify"', '--dir "$OUT/score"'))
    assert len(da) == 1 and '--dir "$OUT/da"' in da[0]
