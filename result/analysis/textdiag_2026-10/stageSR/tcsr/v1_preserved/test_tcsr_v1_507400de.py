"""Synthetic tests for tcsr_check.py and tcsr_table.py (no real checkpoint, cache, code file or score is read)."""
import hashlib
import json
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import tcsr_check as C  # noqa: E402
import tcsr_table as TB  # noqa: E402

RUN = "261028+mscoco_setting1_td1_coco_X_s42+bs+64"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def make_entry(tmp, kind="none", epoch=44):
    run = tmp / RUN
    run.mkdir(parents=True, exist_ok=True)
    ck = run / "model_state_dict.pth"
    ck.write_bytes(b"weights")
    rt = run / "model_state_dict.pth.runtime.json"
    rt.write_text(json.dumps({"checkpoint_sha256": sha(ck), "checkpoint_epoch_zero_based": epoch}))
    a = run / "args.txt"; a.write_text("x---1\n")
    cf = run / "config.pt"; cf.write_bytes(b"cfg")
    e = {"name": "TC_s42", "run_dir": str(run), "epoch_dir": str(run), "checkpoint": str(ck), "checkpoint_sha256": sha(ck),
         "runtime": str(rt), "runtime_sha256": sha(rt), "args": str(a), "args_sha256": sha(a), "config": str(cf),
         "config_sha256": sha(cf), "out_npz": str(tmp / "out" / "TC.npz"), "reference": {"kind": kind}}
    if kind == "attempt2_code_gate":
        code = tmp / "ref.npz"; np.savez(code, q_dna=np.zeros((2, 15), np.int8))
        side = tmp / "ref.json"; side.write_text(json.dumps({"legacy_mAP_at_R": 0.5}))
        e["reference"] = {"kind": kind, "code": str(code), "code_sha256": sha(code), "sidecar": str(side),
                          "sidecar_sha256": sha(side), "legacy_mAP_at_R": 0.5}
    if kind == "historical_BIOG_report_only":
        rec = tmp / "rec.json"; rec.write_text(json.dumps({"eval_mAP_at_R": 0.59}))
        e["reference"] = {"kind": kind, "record": str(rec), "record_sha256": sha(rec), "eval_mAP_at_R": 0.59, "note": "n"}
    return e


# ------------------------------------------------------------------------------------------------ entry
@pytest.mark.parametrize("kind", ["none", "attempt2_code_gate", "historical_BIOG_report_only"])
def test_entry_ok(tmp_path, kind):
    assert C.entry_check(make_entry(tmp_path, kind)) == []


def test_entry_checkpoint_changed(tmp_path):
    e = make_entry(tmp_path)
    open(e["checkpoint"], "wb").write(b"other")
    assert any("checkpoint bytes" in b for b in C.entry_check(e))


def test_entry_runtime_record_mismatch(tmp_path):
    e = make_entry(tmp_path)
    e["checkpoint_sha256"] = "0" * 64
    bad = C.entry_check(e)
    assert any("runtime record differs" in b for b in bad)


def test_entry_epoch_not_44(tmp_path):
    e = make_entry(tmp_path, epoch=39)
    assert any("epoch" in b for b in C.entry_check(e))


@pytest.mark.parametrize("k", ["args", "config", "runtime"])
def test_entry_file_changed(tmp_path, k):
    e = make_entry(tmp_path)
    with open(e[k], "ab") as f:
        f.write(b" ")
    assert C.entry_check(e)


@pytest.mark.parametrize("kind,field", [("attempt2_code_gate", "sidecar"), ("historical_BIOG_report_only", "record")])
def test_entry_reference_changed(tmp_path, kind, field):
    e = make_entry(tmp_path, kind)
    with open(e["reference"][field], "a") as f:
        f.write(" ")
    assert any("changed" in b for b in C.entry_check(e))


def test_entry_unknown_reference_kind(tmp_path):
    e = make_entry(tmp_path)
    e["reference"] = {"kind": "other"}
    assert any("unknown reference kind" in b for b in C.entry_check(e))


def test_entry_output_exists(tmp_path):
    e = make_entry(tmp_path)
    os.makedirs(os.path.dirname(e["out_npz"]))
    open(e["out_npz"], "w").write("x")
    assert any("output npz exists" in b for b in C.entry_check(e))


def test_manifest_sha_required(tmp_path):
    p = tmp_path / "m.json"; p.write_text(json.dumps({"schema": "tcsr_manifest/1", "entries": [1]}))
    assert C.load_manifest(str(p), sha(p))["entries"] == [1]
    with pytest.raises(C.TCSRError):
        C.load_manifest(str(p), "0" * 64)


def test_run_rel_ignores_moved_prefix():
    a = "/home/yschoi/gdna_textdiag/result/261031+mscoco_setting1_td1_coco_A_s42+bs/epoch_ckpt/e044"
    b = "/home/yschoi/GroundedDNA/result/261031+mscoco_setting1_td1_coco_A_s42+bs/epoch_ckpt/e044"
    assert C.run_rel(a) == C.run_rel(b) and C.run_rel("/x/y") is None


# ------------------------------------------------------------------------------------------------ verify
def good_side(e, leg=0.6):
    return {"wrapper": {"mode": "BIOG"}, "device": "cpu", "result_dir": e["epoch_dir"].replace("/tmp", "/moved"),
            "checkpoint_sha256": e["checkpoint_sha256"], "epoch": 44, "n_query": 1000, "n_gallery": 9000,
            "legacy_mAP_at_R": leg, "imported_sources": {"/src/a.py": "h1"}}


PIN = {"/src/a.py": "h1"}


def test_verify_tc_pass_two_way(tmp_path):
    e = make_entry(tmp_path)
    r = C.verify(e, good_side(e), {"compat": {"legacy_mAP_at_R": 0.6}}, PIN)
    assert r["pass"] and r["report"]["historical"].startswith("NA")


def test_verify_base_report_only_difference_does_not_gate(tmp_path):
    e = make_entry(tmp_path, "historical_BIOG_report_only")
    r = C.verify(e, good_side(e, 0.61), {"compat": {"legacy_mAP_at_R": 0.61}}, PIN)
    assert r["pass"] and r["report"]["historical_BIOG"]["equal_within_tol"] is False
    assert math.isclose(r["report"]["historical_BIOG"]["diff"], 0.02)


@pytest.mark.parametrize("mut", [
    lambda s: s["wrapper"].update(mode="RAW"), lambda s: s.update(device="cuda"),
    lambda s: s.update(result_dir="/x/261028+mscoco_setting1_td1_coco_OTHER_s42+bs"), lambda s: s.update(checkpoint_sha256="z"),
    lambda s: s.update(epoch=39), lambda s: s.update(n_query=999), lambda s: s.update(n_gallery=8999),
    lambda s: s.update(imported_sources={"/src/a.py": "other"}), lambda s: s.update(imported_sources={}),
    lambda s: s.update(imported_sources={"/src/a.py": "h1", "/src/b.py": "h2"})])
def test_verify_gate_items_fail(tmp_path, mut):
    e = make_entry(tmp_path)
    s = good_side(e)
    mut(s)
    assert not C.verify(e, s, {"compat": {"legacy_mAP_at_R": 0.6}}, PIN)["pass"]


def test_verify_legacy_vs_compat_fail(tmp_path):
    e = make_entry(tmp_path)
    assert not C.verify(e, good_side(e), {"compat": {"legacy_mAP_at_R": 0.6 + 1e-6}}, PIN)["pass"]
    assert not C.verify(e, good_side(e), {"compat": {}}, PIN)["pass"]


def test_verify_ctrl_gate(tmp_path):
    e = make_entry(tmp_path, "attempt2_code_gate")
    ref = {"q_dna": np.zeros((2, 15), np.int8), "q_rows": np.arange(2)}
    r = C.verify(e, good_side(e, 0.5), {"compat": {"legacy_mAP_at_R": 0.5}}, PIN, dict(ref), dict(ref))
    assert r["pass"]
    diff = {"q_dna": np.ones((2, 15), np.int8), "q_rows": np.arange(2)}
    assert not C.verify(e, good_side(e, 0.5), {"compat": {"legacy_mAP_at_R": 0.5}}, PIN, diff, dict(ref))["pass"]
    assert not C.verify(e, good_side(e, 0.5), {"compat": {"legacy_mAP_at_R": 0.5}}, PIN, {"q_dna": ref["q_dna"]}, dict(ref))["pass"]
    assert not C.verify(e, good_side(e, 0.5), {"compat": {"legacy_mAP_at_R": 0.5}}, PIN, None, None)["pass"]
    r2 = C.verify(e, good_side(e, 0.51), {"compat": {"legacy_mAP_at_R": 0.51}}, PIN, dict(ref), dict(ref))
    assert not r2["pass"] and r2["gate"]["ctrl_legacy_equal_attempt2"] is False


def test_arrays_equal_dtype_shape():
    a = {"x": np.zeros(3, np.int8)}
    assert not C.arrays_equal(a, {"x": np.zeros(3, np.int16)})[0]
    assert not C.arrays_equal(a, {"x": np.zeros(4, np.int8)})[0]
    assert C.arrays_equal(a, {"x": np.zeros(3, np.int8)})[0]


def test_cli_refusal_rc1(tmp_path, capsys):
    assert C.main(["entry", str(tmp_path / "missing.json"), "0" * 64, "0"]) == 1
    assert "refused" in capsys.readouterr().err
    assert C.main(["bogus"]) == 1


# ------------------------------------------------------------------------------------------------ table
def score_json(seed, tc_shift, lo, hi, same_pop=True):
    def model(shift):
        A = {ax: {"ap": 0.4 + shift} for ax in TB.A_AXES}
        B = {f"{sl}/{ax}": {"ap": 0.3 + shift} for sl, ax in TB.OWN}
        P = {f"{sl}/{ax}": {"recall": 0.1 + shift, "recall_support": 100, "precision": 0.5, "precision_support": 40,
                            "base_rate": 0.1, "base_support": 1000, "lift": 5.0} for sl, ax in TB.OWN}
        return {"A": A, "B": B, "pairs": P}
    boot = {f"A/{ax}/ap": {"n": 1000, "diff": tc_shift, "lo": lo, "hi": hi} for ax in TB.A_AXES}
    boot.update({f"B/{sl}/{ax}/ap": {"n": 1000, "diff": tc_shift, "lo": lo, "hi": hi} for sl, ax in TB.OWN})
    return {"population_check": {"same_rows_same_order": same_pop},
            "models": {f"TC_s{seed}": model(tc_shift), f"BASE_s{seed}": model(0.0)},
            f"bootstrap_vs_BASE_s{seed}": {f"TC_s{seed}": boot}}


def write_scores(d, specs):
    d.mkdir(parents=True, exist_ok=True)
    for seed, (sh, lo, hi) in zip(TB.SEEDS, specs):
        (d / f"coco_TC_vs_BASE_s{seed}.json").write_text(json.dumps(score_json(seed, sh, lo, hi)))


def test_table_marks_and_labels(tmp_path):
    write_scores(tmp_path / "s", [(0.02, 0.01, 0.03), (0.02, 0.005, 0.04), (0.01, 0.001, 0.02)])
    (tmp_path / "v").mkdir()
    (tmp_path / "v" / "TC_s42_verify.json").write_text(json.dumps({"name": "TC_s42", "pass": True,
                                                                  "values": {"legacy_in_extraction": .6, "sr_compat": .6}, "report": {}}))
    res = TB.build(str(tmp_path / "s"), str(tmp_path / "v"))
    assert [x["mark"] for x in res["rows"]["A"]["O"]] == ["▲", "▲", "▲"]
    assert TB.label([x["mark"] for x in res["rows"]["A"]["O"]]) == "consistent increase"
    out = tmp_path / "T.md"
    TB.write_md(res, str(out))
    assert "consistent increase" in out.read_text()


def test_table_mixed_and_decrease():
    assert TB.label(["▲", "○", "▲"]) == "mixed" and TB.label(["▼", "▼", "▼"]) == "consistent decrease"
    assert TB.cls({"lo": -0.01, "hi": 0.02}) == "○" and TB.cls({"lo": -0.03, "hi": -0.01}) == "▼"


def test_u1_derivation_by_hand():
    # S = 100 share&judged, recall .2 -> TP 20; E = 40 equal&judged -> 20 equal non-share; J = 1000 -> non-share 900
    p = {"recall": 0.2, "recall_support": 100, "precision": 0.5, "precision_support": 40, "base_support": 1000}
    assert math.isclose(TB.u1(p), 20 / 900)
    assert TB.u1(dict(p, recall=None)) is None and TB.u1(dict(p, base_support=100)) is None


def test_table_refuses_population_mismatch(tmp_path):
    d = tmp_path / "s"; d.mkdir()
    for seed in TB.SEEDS:
        (d / f"coco_TC_vs_BASE_s{seed}.json").write_text(json.dumps(score_json(seed, 0.0, -0.1, 0.1, same_pop=(seed != 43))))
    (tmp_path / "v").mkdir()
    with pytest.raises(SystemExit):
        TB.build(str(d), str(tmp_path / "v"))


def test_table_cli_refuses_existing(tmp_path):
    o = tmp_path / "T.md"; o.write_text("x")
    assert TB.main(["--score_dir", str(tmp_path), "--verify_dir", str(tmp_path), "--out", str(o)]) == 1
