"""VB2D0 SR tests (tmp_path only; real stored score files are only READ and renamed copies are written to tmp). Each refusal is asserted
by its own message or gate name."""
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import vb2d0_sr_check as C  # noqa: E402
import vb2d0_sr_manifest as M  # noqa: E402
import vb2d0_sr_table as TB  # noqa: E402

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
A2 = os.path.join(TD, "stageSR", "out", "score_attempt2_20261125")


# ---------------- check: run folders, entries, verify gate ----------------

@pytest.mark.parametrize("seg", ["mscoco", "nuswide", "flickr25k"])
def test_run_rel_all_three_datasets(seg):
    p = f"/r/261127+{seg}_setting1_td1_x_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e009/model_state_dict.pth"
    assert C.run_rel(p) == f"261127+{seg}_setting1_td1_x_s42+bs+64+e+60+proj_lr+0.001/epoch_ckpt/e009/model_state_dict.pth"
    assert C.run_rel("/r/261127+cifar10_setting1_x/e") is None


def mk_entry(tmp_path, kind="mideval_gate", nq=1050, ng=9450, ds="nus"):
    rd = tmp_path / f"261127+nuswide_setting1_td1_nus_V6fK64apG0PSVB2D0_N9_s42{M.SUF}"
    epd = rd / "epoch_ckpt" / "e009"; epd.mkdir(parents=True)
    ck = epd / "model_state_dict.pth"; ck.write_bytes(b"ckpt")
    json.dump({"checkpoint_sha256": C.sha(ck), "checkpoint_epoch_zero_based": 9, "checkpoint_path": str(ck)}, open(str(ck) + ".runtime.json", "w"))
    (epd / "args.txt").write_text("a----1\n"); (rd / "config.pt").write_bytes(b"cfg")
    mv = tmp_path / "mideval.json"; json.dump({"result_dir": str(epd), "epoch": 9, "eval_mAP_at_R": 0.6865751943757087}, open(mv, "w"))
    e = {"name": "VB2D0_nus_s42_e009", "arm": "VB2D0", "dataset": ds, "seed": 42, "epoch": 9, "run_dir": str(rd), "epoch_dir": str(epd),
         "checkpoint": str(ck), "checkpoint_sha256": C.sha(ck), "runtime": str(ck) + ".runtime.json", "runtime_sha256": C.sha(str(ck) + ".runtime.json"),
         "args": str(epd / "args.txt"), "args_sha256": C.sha(epd / "args.txt"), "config": str(rd / "config.pt"), "config_sha256": C.sha(rd / "config.pt"),
         "n_query": nq, "n_gallery": ng, "timeout_s": 7200, "threads": 8, "out_npz": str(tmp_path / "out.npz")}
    e["reference"] = ({"kind": "mideval_gate", "mideval": str(mv), "mideval_sha256": C.sha(mv), "eval_mAP_at_R": 0.6865751943757087}
                      if kind == "mideval_gate" else {"kind": kind})
    return e


def side_comp(e, leg=0.6865751943757087, cmp=None, nq=1050, ng=9450, mode="BIOG", dev="cpu", imp=None):
    side = {"wrapper": {"mode": mode}, "device": dev, "result_dir": e["epoch_dir"], "checkpoint_sha256": e["checkpoint_sha256"], "epoch": 9,
            "n_query": nq, "n_gallery": ng, "legacy_mAP_at_R": leg, "imported_sources": imp if imp is not None else {"/x.py": "h"}}
    return side, {"compat": {"legacy_mAP_at_R": leg if cmp is None else cmp}}


def test_verify_mideval_gate_pass(tmp_path):
    e = mk_entry(tmp_path)
    side, comp = side_comp(e)
    r = C.verify(e, side, comp, {"/x.py": "h"})
    assert r["pass"] and r["gate"]["legacy_equal_mideval"] and r["gate"]["n_query_as_entry"]


@pytest.mark.parametrize("kw,gate", [(dict(leg=0.6865761943757087), "legacy_equal_mideval"), (dict(nq=1000), "n_query_as_entry"),
                                     (dict(ng=9000), "n_gallery_as_entry"), (dict(cmp=0.69), "legacy_vs_compat"),
                                     (dict(mode="BIO"), "wrapper_mode_BIOG"), (dict(dev="cuda"), "device_cpu"),
                                     (dict(imp={"/y.py": "h"}), "imported_sources_pinned")])
def test_verify_mideval_gate_refusals(tmp_path, kw, gate):
    e = mk_entry(tmp_path)
    side, comp = side_comp(e, **kw)
    if "leg" in kw:
        comp = {"compat": {"legacy_mAP_at_R": kw["leg"]}}          # compat agrees with the extraction; only the mideval gate differs
    r = C.verify(e, side, comp, {"/x.py": "h"})
    assert not r["pass"] and r["gate"][gate] is False, r["gate"]


def test_verify_unknown_reference_kind_fails(tmp_path):
    e = mk_entry(tmp_path, kind="new_run")
    side, comp = side_comp(e)
    r = C.verify(e, side, comp, {"/x.py": "h"})
    assert not r["pass"] and r["gate"].get("known_reference_kind") is False


def test_entry_check_mideval_changed_and_unknown_kind(tmp_path):
    e = mk_entry(tmp_path)
    assert C.entry_check(e) == []
    open(e["reference"]["mideval"], "a").write(" ")
    assert "mideval reference changed" in C.entry_check(e)
    e2 = mk_entry(tmp_path / "b") if (tmp_path / "b").mkdir() is None else None
    e2["reference"] = {"kind": "new_run"}
    assert any("unknown reference kind" in x for x in C.entry_check(e2))


def test_static_check_requires_the_mideval_pin(tmp_path):
    e = mk_entry(tmp_path)
    pins = {e[k]: e[f"{k}_sha256"] for k in ("checkpoint", "runtime", "args", "config")}
    m = {"entries": [e]}
    assert C.static_check(m, {**pins, e["reference"]["mideval"]: e["reference"]["mideval_sha256"]})[e["name"]] == []
    assert "mideval reference: PIN sha differs from the manifest" in C.static_check(m, pins)[e["name"]]


def test_load_manifest_schema(tmp_path):
    p = tmp_path / "m.json"; json.dump({"schema": "tcrtsr_manifest/1", "entries": [1]}, open(p, "w"))
    with pytest.raises(C.VB2D0SRError):
        C.load_manifest(str(p), C.sha(p))


# ---------------- manifest: the mideval reference ----------------

def test_mideval_ref_binds_the_same_checkpoint(tmp_path, monkeypatch):
    e = mk_entry(tmp_path)
    md = tmp_path / "md"; md.mkdir()
    json.dump({"result_dir": e["epoch_dir"], "epoch": 9, "eval_mAP_at_R": 0.5}, open(md / "nus_base_s42.json", "w"))
    monkeypatch.setitem(M.MIDEVAL, "VB2D0", str(md))
    r = M.mideval_ref("VB2D0", "nus", e)
    assert r["kind"] == "mideval_gate" and r["eval_mAP_at_R"] == 0.5
    json.dump({"result_dir": e["epoch_dir"] + "_other", "epoch": 9, "eval_mAP_at_R": 0.5}, open(md / "nus_base_s42.json", "w"))
    with pytest.raises(SystemExit):
        M.mideval_ref("VB2D0", "nus", e)
    json.dump({"result_dir": e["epoch_dir"], "epoch": 4, "eval_mAP_at_R": 0.5}, open(md / "nus_base_s42.json", "w"))
    with pytest.raises(SystemExit):
        M.mideval_ref("VB2D0", "nus", e)


def test_manifest_constants():
    assert M.ARMS == ("FZ", "VB2", "VB2D0") and {k: v["ep"] for k, v in M.DS.items()} == {"coco": 44, "nus": 9, "flickr": 9}
    assert {k: (v["nq"], v["ng"]) for k, v in M.DS.items()} == {"coco": (1000, 9000), "nus": (1050, 9450), "flickr": (500, 4500)}


# ---------------- table on the REAL scorer output format ----------------

def renamed_scores(tmp_path):
    """real stored scorings (attempt 2; baseline OFF_s42, CURRENT_s42 bootstrapped against it) with the model names changed:
    OFF_s42 -> <comp>_s42 (the baseline), CURRENT_s42 -> VB2D0_s42."""
    sd = tmp_path / "score"; sd.mkdir()
    for ds in TB.DATASETS:
        src = json.load(open(os.path.join(A2, f"{ds}_CURRENT_vs_OFF_s42.json")))
        assert [k for k in src if k.startswith("bootstrap_vs_")] == ["bootstrap_vs_OFF_s42"]
        for comp in ("VB2", "FZ"):
            s = json.loads(json.dumps(src).replace('"OFF_s42"', f'"{comp}_s42"').replace('"CURRENT_s42"', '"VB2D0_s42"'))
            s[f"bootstrap_vs_{comp}_s42"] = s.pop("bootstrap_vs_OFF_s42")
            json.dump(s, open(sd / f"{ds}_VB2D0_vs_{comp}_s42.json", "w"))
    vd = tmp_path / "verify"; vd.mkdir()
    json.dump({"name": "X", "pass": True, "values": {"legacy_in_extraction": 0.1, "sr_compat": 0.1}}, open(vd / "X_verify.json", "w"))
    return str(sd), str(vd)


def test_table_on_the_real_scorer_format(tmp_path):
    sd, vd = renamed_scores(tmp_path)
    res = TB.build(sd, vd)
    assert set(res["datasets"]) == {"coco", "nus", "flickr"} and res["datasets"]["flickr"]["provisional"] is True
    c = res["datasets"]["coco"]["contrasts"]["VB2"]
    assert list(c["A"]) == ["O", "O-p", "A", "L"] and list(c["B"]) == ["slot1/O", "slot3/A", "slot4/L"]
    assert list(res["datasets"]["nus"]["contrasts"]["FZ"]["B"]) == ["slot1/object", "slot4/scene"]
    assert all(x["mark"] in ("▲", "○", "▼", "NA") for d in res["datasets"].values() for cc in d["contrasts"].values() for x in cc["A"].values())
    out = tmp_path / "T.md"
    TB.write_md(res, str(out))
    s = out.read_text()
    assert "PROVISIONAL" in s and "VB2D0 − VB2 (primary)" in s and "VB2D0 − FZ (secondary)" in s and "G1V16 scope" in s


def test_table_refuses_a_failed_verify(tmp_path):
    sd, vd = renamed_scores(tmp_path)
    json.dump({"name": "Y", "pass": False, "values": {}}, open(os.path.join(vd, "Y_verify.json"), "w"))
    with pytest.raises(TB.TableError):
        TB.build(sd, vd)


def test_table_refuses_a_wrong_dataset_or_population(tmp_path):
    sd, vd = renamed_scores(tmp_path)
    p = os.path.join(sd, "nus_VB2D0_vs_VB2_s42.json"); j = json.load(open(p)); j["dataset"] = "coco"; json.dump(j, open(p, "w"))
    with pytest.raises(TB.TableError):
        TB.build(sd, vd)
    sd2, vd2 = renamed_scores(tmp_path / "b") if (tmp_path / "b").mkdir() is None else None
    p = os.path.join(sd2, "coco_VB2D0_vs_FZ_s42.json"); j = json.load(open(p)); j["population_check"]["same_rows_same_order"] = False
    json.dump(j, open(p, "w"))
    with pytest.raises(TB.TableError):
        TB.build(sd2, vd2)


def test_table_reuses_the_pinned_tcsr_helpers():
    assert TB.T.__file__ == TB.TCSR_TABLE and TB.T.ci_mark({"n": 3, "diff": 0.1, "lo": 0.05, "hi": 0.2})[0] == "▲"


def test_runner_wiring():
    s = open(os.path.join(HERE, "run_vb2d0_sr.sh")).read()
    assert '--baseline "${comp}_s42"' in s and "for comp in VB2 FZ" in s and "for ds in coco nus flickr" in s
    assert '--compat --expect "$exp"' in s and "vb2d0_sr_check.py\" static" in s
