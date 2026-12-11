"""TCRTSR tests on synthetic fixtures (tmp_path only): static identity over all entries (incl. a stale LATER entry), per-entry epoch
in entry / verify, manifest builder hashing bytes, table wrapper header."""
import hashlib
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import tcrtsr_check as C  # noqa: E402
import tcrtsr_manifest as M  # noqa: E402
import tcrtsr_table as W  # noqa: E402

TT = W.TT


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def mk_run(root, tag, epochs=(4, 19, 44), date="261127", bad_runtime_epoch=None):
    rd = os.path.join(root, f"{date}+mscoco_setting1_{tag}+bs+64+e+60+proj_lr+0.001")
    os.makedirs(rd)
    open(os.path.join(rd, "config.pt"), "wb").write(b"cfg-" + tag.encode())
    for ep in epochs:
        d = os.path.join(rd, "epoch_ckpt", f"e{ep:03d}")
        os.makedirs(d)
        ck = os.path.join(d, "model_state_dict.pth")
        open(ck, "wb").write(f"{tag}-{ep}".encode())
        open(os.path.join(d, "args.txt"), "w").write(f"tag----{tag}\n")
        json.dump({"checkpoint_epoch_zero_based": bad_runtime_epoch if bad_runtime_epoch is not None else ep,
                   "checkpoint_sha256": sha(ck), "checkpoint_path": ck}, open(ck + ".runtime.json", "w"))
    return rd


def mk_manifest(tmp, n_new=3, stale_index=None, ctrl=True):
    """CTRL + n_new new-run entries in real manifest format; returns (manifest path, sha, pins path, entries)."""
    root = str(tmp / "res"); os.makedirs(root)
    entries = []
    if ctrl:
        rd = mk_run(root, "td1_coco_CTRLRUN_s42", epochs=(44,))
        e = M.entry("CTRL", 42, 44, rd, str(tmp / "out" / "codes"))
        code = tmp / "ctrl_code.npz"; np.savez(code, a=np.arange(3)); side = tmp / "ctrl_side.json"; side.write_text("{}")
        e["reference"] = {"kind": "attempt2_code_gate", "code": str(code), "code_sha256": sha(code), "sidecar": str(side),
                          "sidecar_sha256": sha(side), "legacy_mAP_at_R": 0.6, "checkpoint_sha256": e["checkpoint_sha256"]}
        entries.append(e)
    rd = mk_run(root, "td1_coco_V6c1fK64apG0PSTC26_N44_s42")
    for k, ep in enumerate((44, 19, 4)[:n_new]):
        e = M.entry("TC", 42, ep, rd, str(tmp / "out" / "codes"))
        e["reference"] = {"kind": "new_run"}
        entries.append(e)
    pins = tmp / "PINS.txt"
    with open(pins, "w") as f:
        for e in entries:
            for k in ("checkpoint", "runtime", "args", "config"):
                f.write(f"{sha(e[k])}  {e[k]}\n")
            if e["reference"]["kind"] == "attempt2_code_gate":
                f.write(f"{e['reference']['code_sha256']}  {e['reference']['code']}\n{e['reference']['sidecar_sha256']}  {e['reference']['sidecar']}\n")
    if stale_index is not None:
        entries[stale_index]["checkpoint_sha256"] = "0" * 64          # a stale record in that entry only
    man = tmp / "manifest.json"
    man.write_text(json.dumps({"schema": C.SCHEMA, "entries": entries}))
    return str(man), sha(man), str(pins), entries


# ---------------- static identity ----------------

def test_static_all_ok(tmp_path):
    man, ms, pins, _ = mk_manifest(tmp_path)
    assert C.main(["static", man, ms, pins]) == 0


def test_static_stale_last_entry_refuses_everything(tmp_path, capsys):
    man, ms, pins, ents = mk_manifest(tmp_path, stale_index=3)
    assert C.main(["static", man, ms, pins]) == 1
    res = C.static_check(json.load(open(man)), C.pins_txt(pins))
    assert [k for k, v in res.items() if v] == [ents[3]["name"]]      # only the last entry is bad, yet the whole run is refused


@pytest.mark.parametrize("case", ["pin_differs", "not_pinned", "runtime_changed", "args_changed", "config_changed", "epoch_wrong",
                                  "output_exists", "ctrl_code_pin", "dup_path_two_shas", "dup_name", "bad_kind", "epoch_bool"])
def test_static_failures(tmp_path, case):
    man, ms, pins, ents = mk_manifest(tmp_path)
    m = json.load(open(man))
    e = m["entries"][2]
    if case == "pin_differs":
        txt = open(pins).read().replace(sha(e["checkpoint"]), "f" * 64); open(pins, "w").write(txt)
    elif case == "not_pinned":
        txt = "".join(l for l in open(pins) if not l.rstrip().endswith(e["args"])); open(pins, "w").write(txt)
    elif case == "runtime_changed":
        open(e["runtime"], "a").write(" ")
    elif case == "args_changed":
        open(e["args"], "a").write("x\n")
    elif case == "config_changed":
        open(e["config"], "ab").write(b"x")
    elif case == "epoch_wrong":
        e["epoch"] = 20
    elif case == "output_exists":
        os.makedirs(os.path.dirname(e["out_npz"]), exist_ok=True); open(e["out_npz"], "wb").write(b"x")
    elif case == "ctrl_code_pin":
        c = m["entries"][0]["reference"]["code"]; txt = open(pins).read().replace(sha(c), "e" * 64); open(pins, "w").write(txt)
    elif case == "dup_path_two_shas":
        m["entries"][3]["config_sha256"] = "1" * 64                   # same config path, another expected sha
    elif case == "dup_name":
        m["entries"][3]["name"] = m["entries"][2]["name"]
    elif case == "bad_kind":
        e["reference"] = {"kind": "historical_BIOG_report_only"}
    elif case == "epoch_bool":
        e["epoch"] = True
    open(man, "w").write(json.dumps(m))
    assert C.main(["static", man, sha(man), pins]) == 1, case


def test_pins_txt_refuses_two_shas_for_one_path(tmp_path):
    p = tmp_path / "P.txt"; p.write_text("a" * 64 + "  /x\n" + "b" * 64 + "  /x\n")
    with pytest.raises(C.TCRTSRError):
        C.pins_txt(str(p))


def test_static_manifest_sha_required(tmp_path):
    man, ms, pins, _ = mk_manifest(tmp_path)
    assert C.main(["static", man, "0" * 64, pins]) == 1


# ---------------- entry / verify per-entry epoch ----------------

def test_entry_uses_entry_epoch(tmp_path):
    man, ms, pins, ents = mk_manifest(tmp_path)
    for i in range(len(ents)):
        assert C.main(["entry", man, ms, str(i)]) == 0


def side_for(e, leg=0.6, epoch=None):
    return {"wrapper": {"mode": "BIOG"}, "device": "cpu", "result_dir": e["epoch_dir"], "checkpoint_sha256": e["checkpoint_sha256"],
            "epoch": e["epoch"] if epoch is None else epoch, "n_query": 1000, "n_gallery": 9000, "legacy_mAP_at_R": leg,
            "imported_sources": {"/a.py": "h"}}


def test_verify_epoch_equal_gate(tmp_path):
    _, _, _, ents = mk_manifest(tmp_path)
    e = ents[3]                                                       # epoch 4
    assert C.verify(e, side_for(e), {"compat": {"legacy_mAP_at_R": 0.6}}, {"/a.py": "h"})["pass"]
    r = C.verify(e, side_for(e, epoch=44), {"compat": {"legacy_mAP_at_R": 0.6}}, {"/a.py": "h"})
    assert not r["pass"] and r["gate"]["epoch_equal"] is False


def test_verify_ctrl_arrays(tmp_path):
    _, _, _, ents = mk_manifest(tmp_path)
    e = ents[0]
    a = {"x": np.arange(3)}
    ok = C.verify(e, side_for(e), {"compat": {"legacy_mAP_at_R": 0.6}}, {"/a.py": "h"}, a, {"x": np.arange(3)})
    bad = C.verify(e, side_for(e), {"compat": {"legacy_mAP_at_R": 0.6}}, {"/a.py": "h"}, a, {"x": np.arange(4)})
    assert ok["pass"] and not bad["pass"]


# ---------------- manifest builder hashes bytes ----------------

def test_manifest_entry_refuses_stale_runtime(tmp_path):
    rd = mk_run(str(tmp_path), "td1_coco_X_s42", epochs=(4,))
    ck = os.path.join(rd, "epoch_ckpt", "e004", "model_state_dict.pth")
    open(ck, "ab").write(b"slimmed later")                             # bytes no longer match the sidecar
    with pytest.raises(SystemExit):
        M.entry("TC", 42, 4, rd)


def test_manifest_entry_refuses_runtime_epoch(tmp_path):
    rd = mk_run(str(tmp_path), "td1_coco_X_s42", epochs=(19,), bad_runtime_epoch=18)
    with pytest.raises(SystemExit):
        M.entry("TC", 42, 19, rd)


def test_manifest_entry_sha_from_bytes(tmp_path):
    rd = mk_run(str(tmp_path), "td1_coco_X_s42", epochs=(44,))
    e = M.entry("BASE", 42, 44, rd, str(tmp_path / "codes"))
    assert e["checkpoint_sha256"] == sha(e["checkpoint"]) and e["name"] == "BASE_s42_e044" and e["out_npz"].endswith("e044/BASE_coco_s42.npz")


def test_run_dir_exactly_one(tmp_path):
    mk_run(str(tmp_path), "td1_coco_V6c1fK64apG0PSB26_N44_s42", epochs=(4,))
    assert M.run_dir("td1_coco_V6c1fK64apG0PSB26_N44_s42", str(tmp_path)).endswith("proj_lr+0.001")
    mk_run(str(tmp_path), "td1_coco_V6c1fK64apG0PSB26_N44_s42", epochs=(4,), date="261128")
    with pytest.raises(SystemExit):
        M.run_dir("td1_coco_V6c1fK64apG0PSB26_N44_s42", str(tmp_path))


# ---------------- table wrapper ----------------

def pblock(recall, S, precision, E, J):          # the scorer's pair-block field names (as in stageSR/tcsr/tests/test_tcsr.py)
    return {"recall": recall, "recall_support": S, "precision": precision, "precision_support": E, "base_rate": S / J if J else None,
            "base_support": J, "lift": None}


def score_json(seed, shift):
    def model(sh):
        return {"A": {ax: {"ap": 0.4 + sh} for ax in TT.A_AXES}, "B": {f"{sl}/{ax}": {"ap": 0.3 + sh} for sl, ax in TT.OWN},
                "pairs": {f"{sl}/{ax}": pblock(0.1, 100, 0.25, 40, 1000) for sl, ax in TT.OWN}}
    ci = {"n": 1000, "diff": shift, "lo": shift - 0.005, "hi": shift + 0.005}
    boot = {f"A/{ax}/ap": dict(ci) for ax in TT.A_AXES}
    boot.update({f"B/{sl}/{ax}/ap": dict(ci) for sl, ax in TT.OWN})
    return {"population_check": {"same_rows_same_order": True}, "models": {f"TC_s{seed}": model(shift), f"BASE_s{seed}": model(0.0)},
            f"bootstrap_vs_BASE_s{seed}": {f"TC_s{seed}": boot}}


def test_table_wrapper_header_and_numbers(tmp_path):
    sd, vd = tmp_path / "s", tmp_path / "v"; sd.mkdir(); vd.mkdir()
    for s in TT.SEEDS:
        (sd / f"coco_TC_vs_BASE_s{s}.json").write_text(json.dumps(score_json(s, 0.02)))
    (vd / "TC_s42_e044_verify.json").write_text(json.dumps({"name": "TC_s42_e044", "pass": True,
                                                            "values": {"legacy_in_extraction": .6, "sr_compat": .6}, "report": {}}))
    out = tmp_path / "T.md"
    assert W.main(["--epoch", "44", "--score_dir", str(sd), "--verify_dir", str(vd), "--out", str(out)]) == 0
    txt = out.read_text()
    assert "PRIMARY endpoint" in txt and "same current source" in txt and "consistent increase" in txt
    assert "10-22 vs 10-28" not in txt
    assert json.load(open(tmp_path / "T.json"))["epoch"] == 44
    assert W.main(["--epoch", "44", "--score_dir", str(sd), "--verify_dir", str(vd), "--out", str(out)]) == 1   # write once
    out2 = tmp_path / "T19.md"
    assert W.main(["--epoch", "19", "--score_dir", str(sd), "--verify_dir", str(vd), "--out", str(out2)]) == 0
    assert "fixed sensitivity epoch" in out2.read_text()


def test_table_wrapper_refuses_population_mismatch(tmp_path):
    sd, vd = tmp_path / "s", tmp_path / "v"; sd.mkdir(); vd.mkdir()
    for s in TT.SEEDS:
        j = score_json(s, 0.0); j["population_check"]["same_rows_same_order"] = (s != 43)
        (sd / f"coco_TC_vs_BASE_s{s}.json").write_text(json.dumps(j))
    assert W.main(["--epoch", "4", "--score_dir", str(sd), "--verify_dir", str(vd), "--out", str(tmp_path / "T.md")]) == 1


def test_static_checkpoint_bytes_changed_alone(tmp_path):
    # bytes changed after the manifest and PIN were written; sidecar, manifest and PIN still agree with each other (the TCSR case)
    man, ms, pins, ents = mk_manifest(tmp_path)
    open(ents[2]["checkpoint"], "ab").write(b"slimmed in place")
    assert C.main(["static", man, ms, pins]) == 1
    assert C.main(["entry", man, ms, "2"]) == 1


def test_static_float_epoch_refused(tmp_path):
    man, ms, pins, ents = mk_manifest(tmp_path)
    m = json.load(open(man)); m["entries"][3]["epoch"] = 4.0                # runtime epoch is 4: only the type check sees it
    open(man, "w").write(json.dumps(m))
    assert C.main(["static", man, sha(man), pins]) == 1
