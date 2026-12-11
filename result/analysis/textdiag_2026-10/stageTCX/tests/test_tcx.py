"""TCX tool tests (2026-11-28). Real artifacts are only READ (11-24 CPD runs, 10-22 / 11-27 COCO runs); every write goes to tmp_path.
Run: python -m pytest -q stageTCX/tests/test_tcx.py"""
import json
import os
import shutil
import subprocess
import sys

import pytest

T = os.environ.get("TCX_DIR", "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTCX")
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
R = "/home/yschoi/GroundedDNA/result"
SUF = "+bs+64+e+60+proj_lr+0.001"
sys.path.insert(0, T)
import gen_tcx as G  # noqa: E402
import check_tcx as C  # noqa: E402
import nest_gate as N  # noqa: E402
import smoke_gate_tcx as SG  # noqa: E402

B22 = f"{R}/261022+mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44_s42{SUF}"
B22s43 = f"{R}/261022+mscoco_setting1_td1_coco_V6c1fK64apG0PS_N44_s43{SUF}"
B26 = f"{R}/261127+mscoco_setting1_td1_coco_V6c1fK64apG0PSB26_N44_s42{SUF}"
TC26 = f"{R}/261127+mscoco_setting1_td1_coco_V6c1fK64apG0PSTC26_N44_s42{SUF}"
TC26SMK = f"{R}/261127+mscoco_setting1_td1_coco_V6c1fK64apG0PSTC26SMK_s42{SUF}"


# ---------- generator ----------
def test_generator_check_passes_on_written_files():
    r = subprocess.run([PY, "-I", f"{T}/gen_tcx.py", "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:]
    assert r.stdout.count("[PASS]") == 62 and "[FAIL]" not in r.stdout


def test_generator_check_fails_on_a_changed_token(tmp_path):
    d = tmp_path / "tcx"
    (d / "cmds").mkdir(parents=True)
    shutil.copy(f"{T}/gen_tcx.py", d / "gen_tcx.py")
    for f in os.listdir(f"{T}/cmds"):
        shutil.copy(f"{T}/cmds/{f}", d / "cmds" / f)
    p = d / "cmds" / (G.tag("nus", "XT", 43) + ".cmd")
    p.write_text(p.read_text().replace("--lambda_codon_joint 0.05", "--lambda_codon_joint 0.06"))
    r = subprocess.run([PY, "-I", str(d / "gen_tcx.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 1 and "[FAIL]" in r.stdout


def test_generator_check_fails_on_an_extra_command_file(tmp_path):
    d = tmp_path / "tcx"
    (d / "cmds").mkdir(parents=True)
    shutil.copy(f"{T}/gen_tcx.py", d / "gen_tcx.py")
    for f in os.listdir(f"{T}/cmds"):
        shutil.copy(f"{T}/cmds/{f}", d / "cmds" / f)
    (d / "cmds" / "stray.cmd").write_text("python x\n")
    r = subprocess.run([PY, "-I", str(d / "gen_tcx.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 1 and "[FAIL] exactly the 20 generated command files" in r.stdout


def test_generator_shapes():
    cmds = G.commands()
    assert len(cmds) == 20
    for ds in G.DATASETS:
        for s in G.SEEDS:
            b, t = cmds[G.tag(ds, "XB", s)], cmds[G.tag(ds, "XT", s)]
            assert t == b.replace(G.tag(ds, "XB", s), G.tag(ds, "XT", s)) + " --cibhash_dynamic_tau_space centered"
            assert " --stop_after_epoch 59 " in b and " --routing_plan_detach_pool" in b
            assert f" --random_seed {s} " in b and f" --sinkhorn_schedule_horizon {G.SKH[ds]} " in b


# ---------- check_tcx.check_run on a real (11-24) run, read only ----------
def _logdir(tmp_path, tag, rc=0, route=True):
    ld = tmp_path / "log"
    ld.mkdir(exist_ok=True)
    (ld / "cells.txt").write_text(f"{rc}|{tag}\n")
    (ld / f"{tag}.log").write_text(("[storage_entry] route=/home/yschoi/GroundedDNA; x\n" if route else "x\n") + "rc=0\n")
    return str(ld)


OLD_FLICKR_TAG = "td1_flickr_V6fK64apG0PSCPD_N9_s42"


def test_check_run_passes_on_the_11_24_cpd_flickr_run_as_base(tmp_path):
    ok, d, new = C.check_run("flickr", OLD_FLICKR_TAG, 42, "XB", 9, _logdir(tmp_path, OLD_FLICKR_TAG))
    assert d == C.REF_RUN["flickr"] and new == []
    assert all(ok.values()), [k for k, v in ok.items() if not v]


def test_check_run_fails_when_the_arm_is_wrong(tmp_path):
    ok, _, _ = C.check_run("flickr", OLD_FLICKR_TAG, 42, "XT", 9, _logdir(tmp_path, OLD_FLICKR_TAG))
    assert not ok[f"{OLD_FLICKR_TAG} args cibhash_dynamic_tau_space = centered"]


def test_check_run_fails_when_the_stop_is_wrong(tmp_path):
    ok, _, _ = C.check_run("flickr", OLD_FLICKR_TAG, 42, "XB", 59, _logdir(tmp_path, OLD_FLICKR_TAG))
    failed = [k for k, v in ok.items() if not v]
    assert any("stop_after_epoch = 59" in k for k in failed) and any("log.csv epochs 0..59" in k for k in failed)


def test_check_run_fails_on_runner_rc_and_missing_route(tmp_path):
    ok, _, _ = C.check_run("flickr", OLD_FLICKR_TAG, 42, "XB", 9, _logdir(tmp_path, OLD_FLICKR_TAG, rc=1, route=False))
    assert not ok[f"{OLD_FLICKR_TAG} runner rc 0"] and not ok[f"{OLD_FLICKR_TAG} cell log names the round-7 route"]


def test_check_run_fails_on_a_differing_reference_line(tmp_path):
    ref = tmp_path / "args_ref.txt"
    txt = open(os.path.join(C.REF_RUN["flickr"], "args.txt")).read()
    assert "lambda_codon_joint" in txt
    lines = [("lambda_codon_joint------9.99" if l.startswith("lambda_codon_joint-") else l) for l in txt.splitlines()]
    ref.write_text("\n".join(lines) + "\n")
    ok, _, _ = C.check_run("flickr", OLD_FLICKR_TAG, 42, "XB", 9, _logdir(tmp_path, OLD_FLICKR_TAG), ref=str(ref))
    assert not ok[f"{OLD_FLICKR_TAG} every shared key equal to the 11-24 CPD line except path / date / tag / stop / seed / cibhash_dynamic_tau_space"]


def test_check_run_fails_on_a_missing_reference_key(tmp_path):
    ref = tmp_path / "args_ref.txt"
    ref.write_text(open(os.path.join(C.REF_RUN["flickr"], "args.txt")).read() + "a_key_only_the_reference_has-----1\n")
    ok, _, _ = C.check_run("flickr", OLD_FLICKR_TAG, 42, "XB", 9, _logdir(tmp_path, OLD_FLICKR_TAG), ref=str(ref))
    assert not ok[f"{OLD_FLICKR_TAG} no 11-24 CPD reference key missing"]


def test_reference_runs_exist_for_every_dataset():
    for ds in G.DATASETS:
        d = C.REF_RUN[ds]
        assert os.path.isdir(d), d
        for e in range(4, G.PRIMARY[ds] + 1, 5):
            assert os.path.isfile(os.path.join(d, "epoch_ckpt", f"e{e:03d}", "model_state_dict.pth"))


# ---------- nest gate on real runs, read only ----------
def _nest(tmp_path, new, ref, upto, name):
    out = tmp_path / f"{name}.json"
    rc = N.main(["--new", new, "--ref", ref, "--upto", str(upto), "--out", str(out)])
    return rc, json.load(open(out))


def test_nest_positive_same_recipe_rerun(tmp_path):
    rc, j = _nest(tmp_path, B26, B22, 44, "pos1")
    assert rc == 0 and j["pass"] is True


def test_nest_positive_stop_only_difference(tmp_path):
    rc, j = _nest(tmp_path, TC26, TC26SMK, 4, "pos2")
    assert rc == 0 and j["pass"] is True


def test_nest_negative_other_arm(tmp_path):
    rc, j = _nest(tmp_path, TC26, B26, 44, "neg1")
    assert rc == 1 and not j["checks"]["N3 rows 0..44 identical as strings in every column"]
    assert not j["checks"]["N4 e004 same keys and bit-identical tensors (new vs reference)"]


def test_nest_negative_other_seed(tmp_path):
    rc, j = _nest(tmp_path, B26, B22s43, 44, "neg2")
    assert rc == 1 and not j["checks"]["N4 e044 same keys and bit-identical tensors (new vs reference)"]


def test_nest_negative_one_changed_log_cell(tmp_path):
    new = tmp_path / "copy"
    new.mkdir()
    lines = open(os.path.join(TC26SMK, "log.csv")).read().splitlines()
    head, row2 = lines[0].split(","), lines[3].split(",")
    i = next(k for k, h in enumerate(head) if h.startswith("train_"))
    row2[i] = row2[i] + "1"
    lines[3] = ",".join(row2)
    (new / "log.csv").write_text("\n".join(lines) + "\n")
    os.makedirs(new / "epoch_ckpt" / "e004")
    for f in ("model_state_dict.pth", "model_state_dict.pth.runtime.json"):
        os.symlink(os.path.join(TC26SMK, "epoch_ckpt", "e004", f), new / "epoch_ckpt" / "e004" / f)
    rc, j = _nest(tmp_path, str(new), TC26, 4, "neg3")
    assert rc == 1 and j["checks"]["N1 same log.csv header"] and not j["checks"]["N3 rows 0..4 identical as strings in every column"]
    assert j["info"]["differing_epochs"] == [2]


def test_nest_refuses_same_dir_and_existing_out(tmp_path):
    assert N.main(["--new", B26, "--ref", B26, "--upto", "44", "--out", str(tmp_path / "x.json")]) == 2
    (tmp_path / "y.json").write_text("{}")
    assert N.main(["--new", B26, "--ref", B22, "--upto", "44", "--out", str(tmp_path / "y.json")]) == 2


# ---------- smoke gate v2 on a synthetic smoke output built from the 11-24 CPD runs (checkpoints symlinked, read only) ----------
def _craft_args(src, dst, changes):
    out = []
    for line in open(src).read().splitlines():
        k = line.split("-", 1)[0]
        if k in changes:
            v = changes[k]
            line = k + "-" * max(1, len(line) - len(k) - len(v)) + v
        out.append(line)
    open(dst, "w").write("\n".join(out) + "\n")


def _sidecar(dst, model_file, epoch):
    json.dump({"checkpoint_epoch_zero_based": epoch, "checkpoint_sha256": SG.sha(model_file)}, open(dst, "w"))


def _fake_run(res, ds, tag, stop, space, ref_epochs_upto):
    src = C.REF_RUN[ds]
    d = res / f"261128+{G.DSNAME[ds]}_setting1_{tag}{SUF}"
    os.makedirs(d / "epoch_ckpt")
    _craft_args(os.path.join(src, "args.txt"), d / "args.txt",
                {"tag": f"['{tag}']", "stop_after_epoch": str(stop), "cibhash_dynamic_tau_space": space})
    rows = open(os.path.join(src, "log.csv")).read().splitlines()
    head, body = rows[0], rows[1:ref_epochs_upto + 2]
    last = body[-1].split(",")
    for e in range(ref_epochs_upto + 1, stop + 1):
        r = list(last)
        r[0] = str(e)
        body.append(",".join(r))
    (d / "log.csv").write_text("\n".join([head] + body) + "\n")
    last_real = None
    for e in range(4, stop + 1, 5):
        E = f"e{e:03d}"
        os.makedirs(d / "epoch_ckpt" / E)
        if e <= ref_epochs_upto:
            last_real = os.path.join(src, "epoch_ckpt", E, "model_state_dict.pth")
            for f in ("model_state_dict.pth", "model_state_dict.pth.runtime.json"):
                os.symlink(os.path.join(src, "epoch_ckpt", E, f), d / "epoch_ckpt" / E / f)
        else:
            os.symlink(last_real, d / "epoch_ckpt" / E / "model_state_dict.pth")
            _sidecar(d / "epoch_ckpt" / E / "model_state_dict.pth.runtime.json", last_real, e)
    os.symlink(last_real, d / "model_state_dict.pth")
    _sidecar(d / "model_state_dict.pth.runtime.json", last_real, stop)
    return str(d)


def _smoke_fixture(tmp_path):
    import torch
    sys.path.insert(0, os.path.dirname(SG.TAU_PY))
    TE = SG._tau_module()
    res, wt = tmp_path / "res", tmp_path / "wt"
    res.mkdir()
    wt.mkdir()
    d = tmp_path / "tcx"
    sm = d / "out" / "smoke"
    sm.mkdir(parents=True)
    (d / "cmds").mkdir()
    for f in os.listdir(f"{T}/cmds"):
        shutil.copy(f"{T}/cmds/{f}", d / "cmds" / f)
    tags = G.smoke_tags()
    rt = _fake_run(res, "coco", tags["tau"], 4, "centered", 4)
    rn = _fake_run(res, "flickr", tags["nest"], 14, "raw", 9)
    (sm / "cells.txt").write_text(f"0|{tags['tau']}\n0|{tags['nest']}\n")
    for t in tags.values():
        (sm / f"{t}.log").write_text("GPU=0\nCMD=" + open(d / "cmds" / f"{t}.cmd").read().rstrip("\n") +
                                     "\n[storage_entry] route=/home/yschoi/GroundedDNA; x\nrc=0\n")
    (sm / "times.txt").write_text("start_tau 1000\nend_tau 1300\nstart_nest 1000\nend_nest 1420\n")
    g = torch.Generator().manual_seed(0)
    r = torch.randn(8, 5, 16, generator=g)
    off = torch.randn(1, 5, 16, generator=g)
    rec = {"cmd_file": str(d / "cmds" / f"{tags['tau']}.cmd"), "ckpt_dir": os.path.join(rt, "epoch_ckpt", "e004"), "epoch": 4,
           "trainer_args": {"cibhash_dynamic_tau": "True", "cibhash_dynamic_tau_space": "'centered'", "cibhash_dynamic_tau_skip_global": "True",
                            "cibhash_ntxent_source": "'visual_token'", "cibhash_dynamic_tau_alpha": "0.3"},
           "fwd": [{"out": {"text_part_centered": r - off, "text_global_feat": r}}], "loss": {"loss_cibhash_ntxent": torch.tensor(2.0)},
           "seconds": 1.0}
    torch.save(rec, sm / "harness_e004.pt")
    assert TE.main(["tau_evidence.py", str(sm / "harness_e004.pt"), str(sm / "tau_evidence.json")]) == 0
    assert N.main(["--new", rn, "--ref", C.REF_RUN["flickr"], "--upto", "9", "--out", str(sm / "nest_smoke.json")]) == 0
    assert C.smoke(str(sm), str(res), str(wt)) == 0
    cmdlist = sorted(str(d / "cmds" / f) for f in os.listdir(d / "cmds"))
    pins = "".join(f"{SG.sha(p)}  {p}\n" for p in cmdlist)
    (d / "PINS_TCX.txt").write_text(pins)
    (sm / "PINS_at_smoke.txt").write_text(pins)
    (sm / "PINS_at_smoke.sha256").write_text(SG.sha(str(sm / "PINS_at_smoke.txt")) + "\n")
    st = tmp_path / "s.status"
    st.write_text("rc=0\n")
    lg = tmp_path / "s.log"
    lg.write_text("[tcx] smoke ok 2026\nTMUX_RUN_RC=0\n")
    return {"tcx": str(d), "sm": str(sm), "res": str(res), "wt": str(wt), "st": str(st), "lg": str(lg), "rt": rt, "rn": rn, "rec": rec}


def _gate(f):
    return SG.gate(f["tcx"], f["st"], f["lg"], f["res"], f["wt"])


def _edit_json(p, fn):
    j = json.load(open(p))
    fn(j)
    json.dump(j, open(p, "w"))


def test_smoke_fixture_checker_and_gate_pass(tmp_path):
    f = _smoke_fixture(tmp_path)
    so = json.load(open(os.path.join(f["sm"], "smoke_ok.json")))
    assert so["guard_s"] == 10800 and so["run_dirs"] == {"tau": f["rt"], "nest": f["rn"]}
    ok = _gate(f)
    assert all(ok.values()), [k for k, v in ok.items() if not v]


def test_gate_refuses_rc1_status_and_missing_success_line(tmp_path):
    f = _smoke_fixture(tmp_path)
    open(f["st"], "w").write("rc=1\n")
    open(f["lg"], "w").write("TMUX_RUN_RC=0\n")
    ok = _gate(f)
    assert not ok["G1 smoke tmux status rc=0"] and not ok["G1 tmux log has '[tcx] smoke ok' and TMUX_RUN_RC=0"]


def test_gate_refuses_swapped_run_dirs(tmp_path):
    f = _smoke_fixture(tmp_path)
    _edit_json(os.path.join(f["sm"], "smoke_ok.json"), lambda j: j.update(run_dirs={"tau": f["rn"], "nest": f["rt"]}))
    ok = _gate(f)
    assert not ok[f"G2 smoke tau run dir is the single run dir of {G.smoke_tags()['tau']}"]


def test_gate_refuses_the_same_run_for_both(tmp_path):
    f = _smoke_fixture(tmp_path)
    _edit_json(os.path.join(f["sm"], "smoke_ok.json"), lambda j: j.update(run_dirs={"tau": f["rt"], "nest": f["rt"]}))
    ok = _gate(f)
    assert not ok["G2 tau and nest run dirs differ"]


def test_gate_refuses_a_missing_or_foreign_check(tmp_path):
    f = _smoke_fixture(tmp_path)
    p = os.path.join(f["sm"], "smoke_ok.json")
    _edit_json(p, lambda j: j["checks"].pop(sorted(j["checks"])[0]))
    assert not _gate(f)["G2 recorded check set = the exact expected set, all True"]
    _edit_json(p, lambda j: j["checks"].update(a=True))
    assert not _gate(f)["G2 recorded check set = the exact expected set, all True"]


def test_gate_refuses_a_second_run_dir_for_a_tag(tmp_path):
    f = _smoke_fixture(tmp_path)
    os.symlink(f["rt"], os.path.join(f["res"], "261129+mscoco_setting1_" + G.smoke_tags()["tau"] + SUF))
    assert not _gate(f)[f"G2 smoke tau run dir is the single run dir of {G.smoke_tags()['tau']}"]


def test_gate_refuses_a_changed_guard(tmp_path):
    f = _smoke_fixture(tmp_path)
    _edit_json(os.path.join(f["sm"], "smoke_ok.json"), lambda j: j.update(guard_s=7200))
    assert not _gate(f)["G2 guard_s = the value recomputed from times.txt, in [7200, 43200]"]


def test_gate_refuses_a_nest_record_with_another_reference(tmp_path):
    f = _smoke_fixture(tmp_path)
    _edit_json(os.path.join(f["sm"], "nest_smoke.json"), lambda j: j.update(ref_run=os.path.abspath(C.REF_RUN["nus"])))
    assert not _gate(f)["G2 nest record bound to the nest run / 11-24 CPD Flickr s42 / upto 9 and re-run all True"]


def test_gate_refuses_a_nest_record_whose_checks_do_not_rerun(tmp_path):
    f = _smoke_fixture(tmp_path)
    _edit_json(os.path.join(f["sm"], "nest_smoke.json"), lambda j: j["checks"].update(extra=True))
    assert not _gate(f)["G2 nest record bound to the nest run / 11-24 CPD Flickr s42 / upto 9 and re-run all True"]


def test_gate_refuses_a_tau_record_for_another_command(tmp_path):
    import torch
    f = _smoke_fixture(tmp_path)
    rec = dict(f["rec"])
    rec["cmd_file"] = os.path.join(f["tcx"], "cmds", G.smoke_tags()["nest"] + ".cmd")
    torch.save(rec, os.path.join(f["sm"], "harness_e004.pt"))
    assert not _gate(f)["G2 tau evidence bound to the tau command / e004 checkpoint / epoch 4 and re-evaluated all True"]


def test_gate_refuses_a_tau_record_that_fails_reevaluation(tmp_path):
    import torch
    f = _smoke_fixture(tmp_path)
    rec = dict(f["rec"])
    rec["trainer_args"] = dict(rec["trainer_args"], cibhash_dynamic_tau_space="'raw'")
    torch.save(rec, os.path.join(f["sm"], "harness_e004.pt"))
    assert not _gate(f)["G2 tau evidence bound to the tau command / e004 checkpoint / epoch 4 and re-evaluated all True"]


def test_gate_refuses_a_changed_command_or_pin_entry(tmp_path):
    f = _smoke_fixture(tmp_path)
    p = os.path.join(f["tcx"], "PINS_TCX.txt")
    lines = open(p).read().splitlines()
    lines[0] = "0" * 64 + lines[0][64:]
    open(p, "w").write("\n".join(lines) + "\n")
    ok = _gate(f)
    assert not ok["G4 every smoke-time entry outside the launcher set unchanged in the current PIN list"]
    assert not ok["G4 current PIN list verifies against the files now"]


# ---------- runner refusals that start nothing ----------
@pytest.mark.parametrize("args,rc", [([], 2), (["cells"], 2), (["cells", "0 0 1 2 3 4"], 2), (["cells", "0 1 2 3 4 9"], 2),
                                     (["cells", "0 1 2"], 2)])
def test_runner_cells_refusals(args, rc):
    if not os.path.isfile(f"{T}/PINS_TCX.txt"):
        pytest.skip("pins not built yet")
    assert not os.path.exists(f"{T}/out/cells")
    r = subprocess.run(["bash", f"{T}/run_tcx.sh"] + args, capture_output=True, text=True)
    assert r.returncode == rc, r.stdout + r.stderr
    assert not os.path.exists(f"{T}/out/cells")


def test_nest_negative_changed_header(tmp_path):
    new = tmp_path / "copyh"
    new.mkdir()
    lines = open(os.path.join(TC26SMK, "log.csv")).read().splitlines()
    head = lines[0].split(",")
    head[-1] = head[-1] + "_x"
    lines[0] = ",".join(head)
    (new / "log.csv").write_text("\n".join(lines) + "\n")
    os.makedirs(new / "epoch_ckpt" / "e004")
    for f in ("model_state_dict.pth", "model_state_dict.pth.runtime.json"):
        os.symlink(os.path.join(TC26SMK, "epoch_ckpt", "e004", f), new / "epoch_ckpt" / "e004" / f)
    rc, j = _nest(tmp_path, str(new), TC26, 4, "negh")
    assert rc == 1 and not j["checks"]["N1 same log.csv header"]


def test_nest_negative_reference_longer_than_upto(tmp_path):
    rc, j = _nest(tmp_path, TC26SMK, TC26, 4, "negr")
    assert rc == 1 and not j["checks"]["N2 reference rows = epochs 0..4"]


def test_nest_negative_new_sidecar_mismatch(tmp_path):
    new = tmp_path / "copys"
    os.makedirs(new / "epoch_ckpt" / "e004")
    os.symlink(os.path.join(TC26SMK, "log.csv"), new / "log.csv")
    os.symlink(os.path.join(TC26SMK, "epoch_ckpt", "e004", "model_state_dict.pth"), new / "epoch_ckpt" / "e004" / "model_state_dict.pth")
    rt = json.load(open(os.path.join(TC26SMK, "epoch_ckpt", "e004", "model_state_dict.pth.runtime.json")))
    rt["checkpoint_sha256"] = "0" * 64
    json.dump(rt, open(new / "epoch_ckpt" / "e004" / "model_state_dict.pth.runtime.json", "w"))
    rc, j = _nest(tmp_path, str(new), TC26, 4, "negs")
    assert rc == 1 and not j["checks"]["N5 new e004 bytes = its runtime sidecar sha"]
    assert j["checks"]["N4 e004 same keys and bit-identical tensors (new vs reference)"]


def test_generator_check_fails_when_the_s42_construction_differs_from_the_old_cpd_file(tmp_path, monkeypatch, capsys):
    fake = {}
    for ds in G.DATASETS:
        p = tmp_path / f"old_{ds}.cmd"
        p.write_text(open(G.OLD_CPD[ds]).read().replace("--lambda_wasserstein", "--lambda_wasserstein_x"))
        fake[ds] = str(p)
    monkeypatch.setattr(G, "OLD_CPD", fake)
    assert G.check(G.commands()) == 1
    out = capsys.readouterr().out
    assert out.count("[FAIL]") == 3 and "BASE construction at s42" in out


# ---------- (v2, supervision TCXI1) training fields must be present and finite ----------
def _run_copy(tmp_path, edit):
    """A copy of the 11-24 CPD Flickr s42 run under a tmp result root: args.txt copied, log.csv edited, checkpoints symlinked (read only)."""
    src = C.REF_RUN["flickr"]
    res = tmp_path / "res"
    d = res / os.path.basename(src)
    os.makedirs(d / "epoch_ckpt")
    shutil.copy(os.path.join(src, "args.txt"), d / "args.txt")
    rows = open(os.path.join(src, "log.csv")).read().splitlines()
    (d / "log.csv").write_text("\n".join(edit(rows)) + "\n")
    for f in ("model_state_dict.pth", "model_state_dict.pth.runtime.json"):
        os.symlink(os.path.join(src, f), d / f)
    for e in ("e004", "e009"):
        os.makedirs(d / "epoch_ckpt" / e)
        for f in ("model_state_dict.pth", "model_state_dict.pth.runtime.json"):
            os.symlink(os.path.join(src, "epoch_ckpt", e, f), d / "epoch_ckpt" / e / f)
    (tmp_path / "wt").mkdir()
    return str(res), str(tmp_path / "wt")


def _train_keys(tag):
    return (f"{tag} log.csv train_* columns = the 11-24 reference set, train_loss included",
            f"{tag} every train_* value present and finite in every row")


def test_check_run_copy_positive(tmp_path):
    res, wt = _run_copy(tmp_path, lambda r: r)
    ok, d, _ = C.check_run("flickr", OLD_FLICKR_TAG, 42, "XB", 9, _logdir(tmp_path, OLD_FLICKR_TAG), res=res, wt_res=wt)
    assert all(ok.values()), [k for k, v in ok.items() if not v]


def test_check_run_fails_on_a_missing_train_column(tmp_path):
    def drop(rows):
        h = rows[0].split(",")
        i = h.index("train_loss")
        return [",".join(c for j, c in enumerate(r.split(",")) if j != i) for r in rows]
    res, wt = _run_copy(tmp_path, drop)
    ok, _, _ = C.check_run("flickr", OLD_FLICKR_TAG, 42, "XB", 9, _logdir(tmp_path, OLD_FLICKR_TAG), res=res, wt_res=wt)
    k_cols, k_fin = _train_keys(OLD_FLICKR_TAG)
    assert not ok[k_cols] and not ok[k_fin]


@pytest.mark.parametrize("bad", ["", "nan", "inf"])
def test_check_run_fails_on_a_blank_or_nonfinite_train_value(tmp_path, bad):
    def blank(rows):
        h = rows[0].split(",")
        i = h.index("train_loss_vq")
        r = rows[4].split(",")
        r[i] = bad
        return rows[:4] + [",".join(r)] + rows[5:]
    res, wt = _run_copy(tmp_path, blank)
    ok, _, _ = C.check_run("flickr", OLD_FLICKR_TAG, 42, "XB", 9, _logdir(tmp_path, OLD_FLICKR_TAG), res=res, wt_res=wt)
    k_cols, k_fin = _train_keys(OLD_FLICKR_TAG)
    assert ok[k_cols] and not ok[k_fin]


def test_check_run_fails_on_a_missing_auxiliary_loss_column(tmp_path):
    def drop(rows):
        h = rows[0].split(",")
        i = h.index("train_loss_plan_distill")
        return [",".join(c for j, c in enumerate(r.split(",")) if j != i) for r in rows]
    res, wt = _run_copy(tmp_path, drop)
    ok, _, _ = C.check_run("flickr", OLD_FLICKR_TAG, 42, "XB", 9, _logdir(tmp_path, OLD_FLICKR_TAG), res=res, wt_res=wt)
    k_cols, k_fin = _train_keys(OLD_FLICKR_TAG)
    assert not ok[k_cols] and not ok[k_fin]


def test_gate_refuses_other_smoke_tags(tmp_path):
    f = _smoke_fixture(tmp_path)
    _edit_json(os.path.join(f["sm"], "smoke_ok.json"), lambda j: j.update(tags={"tau": "x", "nest": "y"}))
    assert not _gate(f)["G2 smoke_ok.json names exactly the two smoke tags"]


# ---------- (v3) smoke evidence manifest ----------
def test_smoke_evidence_build_and_verify_on_the_synthetic_smoke(tmp_path, monkeypatch):
    import smoke_evidence as SE
    f = _smoke_fixture(tmp_path)
    for n in ("times_tau.txt", "times_nest.txt", "harness.log", "tau_evidence.log", "nest_smoke.log"):
        open(os.path.join(f["sm"], n), "w").write("x\n")
    st = tmp_path / "st"
    st.mkdir()
    for n in ("tcx_smoke_20261128.log", "tcx_smoke_20261128.status"):
        (st / n).write_text("rc=0\n")
    monkeypatch.setattr(SE, "SM", f["sm"])
    monkeypatch.setattr(SE, "ST", str(st))
    monkeypatch.setattr(SE, "HERE", f["tcx"])
    out = str(tmp_path / "ev.json")
    assert SE.build(out) == 0 and SE.build(out) == 2
    h = SE.sha(out)
    assert SE.verify(out, h) == 0
    assert SE.verify(out, "0" * 64) == 1
    open(os.path.join(f["sm"], "harness.log"), "a").write("y\n")
    assert SE.verify(out, h) == 1
