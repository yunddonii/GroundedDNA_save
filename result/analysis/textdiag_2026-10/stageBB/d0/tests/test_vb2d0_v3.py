"""VB2D0 checker v2 tests (synthetic; tmp_path fixtures only). The real smoke folder, run dir, tmux log / status, PIN and checkpoint are
never written; the pinned check_bb.py / check_vb2d0.py are only imported. Each refusal is asserted by its OWN message, so that a check
removed while another still refuses the case is detected."""
import hashlib
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import check_vb2d0_v3 as V2  # noqa: E402   (v3; the v2 tests stay in test_vb2d0_v2.py)

CB = V2.CB
TAG, REFTAG, ARM = V2.TAG, V2.REFTAG, V2.ARM
DB = dict(V2.DB_DEFAULTS)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def write_args(d, kv):
    with open(os.path.join(d, "args.txt"), "w") as f:
        for k, v in kv.items():
            f.write(f"{k}{'-' * max(2, 44 - len(k))}{v}\n")


def make_run(root, tag, kv, date="261127", seg="flickr25k_setting1"):
    d = os.path.join(root, f"{date}+{seg}_{tag}{CB.RUN_SUFFIX}")
    os.makedirs(d)
    loc = {"date": date, "tag": repr([tag]), "save_result_path": d, "save_log_path": d + "/", "save_model_state_path": d + "/"}
    write_args(d, {**loc, **kv})
    return d


BASE = {"lr": "0.001", "weight_decay": "0.06", "epoch": "60", **CB.FIXED,
        **{k: f"/c/flickr25k_clip_tokens_s1_v6f/{k}" for k in CB.PATH_KEYS}}


def arm_kv(**over):
    kv = dict(BASE)
    kv.update({k: v.replace("/c/flickr25k_clip_tokens_s1_v6f/", "/c/flickr25k_clip_tokens_s1_v6f_pfx10/") for k, v in kv.items() if k in CB.PATH_KEYS})
    kv.update(CB.ARMVAL[ARM])
    kv.update(DB)
    kv.update(over)
    return {k: v for k, v in kv.items() if v is not None}


@pytest.fixture
def root(tmp_path, monkeypatch):
    r = tmp_path / "result"
    r.mkdir()
    monkeypatch.setattr(CB, "R", str(r))
    return str(r)


def pair(root, arm=None, ref=None, tag=TAG, reftag=REFTAG):
    d = make_run(root, tag, arm if arm is not None else arm_kv())
    e = make_run(root, reftag, ref if ref is not None else dict(BASE))
    return d, e


# ---------------- F1 ----------------

def test_f1_pass_fills_the_three_keys(root):
    d, e = pair(root)
    probs, filled = V2.args_ok_v2(d, e, ARM, TAG, REFTAG)
    assert probs == [] and filled == ["clip_text_suffix", "clip_text_suffix_lr", "train_clip_text_blocks"]


def test_f1_v1_rule_reproduces_the_recorded_failure(root):
    d, e = pair(root)
    assert CB.args_ok(d, e, ARM, TAG, REFTAG) == ["clip_text_suffix: arm 'False' vs CPD None", "clip_text_suffix_lr: arm '1e-05' vs CPD None",
                                                  "train_clip_text_blocks: arm '' vs CPD None"]
    assert ["  args: " + x for x in CB.args_ok(d, e, ARM, TAG, REFTAG)] == V2.FAILED["details"]


def test_f1_reference_holding_the_defaults_is_not_filled(root):
    d, e = pair(root, ref={**BASE, **DB})
    assert V2.args_ok_v2(d, e, ARM, TAG, REFTAG) == ([], [])


@pytest.mark.parametrize("k", list(DB))
def test_f1_refuses_a_key_missing_in_the_arm(root, k):
    d, e = pair(root, arm=arm_kv(**{k: None}))
    probs, _ = V2.args_ok_v2(d, e, ARM, TAG, REFTAG)
    assert f"{k}: missing in the arm's args.txt (the current parser writes it)" in probs


@pytest.mark.parametrize("k,v", [("clip_text_suffix", "True"), ("clip_text_suffix_lr", "2e-05"), ("train_clip_text_blocks", "10,11")])
def test_f1_refuses_a_non_default_arm_value(root, k, v):
    d, e = pair(root, arm=arm_kv(**{k: v}))
    probs, _ = V2.args_ok_v2(d, e, ARM, TAG, REFTAG)
    assert f"{k}={v!r} in the arm, expected the default-off value {DB[k]!r}" in probs


@pytest.mark.parametrize("k,v", [("clip_text_suffix", "True"), ("clip_text_suffix_lr", "2e-05"), ("train_clip_text_blocks", "10,11")])
def test_f1_refuses_a_conflicting_reference_value(root, k, v):
    d, e = pair(root, ref={**BASE, k: v})
    probs, filled = V2.args_ok_v2(d, e, ARM, TAG, REFTAG)
    assert f"{k}: the CPD reference holds {v!r}, which conflicts with the default-off value {DB[k]!r}" in probs and k not in filled


def test_f1_refuses_an_unrelated_new_arm_key(root):
    d, e = pair(root, arm=arm_kv(new_flag="x"))
    assert "new_flag: arm 'x' vs CPD None" in V2.args_ok_v2(d, e, ARM, TAG, REFTAG)[0]


def test_f1_refuses_a_reference_key_missing_in_the_arm(root):
    d, e = pair(root, ref={**BASE, "old_flag": "1"})
    assert "old_flag: arm None vs CPD '1'" in V2.args_ok_v2(d, e, ARM, TAG, REFTAG)[0]


def test_f1_refuses_other_arm_differences(root):
    d, e = pair(root, arm=arm_kv(weight_decay="0.06", lr="0.002"))
    probs = V2.args_ok_v2(d, e, ARM, TAG, REFTAG)[0]
    assert "weight_decay='0.06', expected '0.0'" in probs and "lr: arm '0.002' vs CPD '0.001'" in probs


@pytest.mark.parametrize("variant", ["pass", "new", "path", "fixed", "loc"])
def test_compare_args_equals_check_bb_args_ok(root, variant):
    arm = {"pass": arm_kv(), "new": arm_kv(new_flag="x"), "path": arm_kv(text_whiten_npz="/c/other"),
           "fixed": arm_kv(use_gumbel_softmax="True"), "loc": arm_kv()}[variant]
    d, e = pair(root, arm=arm)
    if variant == "loc":
        a = CB.args_raw(d); a["save_log_path"] = "/elsewhere/"; write_args(d, a)
    assert V2.compare_args(CB.args_raw(d), CB.args_raw(e), d, e, ARM, TAG, REFTAG) == CB.args_ok(d, e, ARM, TAG, REFTAG)


def test_f1_keys_are_not_check_bb_keys(root, monkeypatch):
    d, e = pair(root)
    monkeypatch.setitem(CB.ARMVAL, ARM, dict(CB.ARMVAL[ARM], clip_text_suffix="False"))
    with pytest.raises(AssertionError):
        V2.args_ok_v2(d, e, ARM, TAG, REFTAG)


# ---------------- run_checks_v2 (the real V1.run_checks, no checkpoint) ----------------

def wd_log(n=2):
    L = ["[clip-suffix] active: layer-10 prefix -> blocks 10-11", "[clip-suffix] init from verified snapshot x",
         "[clip-suffix] optimizer group: 32 tensors, 14,175,744 params @ lr=1e-05 weight_decay=0.0"]
    L += [f"[clip-suffix] epoch {e}: effective lr 1.000e-05, weight_decay 0.0" for e in range(n)]
    return "\n".join(L) + "\n"


def csv2(d):
    open(os.path.join(d, "log.csv"), "w").write("epoch,train_loss,val_loss\n0,1.0,2.0\n1,1.0,2.0\n")


def test_run_checks_v2_real_v1_path(root):
    d, e = pair(root); csv2(d)
    ok = V2.run_checks_v2(d, e, TAG, REFTAG, wd_log(), 2, [])
    assert ok[f"{TAG} {V2.ARGS_LABEL}"] is True and all(ok.values()) and f"{TAG} {V2.V1_ARGS_LABEL}" not in ok
    v1 = V2.V1.run_checks(d, e, TAG, REFTAG, wd_log(), 2, [])
    assert {k.replace(V2.ARGS_LABEL, V2.V1_ARGS_LABEL) for k in ok} == set(v1) and v1[f"{TAG} {V2.V1_ARGS_LABEL}"] is False
    assert CB.args_ok.__name__ == "args_ok"


def test_run_checks_v2_args_failure_is_false(root):
    d, e = pair(root, arm=arm_kv(clip_text_suffix=None)); csv2(d)
    assert V2.run_checks_v2(d, e, TAG, REFTAG, wd_log(), 2, [])[f"{TAG} {V2.ARGS_LABEL}"] is False


def test_run_checks_v2_restores_args_ok_on_error(root, monkeypatch):
    d, e = pair(root)
    orig = CB.args_ok

    def boom(*a):
        raise RuntimeError("x")
    monkeypatch.setattr(V2.V1, "run_checks", boom)
    with pytest.raises(RuntimeError):
        V2.run_checks_v2(d, e, TAG, REFTAG, "", 2, [])
    assert CB.args_ok is orig


# ---------------- F2 fixture ----------------

def pass_labels():
    return [f"check {i:02d}" for i in range(V2.FAILED["n_pass"])]


def write_failed_log(p, exp=V2.FAILED, labels=None, fail=None, details=None, extra=(), drop_tail=False):
    labels = pass_labels() if labels is None else labels
    L = list(exp["head"]) + [exp["cell_line"]] + list(exp["details"] if details is None else details)
    L += [f"[PASS] {x}" for x in labels[:3]] + list(exp["fail"] if fail is None else fail) + [f"[PASS] {x}" for x in labels[3:]]
    L += list(extra) + ([] if drop_tail else list(exp["tail"]))
    open(p, "w").write("\n".join(L) + "\n")


class Fx:
    pass


def build(tmp_path, root, monkeypatch):
    """a complete synthetic failed smoke: run dirs, smoke folder, status / tmux log, PIN + pin logs, the frozen inputs list."""
    f = Fx()
    f.rd, f.ref = pair(root)
    csv2(f.rd)
    ck = os.path.join(f.rd, "model_state_dict.pth"); open(ck, "wb").write(b"ckpt-bytes")
    json.dump({"checkpoint_sha256": sha(ck), "checkpoint_path": ck, "extra": {"tag": TAG}, "checkpoint_epoch_zero_based": 1,
               "stop_after_epoch": 1}, open(ck + ".runtime.json", "w"))
    so = tmp_path / "out" / "VB2D0_smoke"; so.mkdir(parents=True); so = str(so)
    cmdf = tmp_path / "smoke.cmd"; cmdf.write_text("python entry -- train_siglip2.py --tag X\n")
    open(os.path.join(so, "cells.txt"), "w").write(f"0|{TAG}\n")
    open(os.path.join(so, f"{TAG}.log"), "w").write("GPU=0\nCMD=python entry -- train_siglip2.py --tag X\nHEAD=x\nrc=0\n")
    open(os.path.join(so, "times.txt"), "w").write("start 1000\nend 1079\n")
    open(os.path.join(so, "jobs.txt"), "w").write("".join(f"flickr25k {k} {f.rd} {so}/{ARM}/{k} flickr25k_base_s42 {so}/decoder_calls.txt\n" for k in V2.SCORERS))
    open(os.path.join(so, "job_rc.txt"), "w").write("".join(f"0|{k} 16:4{i}:00\n" for i, k in enumerate(V2.SCORERS)))
    open(os.path.join(so, "decoder_calls.txt"), "w").write(f"0|{f.rd}\n")
    open(os.path.join(so, "scoring.log"), "w").write("")
    for k in V2.SCORERS:
        o = os.path.join(so, ARM, k); os.makedirs(o)
        body = {"usage": {"run": f.rd, "ckpt": "model_state_dict.pth"}, "near": {}}.get(k, {"result_dir": f.rd})
        json.dump(body, open(os.path.join(o, "flickr25k_base_s42.json"), "w"))
        open(os.path.join(o, "flickr25k_base_s42.log"), "w").write("[clip-suffix] active\n")
    os.makedirs(os.path.join(so, ARM, "near", "gstrat"))
    json.dump({"result_dir": f.rd}, open(os.path.join(so, ARM, "near", "gstrat", "flickr25k_base_s42.json"), "w"))
    st = tmp_path / "st"; st.mkdir()
    status = st / "v8bb_VB2D0_smoke.status"; status.write_text("\n".join(V2.FAILED["status"]) + "\n")
    log = st / "v8bb_VB2D0_smoke.log"; write_failed_log(str(log))
    pdir = tmp_path / "pinned"; pdir.mkdir()
    pinned = []
    for i in range(3):
        q = pdir / f"src{i}.py"; q.write_text(f"x = {i}\n"); pinned.append(str(q))
    pins = tmp_path / "PINS_BB_VB2D0.txt"; pins.write_text("".join(f"{sha(q)}  {q}\n" for q in pinned))
    logs = []
    for n in ("pre", "post"):
        q = tmp_path / f"smoke_{n}.log"; q.write_text("".join(f"{q2}: OK\n" for q2 in pinned)); logs.append(str(q))
    monkeypatch.setattr(V2, "PINS_V1_SHA", sha(str(pins)))
    monkeypatch.setattr(V2, "N_PINS_V1", 3)
    f.paths = dict(status=str(status), tmux_log=str(log), so=so, smoke_cmd=str(cmdf), pins_v1=str(pins), pin_logs=tuple(logs),
                   inputs=str(tmp_path / "RECOVERY_INPUTS_VB2D0.txt"), rec=str(tmp_path / "rec"))
    req = V2.required_inputs(f.paths, f.rd, f.ref)
    open(f.paths["inputs"], "w").write("".join(f"{sha(q)}  {q}\n" for q in req))
    f.so, f.ck, f.pinned = so, ck, pinned
    return f


@pytest.fixture
def fx(tmp_path, root, monkeypatch):
    return build(tmp_path, root, monkeypatch)


def fake_smoke_checks(f, labels=None, args_ok=True):
    labels = pass_labels() if labels is None else labels

    def g(so):
        ok = {x: True for x in labels}
        ok[f"{TAG} {V2.ARGS_LABEL}"] = args_ok
        return ok, 79, f.rd
    return g


# ---------------- failure identity ----------------

def test_failure_identity_pass(fx):
    probs, passes = V2.failure_identity(fx.paths["status"], fx.paths["tmux_log"])
    assert probs == [] and passes == pass_labels()


@pytest.mark.parametrize("lines,msg", [(["rc=0", "seconds=306", "end=2026-11-27 16:44:03"], "status "),
                                       (["rc=1", "seconds=12", "end=2026-11-27 18:00:00"], "status "),
                                       (["rc=1"], "status ")])
def test_failure_identity_refuses_other_status(fx, lines, msg):
    open(fx.paths["status"], "w").write("\n".join(lines) + "\n")
    assert any(p.startswith(msg) for p in V2.failure_identity(fx.paths["status"], fx.paths["tmux_log"])[0])


@pytest.mark.parametrize("kw,msg", [
    (dict(fail=V2.FAILED["fail"] + [f"[FAIL] {TAG} log.csv: exactly epochs 0..1"]), "[FAIL] lines"),
    (dict(fail=[f"[FAIL] {TAG} log.csv: exactly epochs 0..1"]), "[FAIL] lines"),
    (dict(fail=[]), "[FAIL] lines"),
    (dict(details=V2.FAILED["details"] + ["  args: weight_decay: arm '0.0' vs CPD '0.06'"]), "detail lines"),
    (dict(details=V2.FAILED["details"][:2]), "detail lines"),
    (dict(details=["  csv: epochs [] are not exactly 0..1"]), "detail lines"),
    (dict(labels=pass_labels()[:27]), "[PASS] lines"),
    (dict(labels=pass_labels()[:27] + ["check 00"]), "[PASS] lines"),
    (dict(extra=["Traceback (most recent call last):"]), "unexpected line"),
    (dict(drop_tail=True), "tmux log tail"),
])
def test_failure_identity_refuses_other_logs(fx, kw, msg):
    write_failed_log(fx.paths["tmux_log"], **kw)
    assert any(msg in p for p in V2.failure_identity(fx.paths["status"], fx.paths["tmux_log"])[0]), kw


def test_failure_identity_refuses_other_head(fx):
    exp = dict(V2.FAILED, head=[V2.FAILED["head"][0], V2.FAILED["head"][1].replace("smoke VB2D0 0", "smoke VB2D0 3")])
    write_failed_log(fx.paths["tmux_log"], exp=exp)
    assert any("tmux log head" in p for p in V2.failure_identity(fx.paths["status"], fx.paths["tmux_log"])[0])


def test_failure_identity_refuses_missing_cell_line(fx):
    write_failed_log(fx.paths["tmux_log"], exp=dict(V2.FAILED, cell_line=f"=== {TAG} rc=1 2026-11-27 16:40:30"))
    assert any("the cell line" in p for p in V2.failure_identity(fx.paths["status"], fx.paths["tmux_log"])[0])


def test_failure_identity_missing_log(fx):
    os.remove(fx.paths["tmux_log"])
    assert any("missing" in p for p in V2.failure_identity(fx.paths["status"], fx.paths["tmux_log"])[0])


# ---------------- output link ----------------

def test_outputs_link_pass(fx):
    assert V2.outputs_link(fx.so, fx.rd, fx.paths["smoke_cmd"]) == []


def _w(p, s):
    open(p, "w").write(s)


@pytest.mark.parametrize("mut,msg", [
    (lambda f: _w(os.path.join(f.so, "cells.txt"), f"1|{TAG}\n"), "cells.txt"),
    (lambda f: _w(os.path.join(f.so, f"{TAG}.log"), "GPU=0\nCMD=python other\nrc=0\n"), "CMD= line"),
    (lambda f: _w(os.path.join(f.so, f"{TAG}.log"), "GPU=3\nCMD=python entry -- train_siglip2.py --tag X\nrc=0\n"), "first line"),
    (lambda f: _w(os.path.join(f.so, f"{TAG}.log"), "GPU=0\nCMD=python entry -- train_siglip2.py --tag X\nrc=1\n"), "rc lines"),
    (lambda f: os.remove(os.path.join(f.so, "times.txt")), "times.txt"),
    (lambda f: _w(os.path.join(f.so, "jobs.txt"), "flickr25k mideval /x\n"), "jobs.txt"),
    (lambda f: _w(os.path.join(f.so, "job_rc.txt"), "".join(f"{int(k == 'near')}|{k} 16:40:00\n" for k in V2.SCORERS)), "job_rc.txt"),
    (lambda f: _w(os.path.join(f.so, "job_rc.txt"), "".join(f"0|{k} 16:40:00\n" for k in V2.SCORERS[:4])), "job_rc.txt"),
    (lambda f: _w(os.path.join(f.so, "decoder_calls.txt"), "0|/other/run\n"), "decoder_calls.txt"),
    (lambda f: json.dump({"result_dir": "/other/run"}, open(os.path.join(f.so, ARM, "mideval", "flickr25k_base_s42.json"), "w")), "mideval: output does not name"),
    (lambda f: json.dump({"result_dir": "/other/run"}, open(os.path.join(f.so, ARM, "near", "gstrat", "flickr25k_base_s42.json"), "w")), "near: output does not name"),
    (lambda f: os.remove(os.path.join(f.so, ARM, "collision", "flickr25k_base_s42.json")), "collision: output missing"),
    (lambda f: os.remove(os.path.join(f.so, ARM, "decoding", "flickr25k_base_s42.log")), "decoding: json or log missing"),
    (lambda f: json.dump({"run": f.rd, "ckpt": "epoch_ckpt/e004/model_state_dict.pth"}, open(os.path.join(f.so, ARM, "usage", "flickr25k_base_s42.json"), "w")), "usage: not the final"),
    (lambda f: _w(os.path.join(f.so, "smoke_ok.json"), "{}"), "v1 smoke_ok.json exists"),
    (lambda f: open(f.ck, "ab").write(b"x"), "checkpoint bytes differ"),
    (lambda f: json.dump(dict(json.load(open(f.ck + ".runtime.json")), extra={"tag": "other"}), open(f.ck + ".runtime.json", "w")), "names another"),
    (lambda f: json.dump(dict(json.load(open(f.ck + ".runtime.json")), checkpoint_epoch_zero_based=0), open(f.ck + ".runtime.json", "w")), "epoch is not"),
])
def test_outputs_link_refusals(fx, mut, msg):
    mut(fx)
    probs = V2.outputs_link(fx.so, fx.rd, fx.paths["smoke_cmd"])
    assert any(msg in p for p in probs), (msg, probs)


# ---------------- PIN and recovery inputs ----------------

def test_pins_check_pass(fx):
    assert V2.pins_check(fx.paths["pins_v1"], fx.paths["pin_logs"]) == []


def test_pins_check_refuses_changed_pinned_file(fx):
    open(fx.pinned[1], "a").write("y = 1\n")
    assert any("pinned file(s) changed" in p for p in V2.pins_check(fx.paths["pins_v1"], fx.paths["pin_logs"]))


def test_pins_check_refuses_other_pin(fx, monkeypatch):
    monkeypatch.setattr(V2, "PINS_V1_SHA", "0" * 64)
    assert any("is not" in p for p in V2.pins_check(fx.paths["pins_v1"], fx.paths["pin_logs"]))


def test_pins_check_refuses_count(fx, monkeypatch):
    monkeypatch.setattr(V2, "N_PINS_V1", 4)
    assert any("entries, expected" in p for p in V2.pins_check(fx.paths["pins_v1"], fx.paths["pin_logs"]))


@pytest.mark.parametrize("which", [0, 1])
def test_pins_check_refuses_a_bad_pin_log(fx, which):
    q = fx.paths["pin_logs"][which]
    open(q, "w").write(open(q).read().replace(": OK", ": FAILED", 1))
    assert any("pin logs" in p for p in V2.pins_check(fx.paths["pins_v1"], fx.paths["pin_logs"]))


def test_inputs_check_pass(fx):
    assert V2.inputs_check(fx.paths, fx.rd, fx.ref) == []


def test_inputs_check_refuses_changed_input(fx):
    open(os.path.join(fx.so, "scoring.log"), "w").write("late\n")
    assert any("recovery input(s) changed" in p for p in V2.inputs_check(fx.paths, fx.rd, fx.ref))


def test_inputs_check_refuses_unlisted_file(fx):
    open(os.path.join(fx.rd, "new_file.txt"), "w").write("x")
    assert any("!= required set" in p for p in V2.inputs_check(fx.paths, fx.rd, fx.ref))


def test_inputs_check_refuses_malformed_list(fx):
    open(fx.paths["inputs"], "a").write("not a sha line\n")
    assert any("malformed" in p for p in V2.inputs_check(fx.paths, fx.rd, fx.ref))


def test_preflight_pass(fx):
    ok, passes = V2.preflight(fx.paths)
    assert all(ok.values()) and len(ok) == 5 and passes == pass_labels()


def test_preflight_refuses_a_reference_that_holds_the_keys(tmp_path, root, monkeypatch):
    f = build(tmp_path, root, monkeypatch)
    write_args(f.ref, {**CB.args_raw(f.ref), **DB})
    req = V2.required_inputs(f.paths, f.rd, f.ref)
    open(f.paths["inputs"], "w").write("".join(f"{sha(q)}  {q}\n" for q in req))
    ok, _ = V2.preflight(f.paths)
    assert [k for k, v in ok.items() if not v] == [k for k in ok if k.startswith("F1 args")]


# ---------------- whole path: recover -> resolve ----------------

def recovered(fx, monkeypatch):
    monkeypatch.setattr(V2, "smoke_checks_v2", fake_smoke_checks(fx))
    assert V2.recover_smoke(fx.paths) == 0
    return os.path.join(fx.paths["rec"], "smoke_ok_v2.json"), os.path.join(fx.paths["rec"], "recovery_manifest.json")


def test_recover_then_resolve_pass(fx, monkeypatch):
    p, m = recovered(fx, monkeypatch)
    j = json.load(open(p))
    assert j["schema"] == V2.SCHEMA_OK and j["recovery"] is True and all(j["checks"].values())
    assert j["guards_s"] == V2.guards_of(79) and j["recovery_manifest_sha256"] == sha(m)
    man = json.load(open(m))
    assert man["failed_smoke"]["stays_recorded_as_failed"] is True and "RECOVERY SNAPSHOT" in man["digest_scope"]
    assert set(os.listdir(fx.paths["rec"])) == {"attempt.json", "recovery_manifest.json", "smoke_ok_v2.json"}
    assert not os.path.exists(os.path.join(fx.so, "smoke_ok.json")) and not os.path.exists(os.path.join(fx.so, "smoke_ok_v2.json"))
    path, probs = V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)
    assert path == p and probs == []


def test_recover_runs_once(fx, monkeypatch):
    recovered(fx, monkeypatch)
    assert V2.recover_smoke(fx.paths) == 2


def test_recover_failed_attempt_writes_only_the_marker_and_cannot_rerun(fx, monkeypatch):
    open(fx.paths["status"], "w").write("rc=0\n")
    monkeypatch.setattr(V2, "smoke_checks_v2", fake_smoke_checks(fx))
    assert V2.recover_smoke(fx.paths) == 1
    assert os.listdir(fx.paths["rec"]) == ["attempt.json"]
    assert V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[0] is None
    assert V2.recover_smoke(fx.paths) == 2


def test_recover_refuses_a_failing_v2_check(fx, monkeypatch):
    monkeypatch.setattr(V2, "smoke_checks_v2", fake_smoke_checks(fx, args_ok=False))
    assert V2.recover_smoke(fx.paths) == 1 and os.listdir(fx.paths["rec"]) == ["attempt.json"]


def test_recover_refuses_a_different_check_set(fx, monkeypatch):
    monkeypatch.setattr(V2, "smoke_checks_v2", fake_smoke_checks(fx, labels=pass_labels()[:27] + ["a new check"]))
    assert V2.recover_smoke(fx.paths) == 1 and os.listdir(fx.paths["rec"]) == ["attempt.json"]


def _edit(p, **kv):
    j = json.load(open(p)); j.update(kv); json.dump(j, open(p, "w"))


@pytest.mark.parametrize("body", ["{}", "[]", "null", "false", "0", '""', "", "{not json"])
def test_resolve_refuses_empty_or_falsy(fx, monkeypatch, body):
    p, _ = recovered(fx, monkeypatch)
    open(p, "w").write(body)
    path, probs = V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)
    assert path is None and probs == ["smoke_ok_v2.json missing, unreadable, empty or not an object"]


def test_resolve_refuses_missing(fx, monkeypatch):
    p, _ = recovered(fx, monkeypatch)
    os.remove(p)
    assert V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[0] is None


def _edit_ok_keep_manifest(p, **kv):
    """edit smoke_ok_v2 only (its manifest pointer stays valid)"""
    _edit(p, **kv)


@pytest.mark.parametrize("kv,msg", [
    (dict(schema="vb2d0_smoke_ok/1"), "schema / arm / recovery"), (dict(arm="VB2"), "schema / arm / recovery"),
    (dict(recovery=False), "schema / arm / recovery"), (dict(recovery="true"), "schema / arm / recovery"),
    (dict(checks={}), "not every check is True"), (dict(checks={"a": True, "b": False}), "not every check is True"),
    (dict(checks={"a": 1}), "not every check is True"),
    (dict(guards_s={"coco_T10W15": 60, "nus_base": 3600, "flickr25k_base": 3600}), "guards"),
    (dict(guards_s={"coco_T10W15": 3600}), "guards"), (dict(guards_s=[3600]), "guards"),
    (dict(guards_s={"coco_T10W15": True, "nus_base": 3600, "flickr25k_base": 3600}), "guards"),
    (dict(recovery_manifest_sha256="0" * 64), "recovery_manifest.json missing"), (dict(recovery_manifest="/elsewhere.json"), "recovery_manifest.json missing"),
    (dict(checker_v2_sha256="0" * 64), "another checker version"), (dict(pins_v1_sha256="0" * 64), "another PIN recorded"),
    (dict(recovery_inputs_sha256="0" * 64), "another recovery-input list"),
])
def test_resolve_refuses_bad_fields(fx, monkeypatch, kv, msg):
    p, _ = recovered(fx, monkeypatch)
    _edit_ok_keep_manifest(p, **kv)
    path, probs = V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)
    assert path is None and any(msg in x for x in probs), (kv, probs)


def test_resolve_refuses_changed_manifest(fx, monkeypatch):
    _, m = recovered(fx, monkeypatch)
    _edit(m, arm="VB2")
    assert any("recovery_manifest.json missing" in x for x in V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[1])


def test_resolve_refuses_wrong_manifest_schema(fx, monkeypatch):
    p, m = recovered(fx, monkeypatch)
    _edit(m, schema="other/1")
    _edit(p, recovery_manifest_sha256=sha(m))
    assert any("manifest schema" in x for x in V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[1])


def test_resolve_refuses_manifest_with_other_digests(fx, monkeypatch):
    p, m = recovered(fx, monkeypatch)
    j = json.load(open(m)); k = sorted(j["files_sha256"])[0]; j["files_sha256"][k] = "0" * 64; json.dump(j, open(m, "w"))
    _edit(p, recovery_manifest_sha256=sha(m))
    assert any("file digests differ" in x for x in V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[1])


def test_resolve_refuses_manifest_with_other_status_sha(fx, monkeypatch):
    p, m = recovered(fx, monkeypatch)
    _edit(m, source_status_sha256="0" * 64)
    _edit(p, recovery_manifest_sha256=sha(m))
    assert any("status or tmux log changed since the recovery" in x for x in V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[1])


def test_resolve_refuses_manifest_with_other_checker(fx, monkeypatch):
    p, m = recovered(fx, monkeypatch)
    _edit(m, checker_v2_sha256="0" * 64)
    _edit(p, recovery_manifest_sha256=sha(m))
    assert any("another checker version" in x for x in V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[1])


def test_resolve_refuses_an_unrelated_rc1_status_file(fx, monkeypatch, tmp_path):
    recovered(fx, monkeypatch)
    other = tmp_path / "v8bb_other.status"; other.write_text("rc=1\nseconds=306\nend=2026-11-27 16:44:03\n")
    path, probs = V2.resolve_smoke_ok_v2(str(other), fx.paths)
    assert path is None and any("is not the failed smoke's status file" in x for x in probs)


def test_resolve_refuses_the_status_rewritten_to_another_rc1(fx, monkeypatch):
    recovered(fx, monkeypatch)
    open(fx.paths["status"], "w").write("rc=1\nseconds=12\nend=2026-11-28 09:00:00\n")
    probs = V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[1]
    assert any(x.startswith("failure identity: status") for x in probs) and any("status or tmux log changed" in x for x in probs)


def test_resolve_refuses_another_failure_cause(fx, monkeypatch):
    recovered(fx, monkeypatch)
    write_failed_log(fx.paths["tmux_log"], fail=[f"[FAIL] {TAG} log.csv: exactly epochs 0..1"])
    probs = V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[1]
    assert any(x.startswith("failure identity: [FAIL] lines") for x in probs) and any("status or tmux log changed" in x for x in probs)


def test_resolve_refuses_incomplete_outputs(fx, monkeypatch):
    recovered(fx, monkeypatch)
    os.remove(os.path.join(fx.so, ARM, "near", "flickr25k_base_s42.log"))
    probs = V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[1]
    assert any(x.startswith("output link: near: json or log missing") for x in probs)
    assert any(x.startswith("recovery inputs:") for x in probs) and any("file digests differ" in x for x in probs)


def test_resolve_refuses_a_changed_checkpoint(fx, monkeypatch):
    recovered(fx, monkeypatch)
    open(fx.ck, "ab").write(b"z")
    probs = V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[1]
    assert any("checkpoint bytes differ" in x for x in probs) and any(x.startswith("recovery inputs:") for x in probs)


def test_resolve_refuses_a_changed_source(fx, monkeypatch):
    recovered(fx, monkeypatch)
    open(fx.pinned[0], "a").write("z = 2\n")
    assert any(x.startswith("PIN:") for x in V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[1])


def test_resolve_refuses_another_checker_now(fx, monkeypatch):
    recovered(fx, monkeypatch)
    real = V2.sha
    monkeypatch.setattr(V2, "sha", lambda q: "f" * 64 if os.path.realpath(q) == os.path.realpath(V2.__file__) else real(q))
    assert any("another checker version" in x for x in V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[1])


def test_resolve_refuses_a_v1_smoke_ok_appearing(fx, monkeypatch):
    recovered(fx, monkeypatch)
    open(os.path.join(fx.so, "smoke_ok.json"), "w").write('{"arm": "VB2D0"}')
    assert any("v1 smoke_ok.json exists" in x for x in V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[1])


def test_resolve_refuses_a_changed_command_file(fx, monkeypatch):
    recovered(fx, monkeypatch)
    open(fx.paths["smoke_cmd"], "w").write("python entry -- train_siglip2.py --tag Y\n")
    assert any("CMD= line differs" in x for x in V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[1])


# ---------------- wiring of the real files ----------------

def test_runner_names_match_the_checker():
    s = open(os.path.join(HERE, "run_vb2d0_v3.sh")).read()
    assert f"REC={V2.P['rec']}" in s.replace("$O", V2.D0) and f"SMOKE_SESSION={V2.SESSION}" in s
    assert "--resolve-smoke-ok-v2 $ST/$SMOKE_SESSION.status" in s and "--check-cells-v2 $ARM" in s and "CHK=$O/check_vb2d0_v3.py" in s
    assert "PINS_BB_VB2D0_v3.txt" in s and "RECOVERY_INPUTS_VB2D0.txt" in s


def test_real_constants():
    assert V2.P["status"].endswith("stageV8/r7_checks/tmux/v8bb_VB2D0_smoke.status") and V2.P["so"] == os.path.join(V2.D0, "out", "VB2D0_smoke")
    assert V2.FAILED["details"] == ["  args: " + x for x in ("clip_text_suffix: arm 'False' vs CPD None", "clip_text_suffix_lr: arm '1e-05' vs CPD None",
                                                             "train_clip_text_blocks: arm '' vs CPD None")]
    assert V2.SCORERS == CB.SCORERS and len(V2.FAILED["fail"]) == 1


# ---------------- v3 (supervision review of 0f02e20a) ----------------

def counting(fx):
    calls = []
    g = fake_smoke_checks(fx)

    def h(so):
        calls.append(so)
        return g(so)
    return h, calls


def _break_identity(f):
    open(f.paths["status"], "w").write("rc=0\n")


def _break_link(f):
    open(os.path.join(f.so, "cells.txt"), "w").write(f"1|{TAG}\n")


def _break_pin(f):
    open(f.pinned[2], "a").write("q = 3\n")


def _break_inputs(f):
    open(os.path.join(f.rd, "late_file.txt"), "w").write("x")


def _break_f1(f):
    a = CB.args_raw(f.rd); a.pop("clip_text_suffix"); write_args(f.rd, a)


@pytest.mark.parametrize("brk,label", [(_break_identity, 0), (_break_link, 1), (_break_pin, 2), (_break_inputs, 3), (_break_f1, 4)])
def test_v3_a_failing_preflight_item_stops_before_the_smoke_checks(fx, monkeypatch, brk, label):
    brk(fx)
    ok, _ = V2.preflight(fx.paths)
    assert ok[V2.PRE_LABELS[label]] is False
    h, calls = counting(fx)
    monkeypatch.setattr(V2, "smoke_checks_v2", h)
    assert V2.recover_smoke(fx.paths) == 1 and calls == [] and os.listdir(fx.paths["rec"]) == ["attempt.json"]
    assert V2.recover_smoke(fx.paths) == 2 and calls == []


@pytest.mark.parametrize("res", [({}, None), ({"a": 1}, None), ({"a": "True"}, None), ({"a": True, "b": None}, None), ([], None)])
def test_v3_preflight_must_be_nonempty_literal_true(fx, monkeypatch, res):
    h, calls = counting(fx)
    monkeypatch.setattr(V2, "smoke_checks_v2", h)
    monkeypatch.setattr(V2, "preflight", lambda paths, exp=V2.FAILED: (res[0], pass_labels()))
    assert V2.recover_smoke(fx.paths) == 1 and calls == [] and os.listdir(fx.paths["rec"]) == ["attempt.json"]


def test_v3_preflight_true_runs_the_smoke_checks_once(fx, monkeypatch):
    h, calls = counting(fx)
    monkeypatch.setattr(V2, "smoke_checks_v2", h)
    assert V2.recover_smoke(fx.paths) == 0 and calls == [fx.so]


def test_v3_success_writes_exactly_the_completion_set(fx, monkeypatch):
    p, _ = recovered(fx, monkeypatch)
    c = json.load(open(p))["checks"]
    assert set(c) == V2.expected_checks(pass_labels()) and len(c) == 5 + 28 + 1 + 1
    assert V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths) == (p, [])


def test_v3_writer_refuses_an_unexpected_check(fx, monkeypatch):
    real = V2.preflight
    monkeypatch.setattr(V2, "preflight", lambda paths, exp=V2.FAILED: ({**real(paths, exp)[0], "an extra check": True}, real(paths, exp)[1]))
    monkeypatch.setattr(V2, "smoke_checks_v2", fake_smoke_checks(fx))
    assert V2.recover_smoke(fx.paths) == 1 and os.listdir(fx.paths["rec"]) == ["attempt.json"]


SETMSG = "check set is not the exact completion set"


def test_v3_resolve_refuses_an_all_true_subset(fx, monkeypatch):
    p, _ = recovered(fx, monkeypatch)
    j = json.load(open(p)); j["checks"].pop(V2.PRE_LABELS[2]); json.dump(j, open(p, "w"))
    path, probs = V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)
    assert path is None and all(j["checks"].values()) and any(SETMSG in x for x in probs)


def test_v3_resolve_refuses_an_unexpected_check(fx, monkeypatch):
    p, _ = recovered(fx, monkeypatch)
    j = json.load(open(p)); j["checks"]["something else"] = True; json.dump(j, open(p, "w"))
    path, probs = V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)
    assert path is None and any(SETMSG in x for x in probs)


def test_v3_resolve_refuses_a_renamed_check(fx, monkeypatch):
    p, _ = recovered(fx, monkeypatch)
    j = json.load(open(p)); j["checks"]["check 99"] = j["checks"].pop("check 05"); json.dump(j, open(p, "w"))
    assert any(SETMSG in x for x in V2.resolve_smoke_ok_v2(fx.paths["status"], fx.paths)[1])


def test_v3_expected_set_is_computed_from_the_log_not_from_smoke_ok():
    ex = V2.expected_checks(pass_labels())
    assert set(V2.PRE_LABELS) <= ex and V2.CONSIST_LABEL in ex and f"{TAG} {V2.ARGS_LABEL}" in ex and len(ex) == 35


def test_v3_recheck_label_itself_fails_on_a_different_check_set(fx, monkeypatch, capsys):
    # (run 1 of the v3 battery missed C45: the writer exact-set check also refuses this case, so rc 1 alone cannot show the recheck item)
    monkeypatch.setattr(V2, "smoke_checks_v2", fake_smoke_checks(fx, labels=pass_labels()[:27] + ["a new check"]))
    assert V2.recover_smoke(fx.paths) == 1
    out = capsys.readouterr().out
    assert f"[FAIL] {V2.CONSIST_LABEL}" in out and os.listdir(fx.paths["rec"]) == ["attempt.json"]
