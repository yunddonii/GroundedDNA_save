"""Tests for gen_tcrt.py / check_tcrt.py on synthetic run directories (tmp_path only; the real result/ is only READ, for the reference
args.txt of the 10-22 base runs and the frozen commands)."""
import hashlib
import json
import os
import shutil
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import check_tcrt as C  # noqa: E402
import gen_tcrt as G  # noqa: E402

SUF = C.SUF


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def set_line(lines, key, value):
    """Rewrite one args.txt line keeping the writer's fixed width (key + dashes + value right-aligned)."""
    out = []
    for l in lines:
        if l.startswith(key + "-"):
            width = len(l)
            l = key + "-" * max(1, width - len(key) - len(value)) + value
        out.append(l)
    return out


def make_run(res, tag, seed, arm, stop=44, mutate=None, date="261126"):
    d = os.path.join(res, f"{date}+mscoco_setting1_{tag}{SUF}")
    os.makedirs(d)
    lines = open(C.REF[seed]).read().splitlines()
    lines = set_line(lines, "tag", f"['{tag}']")
    lines = set_line(lines, "date", date)
    lines = set_line(lines, "stop_after_epoch", str(stop))
    if arm == "TC26":
        lines = set_line(lines, C.FLAGKEY, "centered")
    if mutate:
        lines = mutate(lines)
    open(os.path.join(d, "args.txt"), "w").write("\n".join(lines) + "\n")
    hdr = "epoch,train_loss,train_x,eval_mAP_at_R\n"
    body = "".join(f"{e},{1.0 + e},0.5,{'0.6' if e == stop else ''}\n" for e in range(stop + 1))
    open(os.path.join(d, "log.csv"), "w").write(hdr + body)

    def ck(p, ep):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        torch.save({"w": torch.full((3,), float(ep)), "epoch_note": int(ep)}, p)
        json.dump({"checkpoint_epoch_zero_based": ep, "checkpoint_sha256": sha(p)}, open(p + ".runtime.json", "w"))
    ck(os.path.join(d, "model_state_dict.pth"), stop)
    for e in range(4, stop + 1, 5):
        ck(os.path.join(d, "epoch_ckpt", f"e{e:03d}", "model_state_dict.pth"), e)
    return d


def make_log(logdir, tag, rc=0, text=None):
    os.makedirs(logdir, exist_ok=True)
    open(os.path.join(logdir, "cells.txt"), "a").write(f"{rc}|{tag}\n")
    open(os.path.join(logdir, tag + ".log"), "w").write(text if text is not None else C.ROUTE_LINE + " result_root=x\nrc=0\n")


@pytest.fixture
def env(tmp_path):
    res, wt, logd = tmp_path / "res", tmp_path / "wt", tmp_path / "log"
    for p in (res, wt, logd):
        p.mkdir()
    return str(res), str(wt), str(logd)


def run(env, tag, seed=42, arm="TC26", stop=44, **kw):
    res, wt, logd = env
    return C.check_run(tag, seed, arm, stop, logd, res, wt)


# ---------------- gen_tcrt ----------------

def test_gen_commands_and_check_pass():
    cmds = G.commands()
    assert len(cmds) == 7 and G.smoke_tag() in cmds
    assert G.check(cmds) == 0


def test_gen_check_fails_on_tampered_command(tmp_path, monkeypatch):
    shutil.copytree(os.path.join(HERE, "cmds"), tmp_path / "cmds")
    p = tmp_path / "cmds" / (G.tag("TC26", 43) + ".cmd")
    p.write_text(p.read_text().replace("--lambda_wasserstein 0.05", "--lambda_wasserstein 0.15"))
    monkeypatch.setattr(G, "HERE", str(tmp_path))
    assert G.check(G.commands()) == 1


def test_gen_refuses_changed_frozen_source(monkeypatch):
    monkeypatch.setitem(G.SRC_SHA, 44, "0" * 64)
    with pytest.raises(AssertionError):
        G.load(44)


def test_gen_tc_differs_from_base_by_flag_only():
    c = G.commands()
    b, t = c[G.tag("B26", 42)].split(), c[G.tag("TC26", 42)].split()
    t[t.index("--tag") + 1] = G.tag("B26", 42)
    assert t == b + G.FLAG


# ---------------- check_run ----------------

def test_run_pass_tc_and_base(env):
    for arm in ("TC26", "B26"):
        tag = G.tag(arm, 42)
        make_run(env[0], tag, 42, arm)
        make_log(env[2], tag)
        ok, d, new = run(env, tag, arm=arm)
        assert all(ok.values()), [k for k, v in ok.items() if not v]


@pytest.mark.parametrize("case", ["rc", "nolog", "traceback", "noroute", "two_dirs", "wt_dir", "missing_key", "other_key",
                                  "flag_wrong", "gumbel", "seed", "stop", "epochs", "nonfinite", "eval_nan", "ck_bytes",
                                  "ck_epoch", "ck_missing", "rt_missing", "root_content"])
def test_run_failures(env, case):
    res, wt, logd = env
    tag = G.tag("TC26", 42)
    mut = None
    if case == "missing_key":
        mut = lambda L: [l for l in L if not l.startswith("lambda_codon_joint-")]
    elif case == "other_key":
        mut = lambda L: set_line(L, "lambda_codon_joint", "0.05")
    elif case == "flag_wrong":
        mut = lambda L: set_line(L, C.FLAGKEY, "raw")
    elif case == "gumbel":
        mut = lambda L: set_line(L, "use_gumbel_softmax", "True")
    elif case == "seed":
        mut = lambda L: set_line(L, "random_seed", "43")
    d = make_run(res, tag, 42, "TC26", mutate=mut)
    make_log(logd, tag, rc=1 if case == "rc" else 0,
             text={"traceback": C.ROUTE_LINE + "\nTraceback (most recent call last):\n", "noroute": "rc=0\n"}.get(case))
    if case == "nolog":
        os.remove(os.path.join(logd, tag + ".log"))
    if case == "two_dirs":
        make_run(res, tag, 42, "TC26", date="261127")
    if case == "wt_dir":
        os.makedirs(os.path.join(wt, f"261126+mscoco_setting1_{tag}{SUF}"))
    if case == "stop":
        open(os.path.join(d, "args.txt"), "w").write("\n".join(set_line(open(os.path.join(d, "args.txt")).read().splitlines(), "stop_after_epoch", "43")) + "\n")
    if case == "epochs":
        L = open(os.path.join(d, "log.csv")).read().splitlines(); del L[5]; open(os.path.join(d, "log.csv"), "w").write("\n".join(L) + "\n")
    if case == "nonfinite":
        L = open(os.path.join(d, "log.csv")).read().splitlines(); L[3] = "2,nan,0.5,"; open(os.path.join(d, "log.csv"), "w").write("\n".join(L) + "\n")
    if case == "eval_nan":
        L = open(os.path.join(d, "log.csv")).read().splitlines(); L[-1] = "44,45.0,0.5,nan"; open(os.path.join(d, "log.csv"), "w").write("\n".join(L) + "\n")
    if case == "ck_bytes":
        open(os.path.join(d, "epoch_ckpt", "e019", "model_state_dict.pth"), "ab").write(b"x")
    if case == "ck_epoch":
        p = os.path.join(d, "epoch_ckpt", "e029", "model_state_dict.pth.runtime.json"); j = json.load(open(p)); j["checkpoint_epoch_zero_based"] = 30; json.dump(j, open(p, "w"))
    if case == "ck_missing":
        shutil.rmtree(os.path.join(d, "epoch_ckpt", "e044"))
    if case == "rt_missing":
        os.remove(os.path.join(d, "model_state_dict.pth.runtime.json"))
    if case == "root_content":                     # root re-saved with other tensors AND a matching sidecar: only check_equal can see it
        p = os.path.join(d, "model_state_dict.pth"); torch.save({"w": torch.zeros(3), "epoch_note": 44}, p)
        json.dump({"checkpoint_epoch_zero_based": 44, "checkpoint_sha256": sha(p)}, open(p + ".runtime.json", "w"))
    ok, _, _ = run(env, tag)
    assert not all(ok.values()), case


def test_run_new_keys_listed_not_failed(env):
    tag = G.tag("B26", 43)
    make_run(env[0], tag, 43, "B26", mutate=lambda L: L + ["zz_new_flag" + "-" * 80 + "off"])
    make_log(env[2], tag)
    ok, d, new = C.check_run(tag, 43, "B26", 44, env[2], env[0], env[1])
    assert all(ok.values()) and new == ["zz_new_flag"]


# ---------------- smoke / cells ----------------

def tau_ok(logd, passed=True, record_dir=None):
    json.dump({"record": os.path.join(record_dir or logd, "harness_e004.pt"), "pass": passed}, open(os.path.join(logd, "tau_evidence.json"), "w"))


@pytest.mark.parametrize("case", ["missing", "false", "elsewhere"])
def test_smoke_needs_tau_evidence(env, tmp_path, case):
    res, wt, logd = env
    tag = G.smoke_tag()
    make_run(res, tag, 42, "TC26", stop=G.SMOKE_STOP)
    make_log(logd, tag)
    open(os.path.join(logd, "times.txt"), "w").write("start 1000\nend 1400\n")
    if case == "false":
        tau_ok(logd, passed=False)
    elif case == "elsewhere":
        tau_ok(logd, record_dir=str(tmp_path))
    assert C.smoke(logd, res, wt) == 1 and not os.path.exists(os.path.join(logd, "smoke_ok.json"))

def test_smoke_guard_and_write_once(env):
    res, wt, logd = env
    tag = G.smoke_tag()
    make_run(res, tag, 42, "TC26", stop=G.SMOKE_STOP)
    make_log(logd, tag)
    open(os.path.join(logd, "times.txt"), "w").write("start 1000\nend 1400\n")
    tau_ok(logd)
    orig = C.check_run
    rc = C.smoke(logd, res, wt)
    assert rc == 0
    j = json.load(open(os.path.join(logd, "smoke_ok.json")))
    assert j["smoke_wall_s"] == 400 and j["guard_s"] == 10800       # 3 x 45 x 400 / 5 = 10,800
    assert C.smoke(logd, res, wt) == 2                              # written once
    assert C.check_run is orig


@pytest.mark.parametrize("times", ["start 1000\nend 1005\n", "start 1000\nend 9000\n", "start 1000\n", ""])
def test_smoke_wall_out_of_range_fails(env, times):
    res, wt, logd = env
    tag = G.smoke_tag()
    make_run(res, tag, 42, "TC26", stop=G.SMOKE_STOP)
    make_log(logd, tag)
    open(os.path.join(logd, "times.txt"), "w").write(times)
    tau_ok(logd)
    assert C.smoke(logd, res, wt) == 1 and not os.path.exists(os.path.join(logd, "smoke_ok.json"))


def test_smoke_guard_floor(env):
    res, wt, logd = env
    tag = G.smoke_tag()
    make_run(res, tag, 42, "TC26", stop=G.SMOKE_STOP)
    make_log(logd, tag)
    open(os.path.join(logd, "times.txt"), "w").write("start 0\nend 60\n")
    tau_ok(logd)
    assert C.smoke(logd, res, wt) == 0
    assert json.load(open(os.path.join(logd, "smoke_ok.json")))["guard_s"] == 7200


def _all_cells(env, mutate_tag=None, mutate=None):
    res, wt, logd = env
    for s in G.SEEDS:
        for a in ("B26", "TC26"):
            t = G.tag(a, s)
            make_run(res, t, s, a, mutate=mutate if t == mutate_tag else None)
            make_log(logd, t)


def test_cells_pass_and_write_once(env):
    _all_cells(env)
    assert C.cells(env[2], env[0], env[1]) == 0
    assert C.cells(env[2], env[0], env[1]) == 2


def test_cells_extra_arm_difference_fails(env):
    # TC26 s44 also changes a key that the 10-22 reference does not hold -> same key set fails? No: a NEW key only in TC26
    _all_cells(env, G.tag("TC26", 44), lambda L: L + ["zz_only_tc" + "-" * 80 + "on"])
    assert C.cells(env[2], env[0], env[1]) == 1


def test_cells_missing_arm_fails(env):
    _all_cells(env)
    shutil.rmtree([os.path.join(env[0], d) for d in os.listdir(env[0]) if G.tag("B26", 43) in d][0])
    assert C.cells(env[2], env[0], env[1]) == 1


def test_cells_new_key_different_value_between_arms_fails(env):
    res, wt, logd = env
    for s in G.SEEDS:
        for a in ("B26", "TC26"):
            t = G.tag(a, s)
            v = "on" if (a == "TC26" and s == 42) else "off"
            make_run(res, t, s, a, mutate=lambda L, v=v: L + ["zz_parser_add" + "-" * (80 - len(v)) + v])
            make_log(logd, t)
    assert C.cells(logd, res, wt) == 1


def test_gen_check_content_only_difference(tmp_path, monkeypatch):
    # a whitespace-only change keeps every token but not the bytes: only the file-content check can see it
    shutil.copytree(os.path.join(HERE, "cmds"), tmp_path / "cmds")
    p = tmp_path / "cmds" / (G.tag("B26", 44) + ".cmd")
    p.write_text(p.read_text().replace(" --save ", "  --save ", 1))
    monkeypatch.setattr(G, "HERE", str(tmp_path))
    assert G.check(G.commands()) == 1


def test_gen_check_arm_pair_only_difference(tmp_path, monkeypatch):
    # TC26 s43 carries one extra token pair AND the expected-content map agrees with it: only "TC26 = B26 + flag" can see it
    shutil.copytree(os.path.join(HERE, "cmds"), tmp_path / "cmds")
    t = G.tag("TC26", 43)
    p = tmp_path / "cmds" / (t + ".cmd")
    p.write_text(p.read_text().rstrip("\n") + " --lambda_anchor 0\n")
    cmds = G.commands(); cmds[t] = p.read_text().rstrip("\n")
    monkeypatch.setattr(G, "HERE", str(tmp_path))
    assert G.check(cmds) == 1
