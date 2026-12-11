"""(2026-12-03) Focused tests for check_rotrf.py. Fixtures live under tmp_path only: check_rotrf.R / WR / CMDS / PINS / SRC_RO are
monkeypatched to fixture paths, so no real run dir, command file, PIN file or source is written. The 4 fixture command files are byte copies
of the real cmds/ files (read only). The endpoint check is the real stageCPDT/cpdt_verify.expect (reused, not stubbed).
Positive: smoke -> gate -> cells writes smoke_ok / cells_ok. Negatives (each alone): RO flag missing / shared, rank, plan detach, val split,
selection mode, evaluation on, wrong stop (args and log), Sinkhorn horizon, missing e059, P checkpoint bytes changed after its sidecar,
L sidecar epoch, final weights without the RO tensors, log lines (CMD binding, ENV, isolation, official extraction), gate on a name-only
record, a changed command, a changed source, an un-re-pinned change."""
import csv, hashlib, json, os, shutil, sys
import pytest
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); REFIT = os.path.dirname(HERE)
sys.path.insert(0, REFIT)
import check_rotrf as M  # noqa: E402

SUF = M.SUF; SINK = {M.C: ("45", "1.0"), M.N: ("10", "0.5"), M.F: ("10", "1.0")}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def write_args(p, tag, stop, **over):
    st = M.stem(tag); hor, ei = SINK[st]
    a = dict(M.WANT, stop_after_epoch=str(stop), sinkhorn_schedule_horizon=hor, sinkhorn_epsilon_init=ei, sinkhorn_epsilon_final="0.1",
             tag=str([tag]), date="261203")
    for k, v in over.items():
        if v is None:
            a.pop(k, None)
        else:
            a[k] = v
    with open(p, "w") as f:
        for k, v in a.items():
            f.write(f"{k:-<30s}{str(v):->70s}\n")


def ro_ckpt(p, ro=True):
    sd = {"free_router.queries": torch.zeros(4, 8)}
    if ro:
        sd.update({"free_router.w_c": torch.zeros(4, 192, 768, dtype=torch.float16), "free_router.w_o": torch.zeros(4, 768, 192, dtype=torch.float16)})
    else:
        sd["free_router.w_v"] = torch.zeros(768, 768, dtype=torch.float16)
    torch.save(sd, p)


def sidecar(ck, epoch, stop, hor, ei="1.0"):
    json.dump({"checkpoint_epoch_zero_based": epoch, "checkpoint_path": ck, "checkpoint_sha256": sha(ck), "stop_after_epoch": stop,
               "lr_schedule_horizon": 60, "training_epoch_budget": 60, "sinkhorn_schedule_horizon": int(hor), "sinkhorn_epsilon_init": float(ei),
               "sinkhorn_epsilon_final": 0.1, "effective_sinkhorn_epsilon": 0.1}, open(ck + ".runtime.json", "w"))


@pytest.fixture
def env(tmp_path, monkeypatch):
    for d in ("R", "WR", "cmds", "src", "out/smoke", "out/cells"):
        (tmp_path / d).mkdir(parents=True)
    for t in [M.SMOKE] + M.CELLS:
        shutil.copyfile(os.path.join(REFIT, "cmds", t + ".cmd"), tmp_path / "cmds" / (t + ".cmd"))
    src = {}
    for n in ("config.py", "model_siglip2.py", "train_siglip2.py"):
        p = tmp_path / "src" / n; p.write_text(f"# fixture {n}\n"); src[str(p)] = sha(p)
    monkeypatch.setattr(M, "R", str(tmp_path / "R")); monkeypatch.setattr(M, "WR", str(tmp_path / "WR"))
    monkeypatch.setattr(M, "CMDS", str(tmp_path / "cmds")); monkeypatch.setattr(M, "PINS", str(tmp_path / "PINS.txt"))
    monkeypatch.setattr(M, "SRC_RO", src)
    repin(tmp_path)
    return tmp_path


def repin(tmp):
    files = sorted([str(tmp / "cmds" / f) for f in os.listdir(tmp / "cmds")] + [str(tmp / "src" / f) for f in os.listdir(tmp / "src")])
    (tmp / "PINS.txt").write_text("".join(f"{sha(p)}  {p}\n" for p in files))


def make_run(tmp, tag, stop, mode, args_over=None, log_drop=(), log_add=(), ckpts=True, final_ro=True):
    st = M.stem(tag); hor, ei = SINK[st]
    d = tmp / "R" / f"261203+x_setting1_{tag}{SUF}"; d.mkdir()
    write_args(d / "args.txt", tag, stop, **(args_over or {}))
    with open(d / "log.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["epoch", "train_loss", "val_loss"]); [w.writerow([e, 1.0 / (e + 1), "nan"]) for e in range(stop + 1)]
    fw = str(d / "model_state_dict.pth"); ro_ckpt(fw, final_ro); sidecar(fw, stop, stop, hor, ei)
    if ckpts:
        for c in M.CKPTS:
            ep = d / "epoch_ckpt" / c; ep.mkdir(parents=True); shutil.copyfile(d / "args.txt", ep / "args.txt")
            ck = str(ep / "model_state_dict.pth"); e = int(c[1:])
            if e in (M.P[st], M.L):
                ro_ckpt(ck); sidecar(ck, e, stop, hor, ei)
            else:
                open(ck, "wb").write(b"x"); open(ck + ".runtime.json", "w").write("{}")
    out = tmp / "out" / mode
    with open(out / "cells.txt", "a") as f:
        f.write(f"0|{tag}\n")
    lines = ["GPU=0", "CMD=" + open(tmp / "cmds" / (tag + ".cmd")).read().rstrip("\n"), "HEAD=81344702",
             "ENV GDNA_NUM_SEMANTIC_PARTS=5 PYTHONPATH=<unset> CUDA_VISIBLE_DEVICES=0",
             "[p0-stage2] OFFICIAL TEST ISOLATED: no test dataset/loader, ...", "rc=0"]
    lines = [x for x in lines if not any(x.startswith(p) for p in log_drop)] + list(log_add)
    (out / (tag + ".log")).write_text("\n".join(lines) + "\n")
    return d


def run_main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["check_rotrf.py", *argv]); return M.main()


def smoke_ok(tmp, monkeypatch):
    make_run(tmp, M.SMOKE, 1, "smoke", ckpts=False)
    assert run_main(monkeypatch, "smoke", str(tmp / "out/smoke")) == 0 and (tmp / "out/smoke/smoke_ok.json").exists()


def test_positive_smoke_gate_cells(env, monkeypatch):
    smoke_ok(env, monkeypatch)
    assert run_main(monkeypatch, "gate", str(env / "out/smoke")) == 0
    for t in M.CELLS:
        make_run(env, t, 59, "cells")
    assert run_main(monkeypatch, "cells", str(env / "out/cells")) == 0
    rec = json.load(open(env / "out/cells/cells_ok.json"))
    assert [c["tag"] for c in rec["cells"]] == M.CELLS and [c["P"]["epoch"] for c in rec["cells"]] == [44, 9, 9]
    assert all(c["L"]["epoch"] == 59 and len(c["L"]["ckpt_sha256"]) == 64 for c in rec["cells"])


@pytest.mark.parametrize("over,key", [
    ({"free_router_readout": None}, "free_router_readout"), ({"free_router_readout": "shared"}, "free_router_readout"),
    ({"free_router_readout_rank": "128"}, "free_router_readout_rank"), ({"routing_plan_detach_pool": "False"}, "routing_plan_detach_pool"),
    ({"val_split_ratio": "0.1"}, "val_split_ratio"), ({"selection_mode": "select"}, "selection_mode"), ({"evaluation": "True"}, "evaluation"),
    ({"stop_after_epoch": "58"}, "stop_after_epoch"), ({"sinkhorn_schedule_horizon": "45"}, "sinkhorn_schedule_horizon"),
    ({"use_gumbel_softmax": "True"}, "use_gumbel_softmax"), ({"num_semantic_parts": "6"}, "num_semantic_parts")])
def test_args_negative(env, over, key):
    make_run(env, M.CELLS[2], 59, "cells", args_over=over)
    r = M.one(M.CELLS[2], 59, str(env / "out/cells"), True)
    assert r["ok"] is False and key in r["args_bad"]


def test_wrong_stop_in_log(env):
    d = make_run(env, M.CELLS[1], 59, "cells")
    rows = open(d / "log.csv").read().splitlines(); (d / "log.csv").write_text("\n".join(rows[:-1]) + "\n")   # epochs 0..58
    r = M.one(M.CELLS[1], 59, str(env / "out/cells"), True)
    assert r["ok"] is False and r["epochs_ok"] is False


def test_missing_e059(env):
    d = make_run(env, M.CELLS[0], 59, "cells"); shutil.rmtree(d / "epoch_ckpt" / "e059")
    r = M.one(M.CELLS[0], 59, str(env / "out/cells"), True)
    assert r["ok"] is False and r["ckpt_list"] is False and r["L"]["ok"] is False and r["P"]["ok"] is True


def test_P_checkpoint_changed_after_sidecar(env):
    d = make_run(env, M.CELLS[0], 59, "cells")
    open(d / "epoch_ckpt/e044/model_state_dict.pth", "ab").write(b"\0")
    r = M.one(M.CELLS[0], 59, str(env / "out/cells"), True)
    assert r["ok"] is False and r["P"]["expect"] is False and r["P"]["sidecar"] is False and r["L"]["ok"] is True


def test_L_sidecar_wrong_epoch(env):
    d = make_run(env, M.CELLS[2], 59, "cells"); ck = str(d / "epoch_ckpt/e059/model_state_dict.pth"); sidecar(ck, 54, 59, "10")
    r = M.one(M.CELLS[2], 59, str(env / "out/cells"), True)
    assert r["ok"] is False and r["L"]["expect"] is False and r["L"]["sidecar"] is False


def test_final_weights_without_ro_tensors(env):
    make_run(env, M.CELLS[2], 59, "cells", final_ro=False)
    r = M.one(M.CELLS[2], 59, str(env / "out/cells"), True)
    assert r["ok"] is False and r["final_weights"] is False


@pytest.mark.parametrize("drop,add,key", [(("CMD=",), ("CMD=python other.py",), "cmd_bound"), (("ENV ",), (), "env"),
                                          (("ENV ",), ("ENV GDNA_NUM_SEMANTIC_PARTS=6 PYTHONPATH=<unset> CUDA_VISIBLE_DEVICES=0",), "env"),
                                          (("[p0-stage2]",), (), "isolated"), ((), ("[final-eval] running extraction ...",), "no_official_eval")])
def test_log_negative(env, drop, add, key):
    make_run(env, M.CELLS[1], 59, "cells", log_drop=drop, log_add=add)
    r = M.one(M.CELLS[1], 59, str(env / "out/cells"), True)
    assert r["ok"] is False and r[key] is False


@pytest.mark.parametrize("rec", [None, {}, {"mode": "smoke"}, {"mode": "smoke", "cells": [{"tag": "td1_flickr_V6fK64apG0PSCPDRORF_smoke1_s42", "ok": True}]}])
def test_gate_refuses_name_only_record(env, monkeypatch, rec):
    make_run(env, M.SMOKE, 1, "smoke", ckpts=False)
    p = env / "out/smoke/smoke_ok.json"
    p.write_text("not json" if rec is None else json.dumps(rec))
    assert run_main(monkeypatch, "gate", str(env / "out/smoke")) == 1


def test_gate_refuses_changed_command_even_if_repinned(env, monkeypatch, capsys):
    smoke_ok(env, monkeypatch)
    p = env / "cmds" / (M.SMOKE + ".cmd"); p.write_text(p.read_text().replace("--free_router_readout_rank 192", "--free_router_readout_rank 128"))
    repin(env)
    assert run_main(monkeypatch, "gate", str(env / "out/smoke")) == 1
    assert "smoke command sha differs" in capsys.readouterr().out


def test_gate_refuses_changed_source(env, monkeypatch, capsys):
    smoke_ok(env, monkeypatch)
    s = sorted(M.SRC_RO)[0]; open(s, "a").write("# edit\n"); M.SRC_RO[s] = sha(s); repin(env)      # re-pinned and "fixed sha" moved too
    assert run_main(monkeypatch, "gate", str(env / "out/smoke")) == 1
    assert "identity differs" in capsys.readouterr().out


def test_gate_refuses_unpinned_change(env, monkeypatch, capsys):
    smoke_ok(env, monkeypatch)
    open(sorted(M.SRC_RO)[1], "a").write("# edit\n")                                                    # not re-pinned
    assert run_main(monkeypatch, "gate", str(env / "out/smoke")) == 1
    assert "identity now not clean" in capsys.readouterr().out


def test_cells_refuse_identity_change_after_smoke(env, monkeypatch, capsys):
    smoke_ok(env, monkeypatch)
    p = env / "cmds" / (M.CELLS[0] + ".cmd"); p.write_text(p.read_text().rstrip("\n") + " \n"); repin(env)   # cell cmd edited, re-pinned
    for t in M.CELLS:
        make_run(env, t, 59, "cells")                                                                    # logs carry the edited CMD
    assert run_main(monkeypatch, "cells", str(env / "out/cells")) == 1 and not (env / "out/cells/cells_ok.json").exists()
    o = capsys.readouterr().out
    assert "cells: 3/3 pass, identity OK" in o and "identity == smoke record: False" in o
