"""(2026-11-29, T2CT CUR-B 9 + G-nest v2) CPU tests for check_t2ct_gnest.py and run_t2ct_curb.sh. No model forward, no training.
Real references are READ only: the real-reference positive control and its negatives COPY the reference files into tmp_path (never a
hard link to a real file); the real manifest is read, and tampered manifests are written as tmp copies. The runner is exercised as a
COPY whose path lines point into tmp_path, with a stub trainer and stub nvidia-smi / df first on PATH, against nine SYNTHETIC tiny
references and a synthetic manifest; the real result root, the real stageT2CT/out and the real GPUs are never touched."""
import csv
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess

import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
SUF = "+bs+64+e+60+proj_lr+0.001"
MAN = os.path.join(HERE, "manifests", "GNEST_REF_MANIFEST_v2.json")
MAN_SHA = "bcaa8001278cf67a55844028324625697b50ab55cf55c88275aab6a7f58c8734"
ROUTE = "[storage_entry] route=/home/yschoi/GroundedDNA; run dir under /home/yschoi/GroundedDNA/result"


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = _mod("check_t2ct_gnest_t", os.path.join(HERE, "check_t2ct_gnest.py"))
REAL = json.load(open(MAN))
ENT = {(e["dataset"], e["seed"]): e for e in REAL["entries"]}
TAGS = [ENT[(d, s)]["curb_tag"] for d in ("coco", "nus", "flickr") for s in (42, 43, 44)]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def argline(k, v):
    v = str(v)
    return k + "-" * max(1, 30 - len(k)) + "-" * max(1, 70 - len(v)) + v


def write_args(ref_args, e, dst, change=None, drop=None, extra=None, newkeys=None, stop="59", tag=None):
    out = []
    for ln in open(ref_args).read().splitlines():
        m = re.match(r"^([A-Za-z0-9_]+)-", ln)
        k = m.group(1) if m else None
        if k is not None and k == drop:
            continue
        if k == "stop_after_epoch":
            ln = argline(k, stop)
        elif k == "tag":
            ln = argline(k, [tag or e["curb_tag"]])
        elif k == "date":
            ln = argline(k, "291129")
        elif k in ("save_result_path", "save_log_path", "save_model_state_path"):
            ln = argline(k, "/tmp/elsewhere/" + k)
        if change and k in change:
            ln = argline(k, change[k])
        out.append(ln)
    nk = dict(e["expected_new_keys"] if newkeys is None else newkeys)
    if drop in nk:
        nk.pop(drop)
    for k, v in nk.items():
        out.append(argline(k, v))
    for k, v in (extra or {}).items():
        out.append(argline(k, v))
    open(dst, "w").write("\n".join(out) + "\n")


def write_log(ref_log, upto, dst, last=59, tamper=None, rows=None, extra_col=False):
    with open(ref_log, newline="") as f:
        r = list(csv.reader(f))
    head, body = r[0], [list(x) for x in r[1:]]
    ei = head.index("epoch")
    assert [x[ei] for x in body] == [str(i) for i in range(upto + 1)], "fixture: reference rows are not 0..P"
    for ep in range(upto + 1, last + 1):
        row = list(body[upto])
        row[ei] = str(ep)
        body.append(row)
    if rows is not None:
        body = body[:rows]
    if tamper:
        ep, col, val = tamper
        body[ep][head.index(col)] = val
    if extra_col:
        head = head + ["zz_extra"]
        body = [x + ["0"] for x in body]
    with open(dst, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(body)


def put_ckpts(ref, upto, d, link_from=None):
    """Copy (never link) the reference checkpoints e004..eP; link_from = an earlier TMP copy of the same files (never a real file)."""
    for e in range(4, upto + 1, 5):
        s = os.path.join(ref, "epoch_ckpt", f"e{e:03d}", "model_state_dict.pth")
        dd = os.path.join(d, "epoch_ckpt", f"e{e:03d}")
        os.makedirs(dd)
        p = os.path.join(dd, "model_state_dict.pth")
        if link_from:
            os.link(os.path.join(link_from, "epoch_ckpt", f"e{e:03d}", "model_state_dict.pth"), p)
        else:
            shutil.copyfile(s, p)
        json.dump({"checkpoint_sha256": sha(p)}, open(p + ".runtime.json", "w"))


def build_run(res, logdir, e, link_from=None, args_kw=None, log_kw=None, rc=0, route=True, traceback=False, date="291129"):
    """A run that reproduces the reference up to P and continues to e059 (log rows only), in res; its cell log + rc in logdir."""
    ref, t, P = e["reference_run"], e["curb_tag"], int(e["upto"])
    d = os.path.join(res, f"{date}+{C.DSNAME[e['dataset']]}_setting1_{t}{SUF}")
    os.makedirs(d)
    put_ckpts(ref, P, d, link_from=link_from)
    write_args(os.path.join(ref, "args.txt"), e, os.path.join(d, "args.txt"), **(args_kw or {}))
    write_log(os.path.join(ref, "log.csv"), P, os.path.join(d, "log.csv"), **(log_kw or {}))
    os.makedirs(logdir, exist_ok=True)
    with open(os.path.join(logdir, "cells.txt"), "a") as f:
        f.write(f"{rc}|{t}\n")
    open(os.path.join(logdir, t + ".log"), "w").write((ROUTE + "\n" if route else "") + ("Traceback (most recent call last):\n" if traceback else "")
                                                       + "epoch 59 done\nrc=0\n")
    return d


def failed(ok):
    return sorted(k for k, v in ok.items() if not v)


# ------------------------------------------------------------------ manifest checks

def _man_copy(tmp_path, edit):
    m = json.load(open(MAN))
    edit(m)
    p = tmp_path / "m.json"
    json.dump(m, open(p, "w"), indent=1)
    return str(p), sha(p)


def test_real_manifest_checks_pass():
    m, ok = C.load_manifest(MAN, MAN_SHA)
    assert ok and all(ok.values()), failed(ok)
    assert sorted(e["curb_tag"] for e in m["entries"]) == sorted(TAGS)


@pytest.mark.parametrize("edit,item", [
    (lambda m: m.update(version=1), "manifest version 2 and complete"),
    (lambda m: m.update(complete=False), "manifest version 2 and complete"),
    (lambda m: m.update(missing=["x"]), "manifest version 2 and complete"),
    (lambda m: m["entries"].pop(4), "exactly the 9 (dataset, seed) entries, each once"),
    (lambda m: m["entries"].append(dict(m["entries"][0])), "exactly the 9 (dataset, seed) entries, each once"),
    (lambda m: m["entries"][3].update(upto=44), "P = 44 / 9 / 9 by dataset"),
    (lambda m: m["entries"][5]["expect"].update(random_seed="42"), "every entry expects random_seed = s and val_split_seed = 42"),
    (lambda m: m["entries"][7]["expect"].update(val_split_seed="43"), "every entry expects random_seed = s and val_split_seed = 42"),
    (lambda m: m["entries"][2]["expected_new_keys"].pop("codon_input_mix"), "every entry expects codon_input_mix = top1 among its new keys"),
])
def test_manifest_negatives(tmp_path, edit, item):
    p, s = _man_copy(tmp_path, edit)
    _, ok = C.load_manifest(p, s)
    assert failed(ok) == [item]


def test_manifest_wrong_sha_fails(tmp_path):
    p, s = _man_copy(tmp_path, lambda m: None)
    _, ok = C.load_manifest(p, "0" * 64)
    assert failed(ok) == ["manifest bytes = the fixed sha"]


# ------------------------------------------------------------------ preflight (real references, read only)

def _cli(args):
    r = subprocess.run([PY, "-I", os.path.join(HERE, "check_t2ct_gnest.py")] + args, capture_output=True, text=True, timeout=900)
    return r.returncode, r.stdout + r.stderr


def test_preflight_real_manifest_passes(tmp_path):
    rc, log = _cli(["preflight", "--manifest", MAN, "--manifest_sha", MAN_SHA, "--out", str(tmp_path / "p.json")])
    rec = json.load(open(tmp_path / "p.json"))
    assert rc == 0 and rec["pass"] is True and rec["reference_problems"] == {}, log[-2000:]


@pytest.mark.parametrize("case", ["missing_ckpt", "missing_log", "changed_sha", "missing_source", "changed_source_sha"])
def test_preflight_blocks_on_one_bad_reference(tmp_path, case):
    def edit(m):
        e = m["entries"][4]                                           # nus s43
        if case == "missing_ckpt":
            e["files"]["epoch_ckpt/e009/model_state_dict.pth"]["path"] = str(tmp_path / "absent.pth")
        elif case == "missing_log":
            e["files"]["log.csv"]["path"] = str(tmp_path / "absent.csv")
        elif case == "changed_sha":
            e["files"]["config.pt"]["sha256"] = "1" * 64
        elif case == "missing_source":
            e["expected_new_keys_source"]["path"] = str(tmp_path / "absent_args.txt")
        else:
            e["expected_new_keys_source"]["sha256"] = "2" * 64
    p, s = _man_copy(tmp_path, edit)
    rc, log = _cli(["preflight", "--manifest", p, "--manifest_sha", s, "--out", str(tmp_path / "p.json")])
    rec = json.load(open(tmp_path / "p.json"))
    assert rc == 1 and rec["pass"] is False and list(rec["reference_problems"]) == ["nus_s43"], log[-1500:]


def test_preflight_refuses_an_existing_out(tmp_path):
    (tmp_path / "p.json").write_text("{}")
    rc, _ = _cli(["preflight", "--manifest", MAN, "--manifest_sha", MAN_SHA, "--out", str(tmp_path / "p.json")])
    assert rc == 2 and (tmp_path / "p.json").read_text() == "{}"


# ------------------------------------------------------------------ entry gate: real-reference positive control

@pytest.mark.parametrize("ds,s", [("coco", 42), ("nus", 43), ("flickr", 44)])
def test_entry_gate_real_reference_positive(tmp_path, ds, s):
    e = ENT[(ds, s)]
    res, wt, logdir = str(tmp_path / "R"), str(tmp_path / "WR"), str(tmp_path / "out")
    os.makedirs(res), os.makedirs(wt)
    build_run(res, logdir, e)
    ok, info = C.entry_gate(e, logdir, res, wt)
    assert ok and all(ok.values()), failed(ok)
    assert sum(1 for k in ok if k.startswith("nest: N4 e")) == len(range(4, int(e["upto"]) + 1, 5))
    assert len(ok) == 5 + 8 + 2 + 5 + 2 * len(range(4, int(e["upto"]) + 1, 5))   # entry 5, args 8, log 2, nest 5 + 2 per checkpoint


@pytest.fixture(scope="module")
def nus_base(tmp_path_factory):
    """One TMP copy of the NUS s43 reference checkpoints, shared (by hard link to this tmp copy only) by the negatives below."""
    d = str(tmp_path_factory.mktemp("nusbase") / "run")
    put_ckpts(ENT[("nus", 43)]["reference_run"], 9, d)
    return d


E43 = ENT[("nus", 43)]
NEG = [
    ("wrong_seed", dict(args_kw={"change": {"random_seed": "42"}}),
     ["args: random_seed = 43 in both", "args: shared keys equal except save paths / date / tag / stop_after_epoch"]),
    ("wrong_val_split_seed", dict(args_kw={"change": {"val_split_seed": "43"}}),
     ["args: shared keys equal except save paths / date / tag / stop_after_epoch", "args: val_split_seed = 42 in both"]),
    ("wrong_dataset", dict(args_kw={"change": {"dataset": "MSCOCO"}}),
     ["args: shared keys equal except save paths / date / tag / stop_after_epoch"]),
    ("wrong_new_key_value", dict(args_kw={"newkeys": {**E43["expected_new_keys"], "codon_input_mix": "top2_weighted"}}),
     ["args: every new key carries exactly the expected value"]),
    ("missing_new_key", dict(args_kw={"newkeys": {k: v for k, v in E43["expected_new_keys"].items() if k != "routing_sparse_ot_gamma_per_eps"}}),
     ["args: every new key carries exactly the expected value", "args: new keys = exactly the manifest's expected_new_keys (AMEND2)"]),
    ("extra_new_key", dict(args_kw={"extra": {"zz_unexpected_key": "1"}}),
     ["args: every new key carries exactly the expected value", "args: new keys = exactly the manifest's expected_new_keys (AMEND2)"]),
    ("gate1_six_plus_one_rule", dict(args_kw={"newkeys": dict(list(E43["expected_new_keys"].items())[:6] + [("codon_input_mix", "top1")])}),
     ["args: every new key carries exactly the expected value", "args: new keys = exactly the manifest's expected_new_keys (AMEND2)"]),
    ("missing_reference_key", dict(args_kw={"drop": "lambda_quant"}), ["args: no reference key missing"]),
    ("wrong_stop", dict(args_kw={"stop": "44"}), ["args: stop_after_epoch = 59"]),
    ("wrong_tag", dict(args_kw={"tag": "td1_nus_V6fK64apG0PSCURT2_N59_s43"}), ["args: tag line names the CUR-B tag"]),
    ("log_row_changed", dict(log_kw={"tamper": (3, "train_loss", "9.99")}), ["nest: N3 rows 0..9 identical as strings in every column"]),
    ("log_late_row_changed_ok", dict(log_kw={"tamper": (30, "train_loss", "9.99")}), []),
    ("log_truncated", dict(log_kw={"rows": 51}), ["log: log.csv epochs 0..59 in order"]),
    ("log_nonfinite_late", dict(log_kw={"tamper": (55, "train_loss", "nan")}),
     ["log: every reference train_* value present and finite in every row"]),
    ("log_header_changed", dict(log_kw={"extra_col": True}),
     ["nest: N1 same log.csv header", "nest: N3 rows 0..9 identical as strings in every column"]),
    ("cell_rc_nonzero", dict(rc=1), ["runner rc 0"]),
    ("no_route_line", dict(route=False), ["cell log names the round-7 route"]),
    ("traceback_in_log", dict(traceback=True), ["cell log has no Traceback"]),
]


@pytest.mark.parametrize("name,kw,want", NEG, ids=[n[0] for n in NEG])
def test_entry_gate_real_reference_negatives(tmp_path, nus_base, name, kw, want):
    res, wt, logdir = str(tmp_path / "R"), str(tmp_path / "WR"), str(tmp_path / "out")
    os.makedirs(res), os.makedirs(wt)
    build_run(res, logdir, E43, link_from=nus_base, **kw)
    ok, _ = C.entry_gate(E43, logdir, res, wt)
    assert failed(ok) == sorted(want), (name, failed(ok))
    assert len(ok) == 5 + 8 + 2 + 5 + 2 * 2                           # every item was evaluated (NUS: e004, e009)


def _replace_file(p, src):
    os.unlink(p)                                                      # never write through a shared inode
    shutil.copyfile(src, p)


def test_entry_gate_tensor_mismatch(tmp_path, nus_base):
    res, wt, logdir = str(tmp_path / "R"), str(tmp_path / "WR"), str(tmp_path / "out")
    os.makedirs(res), os.makedirs(wt)
    d = build_run(res, logdir, E43, link_from=nus_base)
    p = os.path.join(d, "epoch_ckpt", "e009", "model_state_dict.pth")
    _replace_file(p, os.path.join(ENT[("nus", 42)]["reference_run"], "epoch_ckpt", "e009", "model_state_dict.pth"))
    json.dump({"checkpoint_sha256": sha(p)}, open(p + ".runtime.json", "w"))
    ok, _ = C.entry_gate(E43, logdir, res, wt)
    assert failed(ok) == ["nest: N4 e009 same keys and bit-identical tensors (new vs reference)"]


def test_entry_gate_sidecar_mismatch(tmp_path, nus_base):
    res, wt, logdir = str(tmp_path / "R"), str(tmp_path / "WR"), str(tmp_path / "out")
    os.makedirs(res), os.makedirs(wt)
    d = build_run(res, logdir, E43, link_from=nus_base)
    json.dump({"checkpoint_sha256": "3" * 64}, open(os.path.join(d, "epoch_ckpt", "e004", "model_state_dict.pth.runtime.json"), "w"))
    ok, _ = C.entry_gate(E43, logdir, res, wt)
    assert failed(ok) == ["nest: N5 new e004 bytes = its runtime sidecar sha"]


@pytest.mark.parametrize("case", ["two_main", "also_in_worktree", "none"])
def test_entry_gate_run_dir_count(tmp_path, nus_base, case):
    res, wt, logdir = str(tmp_path / "R"), str(tmp_path / "WR"), str(tmp_path / "out")
    os.makedirs(res), os.makedirs(wt)
    if case != "none":
        build_run(res, logdir, E43, link_from=nus_base)
    if case == "two_main":
        build_run(res, logdir + "_x", E43, link_from=nus_base, date="291130")
    elif case == "also_in_worktree":
        build_run(wt, logdir + "_x", E43, link_from=nus_base)
    ok, _ = C.entry_gate(E43, logdir, res, wt)
    want = ["exactly one run dir under " + res + ", none in the worktree result/"]
    if case == "none":
        want += ["cell log has no Traceback", "cell log names the round-7 route", "runner rc 0"]
    assert failed(ok) == sorted(want) and not any(k.startswith(("args:", "log:", "nest:")) for k in ok)


def test_entry_gate_reference_changed_after_the_manifest(tmp_path, nus_base):
    """A reference file whose bytes no longer match the manifest (simulated by a COPY of the entry with a different recorded sha;
    the real file is never touched) fails the entry and nothing else is read for it."""
    e = json.loads(json.dumps(E43))
    e["files"]["args.txt"]["sha256"] = "4" * 64
    res, wt, logdir = str(tmp_path / "R"), str(tmp_path / "WR"), str(tmp_path / "out")
    os.makedirs(res), os.makedirs(wt)
    build_run(res, logdir, E43, link_from=nus_base)
    ok, info = C.entry_gate(e, logdir, res, wt)
    assert failed(ok) == ["reference files still = the manifest sha"] and info["reference_files_changed_or_missing"] == ["args.txt"]
    assert not any(k.startswith(("args:", "log:", "nest:")) for k in ok)


# ---- (2026-11-29, supervision 4e CURB-ENTRY-ERROR-REPORT) file errors inside one entry are recorded, never raised out of the loop

def _errs(info):
    return [(x["stage"], x["type"]) for x in info.get("errors", [])]


def test_entry_gate_missing_new_args_is_recorded_and_the_rest_is_read(tmp_path, nus_base):
    res, wt, logdir = str(tmp_path / "R"), str(tmp_path / "WR"), str(tmp_path / "out")
    os.makedirs(res), os.makedirs(wt)
    d = build_run(res, logdir, E43, link_from=nus_base)
    os.unlink(os.path.join(d, "args.txt"))
    ok, info = C.entry_gate(E43, logdir, res, wt)
    assert failed(ok) == ["args: evaluated without an exception"] and _errs(info) == [("args", "FileNotFoundError")]
    assert info["errors"][0]["file"].endswith("args.txt")
    assert sum(k.startswith("log: ") for k in ok) == 2 and sum(k.startswith("nest: ") for k in ok) == 5 + 2 * 2


def test_entry_gate_duplicate_args_key_is_recorded(tmp_path, nus_base):
    res, wt, logdir = str(tmp_path / "R"), str(tmp_path / "WR"), str(tmp_path / "out")
    os.makedirs(res), os.makedirs(wt)
    d = build_run(res, logdir, E43, link_from=nus_base)
    with open(os.path.join(d, "args.txt"), "a") as f:
        f.write(argline("lambda_quant", "0.05") + "\n")
    ok, info = C.entry_gate(E43, logdir, res, wt)
    assert failed(ok) == ["args: evaluated without an exception"] and _errs(info) == [("args", "ValueError")]
    assert "duplicate key lambda_quant" in info["errors"][0]["message"]


def test_entry_gate_broken_sidecar_json_is_recorded(tmp_path, nus_base):
    res, wt, logdir = str(tmp_path / "R"), str(tmp_path / "WR"), str(tmp_path / "out")
    os.makedirs(res), os.makedirs(wt)
    d = build_run(res, logdir, E43, link_from=nus_base)
    open(os.path.join(d, "epoch_ckpt", "e004", "model_state_dict.pth.runtime.json"), "w").write("{broken")
    ok, info = C.entry_gate(E43, logdir, res, wt)
    assert failed(ok) == ["nest: evaluated without an exception"] and _errs(info) == [("nest", "JSONDecodeError")]
    assert sum(k.startswith("args: ") for k in ok) == 8 and sum(k.startswith("log: ") for k in ok) == 2


def test_entry_gate_malformed_cells_line_is_recorded(tmp_path, nus_base):
    res, wt, logdir = str(tmp_path / "R"), str(tmp_path / "WR"), str(tmp_path / "out")
    os.makedirs(res), os.makedirs(wt)
    build_run(res, logdir, E43, link_from=nus_base)
    with open(os.path.join(logdir, "cells.txt"), "a") as f:
        f.write("garbage-without-a-bar\n")
    ok, info = C.entry_gate(E43, logdir, res, wt)
    assert failed(ok) == ["runner rc 0", "runner rc: evaluated without an exception"] and _errs(info) == [("runner rc", "ValueError")]


def test_entry_gate_reference_stage_error_fails_and_stops_the_entry(tmp_path, nus_base):
    e = json.loads(json.dumps(E43))
    e["files"]["args.txt"] = {"exists": True}                          # no path key: the reference stage raises KeyError
    res, wt, logdir = str(tmp_path / "R"), str(tmp_path / "WR"), str(tmp_path / "out")
    os.makedirs(res), os.makedirs(wt)
    build_run(res, logdir, E43, link_from=nus_base)
    ok, info = C.entry_gate(e, logdir, res, wt)
    assert failed(ok) == ["reference files still = the manifest sha", "reference files: evaluated without an exception"]
    assert _errs(info) == [("reference files", "KeyError")] and not any(k.startswith(("args:", "log:", "nest:")) for k in ok)


@pytest.fixture
def synth_gate(tmp_path):
    """synthetic manifest + one reproducing run per entry + cells.txt / cell logs, for the gate CLI."""
    man, m = synth_manifest(str(tmp_path / "SYN"))
    res, wt, logdir = tmp_path / "R", tmp_path / "WR", tmp_path / "out"
    res.mkdir(), wt.mkdir()
    for e in m["entries"]:
        build_run(str(res), str(logdir), e)
    return {"man": man, "m": m, "res": str(res), "wt": str(wt), "logdir": str(logdir), "tmp": tmp_path}


def _gate_cli(g, man=None):
    man = man or g["man"]
    o = os.path.join(str(g["tmp"]), "gate.json")
    rc, log = _cli(["gate", "--manifest", man, "--manifest_sha", sha(man), "--logdir", g["logdir"], "--res", g["res"], "--wt_res", g["wt"],
                    "--out", o])
    return rc, log, (json.load(open(o)) if os.path.exists(o) else None)


def test_gate_cli_synthetic_positive(synth_gate):
    rc, log, rec = _gate_cli(synth_gate)
    assert rc == 0 and rec["pass"] is True and len(rec["entries"]) == 9, log[-2000:]


def test_gate_cli_error_outside_the_stages_is_caught_per_entry(synth_gate):
    m = json.loads(json.dumps(synth_gate["m"]))
    del m["entries"][0]["curb_tag"]                                    # coco s42: KeyError before any stage
    p = os.path.join(str(synth_gate["tmp"]), "m_notag.json")
    json.dump(m, open(p, "w"), indent=1)
    rc, log, rec = _gate_cli(synth_gate, p)
    assert rc == 1 and rec is not None and rec["pass"] is False and len(rec["entries"]) == 9, log[-2000:]
    bad = rec["entries"]["coco_s42"]
    assert bad["status"] == "NOT ESTABLISHED" and bad["failed"] == ["entry: evaluated without an exception"]
    assert bad["info"]["errors"][0]["type"] == "KeyError"
    assert all(v["status"] == "PASS" for k, v in rec["entries"].items() if k != "coco_s42")


def test_preflight_error_inside_one_entry_is_recorded(tmp_path):
    p, s = _man_copy(tmp_path, lambda m: m["entries"][4].update(files={"args.txt": {"exists": True}}))   # nus s43: no path key
    rc, log = _cli(["preflight", "--manifest", p, "--manifest_sha", s, "--out", str(tmp_path / "p.json")])
    rec = json.load(open(tmp_path / "p.json"))
    assert rc == 1 and rec["pass"] is False and list(rec["reference_problems"]) == ["nus_s43"], log[-1500:]
    assert "KeyError" in rec["reference_problems"]["nus_s43"][0]


@pytest.mark.parametrize("cmd", ["preflight", "gate"])
def test_unreadable_manifest_is_a_manifest_failure(tmp_path, cmd):
    p = tmp_path / "broken.json"
    p.write_text("{not json")
    extra = ["--logdir", str(tmp_path), "--res", str(tmp_path), "--wt_res", str(tmp_path)] if cmd == "gate" else []
    rc, log = _cli([cmd, "--manifest", str(p), "--manifest_sha", sha(p), "--out", str(tmp_path / "o.json")] + extra)
    rec = json.load(open(tmp_path / "o.json"))
    assert rc == 1 and rec["pass"] is False and rec["manifest_checks"]["manifest readable as a JSON object"] is False, log[-1500:]
    assert "entries" not in rec


def test_new_key_values_survive_the_args_format():
    """fixture sanity: every expected new key value round-trips through argline + arg_values (else the positives would be vacuous)."""
    for e in REAL["entries"]:
        for k, v in e["expected_new_keys"].items():
            m = re.match(r"^([A-Za-z0-9_]+)-", argline(k, v))
            assert m and m.group(1) == k and argline(k, v)[len(k):].lstrip("-") == v, (k, v)


# ------------------------------------------------------------------ runner (copy with stubs, synthetic references)

DSN = {"coco": "mscoco", "nus": "nuswide", "flickr": "flickr25k"}


def synth_ref(d, ds, s, P):
    os.makedirs(d)
    with open(os.path.join(d, "log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "train_acc", "val_map"])
        for i in range(P + 1):
            w.writerow([str(i), f"{1.0 / (i + 1 + s):.6f}", f"{0.01 * i:.4f}", f"{0.5 + 0.001 * i:.4f}"])
    lines = [argline("dataset", ds.upper()), argline("random_seed", s), argline("val_split_seed", 42), argline("tag", ["old_tag"]),
             argline("date", "261022"), argline("save_result_path", "/x/r"), argline("save_log_path", "/x/l"),
             argline("save_model_state_path", "/x/m"), argline("stop_after_epoch", P), argline("lr", "0.001")]
    open(os.path.join(d, "args.txt"), "w").write("\n".join(lines) + "\n")
    open(os.path.join(d, "config.pt"), "wb").write(b"cfg-" + ds.encode() + str(s).encode())
    for e in range(4, P + 1, 5):
        dd = os.path.join(d, "epoch_ckpt", f"e{e:03d}")
        os.makedirs(dd)
        p = os.path.join(dd, "model_state_dict.pth")
        torch.save({"w": torch.full((3,), float(s * 100 + e)), "step": e}, p)
        json.dump({"checkpoint_sha256": sha(p)}, open(p + ".runtime.json", "w"))


def synth_manifest(root):
    ents = []
    for d in ("coco", "nus", "flickr"):
        for s in (42, 43, 44):
            P = 44 if d == "coco" else 9
            ref = os.path.join(root, "refs", f"{d}_{s}")
            synth_ref(ref, d, s, P)
            xb = os.path.join(root, "xb", f"{d}_{s}_args.txt")
            os.makedirs(os.path.dirname(xb), exist_ok=True)
            open(xb, "w").write("xb\n")
            nk = {"codon_input_mix": "top1", "new_flag_a": "x"} if d == "coco" else {"codon_input_mix": "top1", "new_flag_a": "x", "new_b": "2"}
            files = {}
            for rel in ["args.txt", "log.csv", "config.pt"] + [f"epoch_ckpt/e{e:03d}/model_state_dict.pth{x}" for e in range(4, P + 1, 5)
                                                               for x in ("", ".runtime.json")]:
                p = os.path.join(ref, rel)
                files[rel] = {"path": p, "sha256": sha(p), "exists": True}
            ents.append({"dataset": d, "seed": s, "curb_tag": ENT[(d, s)]["curb_tag"], "upto": P,
                         "expect": {"random_seed": str(s), "val_split_seed": "42"}, "reference_run": ref, "reference_exists": True,
                         "expected_new_keys": nk, "expected_new_keys_source": {"path": xb, "sha256": sha(xb), "exists": True}, "files": files})
    m = {"version": 2, "complete": True, "missing": [], "gate": "synthetic", "scope": "test", "entries": ents,
         "args_allowed_differences": sorted(C.ALLOWED_DIFF)}
    p = os.path.join(root, "synth_manifest.json")
    json.dump(m, open(p, "w"), indent=1)
    return p, m


def _stub(p, body):
    p.write_text("#!/usr/bin/env bash\n" + body)
    p.chmod(0o755)


@pytest.fixture
def rig(tmp_path):
    T = tmp_path / "T"
    T.mkdir()
    for f in ("gen_t2ct.py", "check_t2ct_gnest.py"):
        shutil.copy(os.path.join(HERE, f), T / f)
    shutil.copytree(os.path.join(HERE, "cmds"), T / "cmds")
    R, WR, FIX, BIN, EV, TREE = (tmp_path / x for x in ("R", "WR", "FIX", "bin", "EV", "TREE"))
    for d in (R, WR, FIX, BIN, EV, TREE):
        d.mkdir()
    man, m = synth_manifest(str(tmp_path / "SYN"))
    for e in m["entries"]:                                            # one ready run per tag, copied by the stub trainer
        tmpres, tmplog = str(FIX / "_res"), str(FIX / "_log")
        os.makedirs(tmpres, exist_ok=True)
        d = build_run(tmpres, tmplog, e)
        shutil.move(d, str(FIX / e["curb_tag"]))
    _stub(BIN / "train_stub", f'''t=""; prev=""; for x in "$@"; do [ "$prev" = "--tag" ] && t=$x; prev=$x; done
touch {FIX}/called_$t; rc=$(cat {FIX}/$t.rc 2>/dev/null || echo 0); echo "{ROUTE}"
case $t in td1_nus*) sleep 2 ;; esac
case $t in td1_coco*) n=mscoco ;; td1_nus*) n=nuswide ;; td1_flickr*) n=flickr25k ;; esac
[ -e {FIX}/mutate_pin ] && [ "$t" = "{TAGS[8]}" ] && echo "# changed" >> {T}/gen_t2ct.py
[ "$rc" -eq 0 ] && cp -r {FIX}/$t "{R}/291129+${{n}}_setting1_$t{SUF}"; exit $rc
''')
    _stub(BIN / "nvidia-smi", f'''[ -e {FIX}/nv_fail ] && exit 9
case "$*" in
  *--query-gpu=index*) printf '0\\n1\\n2\\n3\\n4\\n5\\n' ;;
  *--query-compute-apps=gpu_uuid*) cat {FIX}/busy 2>/dev/null; true ;;
  *--query-gpu=uuid*) for a in "$@"; do last=$a; done; echo "GPU-fake-$last" ;;
esac
''')
    _stub(BIN / "df", f'''echo Avail; cat {FIX}/df 2>/dev/null || echo 200000000
''')
    pin_hash = "a" * 64
    g1ok = EV / "GATE1_OK.json"
    json.dump({"pass": True, "pins_sha256": pin_hash, "start_pins_sha256": pin_hash}, open(g1ok, "w"))
    g1st = EV / "gate1.status"
    g1st.write_text("rc=0\nseconds=294\nend=2026-11-29 17:55:33\n")
    (TREE / "config.py").write_text("x = 1\n")
    applied = EV / "POST_APPLY_SHA256.txt"
    applied.write_text(f"{sha(TREE / 'config.py')}  config.py\n")
    pins = T / "PINS_T2CT_CURB.txt"
    subprocess.run(f"cd {T} && sha256sum gen_t2ct.py check_t2ct_gnest.py cmds/*.cmd > {pins}", shell=True, check=True)
    ov = {"T=": f"T={T}", "R=": f"R={R}; WR={WR}", "PINS=": f"PINS={pins}", "TRAIN_PY=": f"TRAIN_PY={BIN}/train_stub",
          "MAN=": f"MAN={man}; MAN_SHA={sha(man)}", "G1OK=": f"G1OK={g1ok}; G1OK_SHA={sha(g1ok)}", "G1PIN=": f"G1PIN={pin_hash}",
          "G1ST=": f"G1ST={g1st}", "G1ST_SHA=": f"G1ST_SHA={sha(g1st)}", "APPLIED=": f"APPLIED={applied}; APPLIED_SHA={sha(applied)}",
          "APPLIED_TREE=": f"APPLIED_TREE={TREE}"}
    seen = {k: 0 for k in ov}
    lines = []
    for ln in open(os.path.join(HERE, "run_t2ct_curb.sh")).read().splitlines():
        for k, v in ov.items():
            if ln.startswith(k):
                ln = v
                seen[k] += 1
        lines.append(ln)
    assert all(n == 1 for n in seen.values()), seen
    txt = "\n".join(lines) + "\n"
    assert "/stageT2CT/out" not in txt.replace(f"T={T}", "")
    runner = tmp_path / "runner.sh"
    runner.write_text(txt)
    return {"T": T, "R": R, "WR": WR, "FIX": FIX, "BIN": BIN, "EV": EV, "TREE": TREE, "man": man, "runner": runner,
            "ov": ov, "lines": lines, "tmp": tmp_path}


def rewrite(rig, key, value):
    txt = rig["runner"].read_text().splitlines()
    n = [i for i, ln in enumerate(txt) if ln.startswith(key)]
    assert len(n) == 1
    txt[n[0]] = value
    rig["runner"].write_text("\n".join(txt) + "\n")


def go(rig, gpus="0 1 2 3 4 5"):
    env = {**os.environ, "PATH": f"{rig['BIN']}:{os.environ['PATH']}"}
    r = subprocess.run(["bash", str(rig["runner"]), gpus], capture_output=True, text=True, timeout=900, env=env)
    return r.returncode, r.stdout + r.stderr


def nothing_dispatched(rig):
    return not any(p.name.startswith("called_") for p in rig["FIX"].iterdir()) and not any(rig["R"].iterdir())


def out(rig):
    return rig["T"] / "out" / "curb"


def test_runner_success_path(rig):
    rc, log = go(rig)
    assert rc == 0 and "curb ok" in log, log[-3000:]
    rec = json.load(open(out(rig) / "CURB_OK.json"))
    assert rec["pass"] is True and sorted(rec["entries"]) == sorted(f"{d}_s{s}" for d in ("coco", "nus", "flickr") for s in (42, 43, 44))
    assert all(v == "PASS" for v in rec["entries"].values())
    tm = {r["tag"]: r for r in rec["timings"]}
    assert len(tm) == 9 and all(r["rc"] == "0" for r in tm.values())
    for i in range(3):
        assert tm[TAGS[i]]["gpu"] == str(i) and tm[TAGS[i]]["uuid"] == f"GPU-fake-{i}"
        assert tm[TAGS[3 + i]]["gpu"] == tm[TAGS[6 + i]]["gpu"] == str(3 + i)
        assert tm[TAGS[6 + i]]["start"] >= tm[TAGS[3 + i]]["end"]                # NUS then Flickr on the same GPU, never together
    assert len(rec["gpu_map"]) == 6 and len(rec["sizes"]) == 10
    assert (out(rig) / "not_started.txt").read_text() == ""


@pytest.mark.parametrize("case", ["delete_ckpt", "change_log", "delete_source"])
def test_runner_missing_or_changed_reference_blocks_the_first_dispatch(rig, case):
    m = json.load(open(rig["man"]))
    e = [x for x in m["entries"] if (x["dataset"], x["seed"]) == ("nus", 43)][0]
    if case == "delete_ckpt":
        os.unlink(e["files"]["epoch_ckpt/e009/model_state_dict.pth"]["path"])
    elif case == "change_log":
        with open(e["files"]["log.csv"]["path"], "a") as f:
            f.write("10,0,0,0\n")
    else:
        os.unlink(e["expected_new_keys_source"]["path"])
    rc, log = go(rig)
    assert rc == 9 and "zero cells started" in log and nothing_dispatched(rig), log[-2000:]
    assert json.load(open(out(rig) / "gnest_preflight.json"))["reference_problems"].keys() == {"nus_s43"}
    assert not (out(rig) / "cells.txt").exists()


def test_runner_manifest_bytes_changed_blocks_the_first_dispatch(rig):
    with open(rig["man"], "a") as f:
        f.write("\n")
    rc, log = go(rig)
    assert rc == 9 and nothing_dispatched(rig), log[-1500:]


def test_runner_manifest_tags_differ_from_the_runner_tags(rig):
    m = json.load(open(rig["man"]))
    m["entries"][0]["curb_tag"] = "td1_coco_V6c1fK64apG0PSLT10W15CURT2_N59_s42"
    json.dump(m, open(rig["man"], "w"), indent=1)
    rewrite(rig, "MAN=", f"MAN={rig['man']}; MAN_SHA={sha(rig['man'])}")
    rc, log = go(rig)
    assert rc == 5 and "differ from the manifest" in log and nothing_dispatched(rig), log[-1500:]


def _fix_run(rig, ds, s):
    return rig["FIX"] / ENT[(ds, s)]["curb_tag"]


@pytest.mark.parametrize("case,items", [
    ("seed", ["args: random_seed = 43 in both", "args: shared keys equal except save paths / date / tag / stop_after_epoch"]),
    ("new_key", ["args: every new key carries exactly the expected value"]),
    ("log", ["nest: N3 rows 0..9 identical as strings in every column"]),
    ("tensor", ["nest: N4 e009 same keys and bit-identical tensors (new vs reference)"]),
    ("sidecar", ["nest: N5 new e004 bytes = its runtime sidecar sha"]),
])
def test_runner_one_entry_not_established(rig, case, items):
    d = _fix_run(rig, "flickr", 43)
    if case == "seed":
        a = (d / "args.txt").read_text().replace(argline("random_seed", 43), argline("random_seed", 42))
        (d / "args.txt").write_text(a)
    elif case == "new_key":
        a = (d / "args.txt").read_text().replace(argline("new_b", "2"), argline("new_b", "3"))
        (d / "args.txt").write_text(a)
    elif case == "log":
        rows = list(csv.reader(open(d / "log.csv")))
        rows[3][1] = "9.99"
        with open(d / "log.csv", "w", newline="") as f:
            csv.writer(f).writerows(rows)
    elif case == "tensor":
        p = d / "epoch_ckpt" / "e009" / "model_state_dict.pth"
        torch.save({"w": torch.full((3,), -1.0), "step": 9}, p)
        json.dump({"checkpoint_sha256": sha(p)}, open(str(p) + ".runtime.json", "w"))
    else:
        json.dump({"checkpoint_sha256": "5" * 64}, open(d / "epoch_ckpt" / "e004" / "model_state_dict.pth.runtime.json", "w"))
    rc, log = go(rig)
    g = json.load(open(out(rig) / "gnest_gate.json"))
    assert rc == 15 and "NOT ESTABLISHED" in log and not (out(rig) / "CURB_OK.json").exists(), log[-2000:]
    assert g["pass"] is False and g["entries"]["flickr_s43"]["status"] == "NOT ESTABLISHED"
    assert sorted(g["entries"]["flickr_s43"]["failed"]) == sorted(items)
    assert all(v["status"] == "PASS" for k, v in g["entries"].items() if k != "flickr_s43")
    assert len((out(rig) / "sizes.tsv").read_text().splitlines()) == 10


def test_runner_size_cap_exceeded(rig):
    rewrite(rig, "CAP_RUN=", "CAP_RUN=100; CAP_OUT=1073741824")
    rc, log = go(rig)
    assert rc == 13 and "over the cap" in log and not (out(rig) / "CURB_OK.json").exists(), log[-2000:]
    assert json.load(open(out(rig) / "gnest_gate.json"))["pass"] is True


def test_runner_construction_check_failure_blocks_the_first_dispatch(rig):
    T = rig["T"]
    f = T / "cmds" / f"{TAGS[0]}.cmd"
    f.write_text(f.read_text().replace(" --stop_after_epoch 59", " --stop_after_epoch 58"))
    subprocess.run(f"cd {T} && sha256sum gen_t2ct.py check_t2ct_gnest.py cmds/*.cmd > {T}/PINS_T2CT_CURB.txt", shell=True, check=True)
    rc, log = go(rig)
    assert rc == 5 and "construction check failed" in log and nothing_dispatched(rig), log[-1500:]


@pytest.mark.parametrize("case,stage,etype", [("missing_args", "args", "FileNotFoundError"),
                                             ("broken_sidecar", "nest", "JSONDecodeError")])
def test_runner_front_entry_file_error_keeps_all_nine_statuses(rig, case, stage, etype):
    """(supervision 4e) a file error in the FIRST manifest entry (coco s42): all 9 statuses recorded, the later 8 entries evaluated
    (PASS), overall failure (rc 15) and no CURB_OK."""
    d = _fix_run(rig, "coco", 42)
    if case == "missing_args":
        os.unlink(d / "args.txt")
    else:
        (d / "epoch_ckpt" / "e004" / "model_state_dict.pth.runtime.json").write_text("{broken")
    rc, log = go(rig)
    g = json.load(open(out(rig) / "gnest_gate.json"))
    assert rc == 15 and not (out(rig) / "CURB_OK.json").exists(), log[-2000:]
    assert g["pass"] is False and len(g["entries"]) == 9
    bad = g["entries"]["coco_s42"]
    assert bad["status"] == "NOT ESTABLISHED" and bad["failed"] == [f"{stage}: evaluated without an exception"]
    assert [(x["stage"], x["type"]) for x in bad["info"]["errors"]] == [(stage, etype)]
    assert all(v["status"] == "PASS" for k, v in g["entries"].items() if k != "coco_s42")
    assert len((out(rig) / "sizes.tsv").read_text().splitlines()) == 10


def test_runner_nus_cell_failure_skips_its_flickr_and_reads_no_gate(rig):
    (rig["FIX"] / f"{TAGS[4]}.rc").write_text("1")
    rc, log = go(rig)
    assert rc == 10 and "no gate read" in log, log[-2000:]
    assert (out(rig) / "not_started.txt").read_text().split() == [TAGS[7]]
    assert not (rig["FIX"] / f"called_{TAGS[7]}").exists()
    cells = (out(rig) / "cells.txt").read_text().split()
    assert len(cells) == 8 and sorted(cells).count(f"1|{TAGS[4]}") == 1 and sum(c.startswith("0|") for c in cells) == 7
    assert not (out(rig) / "gnest_gate.json").exists() and not (out(rig) / "CURB_OK.json").exists()
    assert len((out(rig) / "timings.tsv").read_text().splitlines()) == 1 + 8


def test_runner_coco_cell_failure_reads_no_gate(rig):
    (rig["FIX"] / f"{TAGS[0]}.rc").write_text("2")
    rc, log = go(rig)
    cells = (out(rig) / "cells.txt").read_text().split()
    assert rc == 10 and f"2|{TAGS[0]}" in cells and sum(c.startswith("0|") for c in cells) == 8, log[-2000:]
    assert not (out(rig) / "gnest_gate.json").exists()


def test_runner_pins_changed_during_the_run(rig):
    (rig["FIX"] / "mutate_pin").write_text("1")
    rc, log = go(rig)
    assert rc == 12 and not (out(rig) / "CURB_OK.json").exists(), log[-2000:]


def test_runner_pin_rewritten_during_the_run_is_refused(rig):
    T = rig["T"]
    stub = rig["BIN"] / "train_stub"
    old = f'echo "# changed" >> {T}/gen_t2ct.py'
    assert old in stub.read_text()
    stub.write_text(stub.read_text().replace(old, f'{{ echo "# changed" >> {T}/gen_t2ct.py; '
                                                  f'(cd {T} && sha256sum gen_t2ct.py check_t2ct_gnest.py cmds/*.cmd > {T}/PINS_T2CT_CURB.txt); }}'))
    (rig["FIX"] / "mutate_pin").write_text("1")
    rc, log = go(rig)
    assert rc == 12 and "PIN file changed during the run" in log and not (out(rig) / "CURB_OK.json").exists(), log[-2000:]


@pytest.mark.parametrize("case,code", [("out_exists", 4), ("run_dir_exists", 4), ("wt_run_dir_exists", 4), ("pins_broken", 3),
                                       ("gpu_busy", 7), ("nv_fail", 7), ("same_gpu", 2), ("five_gpus", 2), ("not_gpu", 2),
                                       ("disk_low", 6), ("df_garbage", 6), ("g1ok_bytes", 8), ("g1ok_not_pass", 8),
                                       ("g1ok_other_pin", 8), ("g1st_not_rc0", 8), ("applied_bytes", 8), ("applied_tree_differs", 8)])
def test_runner_preflight_refusals(rig, case, code):
    gpus = "0 1 2 3 4 5"
    EV = rig["EV"]
    if case == "out_exists":
        out(rig).mkdir(parents=True)
    elif case == "run_dir_exists":
        (rig["R"] / f"291128+nuswide_setting1_{TAGS[5]}{SUF}").mkdir()
    elif case == "wt_run_dir_exists":
        (rig["WR"] / f"291128+flickr25k_setting1_{TAGS[8]}{SUF}").mkdir()
    elif case == "pins_broken":
        with open(rig["T"] / "check_t2ct_gnest.py", "a") as f:
            f.write("# edit\n")
    elif case == "gpu_busy":
        (rig["FIX"] / "busy").write_text("GPU-fake-4\n")
    elif case == "nv_fail":
        (rig["FIX"] / "nv_fail").write_text("1")
    elif case == "same_gpu":
        gpus = "0 1 2 3 4 4"
    elif case == "five_gpus":
        gpus = "0 1 2 3 4"
    elif case == "not_gpu":
        gpus = "0 1 2 3 4 9"
    elif case == "disk_low":
        (rig["FIX"] / "df").write_text(str(30000 * 1024))             # 30000 MiB: above 20000, below 20000 + 9 x 2048
    elif case == "df_garbage":
        (rig["FIX"] / "df").write_text("lots")
    elif case == "g1ok_bytes":
        with open(EV / "GATE1_OK.json", "a") as f:
            f.write(" ")
    elif case in ("g1ok_not_pass", "g1ok_other_pin"):
        rec = json.load(open(EV / "GATE1_OK.json"))
        rec.update(**({"pass": False} if case == "g1ok_not_pass" else {"start_pins_sha256": "b" * 64}))
        json.dump(rec, open(EV / "GATE1_OK.json", "w"))
        rewrite(rig, "G1OK=", f"G1OK={EV / 'GATE1_OK.json'}; G1OK_SHA={sha(EV / 'GATE1_OK.json')}")
    elif case == "g1st_not_rc0":
        (EV / "gate1.status").write_text("rc=1\nseconds=5\nend=x\n")
        rewrite(rig, "G1ST_SHA=", f"G1ST_SHA={sha(EV / 'gate1.status')}")
    elif case == "applied_bytes":
        with open(EV / "POST_APPLY_SHA256.txt", "a") as f:
            f.write("\n")
    elif case == "applied_tree_differs":
        (rig["TREE"] / "config.py").write_text("x = 2\n")
    rc, log = go(rig, gpus)
    assert rc == code, (case, rc, log[-1500:])
    assert not any(p.name.startswith("called_") for p in rig["FIX"].iterdir())
    assert sorted(p.name for p in rig["R"].iterdir()) == ([f"291128+nuswide_setting1_{TAGS[5]}{SUF}"] if case == "run_dir_exists" else [])


def test_runner_every_external_stage_is_time_bounded():
    txt = open(os.path.join(HERE, "run_t2ct_curb.sh")).read()
    body = txt.split("ARG=${1:-}", 1)[1].replace("\\\n", " ")
    calls = [ln for ln in body.splitlines() if any(k in ln for k in ("$PY ", "$TRAIN_PY", "sha256sum -c", "nvidia-smi"))
             and not ln.lstrip().startswith("#")]
    assert calls and all("timeout" in ln for ln in calls), [ln for ln in calls if "timeout" not in ln]
    for fn in ("pins()", "floor()", "size_ok()", "filesha()", "gpuvalid()", "gpufree()"):
        seg = txt.split(fn, 1)[1].split("\n", 3)
        assert "timeout" in "\n".join(seg[:3]), fn
    assert 'timeout --kill-after=60 "$tmo"' in txt
    assert "TMO_COCO=7200; TMO_NUS=7200; TMO_FLICKR=3600" in txt and "FLOOR_MIB=38432" in txt


def test_runner_has_no_data_path_and_no_tmux_run():
    txt = open(os.path.join(HERE, "run_t2ct_curb.sh")).read()
    code = "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith("#"))
    assert "/data/" not in code.replace('startswith("/data/")', "") and "tmux_run.sh" not in code


def _path_check_code():
    txt = open(os.path.join(HERE, "run_t2ct_curb.sh")).read()
    seg = txt.split("> $OUT/path_check.log 2>&1 <<'PYEOF'", 1)[1].split("\n", 1)[1]
    return seg.split("\nPYEOF\n", 1)[0] + "\n"


def test_path_check_refuses_a_path_into_data_and_passes_a_clean_set(tmp_path):
    code = tmp_path / "pc.py"
    code.write_text(_path_check_code())
    cm = tmp_path / "cmds"
    cm.mkdir()
    link = tmp_path / "cache_link"
    os.symlink("/data/yschoi/never_read_target", link)               # realpath only; the target is never opened
    for t in TAGS:
        (cm / f"{t}.cmd").write_text(f"python x.py --tag {t} --cache /home/yschoi/gdna_cache_dense\n")
    man = tmp_path / "m.json"
    json.dump({"entries": [{"curb_tag": t} for t in TAGS]}, open(man, "w"))
    r = subprocess.run([PY, "-I", str(code), str(cm), str(man)] + TAGS, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    (cm / f"{TAGS[3]}.cmd").write_text(f"python x.py --tag {TAGS[3]} --cache {link}\n")
    r = subprocess.run([PY, "-I", str(code), str(cm), str(man)] + TAGS, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "never_read_target" in r.stdout, r.stdout + r.stderr


def test_real_commands_pass_the_path_check(tmp_path):
    code = tmp_path / "pc.py"
    code.write_text(_path_check_code())
    r = subprocess.run([PY, "-I", str(code), os.path.join(HERE, "cmds"), MAN] + TAGS, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "bad: []" in r.stdout, r.stdout + r.stderr
