"""(2026-11-29, T2CT T2 cells: CUR-T2 x 9 and CPD-T2 x 9) CPU tests for check_t2ct_t2.py and run_t2ct_t2.sh. No model forward, no
training, no score. Real artifacts are READ only and every real file a test inspects is first COPIED into tmp_path (never a hard link):
the two real base manifests (preflight), and the gate-1 G-off / G-mech runs plus the TCX BASE Flickr s42 run (args / log / e004) as the
real-artifact replay of the args, log and checkpoint rules. The runner is exercised as a COPY whose path lines point into tmp_path, with a
stub trainer and stub nvidia-smi / df first on PATH, against nine SYNTHETIC base runs per arm and synthetic manifests / evidence; the real
result root, the real stageT2CT/out and the real GPUs are never touched."""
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
ROUTE = "[storage_entry] route=/home/yschoi/GroundedDNA; run dir under /home/yschoi/GroundedDNA/result"
RES = "/home/yschoi/GroundedDNA/result"
REAL_MAN = {a: os.path.join(HERE, "manifests", f"T2_BASE_MANIFEST_{a}.json") for a in ("CURT2", "CPDT2")}
REAL_MAN_SHA = {"CURT2": "679cc2169d8f5fb4a95e4a7d8408f02e4542d5467badeabf4c2fb227e9b98706",
                "CPDT2": "506f0013cdea00653cd0038484c37f56aa425e0921711860b1ae898fef1eaa69"}
GOFF = os.path.join(RES, "261129+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPDT2OFF_N4_s42" + SUF)
GMECH = os.path.join(RES, "261129+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPDT2MECH_N4_s42" + SUF)
XB = os.path.join(RES, "261128+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPDXB_N59_s42" + SUF)
DSN = {"coco": "mscoco", "nus": "nuswide", "flickr": "flickr25k"}
DS = ("coco", "nus", "flickr")
SEEDS = (42, 43, 44)


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = _mod("check_t2ct_t2_t", os.path.join(HERE, "check_t2ct_t2.py"))
TAGS = {a: [C.tag(d, a, s) for d in DS for s in SEEDS] for a in C.ARMS}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def argline(k, v):
    v = str(v)
    return k + "-" * max(1, 30 - len(k)) + "-" * max(1, 70 - len(v)) + v


def failed(ok):
    return sorted(k for k, v in ok.items() if not v)


def _stub(p, body):
    p.write_text("#!/usr/bin/env bash\n" + body)
    p.chmod(0o755)


# ------------------------------------------------------------------ real manifests (read only)

@pytest.mark.parametrize("arm", ["CURT2", "CPDT2"])
def test_real_manifest_preflight_passes(tmp_path, arm):
    out = tmp_path / "pre.json"
    rc = C.main(["preflight", "--arm", arm, "--manifest", REAL_MAN[arm], "--manifest_sha", REAL_MAN_SHA[arm], "--out", str(out)])
    rec = json.load(open(out))
    assert rc == 0 and rec["pass"] is True and rec["base_problems"] == {} and all(rec["preflight_checks"].values()), rec


def test_real_manifests_name_their_own_base_only():
    """CURRENT and CPD bases are never mixed: every CUR-T2 base is a CUR-B run, every CPD-T2 base a TCX BASE (XB) run."""
    a, b = (json.load(open(REAL_MAN[x])) for x in ("CURT2", "CPDT2"))
    assert all("CURB_N59" in e["base_run"] and "261129+" in os.path.basename(e["base_run"]) for e in a["entries"])
    assert all("CPDXB_N59" in e["base_run"] and "261128+" in os.path.basename(e["base_run"]) for e in b["entries"])
    assert not {e["base_run"] for e in a["entries"]} & {e["base_run"] for e in b["entries"]}


def test_real_manifest_with_the_other_arm_is_a_manifest_failure(tmp_path):
    out = tmp_path / "pre.json"
    rc = C.main(["preflight", "--arm", "CPDT2", "--manifest", REAL_MAN["CURT2"], "--manifest_sha", REAL_MAN_SHA["CURT2"], "--out", str(out)])
    rec = json.load(open(out))
    assert rc == 1 and rec["pass"] is False
    assert failed(rec["manifest_checks"]) == ["every entry carries the arm's fixed rule (tags, expected args, changed / new keys, base values)",
                                             "manifest version 1, complete, arm = the runner's arm"]


# ------------------------------------------------------------------ real-artifact replay of the rules (copies of the gate-1 runs)

def _copy_args(src, dst, stop=None, tag=None):
    out = []
    for ln in open(src).read().splitlines():
        m = re.match(r"^([A-Za-z0-9_]+)-", ln)
        k = m.group(1) if m else None
        if k == "stop_after_epoch" and stop is not None:
            ln = argline(k, stop)
        elif k == "tag" and tag is not None:
            ln = argline(k, [tag])
        out.append(ln)
    open(dst, "w").write("\n".join(out) + "\n")


def _real_entry(arm, ds="flickr", s=42):
    return [e for e in json.load(open(REAL_MAN[arm]))["entries"] if (e["dataset"], e["seed"]) == (ds, s)][0]


def test_real_cpdt2_args_rule_on_the_gate1_mech_run(tmp_path):
    """The applied tree with the flag on (G-mech, CPD Flickr s42) vs the TCX BASE run: exactly one new key, codon_input_mix =
    top2_weighted. Only stop (4 -> 59) and the tag are set on the copy, as a real CPD-T2 run will have them."""
    e = _real_entry("CPDT2")
    a = tmp_path / "args.txt"
    _copy_args(os.path.join(GMECH, "args.txt"), a, stop=59, tag=e["t2_tag"])
    b = tmp_path / "base_args.txt"
    shutil.copyfile(os.path.join(XB, "args.txt"), b)
    ok, info = C.check_args(str(a), str(b), e)
    assert failed(ok) == [], (failed(ok), info)


def test_real_curt2_args_rule_on_the_gate1_pair(tmp_path):
    """G-off (flag omitted) vs G-mech (flag on), both from the applied tree: the args differ in codon_input_mix top1 -> top2_weighted
    only (stop and tag set on the copies as CUR-B / CUR-T2 have them)."""
    e = _real_entry("CURT2")
    a, b = tmp_path / "args.txt", tmp_path / "base_args.txt"
    _copy_args(os.path.join(GMECH, "args.txt"), a, stop=59, tag=e["t2_tag"])
    _copy_args(os.path.join(GOFF, "args.txt"), b, stop=59, tag=e["base_tag"])
    ok, info = C.check_args(str(a), str(b), e)
    assert failed(ok) == [], (failed(ok), info)


def test_real_flag_off_run_fails_the_cpdt2_args_rule(tmp_path):
    e = _real_entry("CPDT2")
    a, b = tmp_path / "args.txt", tmp_path / "base_args.txt"
    _copy_args(os.path.join(GOFF, "args.txt"), a, stop=59, tag=e["t2_tag"])
    shutil.copyfile(os.path.join(XB, "args.txt"), b)
    ok, _ = C.check_args(str(a), str(b), e)
    assert failed(ok) == ["codon_input_mix = top2_weighted", "every new key carries exactly the expected value"]


def _copy_log(src, dst):
    shutil.copyfile(os.path.join(src, "log.csv"), dst)


def test_real_log_rule_on_the_gate1_mech_run(tmp_path):
    """The real G-mech log (epochs 0..4) against the real TCX BASE log header: every rule passes except the length (0..59)."""
    a, b = tmp_path / "log.csv", tmp_path / "base_log.csv"
    _copy_log(GMECH, a)
    _copy_log(XB, b)
    ok, info = C.check_log(str(a), str(b))
    assert failed(ok) == ["log.csv epochs 0..59 in order"], failed(ok)
    assert info["max_train_img_changed"] > 0


def test_real_flag_off_log_fails_the_mix_rules(tmp_path):
    a, b = tmp_path / "log.csv", tmp_path / "base_log.csv"
    _copy_log(GOFF, a)
    _copy_log(XB, b)
    ok, _ = C.check_log(str(a), str(b))
    assert failed(ok) == sorted(["log.csv epochs 0..59 in order", "header = the base header plus exactly the 32 codon_mix columns",
                                 "train img / train txt / val img mix diagnostics finite in every row", "every observed w1 in [.5, 1] (AMEND1 F1)",
                                 "every observed changed in [0, 1]", "at least one TRAIN img changed > 0 (mix-active evidence; val not counted)"])


def test_real_checkpoint_keys_on_the_gate1_pair(tmp_path):
    """The real G-mech e004 vs the real G-off e004 (copies): same state_dict keys, shapes and dtypes; the tensors differ."""
    run, base = tmp_path / "run", tmp_path / "base"
    for src, d in ((GMECH, run), (GOFF, base)):
        dd = d / "epoch_ckpt" / "e004"
        dd.mkdir(parents=True)
        for f in ("model_state_dict.pth", "model_state_dict.pth.runtime.json"):
            shutil.copyfile(os.path.join(src, "epoch_ckpt", "e004", f), dd / f)
    e = {"ckpt_epochs": [4], "P": 4, "L": 4,
         "files": {"epoch_ckpt/e004/model_state_dict.pth": {"path": str(base / "epoch_ckpt" / "e004" / "model_state_dict.pth")}}}
    ok = C.check_ckpts(str(run), e)
    assert failed(ok) == [] and len(ok) == 2, ok                       # P = L = 4 here: one keys item
    assert sha(run / "epoch_ckpt" / "e004" / "model_state_dict.pth") != sha(base / "epoch_ckpt" / "e004" / "model_state_dict.pth")


# ------------------------------------------------------------------ synthetic base / T2 runs

BASE_HEAD = ["epoch", "train_loss", "train_acc", "val_map"]


def mix_value(c):
    if "_txt_" in c and c.startswith("val_"):
        return "nan"                                                  # validation text values are recorded, never checked
    return "0.6" if "_w1_" in c else "0.25"


def synth_base(d, arm, ds, s):
    os.makedirs(d)
    rule = C.ARMS[arm]
    lines = [argline("dataset", ds.upper()), argline("random_seed", s), argline("val_split_seed", 42),
             argline("tag", [C.tag(ds, rule["base"], s)]), argline("date", "261129" if arm == "CURT2" else "261128"),
             argline("save_result_path", "/x/r"), argline("save_log_path", "/x/l"), argline("save_model_state_path", "/x/m"),
             argline("stop_after_epoch", 59), argline("lr", "0.001"),
             argline("routing_plan_detach_pool", "False" if arm == "CURT2" else "True")]
    if arm == "CURT2":
        lines.append(argline("codon_input_mix", "top1"))
    open(os.path.join(d, "args.txt"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(d, "log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(BASE_HEAD)
        for i in range(60):
            w.writerow([str(i), f"{1.0 / (i + 1 + s):.6f}", f"{0.01 * i:.4f}", f"{0.5 + 0.001 * i:.4f}"])
    for e in C.CKPT_EPOCHS:
        dd = os.path.join(d, "epoch_ckpt", f"e{e:03d}")
        os.makedirs(dd)
        p = os.path.join(dd, "model_state_dict.pth")
        torch.save({"w": torch.full((3,), float(s * 100 + e)), "b": torch.zeros(2, dtype=torch.float32), "step": e}, p)
        json.dump({"checkpoint_sha256": sha(p)}, open(p + ".runtime.json", "w"))


def synth_t2(d, base, arm, e, date="291129"):
    """A T2 run that follows the rule: base args + the arm's flag change, base log header + the 32 mix columns, 12 checkpoints."""
    os.makedirs(d)
    out = []
    for ln in open(os.path.join(base, "args.txt")).read().splitlines():
        k = re.match(r"^([A-Za-z0-9_]+)-", ln).group(1)
        if k == "tag":
            ln = argline(k, [e["t2_tag"]])
        elif k == "date":
            ln = argline(k, date)
        elif k in ("save_result_path", "save_log_path", "save_model_state_path"):
            ln = argline(k, "/tmp/elsewhere/" + k)
        elif k == "codon_input_mix":
            ln = argline(k, "top2_weighted")
        out.append(ln)
    if arm == "CPDT2":
        out.append(argline("codon_input_mix", "top2_weighted"))
    open(os.path.join(d, "args.txt"), "w").write("\n".join(out) + "\n")
    cols = C.mix_columns()
    head = BASE_HEAD[:2] + cols + BASE_HEAD[2:]
    with open(os.path.join(d, "log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        for i in range(60):
            w.writerow([str(i), f"{1.1 / (i + 1):.6f}"] + [mix_value(c) for c in cols] + [f"{0.02 * i:.4f}", f"{0.4 + 0.001 * i:.4f}"])
    for ep in C.CKPT_EPOCHS:
        dd = os.path.join(d, "epoch_ckpt", f"e{ep:03d}")
        os.makedirs(dd)
        p = os.path.join(dd, "model_state_dict.pth")
        torch.save({"w": torch.full((3,), -float(ep)), "b": torch.ones(2, dtype=torch.float32), "step": ep}, p)
        json.dump({"checkpoint_sha256": sha(p)}, open(p + ".runtime.json", "w"))


def resave(p, obj):
    torch.save(obj, p)
    json.dump({"checkpoint_sha256": sha(p)}, open(str(p) + ".runtime.json", "w"))


def synth_manifest(root, arm):
    """Nine synthetic base runs + the arm's base record + a manifest in the real format (built by the same rules as the real one)."""
    rule = C.ARMS[arm]
    ents, runs = [], {}
    for ds in DS:
        for s in SEEDS:
            d = os.path.join(root, arm, "bases", f"{ds}_{s}")
            synth_base(d, arm, ds, s)
            runs[(ds, s)] = d
            P = C.PMAP[ds]
            files = {}
            for rel in ["args.txt", "log.csv"] + [f"epoch_ckpt/e{e:03d}/model_state_dict.pth{x}" for e in (P, 59) for x in ("", ".runtime.json")]:
                p = os.path.join(d, rel)
                files[rel] = {"path": p, "sha256": sha(p), "exists": True}
            ents.append({"arm": arm, "dataset": ds, "seed": s, "t2_tag": C.tag(ds, arm, s), "base_tag": C.tag(ds, rule["base"], s),
                         "P": P, "L": 59, "ckpt_epochs": C.CKPT_EPOCHS, "base_run": d,
                         "expect": {"random_seed": str(s), "val_split_seed": "42", "stop_after_epoch": "59", "codon_input_mix": C.MIX},
                         "changed": rule["changed"], "expected_new_keys": rule["new"], "base_values": rule["base_values"],
                         "base_absent": rule["base_absent"], "files": files})
    if arm == "CURT2":
        brp = os.path.join(root, arm, "curb", "CURB_OK.json")
        os.makedirs(os.path.dirname(brp))
        gate = os.path.join(root, arm, "curb", "gnest_gate.json")
        json.dump({"pass": True, "entries": {f"{d}_s{s}": {"status": "PASS"} for d in DS for s in SEEDS}}, open(gate, "w"))
        json.dump({"pass": True, "entries": {f"{d}_s{s}": "PASS" for d in DS for s in SEEDS}, "run_dirs": [runs[k] for k in sorted(runs)],
                   "pins_sha256": "c" * 64, "start_pins_sha256": "c" * 64, "pins_at_start_copy_sha256": "c" * 64,
                   "gnest_gate_sha256": sha(gate)}, open(brp, "w"))
    else:
        brp = os.path.join(root, arm, "greuse", "GREUSE_MANIFEST.json")
        os.makedirs(os.path.dirname(brp))
        json.dump({"complete": True, "missing": [], "entries": [
            {"dataset": e["dataset"], "seed": e["seed"], "run": e["base_run"], "cpdb_tag": e["base_tag"],
             "files": {k: {"path": f["path"], "sha256": f["sha256"]} for k, f in e["files"].items()}} for e in ents]}, open(brp, "w"))
    m = {"version": 1, "arm": arm, "base_kind": "synthetic", "base_record": [brp, sha(brp)], "complete": True, "missing": [],
         "rule": "synthetic", "entries": ents}
    p = os.path.join(root, arm, "manifest.json")
    json.dump(m, open(p, "w"), indent=1)
    return p, m


def rewrite_manifest(p, m):
    json.dump(m, open(p, "w"), indent=1)
    return sha(p)


@pytest.fixture(params=["CURT2", "CPDT2"])
def syn(request, tmp_path):
    arm = request.param
    man, m = synth_manifest(str(tmp_path / "SYN"), arm)
    res, wt, logdir = tmp_path / "R", tmp_path / "WR", tmp_path / "LOG"
    for d in (res, wt, logdir):
        d.mkdir()
    for e in m["entries"]:
        d = res / f"291129+{DSN[e['dataset']]}_setting1_{e['t2_tag']}{SUF}"
        synth_t2(str(d), e["base_run"], arm, e)
        (logdir / f"{e['t2_tag']}.log").write_text(ROUTE + "\nepoch 59 done\nrc=0\n")
    (logdir / "cells.txt").write_text("".join(f"0|{e['t2_tag']}\n" for e in m["entries"]))
    return {"arm": arm, "man": man, "m": m, "res": res, "wt": wt, "logdir": logdir, "tmp": tmp_path}


def gate(syn, man=None, man_sha=None):
    out = syn["tmp"] / f"gate_{len(list(syn['tmp'].glob('gate_*.json')))}.json"
    man = man or syn["man"]
    rc = C.main(["gate", "--arm", syn["arm"], "--manifest", man, "--manifest_sha", man_sha or sha(man), "--logdir", str(syn["logdir"]),
                 "--res", str(syn["res"]), "--wt_res", str(syn["wt"]), "--out", str(out)])
    return rc, json.load(open(out))


def preflight(syn, man=None, man_sha=None):
    out = syn["tmp"] / f"pre_{len(list(syn['tmp'].glob('pre_*.json')))}.json"
    man = man or syn["man"]
    rc = C.main(["preflight", "--arm", syn["arm"], "--manifest", man, "--manifest_sha", man_sha or sha(man), "--out", str(out)])
    return rc, json.load(open(out))


def ent(syn, ds="flickr", s=43):
    return [e for e in syn["m"]["entries"] if (e["dataset"], e["seed"]) == (ds, s)][0]


def run_dir(syn, ds="flickr", s=43):
    return syn["res"] / f"291129+{DSN[ds]}_setting1_{ent(syn, ds, s)['t2_tag']}{SUF}"


def test_synthetic_gate_positive(syn):
    rc, g = gate(syn)
    assert rc == 0 and g["pass"] is True and len(g["entries"]) == 9, {k: v["failed"] for k, v in g["entries"].items()}
    n = {k: len(v["checks"]) for k, v in g["entries"].items()}
    assert set(n.values()) == {5 + 10 + 7 + 14}, n


def test_synthetic_preflight_positive(syn):
    rc, p = preflight(syn)
    assert rc == 0 and p["pass"] is True and p["base_problems"] == {}, p


def _set_arg(p, key, value=None, drop=False, add=None):
    lines = []
    for ln in open(p).read().splitlines():
        k = re.match(r"^([A-Za-z0-9_]+)-", ln).group(1)
        if k == key:
            if drop:
                continue
            ln = argline(k, value)
        lines.append(ln)
    if add:
        lines.append(argline(*add))
    open(p, "w").write("\n".join(lines) + "\n")


A = "args: "
SHARED = A + "shared keys equal except save paths / date / tag, apart from exactly the arm's changed keys"
NEWSET, NEWVAL = A + "new keys = exactly the arm's new keys", A + "every new key carries exactly the expected value"
MIXV, CHG = A + "codon_input_mix = top2_weighted", A + "every changed key goes exactly base value -> T2 value"
ARGS_NEG = [
    ("base key missing", dict(key="lr", drop=True), {"CURT2": [A + "no base key missing"], "CPDT2": [A + "no base key missing"]}),
    ("extra key", dict(key="zz_none", add=("zz_extra", "1")), {"CURT2": [NEWSET, NEWVAL], "CPDT2": [NEWSET, NEWVAL]}),
    ("shared key changed", dict(key="lr", value="0.002"), {"CURT2": [SHARED], "CPDT2": [SHARED]}),
    ("mix value top1", dict(key="codon_input_mix", value="top1"), {"CURT2": [SHARED, CHG, MIXV], "CPDT2": [NEWVAL, MIXV]}),
    ("mix key dropped", dict(key="codon_input_mix", drop=True),
     {"CURT2": [A + "no base key missing", SHARED, CHG, MIXV], "CPDT2": [NEWSET, NEWVAL, MIXV]}),
    ("random_seed changed", dict(key="random_seed", value="42"), {"CURT2": [SHARED, A + "random_seed = 43 in both"],
                                                                  "CPDT2": [SHARED, A + "random_seed = 43 in both"]}),
    ("val_split_seed changed", dict(key="val_split_seed", value="43"), {"CURT2": [SHARED, A + "val_split_seed = 42 in both"],
                                                                         "CPDT2": [SHARED, A + "val_split_seed = 42 in both"]}),
    ("stop 58", dict(key="stop_after_epoch", value="58"), {"CURT2": [SHARED, A + "stop_after_epoch = 59 in both"],
                                                          "CPDT2": [SHARED, A + "stop_after_epoch = 59 in both"]}),
    ("other tag", dict(key="tag", value=["td1_flickr_other"]), {"CURT2": [A + "tag line names the T2 tag"],
                                                                "CPDT2": [A + "tag line names the T2 tag"]}),
]


@pytest.mark.parametrize("name,kw,want", ARGS_NEG, ids=[n[0] for n in ARGS_NEG])
def test_gate_args_negatives(syn, name, kw, want):
    _set_arg(run_dir(syn) / "args.txt", **kw)
    rc, g = gate(syn)
    assert rc == 1 and g["entries"]["flickr_s43"]["status"] == "NOT ESTABLISHED"
    assert sorted(g["entries"]["flickr_s43"]["failed"]) == sorted(want[syn["arm"]]), g["entries"]["flickr_s43"]["failed"]
    assert all(v["status"] == "PASS" for k, v in g["entries"].items() if k != "flickr_s43")


def _edit_log(p, fn):
    rows = list(csv.reader(open(p)))
    rows = fn(rows) or rows
    with open(p, "w", newline="") as f:
        csv.writer(f).writerows(rows)


def _col(rows, name):
    return rows[0].index(name)


def _set_cell(name, value, row=30):
    def f(rows):
        rows[row][_col(rows, name)] = value
    return f


def _set_col(name, value):
    def f(rows):
        i = _col(rows, name)
        for r in rows[1:]:
            r[i] = value
    return f


def _drop_col(name):
    def f(rows):
        i = _col(rows, name)
        return [r[:i] + r[i + 1:] for r in rows]
    return f


def _no_train_img_change(rows):
    for c in [c for c in rows[0] if c.startswith("train_codon_mix_img_changed_")]:
        i = _col(rows, c)
        for r in rows[1:]:
            r[i] = "0.0"


Lg = "log: "
LOG_NEG = [
    ("epochs 0..58", lambda rows: rows[:-1], [Lg + "log.csv epochs 0..59 in order"]),
    ("mix column missing", _drop_col("val_codon_mix_img_w1_s2"),
     [Lg + "header = the base header plus exactly the 32 codon_mix columns", Lg + "train img / train txt / val img mix diagnostics finite in every row"]),
    ("extra column", lambda rows: [r + ["0"] for r in rows], [Lg + "header = the base header plus exactly the 32 codon_mix columns"]),
    ("base columns reordered", lambda rows: [[r[0], r[1]] + r[2:-2] + [r[-1], r[-2]] for r in rows],
     [Lg + "header = the base header plus exactly the 32 codon_mix columns"]),
    ("train_loss nan", _set_cell("train_loss", "nan"), [Lg + "every base train_* value present and finite in every row"]),
    ("train txt w1 nan", _set_cell("train_codon_mix_txt_w1_s3", "nan"), [Lg + "train img / train txt / val img mix diagnostics finite in every row"]),
    ("w1 below .5", _set_cell("train_codon_mix_img_w1_s1", "0.4"), [Lg + "every observed w1 in [.5, 1] (AMEND1 F1)"]),
    ("changed above 1", _set_cell("val_codon_mix_img_changed_s4", "1.2"), [Lg + "every observed changed in [0, 1]"]),
    ("no train img change (val only)", _no_train_img_change, [Lg + "at least one TRAIN img changed > 0 (mix-active evidence; val not counted)"]),
]


@pytest.mark.parametrize("name,fn,want", LOG_NEG, ids=[n[0] for n in LOG_NEG])
def test_gate_log_negatives(syn, name, fn, want):
    _edit_log(run_dir(syn) / "log.csv", fn)
    rc, g = gate(syn)
    assert rc == 1 and sorted(g["entries"]["flickr_s43"]["failed"]) == sorted(want), g["entries"]["flickr_s43"]["failed"]
    assert all(v["status"] == "PASS" for k, v in g["entries"].items() if k != "flickr_s43")


def test_gate_val_text_values_are_not_checked(syn):
    """Validation text mix values are recorded as observed (the text path runs in training only for this term); nan there passes."""
    _edit_log(run_dir(syn) / "log.csv", _set_col("val_codon_mix_txt_changed_s1", "nan"))
    rc, g = gate(syn)
    assert rc == 0 and g["pass"] is True


K = "ckpt: "


def _ck(d, e):
    return d / "epoch_ckpt" / f"e{e:03d}" / "model_state_dict.pth"


def _ck_neg(case, d):
    if case == "missing e029":
        shutil.rmtree(d / "epoch_ckpt" / "e029")
    elif case == "sidecar e054":
        json.dump({"checkpoint_sha256": "5" * 64}, open(str(_ck(d, 54)) + ".runtime.json", "w"))
    elif case == "extra key at P":
        resave(_ck(d, 9), {"w": torch.zeros(3), "b": torch.ones(2), "step": 9, "zz": torch.zeros(1)})
    elif case == "shape at L":
        resave(_ck(d, 59), {"w": torch.zeros(4), "b": torch.ones(2), "step": 59})
    elif case == "dtype at P":
        resave(_ck(d, 9), {"w": torch.zeros(3, dtype=torch.float64), "b": torch.ones(2), "step": 9})
    elif case == "L missing":
        shutil.rmtree(d / "epoch_ckpt" / "e059")


CK_NEG = [("missing e029", [K + "e029 present and bytes = its runtime sidecar sha"]),
          ("sidecar e054", [K + "e054 present and bytes = its runtime sidecar sha"]),
          ("extra key at P", [K + "e009 same state_dict keys, shapes and dtypes as the base e009"]),
          ("shape at L", [K + "e059 same state_dict keys, shapes and dtypes as the base e059"]),
          ("dtype at P", [K + "e009 same state_dict keys, shapes and dtypes as the base e009"]),
          ("L missing", [K + "e059 present and bytes = its runtime sidecar sha", K + "e059 same state_dict keys, shapes and dtypes as the base e059"])]


@pytest.mark.parametrize("case,want", CK_NEG, ids=[c[0] for c in CK_NEG])
def test_gate_checkpoint_negatives(syn, case, want):
    _ck_neg(case, run_dir(syn))
    rc, g = gate(syn)
    assert rc == 1 and sorted(g["entries"]["flickr_s43"]["failed"]) == sorted(want), g["entries"]["flickr_s43"]["failed"]
    assert all(v["status"] == "PASS" for k, v in g["entries"].items() if k != "flickr_s43")


def test_gate_unreadable_checkpoint_is_a_recorded_stage_error(syn):
    p = _ck(run_dir(syn), 9)
    p.write_bytes(b"not a checkpoint")
    json.dump({"checkpoint_sha256": sha(p)}, open(str(p) + ".runtime.json", "w"))
    rc, g = gate(syn)
    e = g["entries"]["flickr_s43"]
    assert rc == 1 and e["failed"] == ["checkpoints: evaluated without an exception"] and e["info"]["errors"][0]["stage"] == "checkpoints"
    assert all(v["status"] == "PASS" for k, v in g["entries"].items() if k != "flickr_s43")


@pytest.mark.parametrize("case", ["base_changed", "rc1", "two_main", "also_in_worktree", "none", "no_route", "traceback", "missing_args"])
def test_gate_entry_negatives(syn, case):
    e, d = ent(syn), run_dir(syn)
    want = {"base_changed": ["base files still = the manifest sha"], "rc1": ["runner rc 0"],
            "two_main": [f"exactly one run dir under {syn['res']}, none in the worktree result/"],
            "also_in_worktree": [f"exactly one run dir under {syn['res']}, none in the worktree result/"],
            "none": [f"exactly one run dir under {syn['res']}, none in the worktree result/"],
            "no_route": ["cell log names the round-7 route"], "traceback": ["cell log has no Traceback"],
            "missing_args": ["args: evaluated without an exception"]}[case]
    if case == "base_changed":
        with open(e["files"]["log.csv"]["path"], "a") as f:
            f.write("60,0,0,0\n")
    elif case == "rc1":
        (syn["logdir"] / "cells.txt").write_text((syn["logdir"] / "cells.txt").read_text().replace(f"0|{e['t2_tag']}", f"1|{e['t2_tag']}"))
    elif case == "two_main":
        shutil.copytree(d, syn["res"] / d.name.replace("291129+", "291130+"))
    elif case == "also_in_worktree":
        (syn["wt"] / d.name).mkdir()
    elif case == "none":
        shutil.rmtree(d)
    elif case == "no_route":
        (syn["logdir"] / f"{e['t2_tag']}.log").write_text("epoch 59 done\nrc=0\n")
    elif case == "traceback":
        (syn["logdir"] / f"{e['t2_tag']}.log").write_text(ROUTE + "\nTraceback (most recent call last):\nrc=0\n")
    else:
        os.unlink(d / "args.txt")
    rc, g = gate(syn)
    assert rc == 1 and g["entries"]["flickr_s43"]["failed"] == want, g["entries"]["flickr_s43"]["failed"]
    assert all(v["status"] == "PASS" for k, v in g["entries"].items() if k != "flickr_s43")
    # (battery run 1: 'ambiguous / changed-base entry read further' were undetected) an ambiguous run-dir set or a changed base is NOT
    # read further: only the 5 entry items exist; a readable entry has all 36 (27 when the args stage itself raised)
    n = {"base_changed": 5, "two_main": 5, "also_in_worktree": 5, "none": 5, "rc1": 36, "no_route": 36, "traceback": 36, "missing_args": 27}[case]
    assert len(g["entries"]["flickr_s43"]["checks"]) == n, sorted(g["entries"]["flickr_s43"]["checks"])


def test_gate_malformed_cells_line_fails_every_entry_and_is_recorded(syn):
    with open(syn["logdir"] / "cells.txt", "a") as f:
        f.write("garbage-without-a-bar\n")
    rc, g = gate(syn)
    assert rc == 1 and len(g["entries"]) == 9
    for v in g["entries"].values():
        assert sorted(v["failed"]) == ["runner rc 0", "runner rc: evaluated without an exception"]


def test_gate_manifest_failure_reads_no_entry(syn):
    rc, g = gate(syn, man_sha="0" * 64)
    assert rc == 1 and g["pass"] is False and "entries" not in g and failed(g["manifest_checks"]) == ["manifest bytes = the fixed sha"]


@pytest.mark.parametrize("cmd", ["preflight", "gate"])
def test_unreadable_manifest_is_a_manifest_failure(syn, cmd):
    p = syn["tmp"] / "broken.json"
    p.write_text("{broken")
    rc, g = (preflight if cmd == "preflight" else gate)(syn, man=str(p), man_sha=sha(p))
    assert rc == 1 and g["pass"] is False and g["manifest_checks"]["manifest readable as a JSON object"] is False


# ------------------------------------------------------------------ preflight negatives

def _tamper_entry(syn, fn):
    m = json.load(open(syn["man"]))
    fn(m)
    return rewrite_manifest(syn["man"], m)


RULE = "every entry carries the arm's fixed rule (tags, expected args, changed / new keys, base values)"
MAN_NEG = [
    ("changed keys emptied", lambda m: m["entries"][0].update(changed={"x": ["a", "b"]}), [RULE]),
    ("new keys added", lambda m: m["entries"][2].update(expected_new_keys={"zz": "1"}), [RULE]),
    ("base value", lambda m: m["entries"][4].update(base_values={"routing_plan_detach_pool": "maybe"}), [RULE]),
    ("t2 tag", lambda m: m["entries"][5].update(t2_tag="td1_nus_x"), [RULE]),
    ("base tag", lambda m: m["entries"][6].update(base_tag="td1_flickr_x"), [RULE]),
    ("expect stop", lambda m: m["entries"][1]["expect"].update(stop_after_epoch="44"), [RULE]),
    ("checkpoint list", lambda m: m["entries"][3].update(ckpt_epochs=[4, 9]), ["P = 44 / 9 / 9, L = 59, checkpoints e004..e059"]),
    ("P", lambda m: m["entries"][0].update(P=39), ["P = 44 / 9 / 9, L = 59, checkpoints e004..e059"]),
    ("eight entries", lambda m: m["entries"].pop(), ["exactly the 9 (dataset, seed) entries, each once"]),
    ("incomplete", lambda m: m.update(complete=False), ["manifest version 1, complete, arm = the runner's arm"]),
]


@pytest.mark.parametrize("name,fn,want", MAN_NEG, ids=[n[0] for n in MAN_NEG])
def test_preflight_manifest_negatives(syn, name, fn, want):
    s = _tamper_entry(syn, fn)
    rc, p = preflight(syn, man_sha=s)
    assert rc == 1 and p["pass"] is False and failed(p["manifest_checks"]) == want, failed(p["manifest_checks"])


def _record(syn):
    return syn["m"]["base_record"][0]


def _rewrite_record(syn, fn):
    p = _record(syn)
    r = json.load(open(p))
    fn(r)
    json.dump(r, open(p, "w"))
    m = json.load(open(syn["man"]))
    m["base_record"][1] = sha(p)
    return rewrite_manifest(syn["man"], m)


def test_preflight_base_record_bytes_changed(syn):
    with open(_record(syn), "a") as f:
        f.write(" ")
    rc, p = preflight(syn)
    assert rc == 1 and failed(p["preflight_checks"]) == ["the base record has the manifest sha and binds every base run"]


@pytest.mark.parametrize("case", ["not_pass_or_incomplete", "run_not_bound"])
def test_preflight_base_record_content(syn, case):
    def fn(r):
        if syn["arm"] == "CURT2":
            if case == "not_pass_or_incomplete":
                r["entries"]["nus_s44"] = "NOT ESTABLISHED"
            else:
                r["run_dirs"] = r["run_dirs"][1:]
        else:
            if case == "not_pass_or_incomplete":
                r["complete"] = False
            else:
                r["entries"][3]["files"]["log.csv"]["sha256"] = "9" * 64
    s = _rewrite_record(syn, fn)
    rc, p = preflight(syn, man_sha=s)
    assert rc == 1 and failed(p["preflight_checks"]) == ["the base record has the manifest sha and binds every base run"], p


def _rehash_base(syn, rel, i=7):
    m = json.load(open(syn["man"]))
    f = m["entries"][i]["files"][rel]
    f["sha256"] = sha(f["path"])
    if syn["arm"] == "CPDT2":
        r = json.load(open(_record(syn)))
        r["entries"][i]["files"][rel]["sha256"] = f["sha256"]
        json.dump(r, open(_record(syn), "w"))
        m["base_record"][1] = sha(_record(syn))
    else:
        pass
    return rewrite_manifest(syn["man"], m), m["entries"][i]


@pytest.mark.parametrize("case", ["base_file_changed", "base_file_missing", "base_stop_44", "base_value", "base_absent_key", "base_log_short",
                                  "base_tag"])
def test_preflight_base_negatives(syn, case):
    e = syn["m"]["entries"][7]                                        # flickr s43
    key = f"{e['dataset']}_s{e['seed']}"
    args, log = e["files"]["args.txt"]["path"], e["files"]["log.csv"]["path"]
    s = None
    if case == "base_file_changed":
        with open(log, "a") as f:
            f.write("60,0,0,0\n")
        want = ["log.csv", "base content not read (a base file is missing or changed)"]
    elif case == "base_file_missing":
        os.unlink(args)
        want = ["args.txt", "base content not read (a base file is missing or changed)"]
    else:
        if case == "base_stop_44":
            _set_arg(args, "stop_after_epoch", "44")
            want = ["base args: random_seed = s, val_split_seed = 42, stop_after_epoch = 59"]
        elif case == "base_value":
            _set_arg(args, "routing_plan_detach_pool", "True" if syn["arm"] == "CURT2" else "False")
            want = ["base args: the arm's base values"]
        elif case == "base_tag":                                       # (battery run 1: 'base tag check off' was undetected)
            _set_arg(args, "tag", [C.tag("flickr", C.ARMS[syn["arm"]]["base"], 44)])
            want = ["base args: tag line names the base tag"]
        elif case == "base_absent_key":
            if syn["arm"] == "CURT2":
                _set_arg(args, "codon_input_mix", drop=True)
                want = ["base args: the arm's base values"]
            else:
                _set_arg(args, "zz", add=("codon_input_mix", "top1"))
                want = ["base args: the arm's absent keys are absent"]
        else:
            _edit_log(log, lambda rows: rows[:46])
            want = ["base log: epochs 0..59 in order"]
        s, _ = _rehash_base(syn, "args.txt" if case != "base_log_short" else "log.csv")
    rc, p = preflight(syn, man_sha=s)
    assert rc == 1 and p["pass"] is False and list(p["base_problems"]) == [key], p["base_problems"]
    assert p["base_problems"][key] == want, p["base_problems"][key]


# ------------------------------------------------------------------ runner (copy with stubs, synthetic bases)

@pytest.fixture
def rig(tmp_path):
    T = tmp_path / "T"
    T.mkdir()
    for f in ("gen_t2ct.py", "check_t2ct_gnest.py", "check_t2ct_t2.py"):
        shutil.copy(os.path.join(HERE, f), T / f)
    shutil.copytree(os.path.join(HERE, "cmds"), T / "cmds")
    R, WR, FIX, BIN, EV, TREE = (tmp_path / x for x in ("R", "WR", "FIX", "bin", "EV", "TREE"))
    for d in (R, WR, FIX, BIN, EV, TREE):
        d.mkdir()
    mans = {}
    for arm in ("CURT2", "CPDT2"):
        man, m = synth_manifest(str(tmp_path / "SYN"), arm)
        mans[arm] = (man, m)
        for e in m["entries"]:
            synth_t2(str(FIX / e["t2_tag"]), e["base_run"], arm, e)
    curb = tmp_path / "SYN" / "CURT2" / "curb"
    _stub(BIN / "train_stub", f'''t=""; prev=""; for x in "$@"; do [ "$prev" = "--tag" ] && t=$x; prev=$x; done
touch {FIX}/called_$t; rc=$(cat {FIX}/$t.rc 2>/dev/null || echo 0); echo "{ROUTE}"
case $t in td1_nus*) sleep 2 ;; esac
case $t in td1_coco*) n=mscoco ;; td1_nus*) n=nuswide ;; td1_flickr*) n=flickr25k ;; esac
[ -e {FIX}/mutate_pin ] && case $t in td1_flickr*_s44) true ;; *) false ;; esac && echo "# changed" >> {T}/gen_t2ct.py
[ "$rc" -eq 0 ] && cp -r {FIX}/$t "{R}/291129+${{n}}_setting1_$t{SUF}"; exit $rc
''')
    _stub(BIN / "nvidia-smi", f'''[ -e {FIX}/nv_fail ] && exit 9
case "$*" in
  *--query-gpu=index*) printf '0\\n1\\n2\\n3\\n4\\n5\\n' ;;
  *--query-compute-apps=gpu_uuid*) cat {FIX}/busy 2>/dev/null; true ;;
  *--query-gpu=uuid*) for a in "$@"; do last=$a; done; echo "GPU-fake-$last" ;;
esac
''')
    _stub(BIN / "df", f'''echo Avail; cat {FIX}/df 2>/dev/null || echo 200000000; exit $(cat {FIX}/df_rc 2>/dev/null || echo 0)
''')
    pin_hash = "a" * 64
    g1ok = EV / "GATE1_OK.json"
    json.dump({"pass": True, "pins_sha256": pin_hash, "start_pins_sha256": pin_hash}, open(g1ok, "w"))
    g1st = EV / "gate1.status"
    g1st.write_text("rc=0\nseconds=294\nend=2026-11-29 17:55:33\n")
    cst = EV / "curb.status"
    cst.write_text("rc=0\nseconds=5644\nend=2026-11-29 22:59:23\n")
    (TREE / "config.py").write_text("x = 1\n")
    applied = EV / "POST_APPLY_SHA256.txt"
    applied.write_text(f"{sha(TREE / 'config.py')}  config.py\n")
    for arm in ("CURT2", "CPDT2"):
        subprocess.run(f"cd {T} && sha256sum gen_t2ct.py check_t2ct_gnest.py check_t2ct_t2.py cmds/*.cmd > {T}/PINS_T2CT_{arm}.txt",
                       shell=True, check=True)
    cok, cg = curb / "CURB_OK.json", curb / "gnest_gate.json"
    ov = {"T=": f"T={T}", "R=": f"R={R}; WR={WR}", "TRAIN_PY=": f"TRAIN_PY={BIN}/train_stub",
          "MAN_CURT2=": f"MAN_CURT2={mans['CURT2'][0]}; MAN_CURT2_SHA={sha(mans['CURT2'][0])}",
          "MAN_CPDT2=": f"MAN_CPDT2={mans['CPDT2'][0]}; MAN_CPDT2_SHA={sha(mans['CPDT2'][0])}",
          "G1OK=": f"G1OK={g1ok}; G1OK_SHA={sha(g1ok)}", "G1PIN=": f"G1PIN={pin_hash}",
          "G1ST=": f"G1ST={g1st}", "G1ST_SHA=": f"G1ST_SHA={sha(g1st)}", "APPLIED=": f"APPLIED={applied}; APPLIED_SHA={sha(applied)}",
          "APPLIED_TREE=": f"APPLIED_TREE={TREE}", "CURBOK=": f"CURBOK={cok}; CURBOK_SHA={sha(cok)}",
          "CURBG=": f"CURBG={cg}; CURBG_SHA={sha(cg)}", "CURBST=": f"CURBST={cst}", "CURBST_SHA=": f"CURBST_SHA={sha(cst)}",
          "CURBPIN=": "CURBPIN=" + "c" * 64}
    seen = {k: 0 for k in ov}
    lines = []
    for ln in open(os.path.join(HERE, "run_t2ct_t2.sh")).read().splitlines():
        for k, v in ov.items():
            if ln.startswith(k):
                ln = v
                seen[k] += 1
        lines.append(ln)
    assert all(n == 1 for n in seen.values()), seen
    txt = "\n".join(lines) + "\n"
    assert "/stageT2CT/out" not in txt.replace(f"T={T}", "") and "/home/yschoi/GroundedDNA/result" not in txt
    runner = tmp_path / "runner.sh"
    runner.write_text(txt)
    return {"T": T, "R": R, "WR": WR, "FIX": FIX, "BIN": BIN, "EV": EV, "TREE": TREE, "mans": mans, "runner": runner, "curb": curb,
            "tmp": tmp_path}


def rewrite(rig, key, value):
    txt = rig["runner"].read_text().splitlines()
    n = [i for i, ln in enumerate(txt) if ln.startswith(key)]
    assert len(n) == 1
    txt[n[0]] = value
    rig["runner"].write_text("\n".join(txt) + "\n")


def go(rig, arm="CURT2", gpus="0 1 2 3 4 5", extra=None):
    env = {**os.environ, "PATH": f"{rig['BIN']}:{os.environ['PATH']}"}
    argv = ["bash", str(rig["runner"])] + ([arm, gpus] if extra is None else extra)
    r = subprocess.run(argv, capture_output=True, text=True, timeout=900, env=env)
    return r.returncode, r.stdout + r.stderr


def nothing_dispatched(rig):
    return not any(p.name.startswith("called_") for p in rig["FIX"].iterdir()) and not any(rig["R"].iterdir())


def out(rig, arm="CURT2"):
    return rig["T"] / "out" / arm.lower()


@pytest.mark.parametrize("arm", ["CURT2", "CPDT2"])
def test_runner_success_path(rig, arm):
    rc, log = go(rig, arm)
    assert rc == 0 and "t2 ok" in log, log[-3000:]
    rec = json.load(open(out(rig, arm) / "T2_OK.json"))
    assert rec["pass"] is True and rec["arm"] == arm and sorted(rec["entries"]) == sorted(f"{d}_s{s}" for d in DS for s in SEEDS)
    assert all(v == "PASS" for v in rec["entries"].values())
    assert (rec["curb_evidence_sha256"] is not None) == (arm == "CURT2")
    tm = {r["tag"]: r for r in rec["timings"]}
    T = TAGS[arm]
    assert len(tm) == 9 and sorted(tm) == sorted(T) and all(r["rc"] == "0" for r in tm.values())
    for i in range(3):
        assert tm[T[i]]["gpu"] == str(i) and tm[T[i]]["uuid"] == f"GPU-fake-{i}"
        assert tm[T[3 + i]]["gpu"] == tm[T[6 + i]]["gpu"] == str(3 + i)
        assert tm[T[6 + i]]["start"] >= tm[T[3 + i]]["end"]                # NUS then Flickr on the same GPU, never together
    assert len(rec["gpu_map"]) == 6 and len(rec["sizes"]) == 10
    assert (out(rig, arm) / "not_started.txt").read_text() == ""
    other = "CPDT2" if arm == "CURT2" else "CURT2"
    assert not out(rig, other).exists() and not any((rig["FIX"] / f"called_{t}").exists() for t in TAGS[other])


def test_runner_cpdt2_does_not_read_the_curb_evidence(rig):
    os.unlink(rig["EV"] / "curb.status")
    os.unlink(rig["curb"] / "gnest_gate.json")
    rc, log = go(rig, "CPDT2")
    assert rc == 0 and "t2 ok" in log, log[-2000:]
    rc, log = go(rig, "CURT2")
    assert rc == 8 and "is not the recorded" in log and not any((rig["FIX"] / f"called_{t}").exists() for t in TAGS["CURT2"]), log[-1500:]
    assert not out(rig, "CURT2").exists()


@pytest.mark.parametrize("extra", [["CURB", "0 1 2 3 4 5"], ["CURT2"], ["0 1 2 3 4 5"], ["curt2", "0 1 2 3 4 5"], ["CURT2", "0 1 2 3 4 5", "x"]])
def test_runner_usage(rig, extra):
    rc, log = go(rig, extra=extra)
    assert rc == 2 and "usage" in log and nothing_dispatched(rig) and not (rig["T"] / "out").exists(), (extra, rc, log[-800:])


REFUSALS = [("out_exists", 4), ("run_dir_exists", 4), ("wt_run_dir_exists", 4), ("pins_broken", 3), ("gpu_busy", 7), ("nv_fail", 7),
            ("same_gpu", 2), ("five_gpus", 2), ("not_gpu", 2), ("disk_low", 6), ("df_garbage", 6), ("df_rc", 6), ("g1ok_bytes", 8),
            ("g1ok_not_pass", 8), ("g1ok_other_pin", 8), ("g1st_not_rc0", 8), ("applied_bytes", 8), ("applied_tree_differs", 8),
            ("curbok_bytes", 8), ("curbok_one_entry", 8), ("curbok_other_pin", 8), ("curbok_other_gate", 8), ("curbg_bytes", 8),
            ("curbg_not_pass", 8), ("curbst_bytes", 8), ("curbst_not_rc0", 8), ("base_changed", 9), ("manifest_bytes", 9),
            ("manifest_tag_rule", 9), ("runner_tags", 5)]


@pytest.mark.parametrize("case,code", REFUSALS, ids=[r[0] for r in REFUSALS])
def test_runner_preflight_refusals(rig, case, code):
    gpus, EV, arm = "0 1 2 3 4 5", rig["EV"], "CURT2"
    T = TAGS[arm]
    cok, cg = rig["curb"] / "CURB_OK.json", rig["curb"] / "gnest_gate.json"
    if case == "out_exists":
        out(rig).mkdir(parents=True)
    elif case == "run_dir_exists":
        (rig["R"] / f"291128+nuswide_setting1_{T[5]}{SUF}").mkdir()
    elif case == "wt_run_dir_exists":
        (rig["WR"] / f"291128+flickr25k_setting1_{T[8]}{SUF}").mkdir()
    elif case == "pins_broken":
        with open(rig["T"] / "check_t2ct_t2.py", "a") as f:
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
    elif case == "df_rc":
        (rig["FIX"] / "df_rc").write_text("9")                         # a sufficient number but df exits 9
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
    elif case == "curbok_bytes":
        with open(cok, "a") as f:
            f.write(" ")
    elif case in ("curbok_one_entry", "curbok_other_pin", "curbok_other_gate"):
        rec = json.load(open(cok))
        if case == "curbok_one_entry":
            rec["entries"]["nus_s43"] = "NOT ESTABLISHED"
        elif case == "curbok_other_pin":
            rec["pins_at_start_copy_sha256"] = "d" * 64
        else:
            rec["gnest_gate_sha256"] = "e" * 64
        json.dump(rec, open(cok, "w"))
        rewrite(rig, "CURBOK=", f"CURBOK={cok}; CURBOK_SHA={sha(cok)}")
    elif case == "curbg_bytes":
        with open(cg, "a") as f:
            f.write(" ")
    elif case == "curbg_not_pass":
        g = json.load(open(cg))
        g["entries"]["coco_s44"]["status"] = "NOT ESTABLISHED"
        json.dump(g, open(cg, "w"))
        rewrite(rig, "CURBG=", f"CURBG={cg}; CURBG_SHA={sha(cg)}")
        rec = json.load(open(cok))
        rec["gnest_gate_sha256"] = sha(cg)
        json.dump(rec, open(cok, "w"))
        rewrite(rig, "CURBOK=", f"CURBOK={cok}; CURBOK_SHA={sha(cok)}")
    elif case == "curbst_bytes":
        with open(EV / "curb.status", "a") as f:
            f.write("\n")
    elif case == "curbst_not_rc0":
        (EV / "curb.status").write_text("rc=10\nseconds=5\nend=x\n")
        rewrite(rig, "CURBST_SHA=", f"CURBST_SHA={sha(EV / 'curb.status')}")
    elif case == "base_changed":
        e = rig["mans"][arm][1]["entries"][4]
        with open(e["files"]["log.csv"]["path"], "a") as f:
            f.write("60,0,0,0\n")
    elif case == "manifest_bytes":
        with open(rig["mans"][arm][0], "a") as f:
            f.write("\n")
    elif case == "manifest_tag_rule":
        man, m = rig["mans"][arm]
        m = json.loads(json.dumps(m))
        m["entries"][0]["t2_tag"] = T[1]
        rewrite(rig, "MAN_CURT2=", f"MAN_CURT2={man}; MAN_CURT2_SHA={rewrite_manifest(man, m)}")
    elif case == "runner_tags":                                         # the runner's list differs from the (valid) manifest
        ln = [x for x in rig["runner"].read_text().splitlines() if x.startswith("TAGS_CURT2=(")][0]
        rewrite(rig, "TAGS_CURT2=(", ln.replace(T[0], TAGS["CPDT2"][0], 1))
    rc, log = go(rig, arm, gpus)
    assert rc == code, (case, rc, log[-1500:])
    assert not any(p.name.startswith("called_") for p in rig["FIX"].iterdir())
    assert sorted(p.name for p in rig["R"].iterdir()) == ([f"291128+nuswide_setting1_{T[5]}{SUF}"] if case == "run_dir_exists" else [])
    assert not (out(rig) / "T2_OK.json").exists()


def test_runner_manifest_tag_rule_is_also_refused_by_the_preflight(rig):
    """A manifest whose tags break the arm rule but still match the runner never reaches a dispatch (preflight rc 9)."""
    man, m = rig["mans"]["CPDT2"]
    m = json.loads(json.dumps(m))
    m["entries"][2]["base_tag"] = "td1_coco_x"
    rewrite(rig, "MAN_CPDT2=", f"MAN_CPDT2={man}; MAN_CPDT2_SHA={rewrite_manifest(man, m)}")
    rc, log = go(rig, "CPDT2")
    assert rc == 9 and "zero cells started" in log and nothing_dispatched(rig), log[-1500:]


REAL_TIMEOUT = shutil.which("timeout")
APPS = "nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader"


def _fake_timeout(rig):
    fix = rig["FIX"]
    _stub(rig["BIN"] / "timeout", f'''printf '%s\\n' "$*" >> {fix}/timeout_trace.txt
args=("$@"); i=0
while [ $i -lt ${{#args[@]}} ]; do
  case "${{args[$i]}}" in
    --kill-after=*|--signal=*|--preserve-status|--foreground|-v|--verbose) i=$((i + 1)) ;;
    -k|-s) i=$((i + 2)) ;;
    *) break ;;
  esac
done
cmd=("${{args[@]:$((i + 1))}}")
if [ -e {fix}/force_apps_timeout ] && [ "${{cmd[0]:-}}" = nvidia-smi ] && printf '%s\\n' "${{cmd[@]}}" | grep -qx -- --query-compute-apps=gpu_uuid; then
  echo "FORCED-124 ${{args[$i]}} ${{cmd[*]}}" >> {fix}/timeout_trace.txt; exit 124
fi
exec {REAL_TIMEOUT} "$@"
''')
    assert REAL_TIMEOUT and not REAL_TIMEOUT.startswith(str(rig["BIN"]))


@pytest.mark.parametrize("force", [True, False], ids=["forced_124", "positive_control"])
def test_runner_compute_apps_query_is_time_bounded(rig, force):
    _fake_timeout(rig)
    if force:
        (rig["FIX"] / "force_apps_timeout").write_text("1")
    rc, log = go(rig)
    tr = (rig["FIX"] / "timeout_trace.txt").read_text().splitlines()
    assert f"60 {APPS}" in tr, "TRACE: the compute-apps query was not called under 'timeout 60'"
    if force:
        assert any(x.startswith("FORCED-124 60 nvidia-smi --query-compute-apps=gpu_uuid") for x in tr), "TRACE: the forced 124 was not taken"
        assert rc == 7 and "GPU query failed" in log and nothing_dispatched(rig), (rc, log[-1500:])
    else:
        assert not any(x.startswith("FORCED-124") for x in tr) and rc == 0 and "t2 ok" in log, (rc, log[-1500:])


def test_runner_nus_cell_failure_skips_its_flickr_and_reads_no_gate(rig):
    T = TAGS["CURT2"]
    (rig["FIX"] / f"{T[4]}.rc").write_text("1")
    rc, log = go(rig)
    assert rc == 10 and "no gate read" in log, log[-2000:]
    assert (out(rig) / "not_started.txt").read_text().split() == [T[7]]
    assert not (rig["FIX"] / f"called_{T[7]}").exists()
    cells = (out(rig) / "cells.txt").read_text().split()
    assert len(cells) == 8 and cells.count(f"1|{T[4]}") == 1 and sum(c.startswith("0|") for c in cells) == 7
    assert not (out(rig) / "t2_gate.json").exists() and not (out(rig) / "T2_OK.json").exists()
    assert len((out(rig) / "timings.tsv").read_text().splitlines()) == 1 + 8


def test_runner_coco_cell_failure_reads_no_gate(rig):
    T = TAGS["CPDT2"]
    (rig["FIX"] / f"{T[0]}.rc").write_text("2")
    rc, log = go(rig, "CPDT2")
    cells = (out(rig, "CPDT2") / "cells.txt").read_text().split()
    assert rc == 10 and f"2|{T[0]}" in cells and sum(c.startswith("0|") for c in cells) == 8, log[-2000:]
    assert not (out(rig, "CPDT2") / "t2_gate.json").exists()


@pytest.mark.parametrize("case,items", [
    ("args", ["args: " + "shared keys equal except save paths / date / tag, apart from exactly the arm's changed keys"]),
    ("log", ["log: every observed w1 in [.5, 1] (AMEND1 F1)"]),
    ("ckpt", ["ckpt: e004 present and bytes = its runtime sidecar sha"]),
])
def test_runner_one_entry_not_established(rig, case, items):
    d = rig["FIX"] / TAGS["CURT2"][7]                                   # flickr s43
    if case == "args":
        _set_arg(d / "args.txt", "lr", "0.002")
    elif case == "log":
        _edit_log(d / "log.csv", _set_cell("train_codon_mix_img_w1_s1", "0.4"))
    else:
        json.dump({"checkpoint_sha256": "5" * 64}, open(d / "epoch_ckpt" / "e004" / "model_state_dict.pth.runtime.json", "w"))
    rc, log = go(rig)
    g = json.load(open(out(rig) / "t2_gate.json"))
    assert rc == 15 and "NOT ESTABLISHED" in log and not (out(rig) / "T2_OK.json").exists(), log[-2000:]
    assert g["pass"] is False and g["entries"]["flickr_s43"]["status"] == "NOT ESTABLISHED"
    assert sorted(g["entries"]["flickr_s43"]["failed"]) == sorted(items)
    assert all(v["status"] == "PASS" for k, v in g["entries"].items() if k != "flickr_s43")
    assert len((out(rig) / "sizes.tsv").read_text().splitlines()) == 10


def test_runner_front_entry_file_error_keeps_all_nine_statuses(rig):
    os.unlink(rig["FIX"] / TAGS["CURT2"][0] / "args.txt")
    rc, log = go(rig)
    g = json.load(open(out(rig) / "t2_gate.json"))
    assert rc == 15 and not (out(rig) / "T2_OK.json").exists(), log[-2000:]
    bad = g["entries"]["coco_s42"]
    assert len(g["entries"]) == 9 and bad["failed"] == ["args: evaluated without an exception"]
    assert [(x["stage"], x["type"]) for x in bad["info"]["errors"]] == [("args", "FileNotFoundError")]
    assert all(v["status"] == "PASS" for k, v in g["entries"].items() if k != "coco_s42")


def test_runner_size_cap_exceeded(rig):
    rewrite(rig, "CAP_RUN=", "CAP_RUN=100; CAP_OUT=1073741824")
    rc, log = go(rig)
    assert rc == 13 and "over the cap" in log and not (out(rig) / "T2_OK.json").exists(), log[-2000:]
    assert json.load(open(out(rig) / "t2_gate.json"))["pass"] is True


def test_runner_construction_check_failure_blocks_the_first_dispatch(rig):
    T = rig["T"]
    f = T / "cmds" / f"{TAGS['CURT2'][0]}.cmd"
    f.write_text(f.read_text().replace(" --codon_input_mix top2_weighted", " --codon_input_mix top1"))
    subprocess.run(f"cd {T} && sha256sum gen_t2ct.py check_t2ct_gnest.py check_t2ct_t2.py cmds/*.cmd > {T}/PINS_T2CT_CURT2.txt", shell=True, check=True)
    rc, log = go(rig)
    assert rc == 5 and "construction check failed" in log and nothing_dispatched(rig), log[-1500:]


def test_runner_pins_changed_during_the_run(rig):
    (rig["FIX"] / "mutate_pin").write_text("1")
    rc, log = go(rig)
    assert rc == 12 and not (out(rig) / "T2_OK.json").exists(), log[-2000:]


def test_runner_pin_rewritten_during_the_run_is_refused(rig):
    T = rig["T"]
    stub = rig["BIN"] / "train_stub"
    old = f'echo "# changed" >> {T}/gen_t2ct.py'
    assert old in stub.read_text()
    stub.write_text(stub.read_text().replace(old, f'{{ echo "# changed" >> {T}/gen_t2ct.py; '
                                                  f'(cd {T} && sha256sum gen_t2ct.py check_t2ct_gnest.py check_t2ct_t2.py cmds/*.cmd > {T}/PINS_T2CT_CURT2.txt); }}'))
    (rig["FIX"] / "mutate_pin").write_text("1")
    rc, log = go(rig)
    assert rc == 12 and "PIN file changed during the run" in log and not (out(rig) / "T2_OK.json").exists(), log[-2000:]


def test_runner_every_external_stage_is_time_bounded():
    txt = open(os.path.join(HERE, "run_t2ct_t2.sh")).read()
    body = txt.split("ARG=${2:-}", 1)[1].replace("\\\n", " ")
    calls = [ln for ln in body.splitlines() if any(k in ln for k in ("$PY ", "$TRAIN_PY", "sha256sum -c", "nvidia-smi"))
             and not ln.lstrip().startswith("#")]
    assert calls and all("timeout" in ln for ln in calls), [ln for ln in calls if "timeout" not in ln]
    for fn in ("pins()", "floor()", "size_ok()", "filesha()", "gpuvalid()"):
        seg = txt.split(fn, 1)[1].split("\n", 3)
        assert "timeout" in "\n".join(seg[:3]), fn
    gf = txt.split("gpufree()", 1)[1].split("\n", 3)
    assert "apps=$(timeout 60 nvidia-smi --query-compute-apps" in gf[0] and "u=$(timeout 60 nvidia-smi --query-gpu=uuid" in gf[1]
    assert 'timeout --kill-after=60 "$tmo"' in txt
    assert "TMO_COCO=7200; TMO_NUS=7200; TMO_FLICKR=3600" in txt and "FLOOR_MIB=38432" in txt


def test_runner_has_no_data_path_and_no_tmux_run():
    txt = open(os.path.join(HERE, "run_t2ct_t2.sh")).read()
    code = "\n".join(ln for ln in txt.splitlines() if not ln.lstrip().startswith("#"))
    assert "/data/" not in code.replace('startswith("/data/")', "") and "tmux_run.sh" not in code


def test_runner_keeps_the_reviewed_curb_contract():
    """The lines that carry the CUR-B runner's reviewed contract (helpers, cell / queue functions, dispatch, caps, PIN identity) are
    byte-identical to run_t2ct_curb.sh apart from the log prefix."""
    a = open(os.path.join(HERE, "run_t2ct_curb.sh")).read().replace("[t2ct-curb]", "[P]").splitlines()
    b = open(os.path.join(HERE, "run_t2ct_t2.sh")).read().replace("[t2ct-t2 $ARM]", "[P]").splitlines()
    starts = ("pins() {", "filesha() {", "floor() {", "gpuvalid() {", "gpufree() {", "nodir() {", "onedir() {", "size_ok() {", "cell() {",
              "queue() {", "pids=()", "for i in 0 1 2; do ( queue", "for i in 3 4 5; do ( queue", "crc=0; for p in", "n0=$(grep -c",
              "declare -a RD;", "size_ok_all() {", "size_ok_all || exit 13", "pins || exit 12", "CAP_RUN=", "FLOOR_MIB=", "TMO_COCO=",
              "nodir \"${TAGS[@]}\" || exit 4", "floor || exit 6", "gpufree \"${G[@]}\" || exit 7", "cp $PINS $OUT/PINS_at_start.txt")
    def block(L, i):                                                      # the start line + its indented continuation lines
        n = 1
        while i + n < len(L) and L[i + n].startswith((" ", "\t")):
            n += 1
        return L[i:i + n]
    for s in starts:
        ia, ib = [i for i, ln in enumerate(a) if ln.startswith(s)], [i for i, ln in enumerate(b) if ln.startswith(s)]
        assert len(ia) == 1 and len(ib) == 1, (s, ia, ib)
        assert block(a, ia[0]) == block(b, ib[0]), (s, block(a, ia[0]), block(b, ib[0]))


def _path_check_code():
    txt = open(os.path.join(HERE, "run_t2ct_t2.sh")).read()
    seg = txt.split("> $OUT/path_check.log 2>&1 <<'PYEOF'", 1)[1].split("\n", 1)[1]
    return seg.split("\nPYEOF\n", 1)[0] + "\n"


@pytest.mark.parametrize("arm", ["CURT2", "CPDT2"])
def test_real_commands_and_manifest_pass_the_path_check(tmp_path, arm):
    code = tmp_path / "pc.py"
    code.write_text(_path_check_code())
    r = subprocess.run([PY, "-I", str(code), os.path.join(HERE, "cmds"), REAL_MAN[arm]] + TAGS[arm], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "bad: []" in r.stdout and "tags = runner tags: True" in r.stdout, r.stdout + r.stderr


def test_path_check_refuses_a_path_into_data_and_other_tags(tmp_path):
    code = tmp_path / "pc.py"
    code.write_text(_path_check_code())
    cm = tmp_path / "cmds"
    cm.mkdir()
    link = tmp_path / "cache_link"
    os.symlink("/data/yschoi/never_read_target", link)               # realpath only; the target is never opened
    T = TAGS["CURT2"]
    for t in T:
        (cm / f"{t}.cmd").write_text(f"python x.py --tag {t} --cache /home/yschoi/gdna_cache_dense\n")
    man = tmp_path / "m.json"
    json.dump({"entries": [{"t2_tag": t} for t in T]}, open(man, "w"))
    r = subprocess.run([PY, "-I", str(code), str(cm), str(man)] + T, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    (cm / f"{T[3]}.cmd").write_text(f"python x.py --tag {T[3]} --cache {link}\n")
    r = subprocess.run([PY, "-I", str(code), str(cm), str(man)] + T, capture_output=True, text=True, timeout=60)
    assert r.returncode == 1 and "never_read_target" in r.stdout, r.stdout + r.stderr
    json.dump({"entries": [{"t2_tag": t} for t in TAGS["CPDT2"]]}, open(man, "w"))
    (cm / f"{T[3]}.cmd").write_text(f"python x.py --tag {T[3]}\n")
    r = subprocess.run([PY, "-I", str(code), str(cm), str(man)] + T, capture_output=True, text=True, timeout=60)
    assert r.returncode != 0, r.stdout + r.stderr
