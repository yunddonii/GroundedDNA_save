"""(2026-11-29, T2CT gate 1) CPU tests for check_t2ct.py, gen_t2ct.py and run_t2ct_gate1.sh. No model forward, no training.
Real reference files are READ only and copied into tmp_path; positive fixtures are built from real records, negatives are tampered
copies. The runner is exercised as a COPY whose T / R / WR / PINS / TRAIN_PY / SR_PY / HARNESS_PY lines point into tmp_path, with stub
nvidia-smi and df first on PATH; the real result root, the real stageT2CT/out and the real GPUs are never touched."""
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = "/home/yschoi/GroundedDNA/result"
SUF = "+bs+64+e+60+proj_lr+0.001"
REF = os.path.join(RES, "261124+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPD_N9_s42" + SUF)
XB42 = os.path.join(RES, "261128+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPDXB_N59_s42" + SUF)
XB43 = os.path.join(RES, "261128+flickr25k_setting1_td1_flickr_V6fK64apG0PSCPDXB_N59_s43" + SUF)
TOFF = "td1_flickr_V6fK64apG0PSCPDT2OFF_N4_s42"
TMECH = "td1_flickr_V6fK64apG0PSCPDT2MECH_N4_s42"


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


C = _mod("check_t2ct_t", os.path.join(HERE, "check_t2ct.py"))


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def argline(k, v):
    return f"{k:-<30s}{str(v):->70s}"


def make_args(dst, tag, mix, seed="42", val_seed="42", stop="4", drop=None, extra=None, change=None):
    out = []
    for ln in open(os.path.join(XB42, "args.txt")).read().splitlines():
        k = ln.split("-", 1)[0]
        if drop and k == drop:
            continue
        if k == "stop_after_epoch":
            ln = argline(k, stop)
        elif k == "tag":
            ln = argline(k, [tag])
        elif k == "random_seed":
            ln = argline(k, seed)
        elif k == "val_split_seed":
            ln = argline(k, val_seed)
        elif change and k == change[0]:
            ln = argline(k, change[1])
        out.append(ln)
    if mix is not None:
        out.append(argline("codon_input_mix", mix))
    if extra:
        out.append(argline(*extra))
    open(dst, "w").write("\n".join(out) + "\n")


def make_run(d, src=REF, rows=5, tag=TOFF, mix="top1", mixcols=None, tamper=None, args_kw=None):
    os.makedirs(os.path.join(d, "epoch_ckpt", "e004"))
    with open(os.path.join(src, "log.csv"), newline="") as f:
        r = list(csv.reader(f))
    head, body = r[0], r[1:1 + rows]
    if mixcols is not None:
        names = [f"{p}_{c}" for p in ("train", "val") for c in C.mix_columns()]
        head = head + names
        body = [row + [mixcols(n, i) for n in names] for i, row in enumerate(body)]
    if tamper:
        e, col, val = tamper
        body[e][head.index(col)] = val
    with open(os.path.join(d, "log.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(body)
    ck = os.path.join(d, "epoch_ckpt", "e004", "model_state_dict.pth")
    shutil.copyfile(os.path.join(src, "epoch_ckpt", "e004", "model_state_dict.pth"), ck)
    json.dump({"checkpoint_sha256": sha(ck)}, open(ck + ".runtime.json", "w"))
    make_args(os.path.join(d, "args.txt"), tag, mix, **(args_kw or {}))
    return d


def good_mix(name, i):
    if "_txt_" in name and name.startswith("val_"):
        return "nan"
    if "_w1_" in name:
        return "0.57"
    return "0.2" if "img_changed_s3" in name else "0.0"


# ------------------------------------------------------------------ G-off gate

def test_goff_gate_positive_from_the_reference_itself(tmp_path):
    ok, _ = C.goff_gate(make_run(str(tmp_path / "new")), REF)
    assert all(ok.values()), ok


def test_goff_gate_positive_from_an_independently_trained_identical_run(tmp_path):
    """TCX BASE flickr s42 (trained 11-28 on the T2CT base source) = the 11-24 CPD run up to e009 (TCX nest gate)."""
    ok, _ = C.goff_gate(make_run(str(tmp_path / "new"), src=XB42), REF)
    assert all(ok.values()), ok


@pytest.mark.parametrize("case,item", [
    ("tamper", "O3"), ("extra_row", "O2"), ("other_seed", "O3"), ("sidecar", "O5"), ("header", "O1")])
def test_goff_gate_negatives(tmp_path, case, item):
    d = str(tmp_path / "new")
    if case == "tamper":
        make_run(d, tamper=(2, "train_loss", "0.123456"))
    elif case == "extra_row":
        make_run(d, rows=6)
    elif case == "other_seed":
        make_run(d, src=XB43)
    elif case == "sidecar":
        make_run(d)
        json.dump({"checkpoint_sha256": "0" * 64}, open(os.path.join(d, "epoch_ckpt", "e004", "model_state_dict.pth.runtime.json"), "w"))
    elif case == "header":
        make_run(d, mixcols=good_mix)
    ok, _ = C.goff_gate(d, REF)
    failed = [k for k, v in ok.items() if not v]
    assert failed and any(k.startswith(item) for k in failed), (case, failed)
    if case == "other_seed":
        assert any(k.startswith("O4") for k in failed)


# ------------------------------------------------------------------ args (AMEND1 F2)

@pytest.mark.parametrize("which,mix", [("goff", "top1"), ("gmech", "top2_weighted")])
def test_args_positive(tmp_path, which, mix):
    p = str(tmp_path / "args.txt")
    make_args(p, C.GT.GATE[which][4], mix)
    ok, info = C.check_args(p, which)
    assert all(ok.values()), (ok, info)


@pytest.mark.parametrize("kw,what", [
    ({"seed": "43"}, "random_seed"), ({"val_seed": "43"}, "val_split_seed"), ({"stop": "9"}, "stop_after_epoch"),
    ({"drop": "cibhash_ntxent_source"}, "missing"), ({"extra": ("some_new_key", "1")}, "new keys"),
    ({"change": ("clip_text_suffix", "True")}, "default keys"), ({"change": ("lambda_vq", "0.5")}, "shared keys")])
def test_args_negatives(tmp_path, kw, what):
    p = str(tmp_path / "args.txt")
    make_args(p, TOFF, "top1", **kw)
    ok, _ = C.check_args(p, "goff")
    failed = [k for k, v in ok.items() if not v]
    assert failed and any(what in k for k in failed), (kw, failed)


def test_args_wrong_mix_value_and_missing_mix(tmp_path):
    p = str(tmp_path / "a.txt")
    make_args(p, TOFF, "top2_weighted")
    assert not C.check_args(p, "goff")[0]["codon_input_mix = top1"]
    make_args(p, TMECH, None)
    ok, _ = C.check_args(p, "gmech")
    assert not ok["codon_input_mix = top2_weighted"] and not ok["new keys = the 6 TCX-BASE default keys + codon_input_mix"]


# ------------------------------------------------------------------ log (AMEND1 F1)

def test_log_gmech_positive_and_w1_one_is_allowed(tmp_path):
    d = make_run(str(tmp_path / "r"), tag=TMECH, mix="top2_weighted", mixcols=good_mix)
    ok, _ = C.check_log(os.path.join(d, "log.csv"), "gmech")
    assert all(ok.values()), ok
    d2 = make_run(str(tmp_path / "r2"), tag=TMECH, mix="top2_weighted",
                  mixcols=lambda n, i: "1.0" if "_w1_" in n else good_mix(n, i))
    assert all(C.check_log(os.path.join(d2, "log.csv"), "gmech")[0].values())


@pytest.mark.parametrize("bad,item", [
    (lambda n, i: "0.4" if n == "train_codon_mix_img_w1_s2" else good_mix(n, i), "w1 in [.5, 1]"),
    (lambda n, i: "nan" if n == "train_codon_mix_txt_w1_s1" else good_mix(n, i), "finite"),
    (lambda n, i: "0.0" if "_changed_" in n else good_mix(n, i), "mix-active"),
    (lambda n, i: "1.5" if n == "val_codon_mix_img_changed_s1" else good_mix(n, i), "changed in [0, 1]")])
def test_log_gmech_negatives(tmp_path, bad, item):
    d = make_run(str(tmp_path / "r"), tag=TMECH, mix="top2_weighted", mixcols=bad)
    ok, _ = C.check_log(os.path.join(d, "log.csv"), "gmech")
    failed = [k for k, v in ok.items() if not v]
    assert failed and any(item in k for k in failed), failed


def test_log_goff_refuses_mix_columns(tmp_path):
    d = make_run(str(tmp_path / "r"), mixcols=good_mix)
    assert not C.check_log(os.path.join(d, "log.csv"), "goff")[0]["no codon_mix column (flag off)"]


# ------------------------------------------------------------------ generator

def test_generator_check_passes_and_detects_an_edited_command(tmp_path):
    env = {**os.environ, "GDNA_NUM_SEMANTIC_PARTS": "5"}
    r = subprocess.run(["/home/yschoi/.conda/envs/dna_hashing/bin/python", "-I", "gen_t2ct.py", "--check"], cwd=HERE,
                       capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0 and "FAIL" not in r.stdout, r.stdout[-2000:]
    cp = tmp_path / "copy"                       # (incident 11-29) copy ONLY what the generator reads, never this directory
    cp.mkdir()
    shutil.copy(os.path.join(HERE, "gen_t2ct.py"), cp / "gen_t2ct.py")
    shutil.copytree(os.path.join(HERE, "cmds"), cp / "cmds")
    f = cp / "cmds" / f"{TMECH}.cmd"
    f.write_text(f.read_text().replace("--codon_input_mix top2_weighted", "--codon_input_mix top1"))
    r2 = subprocess.run(["/home/yschoi/.conda/envs/dna_hashing/bin/python", "-I", "gen_t2ct.py", "--check"], cwd=cp,
                        capture_output=True, text=True, timeout=300, env=env)
    assert r2.returncode == 1 and "[FAIL]" in r2.stdout


# ------------------------------------------------------------------ runner (copy with stubs)

def _stub(p, body):
    p.write_text("#!/usr/bin/env bash\n" + body)
    p.chmod(0o755)


@pytest.fixture
def rig(tmp_path):
    T = tmp_path / "T"
    T.mkdir()
    for f in ("gen_t2ct.py", "check_t2ct.py"):
        shutil.copy(os.path.join(HERE, f), T / f)
    shutil.copytree(os.path.join(HERE, "cmds"), T / "cmds")
    R, WR, FIX, BIN = tmp_path / "R", tmp_path / "WR", tmp_path / "FIX", tmp_path / "bin"
    for d in (R, WR, FIX, BIN):
        d.mkdir()
    make_run(str(FIX / TOFF))
    make_run(str(FIX / TMECH), tag=TMECH, mix="top2_weighted", mixcols=good_mix)
    route = "[storage_entry] route=/home/yschoi/GroundedDNA; run dir under /home/yschoi/GroundedDNA/result"
    _stub(BIN / "train_stub", f'''t=""; prev=""; for x in "$@"; do [ "$prev" = "--tag" ] && t=$x; prev=$x; done
rc=$(cat {FIX}/$t.rc 2>/dev/null || echo 0); echo "{route}"
[ "$rc" -eq 0 ] && cp -r {FIX}/$t "{R}/291129+flickr25k_setting1_$t{SUF}"; exit $rc
''')
    _stub(BIN / "sr_stub", f'''touch {FIX}/sr_called; rc=$(cat {FIX}/sr.rc 2>/dev/null || echo 0); out=""; prev=""
for x in "$@"; do [ "$prev" = "--out" ] && out=$x; prev=$x; done
[ "$rc" -eq 0 ] && {{ echo npz > "$out"; echo dump > "$POSTBIO_DUMP"; }}; exit $rc
''')
    _stub(BIN / "harness_stub", f'''touch {FIX}/harness_called; rc=$(cat {FIX}/harness.rc 2>/dev/null || echo 0); out=""; prev=""
for x in "$@"; do [ "$prev" = "--out" ] && out=$x; prev=$x; done
[ -e {FIX}/mutate_pin ] && echo "# changed" >> {T}/gen_t2ct.py
[ "$rc" -eq 0 ] && echo '{{"pass": true}}' > "$out"; exit $rc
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
    pins = T / "PINS_T2CT_GATE1.txt"
    subprocess.run(f"cd {T} && sha256sum gen_t2ct.py check_t2ct.py cmds/*.cmd > {pins}", shell=True, check=True)
    lines = []
    for ln in open(os.path.join(HERE, "run_t2ct_gate1.sh")).read().splitlines():
        for k, v in (("T=", f"T={T}"), ("R=", f"R={R}; WR={WR}"), ("PINS=", f"PINS={pins}"), ("TRAIN_PY=", f"TRAIN_PY={BIN}/train_stub"),
                     ("SR_PY=", f"SR_PY={BIN}/sr_stub"), ("HARNESS_PY=", f"HARNESS_PY={BIN}/harness_stub")):
            if ln.startswith(k):
                ln = v
        lines.append(ln)
    txt = "\n".join(lines) + "\n"
    assert f"T={T}" in txt and f"R={R}" in txt and "stageT2CT/out" not in txt.split("OUT=")[1].split("\n")[0]
    runner = tmp_path / "runner.sh"
    runner.write_text(txt)
    return {"T": T, "R": R, "FIX": FIX, "BIN": BIN, "runner": runner}


def go(rig, gpus="0 1"):
    env = {**os.environ, "PATH": f"{rig['BIN']}:{os.environ['PATH']}"}
    r = subprocess.run(["bash", str(rig["runner"]), gpus], capture_output=True, text=True, timeout=900, env=env)
    return r.returncode, r.stdout + r.stderr


def test_runner_success_path(rig):
    rc, log = go(rig)
    out = rig["T"] / "out" / "gate1"
    assert rc == 0 and "gate1 ok" in log, log[-3000:]
    rec = json.load(open(out / "GATE1_OK.json"))
    assert rec["pass"] is True and (rig["FIX"] / "sr_called").exists() and (rig["FIX"] / "harness_called").exists()
    assert json.load(open(out / "goff_gate.json"))["pass"] is True


def test_runner_goff_gate_failure_stops_before_extraction(rig):
    shutil.rmtree(rig["FIX"] / TOFF)
    make_run(str(rig["FIX"] / TOFF), tamper=(3, "train_loss", "9.99"))
    rc, log = go(rig)
    assert rc == 15 and "G-off gate FAILED" in log and not (rig["FIX"] / "sr_called").exists(), log[-2000:]


def test_runner_cell_failure_reads_no_gate(rig):
    (rig["FIX"] / f"{TMECH}.rc").write_text("1")
    rc, log = go(rig)
    assert rc == 10 and not (rig["T"] / "out" / "gate1" / "run_goff.json").exists(), log[-2000:]


def test_runner_run_check_failure(rig):
    shutil.rmtree(rig["FIX"] / TMECH)
    make_run(str(rig["FIX"] / TMECH), tag=TMECH, mix="top2_weighted",
             mixcols=lambda n, i: "0.3" if "_w1_" in n else good_mix(n, i))
    rc, log = go(rig)
    assert rc == 11 and not (rig["T"] / "out" / "gate1" / "goff_gate.json").exists(), log[-2000:]


def test_runner_extraction_failure_stops_before_harness(rig):
    (rig["FIX"] / "sr.rc").write_text("1")
    rc, log = go(rig)
    assert rc == 16 and not (rig["FIX"] / "harness_called").exists(), log[-2000:]


def test_runner_harness_failure(rig):
    (rig["FIX"] / "harness.rc").write_text("1")
    rc, log = go(rig)
    assert rc == 17 and not (rig["T"] / "out" / "gate1" / "GATE1_OK.json").exists(), log[-2000:]


def test_runner_pins_changed_during_the_run(rig):
    (rig["FIX"] / "mutate_pin").write_text("1")
    rc, log = go(rig)
    assert rc == 12 and not (rig["T"] / "out" / "gate1" / "GATE1_OK.json").exists(), log[-2000:]


@pytest.mark.parametrize("case,code", [("out_exists", 4), ("run_dir_exists", 4), ("pins_broken", 3), ("gpu_busy", 7), ("nv_fail", 7),
                                       ("same_gpu", 2), ("not_gpu", 2), ("disk_low", 6), ("df_garbage", 6)])
def test_runner_preflight_refusals(rig, case, code):
    gpus = "0 1"
    if case == "out_exists":
        (rig["T"] / "out" / "gate1").mkdir(parents=True)
    elif case == "run_dir_exists":
        (rig["R"] / f"291128+flickr25k_setting1_{TOFF}{SUF}").mkdir()
    elif case == "pins_broken":
        with open(rig["T"] / "check_t2ct.py", "a") as f:
            f.write("# edit\n")
    elif case == "gpu_busy":
        (rig["FIX"] / "busy").write_text("GPU-fake-1\n")
    elif case == "nv_fail":
        (rig["FIX"] / "nv_fail").write_text("1")
    elif case == "same_gpu":
        gpus = "1 1"
    elif case == "not_gpu":
        gpus = "0 9"
    elif case == "disk_low":
        (rig["FIX"] / "df").write_text("1000")
    elif case == "df_garbage":
        (rig["FIX"] / "df").write_text("lots")
    rc, log = go(rig, gpus)
    assert rc == code, (case, rc, log[-1500:])
    assert not (rig["FIX"] / "sr_called").exists()
    assert not any(p.name.endswith(TMECH + SUF) for p in rig["R"].iterdir())


# ------------------------------------------------------------------ v2 (supervision ea, 2026-11-29)

def test_log_mix_active_needs_a_positive_train_value(tmp_path):
    """G1-TRAIN-POSITIVE: train img changed all 0 with val > 0 must fail."""
    f = lambda n, i: ("0.3" if n.startswith("val_codon_mix_img_changed") else ("0.0" if "_changed_" in n else good_mix(n, i)))
    d = make_run(str(tmp_path / "r"), tag=TMECH, mix="top2_weighted", mixcols=f)
    ok, info = C.check_log(os.path.join(d, "log.csv"), "gmech")
    assert not ok["at least one TRAIN img changed > 0 (mix-active evidence; val not counted)"]
    assert info["max_val_img_changed (diagnostic only)"] == 0.3


class _Head:
    def __init__(self, w, nan=False):
        self.w, self.nan = w, nan

    def decode_codeword(self, x):
        y = (x[:, :12].reshape(-1, 3, 4) * self.w)
        if self.nan:
            y = y.clone()
            y[0, 0, 0] = float("nan")
        return y


def _w10_fixture(nan_in=None, other_w=False, wrong_raw=False):
    import numpy as np
    import torch
    g = torch.Generator().manual_seed(0)
    top1, mix = torch.randn(6, 5, 12, generator=g), torch.randn(6, 5, 12, generator=g)
    h2 = [_Head(1.0, nan=(nan_in == "top2")) for _ in range(5)]
    h1 = [_Head(1.5 if other_w else 1.0, nan=(nan_in == "top1")) for _ in range(5)]
    r1 = np.stack([top1[:, m, :12].reshape(-1, 3, 4).argmax(-1).numpy() for m in range(5)], 1).astype(np.int8)
    r2 = np.stack([mix[:, m, :12].reshape(-1, 3, 4).argmax(-1).numpy() for m in range(5)], 1).astype(np.int8)
    if wrong_raw:
        r1 = r1.copy()
        r1[0, 1, 0] = (r1[0, 1, 0] + 1) % 4
    return h2, h1, top1, mix, r1, r2


def test_w10_positive_and_negatives():
    """G1-FINITE-HEAD: finite + bit-identical logits + argmax; a NaN head output or different weights must fail."""
    H = _mod("gmech_harness_t", os.path.join(HERE, "gmech_harness.py"))
    ok, _ = H.w10_items(*_w10_fixture())
    assert all(ok.values()), ok
    fin = "W logits finite (top-1 token in both models, mixed token, and their difference)"
    ok, _ = H.w10_items(*_w10_fixture(nan_in="top2"))
    assert not ok[fin]
    ok, _ = H.w10_items(*_w10_fixture(nan_in="top1"))
    assert not ok[fin]
    ok, _ = H.w10_items(*_w10_fixture(other_w=True))
    assert not ok["W w=(1,0): the two models' head logits on the top-1 token are bit-identical"]
    ok, _ = H.w10_items(*_w10_fixture(wrong_raw=True))
    assert not ok["W w=(1,0): argmax of those logits = the top1 model's local raw codons (query)"]


def test_runner_pin_rewritten_during_the_run_is_refused(rig):
    """G1-START-PIN: a pinned source changed AND the PIN rewritten to match must still end rc 12 with no GATE1_OK."""
    T = rig["T"]
    stub = rig["BIN"] / "harness_stub"
    old = f'[ -e {rig["FIX"]}/mutate_pin ] && echo "# changed" >> {T}/gen_t2ct.py'
    assert old in stub.read_text()
    stub.write_text(stub.read_text().replace(old,
        f'[ -e {rig["FIX"]}/mutate_pin ] && {{ echo "# changed" >> {T}/gen_t2ct.py; '
        f'(cd {T} && sha256sum gen_t2ct.py check_t2ct.py cmds/*.cmd > {T}/PINS_T2CT_GATE1.txt); }}'))
    (rig["FIX"] / "mutate_pin").write_text("1")
    rc, log = go(rig)
    assert rc == 12 and "PIN file changed during the run" in log and not (T / "out" / "gate1" / "GATE1_OK.json").exists(), log[-2000:]


def test_runner_df_nonzero_with_a_numeric_line_is_refused(rig):
    """G1-DF-STATUS: df printing a number but exiting nonzero must refuse (rc 6)."""
    (rig["BIN"] / "df").write_text("#!/usr/bin/env bash\necho Avail; echo 200000000; exit 1\n")
    rc, log = go(rig)
    assert rc == 6 and "df failed" in log, log[-1500:]


def test_runner_every_external_stage_is_time_bounded():
    """G1-TIME-BOUND: every python / extraction / harness call of the runner sits under timeout; so do the checksum, df and du helpers."""
    txt = open(os.path.join(HERE, "run_t2ct_gate1.sh")).read()
    body = txt.split("ARG=${1:-}", 1)[1].replace("\\\n", " ")           # join backslash-continued command lines first
    calls = [ln for ln in body.splitlines() if any(k in ln for k in ("$PY ", "$SR_PY", "$HARNESS_PY", "$TRAIN_PY"))
             and not ln.lstrip().startswith("#")]
    assert calls and all("timeout" in ln for ln in calls), [ln for ln in calls if "timeout" not in ln]
    for fn in ("pins()", "floor()", "size_ok()"):
        seg = txt.split(fn, 1)[1].split("\n", 3)
        assert "timeout" in "\n".join(seg[:3]), fn
    assert 'timeout --kill-after=60 "$tmo"' in txt                     # the training cells


def test_runner_extraction_nonzero_with_outputs_present_stops_before_harness(rig):
    """run2 gap: an extraction that exits nonzero AFTER writing its npz / dump must still end rc 16 without calling the harness
    (the output-presence check alone would let it through)."""
    stub = rig["BIN"] / "sr_stub"
    old = '[ "$rc" -eq 0 ] && { echo npz > "$out"; echo dump > "$POSTBIO_DUMP"; }; exit $rc'
    assert old in stub.read_text(), "fixture: the stub line to change was not found (the test would be vacuous)"
    stub.write_text(stub.read_text().replace(old, 'echo npz > "$out"; echo dump > "$POSTBIO_DUMP"; exit $rc'))
    (rig["FIX"] / "sr.rc").write_text("1")
    rc, log = go(rig)
    assert rc == 16 and "SR extraction failed" in log and not (rig["FIX"] / "harness_called").exists(), log[-2000:]
