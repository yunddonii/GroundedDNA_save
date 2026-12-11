"""(2026-11-25, stage BB; supervision audit 06:33 item 5) check_bb.args_ok run-location keys.
Fixtures are built from the REAL CPD Flickr smoke args.txt (read only) and written in config.py's own format f"{k:-<30s}{str(v):->70s}",
under tmp_path (BB_RESULT_ROOT). The real result tree is never written. Each run's date / tag / save_* paths must describe its own
directory; every other key is compared exactly (plus the _pfx10 cache paths, the arm flags and the fixed recipe keys)."""
import glob, importlib.util, os, re

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHK = os.path.join(HERE, "check_bb.py"); SUPERSEDED = os.path.join(HERE, "check_bb_d2b73085_superseded.py")
REAL_ROOT = "/home/yschoi/GroundedDNA/result"
REF = "td1_flickr_V6fK64apG0PSCPDSMK_s42"; TAG = "td1_flickr_V6fK64apG0PSFZSMK_s42"; SUF = "+bs+64+e+60+proj_lr+0.001"
SEG = "flickr25k_setting1"
PATH_KEYS = ("siglip2_feature_cache_dir", "eval_cache_dir", "qwen_text_cache_path", "text_whiten_npz")
FZ = {"clip_vision_suffix": "True", "train_clip_vision_blocks": "", "clip_suffix_lr": "1e-05"}


def _real_ref_lines():
    m = glob.glob(os.path.join(REAL_ROOT, f"*_{REF}{SUF}"))
    if len(m) != 1:
        pytest.skip("real CPD smoke run not available")
    return open(os.path.join(m[0], "args.txt")).read().splitlines()


def _parse(lines):
    out = []
    for line in lines:
        mm = re.match(r"^([A-Za-z0-9_]+)-{2,}(.*)$", line)
        out.append((mm.group(1), mm.group(2)) if mm else (None, line))
    return out


def _fmt(k, v):
    return f"{k:-<30s}{str(v):->70s}"


def _write(root, date, tag, kv, seg=SEG, loc_override=None):
    d = os.path.join(root, f"{date}+{seg}_{tag}{SUF}"); os.makedirs(d)
    loc = {"date": date, "tag": repr([tag]), "save_result_path": d, "save_log_path": d + "/", "save_model_state_path": d + "/"}
    loc.update(loc_override or {})
    lines = []
    for k, v in kv:
        if k is None:
            lines.append(v)
        elif k in loc:
            if loc[k] is not None:
                lines.append(_fmt(k, loc[k]))
        else:
            lines.append(_fmt(k, v))
    open(os.path.join(d, "args.txt"), "w").write("\n".join(lines) + "\n")
    return d


def _arm_kv(ref_kv, mutate=None):
    kv = []
    for k, v in ref_kv:
        if k in PATH_KEYS:
            v = v.replace("_v6f", "_v6f_pfx10", 1)
        kv.append((k, v))
    kv += [(k, v) for k, v in FZ.items() if k not in dict(ref_kv)]
    if mutate:
        kv = mutate(kv)
    return kv


def _load(path, monkeypatch, root):
    monkeypatch.setenv("BB_RESULT_ROOT", str(root))
    spec = importlib.util.spec_from_file_location("chk_" + os.path.basename(path)[:-3], path); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _pair(tmp_path, arm_date="261125", ref_date="261124", mutate=None, seg=SEG, arm_tag=TAG, arm_loc=None, ref_loc=None):
    root = tmp_path / "res"; os.makedirs(root, exist_ok=True)
    ref_kv = _parse(_real_ref_lines())
    assert sum(1 for k, _ in ref_kv if k is None) == 0, "the real args.txt has a line the parser cannot split"
    ref = _write(str(root), ref_date, REF, ref_kv, loc_override=ref_loc)
    arm = _write(str(root), arm_date, arm_tag, _arm_kv(ref_kv, mutate), seg=seg, loc_override=arm_loc)
    return root, arm, ref


def _probs(monkeypatch, tmp_path, path=CHK, **kw):
    root, arm, ref = _pair(tmp_path, **kw)
    m = _load(path, monkeypatch, root)
    return m.args_ok(arm, ref, "FZ", TAG, REF)


def _setv(key, val):
    def f(kv):
        assert any(k == key for k, _ in kv), f"fixture: key {key} is not in the real args"   # a mutation that changes nothing is a fixture bug
        return [(k, val if k == key else v) for k, v in kv]
    return f


def test_real_reference_has_the_five_location_keys_only():
    kv = dict(_parse(_real_ref_lines()))
    assert {"date", "tag", "save_result_path", "save_log_path", "save_model_state_path"} <= set(kv)
    holders = sorted(k for k, v in kv.items() if k and (REF in v or "261124" in v))
    assert holders == sorted(["date", "tag", "save_result_path", "save_log_path", "save_model_state_path"])


@pytest.mark.parametrize("arm_date", ["261124", "261125"])
def test_same_or_different_date_passes(monkeypatch, tmp_path, arm_date):
    assert _probs(monkeypatch, tmp_path, arm_date=arm_date) == []


def test_original_reproduction_four_items_fail_before_and_pass_now(monkeypatch, tmp_path):
    old = _probs(monkeypatch, tmp_path, path=SUPERSEDED)
    keys = sorted({p.split(":")[0] for p in old})
    assert keys == ["date", "save_log_path", "save_model_state_path", "save_result_path"], old
    assert _probs(monkeypatch, tmp_path / "new", path=CHK) == []


@pytest.mark.parametrize("case,kw,needle", [
    ("malformed date", {"arm_loc": {"date": "26112"}}, "date '26112' is not 6 digits"),
    ("date not the directory prefix", {"arm_loc": {"date": "261126"}}, "is not '<date 261126>+<segment>"),
    ("date missing", {"arm_loc": {"date": None}}, "run-location key date missing"),
    ("tag of another run", {"arm_loc": {"tag": repr(["td1_flickr_V6fK64apG0PSVB2SMK_s42"])}}, "tag "),
    ("save_result_path under another root", {"arm_loc": {"save_result_path": "/tmp/elsewhere"}}, "save_result_path"),
    ("save_log_path without trailing slash", {"arm_loc": {"save_log_path": "X"}}, "save_log_path"),
    ("save_model_state_path of the reference run", {"arm_loc": {"save_model_state_path": "REFDIR"}}, "save_model_state_path"),
    ("other dataset segment", {"seg": "nuswide_setting1"}, "run directory segment"),
    ("reference date malformed", {"ref_loc": {"date": "2611x4"}}, "CPD: date"),
    ("learning rate changed", {"mutate": _setv("proj_lr", "0.002")}, "proj_lr: arm"),
    ("seed changed", {"mutate": _setv("random_seed", "43")}, "random_seed: arm"),
    ("lambda_wasserstein changed", {"mutate": _setv("lambda_wasserstein", "0.45")}, "lambda_wasserstein"),
    ("routing_plan_detach_pool off", {"mutate": _setv("routing_plan_detach_pool", "False")}, "routing_plan_detach_pool"),
    ("cache path not pfx10", {"mutate": lambda kv: [(k, v.replace("_pfx10", "") if k == "eval_cache_dir" else v) for k, v in kv]}, "eval_cache_dir"),
    ("suffix flag off", {"mutate": _setv("clip_vision_suffix", "False")}, "clip_vision_suffix"),
])
def test_wrong_location_or_setting_fails(monkeypatch, tmp_path, case, kw, needle):
    if kw.get("arm_loc", {}).get("save_model_state_path") == "REFDIR":
        root = tmp_path / "res"
        kw = dict(kw, arm_loc={"save_model_state_path": str(root / f"261124+{SEG}_{REF}{SUF}") + "/"})
    if kw.get("arm_loc", {}).get("save_log_path") == "X":
        kw = dict(kw, arm_loc={"save_log_path": str(tmp_path / "res" / f"261125+{SEG}_{TAG}{SUF}")})
    probs = _probs(monkeypatch, tmp_path, **kw)
    assert probs and any(needle in p for p in probs), (case, probs)


def test_directory_outside_the_result_root_fails(monkeypatch, tmp_path):
    root, arm, ref = _pair(tmp_path)
    other = tmp_path / "other"; os.makedirs(other); moved = str(other / os.path.basename(arm)); os.rename(arm, moved)
    m = _load(CHK, monkeypatch, root)
    probs = m.args_ok(moved, ref, "FZ", TAG, REF)
    assert any("not under the result root" in p for p in probs) and any("save_result_path" in p for p in probs), probs
