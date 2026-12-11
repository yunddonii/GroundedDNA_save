"""Follow-up audit 2026-11-25 section 3: S1 (BIOG wrapper proof, no escape) and S2 (same population / order before any
pairing; bootstrap length). Synthetic inputs only; the real wrapper is exercised with a dummy scorer (no checkpoint)."""
import ast
import os
import subprocess
import sys

import numpy as np
import pytest

import sr_codes as SCD
import sr_metrics as SM
import sr_score as SC
import sr_axes as AX
import sr_data as SD

ROOT_NUS = SD.DS_ROOT["nus"]

SRC = os.environ.get("SR_SRC", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
FAKE_MODEL = "/nonexistent/fake_model_siglip2.py"


def _fake_forward(mode, filename=SCD.POSTBIO, file_global=SCD.POSTBIO, orig_file=FAKE_MODEL):
    orig_ns = {}
    exec(compile("def forward(self, *a, **k):\n    return None\n", orig_file, "exec"), orig_ns)
    g = {"__file__": file_global, "__name__": "__main__", "MODE": mode, "_orig_forward": orig_ns["forward"]}
    exec(compile("def _forward(self, *a, **kw):\n    return _orig_forward(self, *a, **kw)\n", filename, "exec"), g)
    return g["_forward"]


# ---------------------------------------------------------------- S1
def test_s1_correct_synthetic_wrapper_accepted():
    rec = SCD.verify_biog_wrapper(_fake_forward("BIOG"), FAKE_MODEL)
    assert rec["mode"] == "BIOG" and rec["wrapper_sha256"] == SCD.POSTBIO_SHA256


@pytest.mark.parametrize("mode", ["PASS", "BIO", "BIOG_NOGLOBAL", None])
def test_s1_wrong_mode_refused(mode):
    with pytest.raises(SCD.WrapperError, match="MODE"):
        SCD.verify_biog_wrapper(_fake_forward(mode), FAKE_MODEL)


def test_s1_forged_name_refused():
    MODE = "BIOG"                                        # noqa: F841  (a BIOG-looking global next to a forged function)

    def _forward(self, *a, **kw):
        return None
    assert _forward.__name__ == "_forward"
    with pytest.raises(SCD.WrapperError, match="defined in"):
        SCD.verify_biog_wrapper(_forward, FAKE_MODEL)


def test_s1_foreign_globals_refused():
    f = _fake_forward("BIOG", file_global="/tmp/other_wrapper.py")
    with pytest.raises(SCD.WrapperError, match="globals"):
        SCD.verify_biog_wrapper(f, FAKE_MODEL)


def test_s1_wrapped_function_must_be_model_forward():
    with pytest.raises(SCD.WrapperError, match="wrapped"):
        SCD.verify_biog_wrapper(_fake_forward("BIOG", orig_file="/nonexistent/other.py"), FAKE_MODEL)


def test_s1_pin_mismatch_refused():
    with pytest.raises(SCD.WrapperError, match="sha256"):
        SCD.verify_biog_wrapper(_fake_forward("BIOG"), FAKE_MODEL, postbio_sha="0" * 64)


def test_s1_no_cli_escape():
    r = subprocess.run([PY, os.path.join(SRC, "sr_codes.py"), "--result_dir", "/nonexistent", "--out", "/nonexistent/x.npz",
                        "--require_wrapper", ""], capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and "unrecognized arguments" in r.stderr
    tree = ast.parse(open(os.path.join(SRC, "sr_codes.py")).read())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    direct = [n for n in main.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
              and getattr(n.value.func, "id", None) == "verify_biog_wrapper"]
    assert len(direct) == 1, "verify_biog_wrapper must be an unconditional statement of main()"


DUMMY = '''import json, os, sys
sys.path.insert(0, os.environ["SR_SRC"])
import model_siglip2 as MS
import sr_codes as SCD
try:
    rec = SCD.verify_biog_wrapper(MS.SigLIP2SemanticOTModel.forward, MS.__file__)
    print("ACCEPTED " + json.dumps(rec["mode"]))
except SCD.WrapperError as e:
    print("REFUSED " + str(e))
'''


@pytest.mark.slow
@pytest.mark.parametrize("mode,expect", [("BIOG", "ACCEPTED"), ("PASS", "REFUSED"), ("BIO", "REFUSED")])
def test_s1_real_wrapper_end_to_end(tmp_path, mode, expect):
    dummy = tmp_path / "dummy_scorer.py"
    dummy.write_text(DUMMY)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(SR_SRC=SRC, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", GDNA_NUM_SEMANTIC_PARTS="5")
    r = subprocess.run([PY, SCD.POSTBIO, "--mode", mode, "--", str(dummy)], capture_output=True, text=True,
                       timeout=600, env=env, cwd=str(tmp_path))
    # the wrapper exits 3 when it saw no deployment forward (none happens here); the verdict line comes first
    assert r.returncode == 3, (r.returncode, r.stderr[-2000:])
    line = [x for x in r.stdout.splitlines() if x.startswith(("ACCEPTED", "REFUSED"))]
    assert line and line[0].startswith(expect), r.stdout[-2000:]


# ---------------------------------------------------------------- S2
@pytest.fixture(scope="module")
def nus_axes():
    return AX.build_axes("nus", with_captions=False)


def _npz(axes, q=None, g=None, seed=0):
    q = np.arange(0, 40) if q is None else np.asarray(q)
    g = np.arange(100, 400) if g is None else np.asarray(g)
    lab = axes["_labels"]
    paths = np.asarray(axes["_paths"])
    dna = np.random.default_rng(seed).integers(0, 4, (lab.shape[0], 15)).astype(np.int8)
    return {"q_rows": q.copy(), "g_rows": g.copy(), "q_paths": paths[q], "g_paths": paths[g], "q_dna": dna[q],
            "g_dna": dna[g], "q_slot": dna[q].reshape(-1, 5, 3), "g_slot": dna[g].reshape(-1, 5, 3),
            "q_labels": lab[q], "g_labels": lab[g]}


def test_s2_same_population_passes(nus_axes):
    assert SC.check_same_population({"a": _npz(nus_axes), "b": _npz(nus_axes, seed=1)}, nus_axes["_paths"], ROOT_NUS)


def test_s2_swapped_order_refused(nus_axes):
    q = np.arange(0, 40)
    q[[3, 7]] = q[[7, 3]]
    with pytest.raises(SC.PopulationError, match="different order"):
        SC.check_same_population({"a": _npz(nus_axes), "b": _npz(nus_axes, q=q)}, nus_axes["_paths"], ROOT_NUS)


def test_s2_missing_row_refused(nus_axes):
    with pytest.raises(SC.PopulationError, match="population mismatch"):
        SC.check_same_population({"a": _npz(nus_axes), "b": _npz(nus_axes, g=np.arange(100, 399))}, nus_axes["_paths"], ROOT_NUS)


def test_s2_duplicate_row_refused(nus_axes):
    q = np.arange(0, 40)
    q[5] = q[6]
    with pytest.raises(SC.PopulationError, match="duplicate"):
        SC.check_same_population({"a": _npz(nus_axes, q=q)}, nus_axes["_paths"], ROOT_NUS)


def test_s2_row_path_mismatch_within_model_refused(nus_axes):
    z = _npz(nus_axes)
    z["q_rows"] = z["q_rows"].copy()
    z["q_rows"][0] = 999                                   # path of row 0 kept, row index changed
    with pytest.raises(SC.PopulationError, match="disagree"):
        SC.check_internal(z, nus_axes["_paths"], ROOT_NUS)


def test_s2_clip_kmeans_order_checked(nus_axes):
    z = _npz(nus_axes)
    km = {k: z[k] for k in SC.POP_KEYS}
    km.update(q_cluster=np.zeros(40, int), g_cluster=np.zeros(300, int))
    assert SC.check_same_population({"m": z, "clip_kmeans": km}, nus_axes["_paths"], ROOT_NUS)
    km_bad = dict(km)
    km_bad["g_paths"] = km["g_paths"][::-1].copy()
    km_bad["g_rows"] = km["g_rows"][::-1].copy()
    with pytest.raises(SC.PopulationError, match="different order"):
        SC.score_model("nus", nus_axes, z, km_bad)
    km_noid = {"q_cluster": km["q_cluster"], "g_cluster": km["g_cluster"]}
    with pytest.raises(SC.PopulationError, match="missing"):
        SC.score_model("nus", nus_axes, z, km_noid)


def test_s2_bootstrap_length_mismatch_refused():
    with pytest.raises(ValueError, match="length mismatch"):
        SM.paired_bootstrap([0.1, 0.2, 0.3], [0.1, 0.2], n_boot=10, seed=0)


# ---------------------------------------------------------------- S4: V4 three-way check and the launcher's refusals
import json  # noqa: E402
import shutil  # noqa: E402

import v4_check as V4  # noqa: E402

LAUNCHER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "run_sr_extract.sh")
REAL_MANIFEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out", "extract_manifest.json")


PINNED = {"/w/model_siglip2.py": "h1", "/m/val_split.py": "h2"}


def _v4_inputs(v=0.7, leg=0.7, cmp=0.7):
    entry = {"stored_mAP_at_R": v, "stored_n_val": 500, "stored_n_db": 4500, "checkpoint_sha256": "ab",
             "epoch_dir": "/x/epoch_ckpt/e009", "stored_record": {"epoch": 9}}
    side = {"legacy_mAP_at_R": leg, "wrapper": {"mode": "BIOG"}, "n_query": 500, "n_gallery": 4500,
            "checkpoint_sha256": "ab", "device": "cpu", "result_dir": "/x/epoch_ckpt/e009", "epoch": 9,
            "imported_sources": dict(PINNED)}
    comp = {"compat": {"legacy_mAP_at_R": cmp}}
    return entry, side, comp


def test_v4_pass_and_each_failure():
    assert V4.check(*_v4_inputs(), PINNED)["pass"]
    assert not V4.check(*_v4_inputs(leg=0.7 + 2e-9), PINNED)["pass"]
    assert not V4.check(*_v4_inputs(cmp=0.7 - 2e-9), PINNED)["pass"]
    assert not V4.check(*_v4_inputs(v=None), PINNED)["pass"]
    for key, val in (("wrapper", {"mode": "PASS"}), ("n_query", 499), ("device", "cuda"), ("epoch", 8),
                     ("checkpoint_sha256", "cd"), ("result_dir", "/y")):
        e, s, c = _v4_inputs()
        s[key] = val
        assert not V4.check(e, s, c, PINNED)["pass"], key


def test_v4_imported_sources_must_be_pinned():
    e, s, c = _v4_inputs()
    s["imported_sources"]["/w/lazy_module.py"] = "h3"                     # imported but not pinned
    r = V4.check(e, s, c, PINNED)
    assert not r["pass"] and r["unpinned_imports"] == ["/w/lazy_module.py"]
    e, s, c = _v4_inputs()
    s["imported_sources"]["/m/val_split.py"] = "changed"                  # pinned path, different hash
    assert not V4.check(e, s, c, PINNED)["pass"]
    e, s, c = _v4_inputs()
    s["imported_sources"] = {}                                            # nothing recorded
    assert not V4.check(e, s, c, PINNED)["pass"]
    assert not V4.check(*_v4_inputs(), None)["pass"]                       # no pins given


def test_launcher_syntax():
    assert subprocess.run(["bash", "-n", LAUNCHER]).returncode == 0


# ---------------------------------------------------------------- graded nDCG chance and judged-exclusion reporting
import itertools  # noqa: E402
import math  # noqa: E402


@pytest.mark.parametrize("gain,judged,K", [([1.0, 0.5, 0.0, 0.0, 1.0], None, 3), ([0.2, 0.0, 0.7, 1.0], [1, 0, 1, 1], 2),
                                           ([0.0, 0.3], None, 5), ([0.0, 0.0, 0.0], None, 2)])
def test_ndcg_chance_equals_brute_force(gain, judged, K):
    g = np.asarray(gain, float)
    if judged is not None:
        g = g[np.asarray(judged, bool)]
    Kp = min(K, len(g))
    disc = [1 / math.log2(k + 2) for k in range(Kp)]
    idcg = sum(x * d for x, d in zip(sorted(g, reverse=True)[:Kp], disc))
    want = None if idcg <= 0 else float(np.mean([sum(p[k] * disc[k] for k in range(Kp)) / idcg
                                                 for p in itertools.permutations(g)]))
    got = SM.chance_ndcg_at_k(gain, judged, K=K)[0]
    assert (got is None and want is None) or abs(got - want) <= 1e-12


def test_score_reports_chance_and_exclusion(nus_axes):
    res, _ = SC.score_model("nus", nus_axes, _npz(nus_axes))
    gr = res["A"]["graded"]
    for k in SC.NDCG_KS:
        assert gr[f"ndcg{k}_chance"] is not None and 0.0 <= gr[f"ndcg{k}_chance"] <= 1.0
    q, g = np.arange(0, 40), np.arange(100, 400)
    for n in ("object", "scene"):
        _, judged = AX.share_judged(nus_axes[n], q, g)
        cov = res["coverage"][n]
        assert cov["judged_exclusion_rate_mean"] == pytest.approx(1.0 - judged.mean())
        assert cov["queries_without_judged_gallery"] == int((judged.sum(1) == 0).sum())
