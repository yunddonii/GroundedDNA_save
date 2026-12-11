"""(2026-12-03, NOT official) Tests of not_score.py. The REAL pinned scorer files are loaded (read-only); every code set is SYNTHETIC
(random 15-nt codes, synthetic paths / labels under tmp). Covers: scorer identity (pass on the real files; refuse a changed copy of
terminal_compare.py by file sha, and a copy whose file pin matches but whose score() source differs), the replay gate (pass; refuse a
stored value off by 1e-5, a wrong N, changed bytes), the row cross-check against the REAL apply_gf.py output (pass; tampered g_dna
fails), a different image set (UNESTABLISHED), and main() refusals.
Run: PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -p no:cacheprovider --basetemp <scratch> official/tests/test_not_score.py
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import not_score as S  # noqa: E402

PY = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
APPLY_GF = "/home/yschoi/gdna_native_dev/native/apply_gf.py"


@pytest.fixture(scope="module")
def scorer():
    return S.load_scorer()


def codeset(d, nq, ndb, seed, ids_from=0):
    rng = np.random.default_rng(seed); os.makedirs(d)
    lab = {"query": rng.integers(0, 2, (nq, 6)), "db": rng.integers(0, 2, (ndb, 6))}
    paths = {"query": np.array([f"/fx/images/q_{ids_from + i:05d}.jpg" for i in range(nq)]),
             "db": np.array([f"/fx/images/d_{ids_from + i:05d}.jpg" for i in range(ndb)])}
    codes = {s: rng.integers(0, 4, (n, 15)) for s, n in (("query", nq), ("db", ndb))}
    for s in ("query", "db"):
        np.savez_compressed(os.path.join(d, f"extract_{s}.npz"), base_indices=codes[s].astype(np.int64), image_paths=paths[s],
                            multi_hot_labels=lab[s].astype(np.int8))
    np.savez_compressed(os.path.join(d, "raw.npz"), q_bases=codes["query"].astype(np.int8), g_bases=codes["db"].astype(np.int8),
                        q_paths=paths["query"], g_paths=paths["db"], q_labels=lab["query"].astype(np.int8), g_labels=lab["db"].astype(np.int8))
    return d


def ref_entry(scorer, d, nq, ndb):
    TC, gb, mr, gf = scorer
    x = TC.load(d); ids = {s: TC.canon(x[s]["image_paths"])[0] for s in ("query", "db")}
    lab = {s: np.asarray(x[s]["multi_hot_labels"]).astype(np.int64) for s in ("query", "db")}
    o, st = TC.score(TC.load(d), ids, lab, gb, mr, gf)
    assert st == "ok"
    return {"dir": d, "files": {n: S.sha(os.path.join(d, n)) for n in ("extract_query.npz", "extract_db.npz")},
            "n_query": nq, "n_db": ndb, "record": "fixture", "record_values": {k: o[k] for k in ("mAP_at_R", "db_N", "db_U_over_N", "db_pair_collision")}}


def test_identity_real_files_pass(scorer):
    TC = scorer[0]
    assert os.path.realpath(TC.score.__code__.co_filename) == S.TC_PATH and TC.R == 5000


def test_identity_refuses_changed_terminal_compare_copy(tmp_path):
    cp = tmp_path / "terminal_compare.py"
    src = open(S.TC_PATH).read().replace('out["mAP_at_R"] = float(map_at_r(', 'out["mAP_at_R"] = 0.0 + float(map_at_r(')
    assert src != open(S.TC_PATH).read()
    cp.write_text(src)
    with pytest.raises(S.ScorerMismatch, match="scorer identity"):
        S.load_scorer(tc_path=str(cp), file_pins={S.TC_PATH: S.FILE_PINS[S.TC_PATH], S.ABP_PATH: S.FILE_PINS[S.ABP_PATH],
                                                   S.SAP_PATH: S.FILE_PINS[S.SAP_PATH]})


def test_identity_refuses_function_source_mismatch(tmp_path):
    cp = tmp_path / "terminal_compare.py"
    src = open(S.TC_PATH).read().replace('return None, "UNESTABLISHED: GF codes not fully compliant or not 15 nt"',
                                         'return None, "UNESTABLISHED: GF codes not compliant"')
    cp.write_text(src)
    pins = dict(S.FILE_PINS); pins[S.TC_PATH] = hashlib.sha256(src.encode()).hexdigest()   # the FILE pin matches the copy
    with pytest.raises(S.ScorerMismatch, match="score source differs"):
        S.load_scorer(tc_path=str(cp), file_pins=pins)


def test_identity_refuses_wrong_file_pin():
    pins = dict(S.FILE_PINS); pins[S.ABP_PATH] = "0" * 64
    with pytest.raises(S.ScorerMismatch):
        S.load_scorer(file_pins=pins)


def test_replay_pass_and_refusals(scorer, tmp_path):
    TC, gb, mr, gf = scorer
    d = codeset(str(tmp_path / "ref"), 30, 200, 1); ref = ref_entry(scorer, d, 30, 200)
    ids, lab, rep = S.reference(TC, ref, gb, mr, gf)
    assert rep["ok"] and rep["abs_diff"]["mAP_at_R"] == 0.0 and len(ids["db"]) == 200
    bad = json.loads(json.dumps(ref)); bad["record_values"]["mAP_at_R"] += 1e-5
    with pytest.raises(S.ReplayMismatch):
        S.reference(TC, bad, gb, mr, gf)
    bad = json.loads(json.dumps(ref)); bad["n_db"] = 201
    with pytest.raises(S.ReplayMismatch, match="reference N"):
        S.reference(TC, bad, gb, mr, gf)
    bad = json.loads(json.dumps(ref)); bad["files"]["extract_db.npz"] = "0" * 64
    with pytest.raises(S.ReplayMismatch, match="bytes differ"):
        S.reference(TC, bad, gb, mr, gf)


def _apply_gf(d):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1"); env.pop("PYTHONPATH", None)
    p = subprocess.run([PY, "-B", APPLY_GF, "--codes", os.path.join(d, "raw.npz"), "--out", os.path.join(d, "raw_gf.npz")],
                       cwd="/", env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-1500:]


def test_row_crosscheck_with_real_apply_gf(scorer, tmp_path):
    TC, gb, mr, gf = scorer
    ref = ref_entry(scorer, codeset(str(tmp_path / "ref"), 30, 200, 1), 30, 200)
    ids, lab, _ = S.reference(TC, ref, gb, mr, gf)
    d = str(tmp_path / "row"); codeset(d, 30, 200, 1)          # same images and labels as the reference (seed 1), codes re-drawn below
    rng = np.random.default_rng(7); z = dict(np.load(os.path.join(d, "raw.npz")))
    z["q_bases"] = rng.integers(0, 4, z["q_bases"].shape).astype(np.int8); z["g_bases"] = rng.integers(0, 4, z["g_bases"].shape).astype(np.int8)
    np.savez_compressed(os.path.join(d, "raw.npz"), **z)
    for s, k in (("query", "q_bases"), ("db", "g_bases")):
        x = dict(np.load(os.path.join(d, f"extract_{s}.npz"))); x["base_indices"] = z[k].astype(np.int64)
        np.savez_compressed(os.path.join(d, f"extract_{s}.npz"), **x)
    _apply_gf(d)
    o, st, cc = S.score_row(TC, d, ids, lab, gb, mr, gf)
    assert st == "ok" and cc["ok"] and cc["apply_gf_pair_stats_equal"] and 0.0 <= o["mAP_at_R"] <= 1.0
    g = dict(np.load(os.path.join(d, "raw_gf.npz"))); g["g_dna"] = g["g_dna"].copy(); g["g_dna"][0] = (g["g_dna"][0] + 1) % 4
    os.remove(os.path.join(d, "raw_gf.npz")); np.savez(os.path.join(d, "raw_gf.npz"), **g)
    o2, st2, cc2 = S.score_row(TC, d, ids, lab, gb, mr, gf)
    assert st2 == "ok" and cc2["ok"] is False and cc2["g_dna_equals_gf_raw"] is False


def test_row_other_images_unestablished(scorer, tmp_path):
    TC, gb, mr, gf = scorer
    ref = ref_entry(scorer, codeset(str(tmp_path / "ref"), 30, 200, 1), 30, 200)
    ids, lab, _ = S.reference(TC, ref, gb, mr, gf)
    d = codeset(str(tmp_path / "row"), 30, 200, 1, ids_from=1)   # one image shifted in each split
    _apply_gf(d)
    o, st, cc = S.score_row(TC, d, ids, lab, gb, mr, gf)
    assert o is None and st.startswith("UNESTABLISHED") and cc["ok"] is False


def test_main_refusals(scorer, tmp_path):
    man = tmp_path / "man.json"; man.write_text("{}")
    out = tmp_path / "o.json"; out.write_text("x")
    with pytest.raises(SystemExit, match="exists"):
        S.main(["--manifest", str(man), "--man-sha", S.sha(str(man)), "--dataset", "MSCOCO", "--codes", str(tmp_path), "--out", str(out)])
    with pytest.raises(SystemExit, match="manifest sha differs"):
        S.main(["--manifest", str(man), "--man-sha", "0" * 64, "--dataset", "MSCOCO", "--codes", str(tmp_path), "--out", str(tmp_path / "n.json")])


def test_main_replay_refusal_exit_4(scorer, tmp_path):
    TC, gb, mr, gf = scorer
    ref = ref_entry(scorer, codeset(str(tmp_path / "ref"), 30, 200, 1), 30, 200); ref["record_values"]["db_U_over_N"] += 1e-6
    man = tmp_path / "man.json"; man.write_text(json.dumps({"references": {"Flickr25k": ref}, "endpoints": {"Flickr25k": []}}))
    assert S.main(["--manifest", str(man), "--man-sha", S.sha(str(man)), "--dataset", "Flickr25k", "--codes", str(tmp_path),
                   "--out", str(tmp_path / "o.json")]) == 4
    assert not (tmp_path / "o.json").exists()


def test_identity_refuses_function_defined_elsewhere(tmp_path):
    src = open(S.TC_PATH).read()
    (tmp_path / "tc_shadow.py").write_text(src)                     # identical text: the score() SOURCE pin still matches
    cp_src = src + "\nsys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nfrom tc_shadow import score  # noqa\n"
    cp = tmp_path / "terminal_compare.py"; cp.write_text(cp_src)
    pins = dict(S.FILE_PINS); pins[S.TC_PATH] = hashlib.sha256(cp_src.encode()).hexdigest()
    try:
        with pytest.raises(S.ScorerMismatch, match="score defined in"):
            S.load_scorer(tc_path=str(cp), file_pins=pins)
    finally:
        sys.modules.pop("tc_shadow", None)
        while str(tmp_path) in sys.path:
            sys.path.remove(str(tmp_path))


@pytest.mark.parametrize("key,delta", [("db_pair_collision", 1e-8), ("db_N", 1)])
def test_replay_refuses_pair_and_n(scorer, tmp_path, key, delta):
    TC, gb, mr, gf = scorer
    ref = ref_entry(scorer, codeset(str(tmp_path / "ref"), 30, 200, 1), 30, 200); ref["record_values"][key] += delta
    with pytest.raises(S.ReplayMismatch):
        S.reference(TC, ref, gb, mr, gf)


def test_replay_refuses_duplicate_ids(scorer, tmp_path):
    TC, gb, mr, gf = scorer
    d = codeset(str(tmp_path / "ref"), 30, 200, 1); ref = ref_entry(scorer, d, 30, 200)
    x = dict(np.load(os.path.join(d, "extract_db.npz"))); x["image_paths"] = x["image_paths"].copy(); x["image_paths"][1] = x["image_paths"][0]
    os.remove(os.path.join(d, "extract_db.npz")); np.savez_compressed(os.path.join(d, "extract_db.npz"), **x)
    ref["files"]["extract_db.npz"] = S.sha(os.path.join(d, "extract_db.npz"))
    with pytest.raises(S.ReplayMismatch, match="not unique"):
        S.reference(TC, ref, gb, mr, gf)


def test_replay_refuses_unestablished_reference(scorer, tmp_path):
    TC, gb, mr, gf = scorer
    d = codeset(str(tmp_path / "ref"), 30, 200, 1); ref = ref_entry(scorer, d, 30, 200)
    for s in ("query", "db"):
        x = dict(np.load(os.path.join(d, f"extract_{s}.npz"))); x["base_indices"] = x["base_indices"][:, :14]
        os.remove(os.path.join(d, f"extract_{s}.npz")); np.savez_compressed(os.path.join(d, f"extract_{s}.npz"), **x)
        ref["files"][f"extract_{s}.npz"] = S.sha(os.path.join(d, f"extract_{s}.npz"))
    with pytest.raises(S.ReplayMismatch, match="replay status UNESTABLISHED"):
        S.reference(TC, ref, gb, mr, gf)


def test_main_row_not_ok_exit_5(scorer, tmp_path):
    ref = ref_entry(scorer, codeset(str(tmp_path / "ref"), 30, 200, 1), 30, 200)
    codes = tmp_path / "codes"; codes.mkdir()
    d = codeset(str(codes / "bee2018_flickr25k_s43"), 30, 200, 1, ids_from=1); _apply_gf(d)     # other images: UNESTABLISHED row
    ep = {"run_tag": "bee2018_flickr25k_s43", "method": "bee2018", "label": "DNA24-15", "seed": 43, "epoch": 44, "checkpoint_sha256": "c" * 64}
    man = tmp_path / "man.json"; man.write_text(json.dumps({"references": {"Flickr25k": ref}, "endpoints": {"Flickr25k": [ep]}}))
    assert S.main(["--manifest", str(man), "--man-sha", S.sha(str(man)), "--dataset", "Flickr25k", "--codes", str(codes),
                   "--out", str(tmp_path / "o.json")]) == 5
    r = json.load(open(tmp_path / "o.json")); assert r["all_ok"] is False and r["replay"]["ok"] and r["rows"][0]["status"].startswith("UNESTABLISHED")
