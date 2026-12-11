"""T2C tool tests (2026-11-29). Synthetic fixtures with a fake linear codon head; the replay tests READ the real attempt-2 Flickr CPD s42
SR codes / stored score and the SR axes (no model, no checkpoint) and write only to tmp_path.
Run: T2C_DIR=<dir> python -m pytest -q -p no:cacheprovider --basetemp <scratch> stageT2C/tests/test_t2c.py"""
import hashlib
import inspect
import json
import os
import shutil
import sys

import numpy as np
import pytest
import torch

T = os.environ.get("T2C_DIR", "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageT2C")
TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
SR = os.path.join(TD, "stageSR")
MAQ = os.path.join(TD, "stageMAQ")
for p in (T, SR, MAQ, os.path.join(TD, "stageRA")):
    sys.path.insert(0, p)
import t2c_rules as R  # noqa: E402
import t2c_score as S  # noqa: E402
import t2c_verdict as V  # noqa: E402

INF = float("inf")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ---------------------------------------------------------------- rules
def test_top2_stable_ties_inactive_and_sqrt():
    d = np.array([[INF, 4.0, 4.0, 1.0, 9.0], [0.0, 0.0, INF, 1.0, 2.0]])
    k1, k2, d1, d2 = R.top2_batch(d)
    assert k1.tolist() == [3, 0] and k2.tolist() == [1, 1]
    assert np.allclose(d1, [1.0, 0.0]) and np.allclose(d2, [2.0, 0.0])
    with pytest.raises(R.RuleError):
        R.top2_batch(np.array([[INF, 1.0, INF]]))


def test_weights_w_and_e():
    w1, w2 = R.weights_W([1.0, 0.0, 2.0, 0.0], [3.0, 5.0, 2.0, 0.0])
    assert np.allclose(w1, [0.75, 1.0, 0.5, 1.0]) and np.allclose(w1 + w2, 1.0)
    e1, e2 = R.weights_E(3)
    assert np.allclose(e1, 0.5) and np.allclose(e2, 0.5)


def test_random_k_excludes_k1_active_only_deterministic_and_label_free():
    act = np.array([True, False, True, True, False, True])
    seen = {R.random_k(act, 2, "coco", "CURRENT", "q", 0, row, 1) for row in range(200)}
    assert seen <= {0, 3, 5} and 2 not in seen and len(seen) == 3
    a = R.random_k(act, 2, "nus", "CPD", "g", 1, 17, 3)
    assert a == R.random_k(act, 2, "nus", "CPD", "g", 1, 17, 3)
    keys = [("coco", "CURRENT", "q", 0, 5, 1), ("nus", "CURRENT", "q", 0, 5, 1), ("coco", "CPD", "q", 0, 5, 1),
            ("coco", "CURRENT", "g", 0, 5, 1), ("coco", "CURRENT", "q", 1, 5, 1), ("coco", "CURRENT", "q", 0, 6, 1),
            ("coco", "CURRENT", "q", 0, 5, 2)]
    many = np.ones(64, dtype=bool)
    draws = [tuple(R.random_k(many, 0, *k[:3], k[3], k[4] + t, k[5]) for t in range(8)) for k in keys]
    assert len(set(draws)) == len(keys)                         # every seed component changes the stream
    assert "label" not in " ".join(inspect.signature(R.random_k).parameters)


def test_between_hamming_and_bins():
    c1 = np.array([[0, 0, 0], [0, 0, 0], [1, 2, 3]])
    c2 = np.array([[1, 1, 0], [1, 1, 0], [1, 2, 3]])
    mix = np.array([[1, 0, 0], [2, 0, 0], [1, 2, 3]])
    assert R.between(mix, c1, c2).tolist() == [True, False, True]
    assert R.w1_bin([0.5, 0.59, 0.6, 0.95, 1.0]).tolist() == [0, 0, 1, 4, 4]
    with pytest.raises(R.RuleError):
        R.w1_bin([0.4])


# ---------------------------------------------------------------- batch_rules with a fake linear head
class FakeHead(torch.nn.Module):
    def __init__(self, D, seed, nonlinear=False):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.lin = torch.nn.Linear(D // 3, 4)
        with torch.no_grad():
            self.lin.weight.copy_(torch.randn(4, D // 3, generator=g))
            self.lin.bias.copy_(torch.randn(4, generator=g))
        self.nonlinear = nonlinear
        self.D = D

    def forward(self, x, residual=None, gamma=0.0, text_chunks=None):
        ch = x.view(x.shape[0], 3, self.D // 3)
        if self.nonlinear:
            ch = torch.relu(ch) ** 2
        logits = self.lin(ch)
        return {"logits": logits, "base_indices": logits.argmax(-1)}


def fake_batch(B=40, K=12, D=12, seed=0, nonlinear=False):
    g = torch.Generator().manual_seed(seed)
    C = torch.randn(5, K, D, generator=g)
    active = torch.ones(5, K, dtype=torch.bool)
    active[1:, -3:] = False
    z = torch.randn(B, 5, D, generator=g)
    dist = ((z.unsqueeze(2) - C.unsqueeze(0)) ** 2).sum(-1)
    dist = dist.masked_fill(~active.unsqueeze(0), INF)
    idx = dist.argmin(-1)
    st = z + (C[torch.arange(5).view(1, -1).expand(B, -1), idx] - z)
    heads = [FakeHead(D, 100 + m, nonlinear) for m in range(5)]
    hooked = torch.stack([heads[m](st[:, m, :])["base_indices"] for m in range(5)], dim=1)
    rows = np.arange(1000, 1000 + B)
    return heads, C, active, z, st, idx, dist, hooked, rows


def test_batch_rules_gates_and_rules():
    heads, C, active, z, st, idx, dist, hooked, rows = fake_batch()
    raw, info, gates = R.batch_rules(heads, C, active, z, st, idx, dist, hooked, rows, "coco", "CURRENT", "q")
    assert gates["k1_equals_assigned_index"] and gates["k1_raw_equals_hooked_raw"] and gates["ste_k1_equals_recorded_st"]
    assert gates["linearity_max_abs"] <= 1e-5
    assert np.array_equal(raw["K1"], hooked.reshape(len(rows), 15).numpy().astype(np.int8))
    for r in R.RULES:
        assert np.array_equal(raw[r][:, :3], hooked[:, 0].numpy())                    # global slot untouched
    for m in range(1, 5):
        k1, k2, d1, d2 = R.top2_batch(dist[:, m, :].double().numpy())
        w1, _ = R.weights_W(d1, d2)
        x = z[:, m] + ((torch.as_tensor(w1, dtype=z.dtype).view(-1, 1) * C[m][k1] + torch.as_tensor(1 - w1, dtype=z.dtype).view(-1, 1) * C[m][k2]) - z[:, m])
        assert np.array_equal(raw["W"][:, 3 * m:3 * m + 3], heads[m](x)["base_indices"].numpy())
        xe = z[:, m] + ((0.5 * C[m][k1] + 0.5 * C[m][k2]) - z[:, m])
        assert np.array_equal(raw["E"][:, 3 * m:3 * m + 3], heads[m](xe)["base_indices"].numpy())
        assert np.allclose(info["w1"][:, m - 1], w1)
        kr = info["kr"][:, m - 1]
        assert (kr != k1[:, None]).all() and active[m][torch.as_tensor(kr)].all()
    assert (raw["W"] != raw["K1"]).any()                                               # mixing changes some codons
    assert not np.array_equal(raw["R0"], raw["R1"])


def test_batch_rules_gate_failures():
    heads, C, active, z, st, idx, dist, hooked, rows = fake_batch(seed=1)
    bad = hooked.clone()
    bad[0, 2] = (bad[0, 2] + 1) % 4
    assert not R.batch_rules(heads, C, active, z, st, idx, dist, bad, rows, "coco", "CPD", "g")[2]["k1_raw_equals_hooked_raw"]
    bi = idx.clone()
    bi[3, 1] = (bi[3, 1] + 1) % 9
    assert not R.batch_rules(heads, C, active, z, st, bi, dist, hooked, rows, "coco", "CPD", "g")[2]["k1_equals_assigned_index"]
    bs = st.clone()
    bs[5, 4, 0] += 1.0
    assert not R.batch_rules(heads, C, active, z, bs, idx, dist, hooked, rows, "coco", "CPD", "g")[2]["ste_k1_equals_recorded_st"]
    nh, C2, a2, z2, st2, idx2, d2, h2, r2 = fake_batch(seed=2, nonlinear=True)
    assert R.batch_rules(nh, C2, a2, z2, st2, idx2, d2, h2, r2, "nus", "CPD", "q")[2]["linearity_max_abs"] > 1e-5


def test_batch_rules_never_selects_inactive():
    heads, C, active, z, st, idx, dist, hooked, rows = fake_batch(seed=3)
    _, info, _ = R.batch_rules(heads, C, active, z, st, idx, dist, hooked, rows, "flickr", "CURRENT", "q")
    K = C.shape[1]
    assert (info["k1"] < K - 3).all() and (info["k2"] < K - 3).all() and (info["kr"] < K - 3).all()


# ---------------------------------------------------------------- scorer helpers
def test_pair_counts_and_stats():
    hit = np.array([[1, 1, 0, 0], [0, 1, 1, 1]], bool)
    share = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], bool)
    judged = np.array([[1, 1, 1, 0], [1, 1, 1, 1]], bool)
    c = S.pair_counts(hit, share, judged)
    assert c["tp"].tolist() == [1, 2] and c["hu"].tolist() == [1, 1] and c["sh"].tolist() == [2, 2]
    assert c["un"].tolist() == [1, 2] and c["j"].tolist() == [3, 4]
    st = S.stats_from(S.sums(c))
    # E1 = 3/4, U1 = 2/3, precision = 3/5: three different denominators
    assert st["E1"] == pytest.approx(0.75) and st["U1"] == pytest.approx(2 / 3) and st["precision"] == pytest.approx(0.6)
    assert S.stats_from({"tp": 0, "hu": 0, "sh": 0, "un": 0, "j": 0}) == {"E1": None, "U1": None, "precision": None}


def test_boot_pair_delta_zero_for_identical_and_signed():
    rng = np.random.default_rng(0)
    n = 50
    pa = {"tp": rng.integers(0, 5, n), "hu": rng.integers(0, 5, n), "sh": rng.integers(5, 10, n), "un": rng.integers(5, 10, n),
          "j": np.full(n, 20)}
    bi = np.random.default_rng(0).integers(0, n, size=(200, n))
    d0 = S.boot_pair_delta(pa, pa, bi)
    assert all(d0[k]["diff"] == 0 and d0[k]["lo"] == 0 and d0[k]["hi"] == 0 for k in d0)
    pb = dict(pa, tp=pa["tp"] + 2)
    d1 = S.boot_pair_delta(pb, pa, bi)
    assert d1["E1"]["lo"] > 0 and d1["precision"]["lo"] > 0


def test_label_map_two_definitions_differ():
    import sr_metrics as SM
    dist = np.array([[0, 1, 1, 2, 3]], dtype=np.int16)
    ql = np.array([[1, 0]], np.int8)
    gl = np.array([[0, 1], [1, 0], [0, 1], [1, 0], [1, 0]], np.int8)
    lab, leg, tie = S.label_map(SM, dist, ql, gl, R=2)
    assert leg[0] == pytest.approx(0.5)                     # top 2 in gallery order: [0 (rel no), 1 (rel yes)] -> 1/2 found / 1 found
    assert tie[0] is not None and tie[0] != leg[0]          # tie-aware uses min(total relevant, R) and the tie expectation
    lab2, leg2, tie2 = S.label_map(SM, np.zeros((1, 3), np.int16), np.array([[1, 0]], np.int8),
                                   np.array([[0, 1], [0, 1], [0, 1]], np.int8), R=2)
    assert leg2 == [0.0] and tie2 == [None] and lab2["tie_n_query"] == 0


def test_pooled_and_adv_handle_none():
    assert S.pooled_perq([[1.0, None, 3.0], [3.0, 2.0, 5.0]]) == [2.0, None, 4.0]
    assert S.adv_perq([1.0, None, 0.5], [0.25, 1.0, None]) == [0.75, None, None]


def test_unpinned_detects_missing_and_changed(tmp_path):
    f = tmp_path / "a.py"
    f.write_text("x = 1\n")
    pins = tmp_path / "PINS.txt"
    pins.write_text(f"{sha(f)}  {f}\n")
    pm = S.pins_map(str(pins))
    assert S.unpinned({str(f): sha(f)}, pm) == []
    assert S.unpinned({str(f): "0" * 64}, pm) == [str(f)]
    assert S.unpinned({str(tmp_path / "b.py"): "1" * 64}, pm) == [str(tmp_path / "b.py")]


# ---------------------------------------------------------------- verdict
def _iv(lo, hi):
    return {"diff": (lo + hi) / 2 if lo is not None and hi is not None else None, "lo": lo, "hi": hi}


def fake_score(ds, base="CURRENT", near_wk=(0.01, 0.02), near_wr=(0.01, 0.02), prec=(-0.01, 0.01), bown=(-0.01, 0.01),
               legacy_w=0.60, legacy_k=0.60, over=None):
    axes = {"coco": ("O", "O-p", "A", "L"), "nus": ("object", "scene"), "flickr": ("object", "scene")}[ds]
    def comp(near, pr, bo):
        return {"pairs": {ax: {"near": {"E1": _iv(*near)}, "exact": {"precision": _iv(*pr)}} for ax in axes},
                "B_own": {ax: _iv(*bo) for ax in axes}}
    c = {"W-K1": comp(near_wk, prec, bown), "E-K1": comp(near_wk, prec, bown), "W-R": comp(near_wr, prec, bown)}
    if over:
        over(c)
    rules = {"K1": {"label": {"legacy_mAP_at_R": legacy_k}}, "W": {"label": {"legacy_mAP_at_R": legacy_w}},
             "E": {"label": {"legacy_mAP_at_R": legacy_w}}}
    return {"dataset": ds, "base": base, "pass": True, "comparisons": c, "rules_by_name": rules}


def test_verdict_all_pass_and_labels():
    j = V.judge(fake_score("coco"))
    assert j["pass"] and j["h"] == 2 and j["items"] == {"M1": True, "M2": True, "G1": True, "G3": True, "G2": True}
    assert V.judge(fake_score("nus"))["h"] == 1


def test_verdict_each_item_can_fail():
    assert V.judge(fake_score("coco", near_wr=(-0.01, 0.02)))["items"]["M1"] is False
    assert V.judge(fake_score("coco", near_wk=(-0.01, 0.02)))["items"]["M2"] is False
    assert V.judge(fake_score("coco", prec=(-0.03, -0.01)))["items"]["G1"] is False
    assert V.judge(fake_score("coco", bown=(-0.03, -0.01)))["items"]["G3"] is False
    assert V.judge(fake_score("coco", legacy_w=0.591, legacy_k=0.60))["items"]["G2"] is False
    assert V.judge(fake_score("coco", legacy_w=0.5921, legacy_k=0.60))["items"]["G2"] is True
    # exactly one of three COCO axes passing M1 is below h = 2
    def one_ax(c):
        for ax in ("A", "L"):
            c["W-R"]["pairs"][ax]["near"]["E1"] = _iv(-0.01, 0.01)
    assert V.judge(fake_score("coco", over=one_ax))["items"]["M1"] is False


def test_verdict_na_and_exclusions():
    def g1_na(c):
        c["W-K1"]["pairs"]["A"]["exact"]["precision"] = _iv(None, None)
    j = V.judge(fake_score("coco", over=g1_na))
    assert j["items"]["G1"] == V.NE and not j["pass"]
    def g3_na(c):
        c["W-K1"]["B_own"]["L"] = None
    assert V.judge(fake_score("coco", over=g3_na))["items"]["G3"] == V.NE
    def m1_na(c):
        c["W-R"]["pairs"]["L"]["near"]["E1"] = _iv(None, None)
    assert V.judge(fake_score("coco", over=m1_na))["items"]["M1"] is True          # 2 of 3 still >= h
    def op_bad(c):                                                                     # O-p is not judged
        c["W-K1"]["pairs"]["O-p"]["exact"]["precision"] = _iv(-0.5, -0.4)
        c["W-K1"]["B_own"]["O-p"] = _iv(-0.5, -0.4)
    assert V.judge(fake_score("coco", over=op_bad))["pass"]
    j2 = V.judge(fake_score("coco", legacy_w=None))
    assert j2["items"]["G2"] == V.NE and not j2["pass"]


def test_verdict_main_bases_independent_flickr_report_only(tmp_path):
    for b in ("CURRENT", "CPD"):
        for ds in ("coco", "nus", "flickr"):
            sc = fake_score(ds, base=b)
            if b == "CPD" and ds == "nus":
                sc = fake_score(ds, base=b, prec=(-0.03, -0.01))
            if ds == "flickr":
                sc = fake_score(ds, base=b, prec=(-0.5, -0.4), near_wk=(-1, -0.5))
            json.dump(sc, open(tmp_path / f"score_{b}_{ds}.json", "w"))
    out = tmp_path / "v.json"
    assert V.main(["--scores", str(tmp_path), "--out", str(out)]) == 0
    r = json.load(open(out))
    assert r["bases"]["CURRENT"]["label"] == V.LABEL_OK and r["bases"]["CPD"]["label"] == V.LABEL_NO
    assert r["report_only"]["CURRENT"]["flickr_W"]["pass"] is False
    assert V.main(["--scores", str(tmp_path), "--out", str(out)]) == 2               # never overwrites


def test_verdict_refuses_a_failing_score_record(tmp_path):
    for b in ("CURRENT", "CPD"):
        for ds in ("coco", "nus", "flickr"):
            sc = fake_score(ds, base=b)
            if b == "CURRENT" and ds == "coco":
                sc["pass"] = False
            json.dump(sc, open(tmp_path / f"score_{b}_{ds}.json", "w"))
    with pytest.raises(SystemExit):
        V.main(["--scores", str(tmp_path), "--out", str(tmp_path / "v.json")])


# ---------------------------------------------------------------- runner (static)
def runner():
    return open(os.path.join(T, "run_t2c.sh")).read()


def test_runner_environment_order_and_checks():
    s = runner()
    assert "export CUDA_VISIBLE_DEVICES= GDNA_NUM_SEMANTIC_PARTS=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8" in s
    assert 'ALL="CURRENT_coco CURRENT_nus CURRENT_flickr CPD_coco CPD_nus CPD_flickr"' in s
    assert 'then OUT=$T/out/smoke1; ENTRIES="CURRENT_coco"; else OUT=$T/out/run1; ENTRIES=$ALL; fi' in s
    assert s.index("sha256sum -c --quiet PINS_T2C.txt ) || { echo \"[t2c] pins broken\"; exit 3; }") < s.index("mkdir -p $OUT")
    assert s.count("pins changed during the run\"; exit 12") == 2                        # after smoke and after main
    assert s.index("pins changed during the run") < s.index("SMOKE_OK.json', 'w')")       # smoke record only after the PIN check
    assert "[ ! -e $OUT ] || { echo \"[t2c] $OUT exists; runs once\"; exit 4; }" in s
    assert '= "$MAN_SHA" ] || { echo "[t2c] manifest sha differs from MAN_SHA"; exit 5; }' in s
    assert s.index("preflight_$e.json") < s.index("t2c_extract.py --manifest")
    assert "maq_preflight_check.py --rc $rc" in s
    assert s.count("env -u PYTHONPATH -u POSTBIO_DUMP") == 2
    assert "postbio_score.py --mode BIOG -- \\\n      $T/t2c_extract.py" in s
    assert "--pins $T/PINS_T2C.txt" in s and "exit 13" in s and "exit 14" in s
    assert 'usage: run_t2c.sh smoke|main"; exit 2' in s


def _main_gate_snippet(tmp, pin, man, run):
    s = runner()
    a = s.index('  $PY -I -c "\nimport json, sys\nr = json.load(open(\'$T/out/smoke1/SMOKE_OK.json\'))')
    b = s.index('" 2>/dev/null || { echo "[t2c] smoke record missing')
    code = s[a + len('  $PY -I -c "'):b]
    return code.replace("$T", str(tmp)).replace("$PIN_SHA", pin).replace("$MAN_SHA", man).replace("$RUN_SHA", run)


def test_runner_main_requires_a_matching_smoke_record(tmp_path):
    import subprocess
    py = "/home/yschoi/.conda/envs/dna_hashing/bin/python"
    (tmp_path / "out" / "smoke1").mkdir(parents=True)
    good = {"entry": "CURRENT_coco", "pass": True, "pins_sha256": "p" * 64, "manifest_sha256": "m" * 64, "runner_sha256": "r" * 64}
    rec = tmp_path / "out" / "smoke1" / "SMOKE_OK.json"
    code = _main_gate_snippet(tmp_path, "p" * 64, "m" * 64, "r" * 64)
    def rc(d):
        json.dump(d, open(rec, "w"))
        return subprocess.run([py, "-I", "-c", code]).returncode
    assert rc(good) == 0
    assert rc({**good, "pass": False}) == 1
    assert rc({**good, "pins_sha256": "x" * 64}) == 1
    assert rc({**good, "manifest_sha256": "x" * 64}) == 1
    assert rc({**good, "runner_sha256": "x" * 64}) == 1
    assert rc({**good, "entry": "CPD_coco"}) == 1
    rec.unlink()
    assert subprocess.run([py, "-I", "-c", code], stderr=subprocess.DEVNULL).returncode == 1     # missing record


def test_pins_builder_refuses_without_matching_man_sha(tmp_path, monkeypatch):
    import make_t2c_pins as P
    d = tmp_path / "stageT2C"
    d.mkdir()
    (d / "t2c_manifest.json").write_text("{}")
    (d / "run_t2c.sh").write_text("MAN_SHA=" + "0" * 64 + "\n")
    monkeypatch.setattr(P, "T", str(d))
    assert P.main(["x", "pins"]) == 1 and not (d / "PINS_T2C.txt").exists()
    (d / "t2c_manifest.json").write_text("{}")
    assert P.main(["x", "manifest"]) == 1                                              # manifest exists -> refuses


# ---------------------------------------------------------------- scorer replay on real SR codes (read-only)
REAL_NPZ = os.path.join(SR, "out", "codes_attempt2_20261125", "CPD_flickr_s42.npz")
REAL_JSON = os.path.join(SR, "out", "codes_attempt2_20261125", "CPD_flickr_s42.json")
REAL_SCORE = os.path.join(SR, "out", "score_attempt2_20261125", "flickr_all_vs_CURRENT_s42.json")


def build_replay(tmp_path, corrupt=None, legacy_shift=0.0, score_path=REAL_SCORE, extra_import=None):
    import sr_codes as SC
    import sr_axes, sr_data, sr_metrics, sr_score, maq_score, slot_aware_projection  # noqa: F401,E401  (the scorer's import closure)
    ref = dict(np.load(REAL_NPZ))
    side_ref = json.load(open(REAL_JSON))
    fin = {"q": ref["q_dna"].astype(np.int8), "g": ref["g_dna"].astype(np.int8)}
    ex = {k: ref[k] for k in ("q_rows", "g_rows", "q_paths", "g_paths")}
    ex["q_labels"], ex["g_labels"] = ref["q_labels"].astype(np.int8), ref["g_labels"].astype(np.int8)
    for s in ("q", "g"):
        ex[f"{s}_wrapper_final"] = fin[s]
        for r in R.RULES:
            ex[f"{s}_raw_{r}"] = fin[s].copy()
        loc = fin[s].reshape(-1, 5, 3)[:, 1:]
        ex[f"{s}_c1"], ex[f"{s}_c2"] = loc.copy(), loc.copy()
        ex[f"{s}_w1"] = np.full((len(fin[s]), 4), 0.75)
        for k in ("k1", "k2"):
            ex[f"{s}_{k}"] = np.zeros((len(fin[s]), 4), np.int64)
        ex[f"{s}_kr"] = np.zeros((len(fin[s]), 4, 3), np.int64)
    if corrupt:
        corrupt(ex)
    xp = tmp_path / "t2c_CPD_flickr.npz"
    np.savez(xp, **ex)
    man = {"_order": [], "CPD_flickr": {"base": "CPD", "dataset": "flickr", "checkpoint_sha256": side_ref["checkpoint_sha256"],
                                          "sr_codes": REAL_NPZ, "sr_codes_sha256": sha(REAL_NPZ), "sr_score": str(score_path),
                                          "sr_score_sha256": sha(score_path), "stored_model": "CPD_s42",
                                          "legacy_mAP_at_R": 0.7482097352210001 + legacy_shift}}
    mp = tmp_path / "man.json"
    json.dump(man, open(mp, "w"))
    imported = SC.imported_sources()
    pins = tmp_path / "PINS.txt"
    pins.write_text("".join(f"{h}  {p}\n" for p, h in imported.items()))
    side = {"entry": "CPD_flickr", "checkpoint_sha256": side_ref["checkpoint_sha256"], "sr_codes_sha256": sha(REAL_NPZ),
            "manifest_sha256": sha(mp), "npz_sha256": sha(xp), "gates": {"all": True},
            "imported_sources": {**{p: h for p, h in list(imported.items())[:5]}, **(extra_import or {})}}
    json.dump(side, open(tmp_path / "t2c_CPD_flickr.json", "w"))
    return mp, xp, pins


def run_replay(tmp_path, **kw):  # noqa: D103
    mp, xp, pins = build_replay(tmp_path, **kw)
    out = tmp_path / "score.json"
    rc = S.main(["--manifest", str(mp), "--manifest_sha", sha(mp), "--entry", "CPD_flickr", "--extract", str(xp),
                 "--pins", str(pins), "--out", str(out), "--workers", "1"])
    return rc, json.load(open(out))


@pytest.mark.skipif(not os.path.isfile(REAL_NPZ), reason="real SR codes not present")
def test_scorer_replay_identity_rules_pass_and_zero_deltas(tmp_path):
    rc, r = run_replay(tmp_path)
    assert rc == 0 and r["pass"], [k for k, v in r["gates"].items() if v is not True]
    w = r["comparisons"]["W-K1"]
    assert all(w["pairs"][ax]["near"]["E1"]["diff"] == 0 for ax in ("object", "scene"))
    assert w["label_legacy_point_diff"] == 0
    assert r["rules_by_name"]["K1"]["label"]["legacy_mAP_at_R"] == pytest.approx(0.7482097352210001, abs=1e-12)
    assert r["mechanism"]["q"]["W"]["changed_fraction_per_slot"] == [0.0, 0.0, 0.0, 0.0]
    for ax in ("object", "scene"):                                     # near (Hamming <= 1) is a wider event than exact equality
        k1p = r["rules_by_name"]["K1"]["pairs"][ax]
        assert k1p["near"]["E1"] > k1p["exact"]["E1"] and k1p["near"]["counts"]["tp"] > k1p["exact"]["counts"]["tp"]


@pytest.mark.skipif(not os.path.isfile(REAL_NPZ), reason="real SR codes not present")
def test_scorer_replay_k1_gate_catches_a_changed_gallery_code(tmp_path):
    def corrupt(ex):
        ex["g_raw_K1"][7, 4] = (ex["g_raw_K1"][7, 4] + 1) % 4
    rc, r = run_replay(tmp_path, corrupt=corrupt)
    assert rc == 1 and r["pass"] is False and r["gates"]["g BIOG(K1 raw) = SR g_dna"] is False
    assert r["comparisons"] is None and r["rules_by_name"] is None


@pytest.mark.skipif(not os.path.isfile(REAL_NPZ), reason="real SR codes not present")
def test_scorer_replay_legacy_gate_and_pins_gate(tmp_path):
    rc, r = run_replay(tmp_path, legacy_shift=1e-6)
    assert rc == 1 and r["gates"]["K1 legacy mAP@R = V4 stored"] is False
    d2 = tmp_path / "b"
    d2.mkdir()
    mp, xp, pins = build_replay(d2)
    pins.write_text(pins.read_text().splitlines()[0] + "\n")
    out = d2 / "score.json"
    rc2 = S.main(["--manifest", str(mp), "--manifest_sha", sha(mp), "--entry", "CPD_flickr", "--extract", str(xp),
                  "--pins", str(pins), "--out", str(out), "--workers", "1"])
    g = json.load(open(out))["gates"]
    assert rc2 == 1 and g["scorer imported sources all pinned with the same sha"] is False


@pytest.mark.skipif(not os.path.isfile(REAL_NPZ), reason="real SR codes not present")
def test_scorer_replay_population_order_and_label_gates(tmp_path):
    def swap_rows(ex):
        ex["g_rows"][[0, 1]] = ex["g_rows"][[1, 0]]
        ex["g_paths"][[0, 1]] = ex["g_paths"][[1, 0]]
    with pytest.raises(Exception):
        run_replay(tmp_path, corrupt=swap_rows)
    d2 = tmp_path / "c"
    d2.mkdir()
    def lab(ex):
        ex["g_labels"][3] = 1 - ex["g_labels"][3]
    rc, r = run_replay(d2, corrupt=lab)
    assert rc == 1 and r["gates"]["gallery labels = annotation"] is False


@pytest.mark.skipif(not os.path.isfile(REAL_NPZ), reason="real SR codes not present")
def test_scorer_replay_k1_stored_value_gates(tmp_path):
    st = json.load(open(REAL_SCORE))
    m = st["models"]["CPD_s42"]
    m["A"]["object"]["ap"] += 1e-6
    m["B"]["slot4/scene"]["ap"] += 1e-6
    m["pairs"]["slot1/object"]["precision_support"] += 1
    sp = tmp_path / "score_mod.json"
    json.dump(st, open(sp, "w"))
    mp, xp, pins = build_replay(tmp_path, score_path=sp)
    out = tmp_path / "score.json"
    rc = S.main(["--manifest", str(mp), "--manifest_sha", sha(mp), "--entry", "CPD_flickr", "--extract", str(xp),
                 "--pins", str(pins), "--out", str(out), "--workers", "1"])
    g = json.load(open(out))["gates"]
    assert rc == 1
    assert g["K1 A object AP = stored"] is False and g["K1 A scene AP = stored"] is True
    assert g["K1 B slot4/scene AP = stored"] is False and g["K1 B slot1/scene AP = stored"] is True
    assert g["K1 exact pair counts slot1/object = stored"] is False and g["K1 exact pair counts slot4/scene = stored"] is True


@pytest.mark.skipif(not os.path.isfile(REAL_NPZ), reason="real SR codes not present")
def test_scorer_replay_extraction_import_gate(tmp_path):
    rc, r = run_replay(tmp_path, extra_import={"/home/yschoi/gdna_textdiag/not_pinned_module.py": "0" * 64})
    assert rc == 1 and r["gates"]["extraction imported sources all pinned with the same sha"] is False
