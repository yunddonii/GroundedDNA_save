"""MAQ tool tests (2026-11-28). Synthetic fixtures; the replay test READS the real attempt-2 Flickr CPD s42 SR codes / score and the
SR axes (no model, no checkpoint); every write goes to tmp_path. Run: python -m pytest -q stageMAQ/tests/test_maq.py"""
import json
import shutil
import os
import sys

import numpy as np
import pytest
import torch

M = os.environ.get("MAQ_DIR", "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageMAQ")
SR = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageSR"
sys.path.insert(0, M)
sys.path.insert(0, SR)
import maq_score as S  # noqa: E402
import maq_extract as X  # noqa: E402

INF = float("inf")


# ---------- rules ----------
def test_nearest_k_ties_by_index_and_inactive_excluded():
    d = np.full((4, 6), 5.0)
    d[:, 0] = INF
    d[0, [1, 2, 3]] = [1.0, 1.0, 0.5]
    out = S.nearest_sets(d, "k3")
    assert out[0].tolist() == [3, 1, 2] and 0 not in np.concatenate(out)
    assert [len(x) for x in S.nearest_sets(d, "k2")] == [2, 2, 2, 2]
    assert S.nearest_sets(d, "k1")[0].tolist() == [3]


def test_alpha_rule_on_euclidean_distance_and_cap():
    d = np.full((4, 8), 100.0)
    d[0, :5] = [1.0, 1.0 * 1.05 ** 2, 1.0 * 1.1 ** 2, 1.0 * 1.2 ** 2, 1.0 * 1.0001]
    assert S.nearest_sets(d, "a105")[0].tolist() == [0, 4, 1]
    assert S.nearest_sets(d, "a110")[0].tolist() == [0, 4, 1]          # capped at 3
    assert len(S.nearest_sets(d, "a120")[0]) == 3
    assert S.nearest_sets(d, "a120")[1].tolist() == list(range(8))[:3]   # all tie at 100 -> index order, cap 3


def test_alpha_rule_zero_distance_keeps_only_exact_zeros():
    d = np.full((4, 5), 2.0)
    d[0, [2, 4]] = 0.0
    assert S.nearest_sets(d, "a120")[0].tolist() == [2, 4]


def test_random_sets_match_counts_keep_original_and_are_deterministic():
    d = np.full((4, 10), 3.0)
    d[:, 9] = INF
    near = S.nearest_sets(d, "k3")
    r1 = S.random_sets(near, d, "coco", "k3", 0, 1234)
    r2 = S.random_sets(near, d, "coco", "k3", 0, 1234)
    r3 = S.random_sets(near, d, "coco", "k3", 1, 1234)
    for a, b, n in zip(r1, r2, near):
        assert a.tolist() == b.tolist() and a[0] == n[0] and len(a) == len(n) and len(set(a.tolist())) == len(a) and 9 not in a
    assert any(a.tolist() != c.tolist() for a, c in zip(r1, r3))


# ---------- packing / candidates ----------
def test_pack_unpack_and_slot_codon_match_sr_codon_id():
    import sr_score as SS
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4, size=(50, 15)).astype(np.int8)
    p = S.pack(x)
    assert np.array_equal(S.unpack(p), x)
    for m in range(5):
        assert np.array_equal(S.slot_codon(p, m), SS.codon_id(x.reshape(50, 5, 3)[:, m]))


def test_raw_candidates_product_and_inactive_refusal():
    t = np.zeros((4, 4, 3), dtype=np.int64)
    for j in range(4):
        for k in range(4):
            t[j, k] = [k, (k + j) % 4, 0]
    u, n = S.raw_candidates(t, np.array([1, 2, 3]), [np.array([0, 1]), np.array([2]), np.array([0, 3]), np.array([1])])
    assert n == 4 and len(u) == 4
    t[1, 2] = -1
    with pytest.raises(RuntimeError):
        S.raw_candidates(t, np.array([1, 2, 3]), [np.array([0]), np.array([2]), np.array([0]), np.array([0])])


def test_stats_na_on_zero_denominators():
    s = S.stats_from({"tp": 0, "hu": 0, "sh": 0, "un": 0, "j": 0})
    assert all(v is None for v in s.values())
    s = S.stats_from({"tp": 2, "hu": 1, "sh": 4, "un": 8, "j": 12})
    assert s["E"] == .5 and s["U"] == .125 and abs(s["precision"] - 2 / 3) < 1e-12 and abs(s["lift"] - (2 / 3) / (4 / 12)) < 1e-12


def test_projection_cache_equals_direct_projection():
    sys.path.insert(0, "/home/yschoi/gdna_textdiag")
    sys.path.insert(0, S.RA)
    from slot_aware_projection import batch_global_first
    rng = np.random.default_rng(1)
    x = rng.integers(0, 4, size=(300, 15)).astype(np.int8)
    p = S.pack(np.concatenate([x, x[:50]]))
    u, pu = S.project_all(p, 1)
    got = pu[np.searchsorted(u, S.pack(x))]
    assert np.array_equal(S.unpack(got), batch_global_first(x))


# ---------- extraction helpers on a toy model ----------
class ToyQ(torch.nn.Module):
    def __init__(self, C):
        super().__init__()
        self.C = C
        self.distance_mode, self.sphere_local, self.bypass = "euclidean", False, False

    def get_effective_codebooks(self):
        return self.C

    def get_effective_active_mask(self):
        return torch.ones(self.C.shape[:2], dtype=torch.bool)

    def forward(self, z):
        d = ((z.unsqueeze(2) - self.C.unsqueeze(0)) ** 2).sum(-1)
        idx = d.argmin(-1)
        q = self.C[torch.arange(5).view(1, -1), idx]
        return {"quantized_tokens": z + (q - z), "quantized_tokens_raw": q, "codebook_indices": idx, "codebook_distances": d}


class ToyHead(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.w = torch.nn.Parameter(w)

    def forward(self, x, residual=None, gamma=0.0, text_chunks=None):
        lg = (x @ self.w).reshape(x.shape[0], 3, 4)
        return {"base_indices": lg.argmax(-1)}


class ToyModel(torch.nn.Module):
    def __init__(self, D=6, K=8, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.quantizer = ToyQ(torch.randn(5, K, D, generator=g))
        self.codon_heads = torch.nn.ModuleList([ToyHead(torch.randn(D, 12, generator=g)) for _ in range(5)])
        self.disable_global_gate, self.codon_residual_gamma, self.codon_text_anchor, self.codon_input_source = True, 0.0, False, "quantized"

    def forward(self, z):
        o = self.quantizer(z)
        return torch.stack([h(o["quantized_tokens"][:, m], residual=None, gamma=0.0, text_chunks=None)["base_indices"]
                            for m, h in enumerate(self.codon_heads)], 1)


def test_codon_table_matches_forced_forward_and_positive_control():
    mdl = ToyModel().eval()
    z = torch.randn(7, 5, 6, generator=torch.Generator().manual_seed(3))
    T = X.codon_table(mdl, z, mdl.quantizer.get_effective_active_mask())
    C = mdl.quantizer.C
    for m in range(1, 5):
        for k in range(C.shape[1]):
            x = z[:, m] + (C[m, k].unsqueeze(0) - z[:, m])
            assert torch.equal(T[:, m - 1, k], mdl.codon_heads[m](x)["base_indices"].to(torch.int64))
    # positive control: different codewords give different codons somewhere in this synthetic head
    assert any(not torch.equal(T[:, m, 0], T[:, m, k]) for m in range(4) for k in range(1, C.shape[1]))


def test_recorder_sees_head_inputs_equal_to_ste_tokens_and_original_codons():
    mdl = ToyModel().eval()
    z = torch.randn(4, 5, 6, generator=torch.Generator().manual_seed(4))
    rec = X.Recorder(mdl)
    with torch.no_grad():
        out = mdl(z)
    rec.remove()
    qc = rec.q_calls[0]
    for m in range(5):
        assert torch.equal(rec.h_pre[m][0]["x"], qc["st"][:, m])
        assert torch.equal(rec.h_out[m][0], out[:, m])
    T = X.codon_table(mdl, qc["z"], mdl.quantizer.get_effective_active_mask())
    for m in range(1, 5):
        assert torch.equal(T[torch.arange(4), m - 1, qc["idx"][:, m]], out[:, m].to(torch.int64))
    assert len(mdl.quantizer._forward_hooks) == 0


def test_runtime_asserts_refuse_global_gate_and_residual():
    mdl = ToyModel().eval()
    X.runtime_asserts(mdl)
    mdl.disable_global_gate = False
    with pytest.raises(RuntimeError):
        X.runtime_asserts(mdl)
    mdl.disable_global_gate, mdl.codon_residual_gamma = True, 0.5
    with pytest.raises(RuntimeError):
        X.runtime_asserts(mdl)


# ---------- K = 1 replay through the whole scorer on real SR codes (synthetic candidates) ----------
def _fake_maq(tmp_path, sr_npz, seed=0):
    sr = dict(np.load(sr_npz))
    N = len(sr["q_rows"])
    rng = np.random.default_rng(seed)
    K = 64
    table = rng.integers(0, 4, size=(N, 4, K, 3)).astype(np.int8)
    idx = rng.integers(0, K, size=(N, 4))
    for j in range(4):
        table[np.arange(N), j, idx[:, j]] = sr["q_slot"][:, j + 1]
    dist = rng.random((N, 4, K)).astype(np.float32) + 1.0
    dist[np.arange(N)[:, None], np.arange(4)[None], idx] = 0.5
    p = tmp_path / "maq.npz"
    np.savez(p, q_rows=sr["q_rows"], q_paths=sr["q_paths"], dist=dist, idx=idx, table=table, raw15=sr["q_dna"].astype(np.int8),
             final15=sr["q_dna"].astype(np.int8), global_raw=sr["q_dna"][:, :3].astype(np.int8), active=np.ones((4, K), bool))
    json.dump({"gates": {"R1": True}, "sr_codes_sha256": S.sha(sr_npz)}, open(tmp_path / "maq.json", "w"))
    return str(p)


def test_scorer_k1_regression_passes_on_real_flickr_codes(tmp_path, monkeypatch):
    sr_npz = os.path.join(SR, "out/codes_attempt2_20261125/CPD_flickr_s42.npz")
    score = os.path.join(SR, "out/score_attempt2_20261125/flickr_all_vs_CURRENT_s42.json")
    maq = _fake_maq(tmp_path, sr_npz)
    monkeypatch.setattr(S, "RULES", ("k1", "k2"))
    monkeypatch.setattr(S, "DRAWS", 1)
    monkeypatch.setattr(sys, "argv", ["maq_score.py", "--dataset", "flickr", "--maq", maq, "--sr_codes", sr_npz, "--sr_score", score,
                                      "--out", str(tmp_path / "o.json"), "--workers", "4"])
    assert S.main() == 0
    j = json.load(open(tmp_path / "o.json"))
    assert j["pass"] and all(j["gates"].values())
    b = j["B"]["slot1/object"]["k2"]
    assert b["nearest"]["counts"]["tp"] >= j["B"]["slot1/object"]["k1"]["counts"]["tp"]


def test_scorer_k1_regression_fails_when_one_query_code_is_changed(tmp_path, monkeypatch):
    sr_npz = os.path.join(SR, "out/codes_attempt2_20261125/CPD_flickr_s42.npz")
    score = os.path.join(SR, "out/score_attempt2_20261125/flickr_all_vs_CURRENT_s42.json")
    maq = _fake_maq(tmp_path, sr_npz)
    z = dict(np.load(maq))
    z["final15"] = z["final15"].copy()
    z["final15"][0, 5] = (z["final15"][0, 5] + 1) % 4
    np.savez(maq, **z)
    monkeypatch.setattr(S, "RULES", ("k1",))
    monkeypatch.setattr(S, "DRAWS", 1)
    monkeypatch.setattr(sys, "argv", ["maq_score.py", "--dataset", "flickr", "--maq", maq, "--sr_codes", sr_npz, "--sr_score", score,
                                      "--out", str(tmp_path / "o.json"), "--workers", "1"])
    assert S.main() == 1
    assert not json.load(open(tmp_path / "o.json"))["gates"]["final codes = SR q_dna"]


def test_random_sets_never_repeat_the_original_over_many_queries():
    d = np.full((4, 6), 3.0)
    near = S.nearest_sets(d, "k3")
    for q in range(300):
        for draw in range(3):
            for a in S.random_sets(near, d, "nus", "k3", draw, q):
                assert len(set(a.tolist())) == 3 and a[0] == near[0][0] or a[0] in (n[0] for n in near)
                assert list(a).count(a[0]) == 1


def _run_with_score_edit(tmp_path, monkeypatch, edit):
    sr_npz = os.path.join(SR, "out/codes_attempt2_20261125/CPD_flickr_s42.npz")
    score = os.path.join(SR, "out/score_attempt2_20261125/flickr_all_vs_CURRENT_s42.json")
    j = json.load(open(score))
    edit(j["models"]["CPD_s42"])
    sp = tmp_path / "score.json"
    json.dump(j, open(sp, "w"))
    maq = _fake_maq(tmp_path, sr_npz)
    monkeypatch.setattr(S, "RULES", ("k1",))
    monkeypatch.setattr(S, "DRAWS", 1)
    monkeypatch.setattr(sys, "argv", ["maq_score.py", "--dataset", "flickr", "--maq", maq, "--sr_codes", sr_npz, "--sr_score", str(sp),
                                      "--out", str(tmp_path / "o.json"), "--workers", "1"])
    rc = S.main()
    return rc, json.load(open(tmp_path / "o.json"))["gates"]


def test_scorer_k1_count_gate_fails_on_a_different_reference_support(tmp_path, monkeypatch):
    rc, g = _run_with_score_edit(tmp_path, monkeypatch, lambda m: m["pairs"]["slot1/object"].update(recall_support=1))
    assert rc == 1 and not g["K=1 slot1/object counts = SR attempt-2 pairs"]


def test_scorer_k1_ap_gate_fails_on_a_different_reference_ap(tmp_path, monkeypatch):
    rc, g = _run_with_score_edit(tmp_path, monkeypatch, lambda m: m["A"]["scene"].update(ap=m["A"]["scene"]["ap"] + 1e-6))
    assert rc == 1 and not g["K=1 A scene AP = SR attempt-2"]


def test_nearest_never_selects_inactive_when_fewer_active_than_k():
    d = np.full((4, 5), INF)
    d[:, 1] = 2.0
    d[:, 3] = 1.0
    for rule in ("k2", "k3", "a120"):
        for sel in S.nearest_sets(d, rule):
            assert set(sel.tolist()) <= {1, 3}
    assert S.nearest_sets(d, "k3")[0].tolist() == [3, 1]


# ---------- (v2) config.pt binding and output cap (data-free) ----------
def _layout(tmp_path, endpoint_cfg=False, epoch_layout=True):
    import maq_config_bind as CB  # noqa: F401
    run = tmp_path / "run"
    ep = run / "epoch_ckpt" / "e009" if epoch_layout else run / "other" / "e009"
    ep.mkdir(parents=True)
    (ep / "args.txt").write_text("x-----1\n")
    torch.save({"codebook_freeze_after_epoch": -1}, run / "config.pt")
    if endpoint_cfg:
        torch.save({"codebook_freeze_after_epoch": -1, "z": 1}, ep / "config.pt")
    return str(run), str(ep)


def test_config_bind_accepts_the_declared_root_config(tmp_path):
    import maq_config_bind as CB
    run, ep = _layout(tmp_path)
    p = os.path.join(run, "config.pt")
    r = CB.check(ep, p, CB.sha(p))
    assert r["selected"] == os.path.realpath(p)


def test_config_bind_refuses_a_new_endpoint_config_taking_precedence(tmp_path):
    import maq_config_bind as CB
    run, ep = _layout(tmp_path)
    p = os.path.join(run, "config.pt")
    h = CB.sha(p)
    torch.save({"x": 2}, os.path.join(ep, "config.pt"))
    with pytest.raises(CB.ConfigBindError):
        CB.check(ep, p, h)


def test_config_bind_refuses_changed_bytes_and_missing_selection(tmp_path):
    import maq_config_bind as CB
    run, ep = _layout(tmp_path)
    p = os.path.join(run, "config.pt")
    with pytest.raises(CB.ConfigBindError):
        CB.check(ep, p, "0" * 64)
    run2, ep2 = _layout(tmp_path / "b", epoch_layout=False)        # not an epoch_ckpt layout: the root config is never selected
    with pytest.raises(CB.ConfigBindError):
        CB.check(ep2, os.path.join(run2, "config.pt"), CB.sha(os.path.join(run2, "config.pt")))


def test_config_bind_prefers_the_endpoint_config_when_declared(tmp_path):
    import maq_config_bind as CB
    run, ep = _layout(tmp_path, endpoint_cfg=True)
    p = os.path.join(ep, "config.pt")
    assert CB.check(ep, p, CB.sha(p))["selected"] == os.path.realpath(p)
    with pytest.raises(CB.ConfigBindError):
        CB.check(ep, os.path.join(run, "config.pt"), CB.sha(os.path.join(run, "config.pt")))


@pytest.mark.parametrize("sizes,cap,rc", [([10, 20], 100, 0), ([50, 50], 100, 0), ([50, 51], 100, 1)])
def test_output_cap_normal_boundary_over(tmp_path, sizes, cap, rc):
    import maq_output_cap as OC
    fs = []
    for i, n in enumerate(sizes):
        p = tmp_path / f"f{i}"
        p.write_bytes(b"x" * n)
        fs.append(str(p))
    out = tmp_path / "cap.json"
    assert OC.main(["--cap", str(cap), "--out", str(out)] + fs) == rc
    j = json.load(open(out))
    assert j["total_bytes"] == sum(sizes) and j["pass"] is (rc == 0)
    assert all(os.path.isfile(f) for f in fs)


def test_output_cap_missing_file_fails(tmp_path):
    import maq_output_cap as OC
    p = tmp_path / "a"
    p.write_bytes(b"x")
    assert OC.main(["--cap", "100", "--out", str(tmp_path / "c.json"), str(p), str(tmp_path / "nope")]) == 1


def test_config_bind_refuses_a_byte_identical_endpoint_copy_taking_precedence(tmp_path):
    import shutil
    import maq_config_bind as CB
    run, ep = _layout(tmp_path)
    p = os.path.join(run, "config.pt")
    shutil.copy(p, os.path.join(ep, "config.pt"))           # same bytes, other path: only the path check can refuse
    with pytest.raises(CB.ConfigBindError, match="not the declared"):
        CB.check(ep, p, CB.sha(p))


# ---------- (v3, after run1 rc 10) runner environment parity with the established SR runners ----------
def _env_assignments(line):
    out = {}
    for tok in line.split():
        if "=" in tok and tok.split("=", 1)[0].isupper():
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def test_runner_exports_the_sr_runner_extraction_environment():
    txt = open(os.path.join(M, "run_maq.sh")).read()
    exp = [l for l in txt.splitlines() if l.startswith("export ")]
    assert len(exp) == 1
    got = _env_assignments(exp[0])
    ref = _env_assignments([l for l in open(os.path.join(SR, "tcrtsr", "run_tcrtsr.sh")).read().splitlines()
                            if "GDNA_NUM_SEMANTIC_PARTS=" in l][0])
    for k in ("CUDA_VISIBLE_DEVICES", "GDNA_NUM_SEMANTIC_PARTS", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        assert k in ref and got.get(k) == ref[k], (k, got.get(k), ref.get(k))
    assert got["GDNA_NUM_SEMANTIC_PARTS"] == "5"
    model_calls = [l for l in txt.splitlines() if "postbio_score.py --mode BIOG" in l]
    assert len(model_calls) == 2 and all("-u POSTBIO_DUMP" in l and "-u PYTHONPATH" in l for l in model_calls)
    assert txt.index("--preflight") < txt.rindex("maq_extract.py --result_dir")   # preflight of all datasets before any extraction


# ---------- (v3 recovery) parts guard, dedicated preflight protocol, fake-child runner environment ----------
class _Mod:
    def __init__(self, t, l):
        self.NUM_SEMANTIC_PARTS, self.NUM_LOCAL_PARTS = t, l


def test_check_parts_accepts_only_the_5_slot_build():
    assert X.check_parts(_Mod(5, 4)) == {"num_semantic_parts": 5, "num_local_parts": 4}
    for t, l in ((6, 5), (5, 5), (4, 3)):
        with pytest.raises(RuntimeError):
            X.check_parts(_Mod(t, l))


def _pf_fixture(tmp_path, **over):
    import maq_preflight_check as PC
    man = {"flickr": {"result_dir": "/r/e009", "checkpoint_sha256": "a" * 64, "sr_codes_sha256": "b" * 64,
                      "config_pt": str(tmp_path / "config.pt"), "config_pt_sha256": "c" * 64}}
    mp = tmp_path / "man.json"
    json.dump(man, open(mp, "w"))
    rec = {"protocol": "maq-preflight-v1", "pass": True, "result_dir": "/r/e009", "checkpoint_sha256": "a" * 64, "sr_codes_sha256": "b" * 64,
           "num_semantic_parts": 5, "num_local_parts": 4, "config_pt": {"selected": str(tmp_path / "config.pt"), "sha256": "c" * 64},
           "state_digest": "d", "state_digest_after": "d"}
    rec.update(over)
    rp = tmp_path / "pf.json"
    json.dump(rec, open(rp, "w"))
    lp = tmp_path / "pf.log"
    lp.write_text("x\n" + PC.WRAPPER_LAST + "\n")
    return PC, str(lp), str(rp), str(mp)


def test_preflight_check_accepts_the_dedicated_exit_only(tmp_path):
    PC, lp, rp, mp = _pf_fixture(tmp_path)
    assert PC.decide(3, lp, rp, mp, "flickr", 0) == []
    assert PC.decide(0, lp, rp, mp, "flickr", 0) != []                    # rc 0 is not the protocol
    assert PC.decide(1, lp, rp, mp, "flickr", 0) != []
    open(lp, "a").write("Traceback\n")
    assert PC.decide(3, lp, rp, mp, "flickr", 0) != []                    # another last line


@pytest.mark.parametrize("over", [{"pass": False}, {"protocol": "x"}, {"checkpoint_sha256": "e" * 64}, {"num_semantic_parts": 6},
                                  {"state_digest_after": "z"}, {"config_pt": {"selected": "/other", "sha256": "c" * 64}}])
def test_preflight_check_refuses_failing_or_foreign_records(tmp_path, over):
    PC, lp, rp, mp = _pf_fixture(tmp_path, **over)
    assert PC.decide(3, lp, rp, mp, "flickr", 0) != []


def test_preflight_check_refuses_a_stale_or_missing_record(tmp_path):
    import time
    PC, lp, rp, mp = _pf_fixture(tmp_path)
    assert PC.decide(3, lp, rp, mp, "flickr", time.time() + 100) != []
    os.remove(rp)
    assert PC.decide(3, lp, rp, mp, "flickr", 0) != []


FAKE_PY = r"""#!/usr/bin/env bash
REAL=/home/yschoi/.conda/envs/dna_hashing/bin/python
case " $* " in *" -c "*|*maq_output_cap.py*|*maq_preflight_check.py*) exec $REAL "$@";; esac
n=$(ls "$FAKE_LOG" | wc -l); env > "$FAKE_LOG/call_$n.env"; echo "$*" > "$FAKE_LOG/call_$n.args"
out=""; rd=""; cfg=""; csha=""; prev=""
for x in "$@"; do case $prev in --out) out=$x;; --result_dir) rd=$x;; --config_pt) cfg=$x;; --config_sha) csha=$x;; esac; prev=$x; done
if [[ " $* " == *" --preflight "* ]]; then
  $REAL - "$out" "$rd" "$cfg" "$csha" "$FAKE_MAN" "$FAKE_MODE" <<'PYEOF'
import json, sys
out, rd, cfg, csha, man, mode = sys.argv[1:]
m = [v for v in json.load(open(man)).values() if v["result_dir"] == rd][0]
rec = {"protocol": "maq-preflight-v1", "pass": True, "result_dir": rd, "checkpoint_sha256": m["checkpoint_sha256"] if mode != "foreign" else "0" * 64,
       "sr_codes_sha256": m["sr_codes_sha256"], "num_semantic_parts": 5, "num_local_parts": 4, "config_pt": {"selected": cfg, "sha256": csha},
       "state_digest": "d", "state_digest_after": "d"}
json.dump(rec, open(out, "w"))
PYEOF
  echo "[postbio] the wrapper never saw a deployment forward"
  [ "$FAKE_MODE" = "rc0" ] && exit 0
  exit 3
fi
[ -n "$out" ] && : > "$out" && [[ "$out" == *.npz ]] && : > "${out%.npz}.json"
exit 0
"""


def _fake_runner(tmp_path, mode="ok", parent_env=None):
    import subprocess
    root = tmp_path / "fake"
    mdir, td, logd = root / "stageMAQ", root / "td", root / "log"
    (mdir).mkdir(parents=True)
    td.mkdir()
    logd.mkdir()
    for f in ("maq_preflight_check.py", "maq_output_cap.py"):
        shutil.copy(os.path.join(M, f), mdir / f)
    fpy = root / "fakepy"
    fpy.write_text(FAKE_PY)
    os.chmod(fpy, 0o755)
    man = {}
    for ds in ("flickr", "nus", "coco"):
        rd = root / "runs" / ds / "epoch_ckpt" / "e009"
        rd.mkdir(parents=True)
        (rd / "model_state_dict.pth").write_bytes(b"x")
        man[ds] = {"result_dir": str(rd), "sr_codes": str(root / f"{ds}.npz"), "sr_score": str(root / f"{ds}.json"),
                   "config_pt": str(root / "runs" / ds / "config.pt"), "config_pt_sha256": "c" * 64,
                   "checkpoint_sha256": "a" * 64, "sr_codes_sha256": "b" * 64}
    json.dump(man, open(mdir / "maq_manifest.json", "w"))
    (mdir / "PINS_MAQ.txt").write_text(f"{S.sha(str(mdir / 'maq_manifest.json'))}  {mdir / 'maq_manifest.json'}\n")
    txt = open(os.path.join(M, "run_maq.sh")).read()
    lines = txt.splitlines()
    swap = {"M=": f"M={mdir}", "TD=": f"TD={td}", "PY=": f"PY={fpy}"}
    for i, l in enumerate(lines):
        for k, v in swap.items():
            if l.startswith(k):
                lines[i] = v
    assert sum(l.startswith(("M=", "TD=", "PY=")) for l in lines) == 3
    rs = root / "run_maq.sh"
    rs.write_text("\n".join(lines) + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GDNA_", "POSTBIO", "PYTHONPATH"))}
    env.update({"FAKE_LOG": str(logd), "FAKE_MAN": str(mdir / "maq_manifest.json"), "FAKE_MODE": mode})
    env.update(parent_env or {})
    r = subprocess.run(["bash", str(rs)], capture_output=True, text=True, env=env, timeout=600)
    calls = sorted(logd.glob("call_*.env"), key=lambda p: int(p.stem.split("_")[1]))
    envs = [dict(l.split("=", 1) for l in p.read_text().splitlines() if "=" in l) for p in calls]
    args = [p.with_suffix(".args").read_text() for p in calls]
    return r, envs, args


WANT_ENV = {"GDNA_NUM_SEMANTIC_PARTS": "5", "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "PYTHONHASHSEED": "0"}


@pytest.mark.parametrize("parent", [{}, {"GDNA_NUM_SEMANTIC_PARTS": "6", "POSTBIO_DUMP": "/tmp/x", "PYTHONPATH": "/tmp/y"}])
def test_fake_child_runner_passes_the_fixed_environment(tmp_path, parent):
    r, envs, args = _fake_runner(tmp_path, "ok", parent)
    assert r.returncode == 0 and "[maq] ok" in r.stdout, r.stdout + r.stderr
    model = [e for e, a in zip(envs, args) if "postbio_score.py" in a]
    assert len(model) == 6 and sum("--preflight" in a for a in args) == 3
    assert [i for i, a in enumerate(args) if "--preflight" in a] == [0, 1, 2]     # every preflight before any extraction
    for e in model:
        for k, v in WANT_ENV.items():
            assert e.get(k) == v, (k, e.get(k))
        assert "POSTBIO_DUMP" not in e and "PYTHONPATH" not in e


@pytest.mark.parametrize("mode", ["rc0", "foreign"])
def test_fake_child_runner_refuses_a_non_protocol_preflight(tmp_path, mode):
    r, envs, args = _fake_runner(tmp_path, mode)
    assert r.returncode == 9, r.stdout + r.stderr
    assert not any("--preflight" not in a and "postbio_score.py" in a for a in args)     # no extraction started


def test_parts_guard_runs_before_the_model_constructor():
    src = open(os.path.join(M, "maq_extract.py")).read()
    body = src[src.index("def main():"):]
    assert "check_parts(MS)" in body and body.index("check_parts(MS)") < body.index("MS.SigLIP2SemanticOTModel(args)")
