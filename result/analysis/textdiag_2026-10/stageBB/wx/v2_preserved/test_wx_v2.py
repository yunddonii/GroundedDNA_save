"""WX tests on synthetic data only (tmp_path): measurement functions, CTRL gate, static identity."""
import hashlib
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import wx_diag as X  # noqa: E402


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def test_selftest_passes():
    assert X.selftest() == 0


def test_shift_live_minus_cache_and_lowvar_share():
    rng = np.random.default_rng(1)
    D = 6
    S = np.array([5, 4, 3, 0.3, 0.2, 0.1]); U = np.eye(D)
    xc = rng.normal(size=(300, D)) * np.sqrt(S)
    mu = xc.mean(0); W = np.diag((S + 1e-5) ** -0.25)
    d = np.zeros(D); d[-1] = 0.2                                          # shift along the lowest-variance axis
    st = X.shift_stats(xc + d, xc, mu, W, S, U)
    assert st["lowvar_share_of_mean_shift"] == 1.0
    assert st["whitened"]["live_minus_cache_mean"] > 1.5 * st["raw"]["live_minus_cache_mean"]      # W amplifies a low-variance shift (~2.3x here)
    assert st["fit_check_max_abs_mean_minus_mu"] < 1e-12


def test_row_stats_counts_zero_vectors():
    xl = np.ones((5, 3)); xc = np.ones((5, 3)); xc[2] = 0
    r = X.row_stats(xl, xc)
    assert r["zero_norm_cache"] == 1 and r["zero_norm_live"] == 0 and abs(r["cos_live_cache_median"] - 1) < 1e-12


def test_pairwise_and_per_slot():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(50, 4, 8))
    assert abs(X.pairwise_slot_cos(np.repeat(A[:, :1], 4, axis=1)) - 1) < 1e-12
    assert X.pairwise_slot_cos(A) < 0.5
    pc = X.per_slot_cos(-A, A)
    assert all(abs(c + 1) < 1e-12 for c in pc)


def test_vjp_rules():
    rng = np.random.default_rng(3)
    D = 5
    S = np.linspace(2, 0.01, D); U = np.eye(D); W = np.diag((S + 1e-5) ** -0.25)
    gy = rng.normal(size=(10, D))
    err, g = X.vjp_check_and_gain(gy @ W.T, gy, W, S, U)
    assert err < X.VJP_TOL and abs(g["gain"] - np.linalg.norm(gy @ W.T) / np.linalg.norm(gy)) < 1e-12
    err2, _ = X.vjp_check_and_gain(gy @ W.T + 1e-2, gy, W, S, U)
    assert err2 > X.VJP_TOL
    _, gz = X.vjp_check_and_gain(np.zeros((3, D)), np.zeros((3, D)), W, S, U)
    assert gz["gain"] is None and "zero" in gz["reason"]


def ctrl_res(cos=0.9999, shift=0.001, zero=0, anchor=0.9999, calls=None):
    slot = {"rows": {"cos_live_cache_p01": cos, "zero_norm_live": zero, "zero_norm_cache": 0}, "shift": {"raw": {"live_minus_cache_mean": shift}}}
    return {"slots": {m: json.loads(json.dumps(slot)) for m in ("1", "2", "3", "4")},
            "anchors": {"per_slot_cos_live_vs_cache_median": [anchor] * 4},
            "part_b": {"live_whitening_calls_per_batch": calls if calls is not None else [1] * X.N_BATCH}}


def test_ctrl_gate_pass():
    assert all(X.ctrl_gate(ctrl_res()).values())


@pytest.mark.parametrize("kw", [dict(cos=0.99), dict(shift=0.05), dict(shift=None), dict(zero=1), dict(anchor=0.99), dict(anchor=None),
                                dict(calls=[1] * (X.N_BATCH - 1) + [0])])
def test_ctrl_gate_fail(kw):
    assert not all(X.ctrl_gate(ctrl_res(**kw)).values()), kw


def mk_entry(tmp_path, epoch=9):
    files = {}
    for k in ("checkpoint", "args", "config", "whiten_npz", "text_part", "text_prefix_l10", "text_prefix_mask", "text_prefix_eos", "opt_rows"):
        p = tmp_path / f"{k}.bin"; p.write_bytes(k.encode()); files[k] = str(p)
    rt = tmp_path / "rt.json"; json.dump({"checkpoint_sha256": sha(files["checkpoint"]), "checkpoint_epoch_zero_based": epoch}, open(rt, "w"))
    files["runtime"] = str(rt)
    e = {"name": "E", "epoch": 9, "out": str(tmp_path / "out.json"), **files}
    for k in list(files):
        e[f"{k}_sha256"] = sha(files[k])
    vp = tmp_path / "visual_prefix_l10_aug0.f16.npy"; vp.write_bytes(b"visual")
    e["read_set"] = {str(vp): sha(vp), files["text_part"]: sha(files["text_part"])}
    return e


def test_static_ok(tmp_path):
    assert X.static_check({"entries": [mk_entry(tmp_path)]})["E"] == []


@pytest.mark.parametrize("case", ["ckpt", "runtime_sha", "epoch", "out", "array", "config_changed", "config_missing", "visual_read_set", "no_read_set"])
def test_static_fail(tmp_path, case):
    e = mk_entry(tmp_path, epoch=8 if case == "epoch" else 9)
    if case == "epoch":
        e["runtime_sha256"] = sha(e["runtime"])
    if case == "ckpt":
        open(e["checkpoint"], "ab").write(b"x")
    if case == "runtime_sha":
        json.dump({"checkpoint_sha256": "0" * 64, "checkpoint_epoch_zero_based": 9}, open(e["runtime"], "w")); e["runtime_sha256"] = sha(e["runtime"])
    if case == "out":
        open(e["out"], "w").write("{}")
    if case == "array":
        open(e["text_prefix_l10"], "ab").write(b"x")
    if case == "config_changed":
        open(e["config"], "ab").write(b"x")
    if case == "config_missing":
        os.remove(e["config"])
    if case == "visual_read_set":
        p = [k for k in e["read_set"] if "visual_prefix" in k][0]; open(p, "ab").write(b"x")
    if case == "no_read_set":
        e["read_set"] = {}
    X._SHA_MEMO.clear()
    assert X.static_check({"entries": [e]})["E"], case


def test_shift_terms_are_distinct_when_mu_is_not_the_cache_mean():
    rng = np.random.default_rng(4)
    D = 4
    S = np.ones(D); U = np.eye(D); W = np.eye(D)
    xc = rng.normal(size=(200, D))
    mu = xc.mean(0) + np.array([1.0, 0, 0, 0])                                # fit population differs from these rows
    st = X.shift_stats(xc.copy(), xc, mu, W, S, U)
    assert st["raw"]["live_minus_cache_mean"] == 0.0                         # live = cache
    assert st["raw"]["live_mean_minus_mu"] > 0.4 and st["raw"]["cache_mean_minus_mu"] > 0.4
    assert st["fit_check_max_abs_mean_minus_mu"] > 0.9


# ---------------- v2: capture on a frozen and on a trainable suffix (supervision 78e8d221 X1) ----------------
import torch  # noqa: E402


class FakeModel(torch.nn.Module):
    """the forward's real call order: live features (view 1) -> _whiten_slots(raw, 0) -> downstream; the CACHE transform
    _whiten_slots(cache, 0).detach(); view 2 passes a detached override."""
    def __init__(self, trainable):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4)
        for p in self.lin.parameters():
            p.requires_grad_(trainable)
        self.register_buffer("mu", torch.randn(5, 4))
        self.register_buffer("Wm", torch.stack([torch.diag(torch.tensor([1.0, 2.0, 3.0, 4.0])) * (m + 1) for m in range(5)]))

    def _clip_text_live_features(self, raw, prefix, mask, eos, override):
        if override is not None:
            return override
        return torch.cat([torch.zeros_like(raw[:, :1]), self.lin(prefix)], dim=1)

    def _whiten_slots(self, x, slot_offset=0):
        M = x.shape[1]
        return torch.einsum("bmd,mde->bme", x - self.mu[slot_offset:slot_offset + M], self.Wm[slot_offset:slot_offset + M])

    def forward(self, raw, prefix, cache, override=None):
        r = self._clip_text_live_features(raw, prefix, None, None, override)
        y = self._whiten_slots(r, 0)
        _ = self._whiten_slots(cache, 0).detach()
        return {"loss": (torch.tanh(y) ** 2).sum(), "text_part_live": r}


def run_fake(trainable, capture=X.install_capture):
    torch.manual_seed(0)
    m = FakeModel(trainable)
    raw, prefix, cache = torch.zeros(3, 5, 4), torch.randn(3, 4, 4), torch.randn(3, 5, 4)
    st = capture(m)
    out = m(raw, prefix, cache)
    _ = m(raw, prefix, cache, override=out["text_part_live"].detach())
    return m, st, out


@pytest.mark.parametrize("trainable", [False, True])
def test_capture_frozen_and_trainable(trainable):
    m, st, out = run_fake(trainable)
    assert X.check_capture(st) is None
    x, y, _ = st["cap"][0]
    gx, gy = torch.autograd.grad(out["loss"], [x, y])
    for k in range(1, 5):
        err, g = X.vjp_check_and_gain(gx[:, k].double().numpy(), gy[:, k].double().numpy(), m.Wm[k].double().numpy(), np.ones(4), np.eye(4))
        assert err < X.VJP_TOL and g["gain"] > 0


def test_capture_values_unchanged():
    torch.manual_seed(0)
    m = FakeModel(True)
    raw, prefix, cache = torch.zeros(3, 5, 4), torch.randn(3, 4, 4), torch.randn(3, 5, 4)
    ref = m(raw, prefix, cache)["loss"].detach()
    X.install_capture(m)
    assert torch.equal(m(raw, prefix, cache)["loss"].detach(), ref)


def v1_capture(m):
    """the v1 rule (capture iff x.requires_grad) -- must FAIL on a frozen suffix"""
    st = {"leaf": None, "cap": [], "live_calls": 1, "whiten_calls": 0}
    orig = m._whiten_slots

    def wh(x, slot_offset=0):
        y = orig(x, slot_offset)
        if x.requires_grad:
            st["cap"].append((x, y, slot_offset))
        return y
    m._whiten_slots = wh
    return st


def test_negative_v1_rule_fails_on_frozen():
    _, st, _ = run_fake(False, capture=v1_capture)
    assert X.check_capture(st) is not None


def wrong_capture(m):
    """captures every offset-0 whitening call (also the cache transform) -- must be rejected"""
    st = X.install_capture(m)
    orig = m._whiten_slots

    def wh(x, slot_offset=0):
        y = orig(x, slot_offset)
        if slot_offset == 0 and x is not st["leaf"]:
            st["cap"].append((x, y, slot_offset))
        return y
    m._whiten_slots = wh
    return st


def test_negative_wrong_capture_rejected():
    _, st, _ = run_fake(True, capture=wrong_capture)
    assert X.check_capture(st) is not None


def test_state_digest_detects_a_change():
    m = FakeModel(True)
    d0 = X.state_digest(m)
    assert X.state_digest(m) == d0
    with torch.no_grad():
        m.mu[0, 0] += 1
    assert X.state_digest(m) != d0


class TS:
    def __init__(self, fc):
        self._feat_cache_rows = np.asarray(fc)


def test_rows_check():
    fc = np.array([10, 11, 12, 13, 14, 15])                 # dataset index -> cache row
    ok = X.rows_check((TS(fc), np.array([0, 2, 4])), np.array([14, 10, 12]), 3)
    assert ok["same_population"]
    assert not X.rows_check((TS(fc), np.array([0, 2, 5])), np.array([14, 10, 12]), 3)["same_population"]
    assert not X.rows_check((TS(fc), np.array([0, 2, 4])), np.array([14, 10, 12]), 4)["same_population"]


def _st(live_calls=1, cap=None):
    x = torch.zeros(2, 5, 4, requires_grad=True)
    return {"live_calls": live_calls, "whiten_calls": 2, "leaf": x, "cap": cap if cap is not None else [(x, x * 2, 0)]}


@pytest.mark.parametrize("st", [_st(live_calls=2), _st(live_calls=0), _st(cap=[]),
                                _st(cap=[(torch.zeros(2, 5, 4), torch.zeros(2, 5, 4), 1)]),
                                _st(cap=[(torch.zeros(2, 4, 4), torch.zeros(2, 4, 4), 0)]),
                                _st(cap=[(torch.zeros(2, 5, 4), torch.zeros(2, 5, 3), 0)])])
def test_check_capture_rejects(st):
    assert X.check_capture(st) is not None


def test_check_capture_accepts():
    assert X.check_capture(_st()) is None
