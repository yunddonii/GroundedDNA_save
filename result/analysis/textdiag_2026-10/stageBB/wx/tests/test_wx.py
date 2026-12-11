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
    for k in ("checkpoint", "args", "config", "whiten_npz", "text_part", "text_prefix_l10", "text_prefix_mask", "text_prefix_eos", "opt_rows",
              "train_list"):
        p = tmp_path / f"{k}.bin"; p.write_bytes(k.encode()); files[k] = str(p)
    open(files["train_list"], "w").write("img/a.jpg 1 0\nimg/b.jpg 0 1\n")                 # (v3 W2b) two lines, order matters
    rt = tmp_path / "rt.json"; json.dump({"checkpoint_sha256": sha(files["checkpoint"]), "checkpoint_epoch_zero_based": epoch}, open(rt, "w"))
    files["runtime"] = str(rt)
    e = {"name": "E", "epoch": 9, "out": str(tmp_path / "out.json"), **files}
    for k in list(files):
        e[f"{k}_sha256"] = sha(files[k])
    vp = tmp_path / "visual_prefix_l10_aug0.f16.npy"; vp.write_bytes(b"visual")
    e["read_set"] = {str(vp): sha(vp), files["text_part"]: sha(files["text_part"]), files["train_list"]: sha(files["train_list"])}
    return e


def test_static_ok(tmp_path):
    assert X.static_check({"entries": [mk_entry(tmp_path)]})["E"] == []


@pytest.mark.parametrize("case", ["ckpt", "runtime_sha", "epoch", "out", "array", "config_changed", "config_missing", "visual_read_set", "no_read_set",
                                  "train_list_changed", "train_list_reordered", "train_list_field_missing", "train_list_not_in_read_set"])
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
    if case == "train_list_changed":
        open(e["train_list"], "a").write("img/c.jpg 1 1\n")
    if case == "train_list_reordered":
        open(e["train_list"], "w").write("img/b.jpg 0 1\nimg/a.jpg 1 0\n")              # same membership, other order
    if case == "train_list_field_missing":
        del e["train_list"]
    if case == "train_list_not_in_read_set":
        del e["read_set"][e["train_list"]]
    X._SHA_MEMO.clear()
    want = {"ckpt": "checkpoint missing or bytes differ", "runtime_sha": "runtime sidecar sha differs", "epoch": "runtime epoch differs",
            "out": "output exists", "array": "text_prefix_l10 missing or bytes differ", "config_changed": "config missing or bytes differ",
            "config_missing": "config missing or bytes differ", "visual_read_set": "read-set file missing or changed", "no_read_set": "no read set",
            "train_list_changed": "train_list missing or bytes differ", "train_list_reordered": "train_list missing or bytes differ",
            "train_list_field_missing": "train_list missing or bytes differ",
            "train_list_not_in_read_set": "the train list is not in the read set"}[case]          # (v3) each case by its own message
    probs = X.static_check({"entries": [e]})["E"]
    assert any(want in x for x in probs), (case, probs)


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



# ---------------- v3 (supervision fa18c088 W2a / W2b / W3) ----------------
import importlib.util  # noqa: E402
import types  # noqa: E402

WT = "/home/yschoi/gdna_textdiag"


def real_parser():
    """the loader's own args.txt parser + sign repair (scripts/regen_viz_routing._parse_args_txt -> dna_utils/args_txt_sign.py)."""
    spec = importlib.util.spec_from_file_location("rvr_for_test", os.path.join(WT, "scripts", "regen_viz_routing.py"))
    m = importlib.util.module_from_spec(spec)
    sys.path.insert(0, WT)
    spec.loader.exec_module(m)
    return m._parse_args_txt


CFG = {"lr": 0.001, "codebook_freeze_after_epoch": -1, "use_gumbel_softmax": False, "clip_text_suffix": True, "text_whiten_npz": "/c/w.npz",
       "tag": ["td1_x"], "eps": 1e-05, "none_key": None, "empty": "", "device": "cuda:0"}


def write_run(tmp_path, cfg=None, args_cfg=None, extra=()):
    """a run dir: config.pt = cfg (+ extra keys), args.txt = Config.print_info of args_cfg (default cfg)."""
    import torch
    d = tmp_path / "run"; d.mkdir(exist_ok=True)
    cfg = dict(CFG if cfg is None else cfg)
    with open(d / "args.txt", "w") as f:
        for k, v in (args_cfg if args_cfg is not None else cfg).items():
            f.write(f"{k:-<30s}{str(v):->70s}\n")
    for k in extra:
        cfg[k] = 0.5
    torch.save(cfg, d / "config.pt")
    e = {"name": "E", "run_dir": str(d), "args": str(d / "args.txt"), "config": str(d / "config.pt"), "config_sha256": sha(d / "config.pt")}
    return e


def loaded(e):
    ns = real_parser()(e["args"])
    ns.device = "cpu"                                                     # what WD.load_args does
    return ns


def test_config_link_pass_restores_the_sign(tmp_path):
    e = write_run(tmp_path, extra=("_best_mid_mAP", "_val_protocol"))
    ns = loaded(e)
    assert ns.codebook_freeze_after_epoch == -1                            # restored from config.pt by the real parser
    p, summ = X.config_link(e, ns)
    assert p == [] and summ["negative_values_restored"] == {"codebook_freeze_after_epoch": -1}
    assert summ["training_end_keys"] == ["_best_mid_mAP", "_val_protocol"] and summ["config_sha256"] == e["config_sha256"]


def test_config_unreadable_is_refused_not_swallowed(tmp_path):
    e = write_run(tmp_path)
    open(e["config"], "wb").write(b"not a pickle")
    e["config_sha256"] = sha(e["config"]); X._SHA_MEMO.clear()
    sign = importlib.util.spec_from_file_location("ats_for_test", os.path.join(WT, "dna_utils", "args_txt_sign.py"))
    S = importlib.util.module_from_spec(sign); sign.loader.exec_module(S)
    assert S.negative_values(e["args"]) is None                           # the v2 path: the failure is swallowed ...
    ns = real_parser()(e["args"]); ns.device = "cpu"
    assert ns.codebook_freeze_after_epoch == 1                            # ... and the sign is silently lost
    p, summ = X.config_link(e, ns)
    assert summ is None and len(p) == 1 and p[0].startswith("config.pt unreadable: ")


@pytest.mark.parametrize("obj", [[1, 2], {}, {1: "x"}, "text"])
def test_config_not_a_dict_is_refused(tmp_path, obj):
    import torch
    e = write_run(tmp_path)
    torch.save(obj, e["config"]); e["config_sha256"] = sha(e["config"]); X._SHA_MEMO.clear()
    p, _ = X.config_link(e, loaded(e))
    assert p and "not a non-empty dict with str keys" in p[0]


def test_config_missing_or_changed_is_refused(tmp_path):
    e = write_run(tmp_path)
    open(e["config"], "ab").write(b"x"); X._SHA_MEMO.clear()
    assert X.config_link(e, loaded(e))[0] == ["config.pt missing or its bytes differ from the manifest"]
    os.remove(e["config"]); X._SHA_MEMO.clear()
    assert X.config_link(e, types.SimpleNamespace())[0] == ["config.pt missing or its bytes differ from the manifest"]


def test_config_extra_key_beyond_training_end_keys(tmp_path):
    e = write_run(tmp_path, extra=("surprise",))
    assert any("beyond the training-end keys" in x for x in X.config_link(e, loaded(e))[0])


def test_config_lacking_an_args_key(tmp_path):
    e = write_run(tmp_path, cfg={k: v for k, v in CFG.items() if k != "lr"}, args_cfg=CFG)
    assert any("args.txt keys missing in config.pt" in x for x in X.config_link(e, loaded(e))[0])


def test_args_value_not_the_printed_config_value(tmp_path):
    e = write_run(tmp_path, args_cfg={**CFG, "lr": 0.002})
    assert any("args.txt values are not the printed config values" in x for x in X.config_link(e, loaded(e))[0])


def test_loader_value_differs_from_config(tmp_path):
    e = write_run(tmp_path)
    ns = loaded(e); ns.codebook_freeze_after_epoch = 1                   # a lost sign (what a swallowed config failure produces)
    assert any("loader (sign-restored) args differ from config.pt" in x for x in X.config_link(e, ns)[0])


@pytest.mark.parametrize("k,v", [("use_gumbel_softmax", 0), ("none_key", "None"), ("eps", 1e-4), ("tag", ["other"]), ("device", "cuda:0")])
def test_loader_value_mismatch_kinds(tmp_path, k, v):
    e = write_run(tmp_path)
    ns = loaded(e); setattr(ns, k, v)
    assert any("loader (sign-restored) args differ from config.pt" in x for x in X.config_link(e, ns)[0]), (k, v)


def test_loader_keys_differ(tmp_path):
    e = write_run(tmp_path)
    ns = loaded(e); ns.extra_attr = 1
    assert any("loader keys differ from args.txt keys" in x for x in X.config_link(e, ns)[0])


def test_config_preflight_checks_every_entry_and_reports_loader_failure(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"; a.mkdir(); b.mkdir()
    ea = write_run(a); ea["name"] = "A"
    eb = write_run(b); eb["name"] = "B"
    open(eb["config"], "wb").write(b"junk"); eb["config_sha256"] = sha(eb["config"]); X._SHA_MEMO.clear()
    bad = X.config_preflight({"entries": [ea, eb]}, load_args=lambda d: loaded({"args": os.path.join(d, "args.txt")}))
    assert bad["A"] == [] and bad["B"] and bad["B"][0].startswith("config.pt unreadable")

    def boom(d):
        raise AssertionError("outside this tool's scope")
    bad2 = X.config_preflight({"entries": [ea]}, load_args=boom)
    assert bad2["A"] == ["loader failed: AssertionError: outside this tool's scope"]


def test_train_list_check(tmp_path):
    tl = tmp_path / "Flickr25k" / "setting1"; tl.mkdir(parents=True); f = tl / "train.txt"; f.write_text("a 1\nb 0\n")
    args = types.SimpleNamespace(dataset_dir=str(tmp_path), dataset="Flickr25k", setting="setting1")
    e = {"train_list": str(f), "train_list_sha256": sha(f)}
    assert X.train_list_check(args, e) is None
    assert X.train_list_check(types.SimpleNamespace(dataset_dir=str(tmp_path), dataset="NUSWIDE", setting="setting1"), e)
    f.write_text("b 0\na 1\n"); X._SHA_MEMO.clear()
    assert X.train_list_check(args, e)


def test_selected_rows_digest_binds_order():
    fc = np.arange(100, 120)
    d1 = X.selected_rows_digest([3, 1, 2], fc)
    assert d1["n"] == 3 and d1 == X.selected_rows_digest(np.array([3, 1, 2]), fc)
    d2 = X.selected_rows_digest([1, 2, 3], fc)
    assert d2["dataset_rows_sha256"] != d1["dataset_rows_sha256"] and d2["cache_rows_sha256"] != d1["cache_rows_sha256"]
    assert X.selected_rows_digest([3, 1, 2], fc[::-1])["cache_rows_sha256"] != d1["cache_rows_sha256"]


class NB(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(2))
        self.register_buffer("kept", torch.zeros(2))
        self.register_buffer("mu", torch.zeros(3), persistent=False)        # like text_whiten_mu / text_whiten_W


def _v2_state_digest():
    spec = importlib.util.spec_from_file_location("wx_diag_v2_for_test", os.path.join(HERE, "v2_preserved", "wx_diag_v2.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m.state_digest


def test_state_digest_covers_nonpersistent_buffers():
    m = NB()
    d0, v2 = X.state_digest(m), _v2_state_digest()
    old0 = v2(m)
    assert "buffer:mu" in d0 and "param:w" in d0 and "buffer:kept" in d0
    with torch.no_grad():
        m.mu += 1
    assert X.state_digest(m) != d0
    assert v2(m) == old0                                                   # the v2 (state_dict) digest misses it


def test_state_digest_covers_parameters_and_dtype():
    m = NB(); d0 = X.state_digest(m)
    with torch.no_grad():
        m.w[0] = 2.0
    assert X.state_digest(m) != d0
    m2 = NB(); m2.kept = torch.zeros(2, dtype=torch.int32)                 # same zero bytes, other dtype
    assert X.state_digest(m2)["buffer:kept"] != X.state_digest(NB())["buffer:kept"]


def test_real_manifest_v3_train_lists():
    man = json.load(open(os.path.join(HERE, "wx_manifest.json")))
    for e in man["entries"]:
        args = X.raw_args(e["args"])
        assert e["train_list"] == os.path.join(args["dataset_dir"], args["dataset"], args["setting"], "train.txt")
        assert e["read_set"][e["train_list"]] == e["train_list_sha256"] and e["train_list"].endswith("/setting1/train.txt")



def main_fixture(tmp_path, monkeypatch, bad_config=False):
    """a one-entry manifest whose config / args are a real torch config + print_info args.txt; the loader is the real parser."""
    e = mk_entry(tmp_path)
    r = write_run(tmp_path)
    if bad_config:
        open(r["config"], "wb").write(b"junk")
    for k in ("config", "args"):
        e[k] = r[k]; e[f"{k}_sha256"] = sha(r[k])
    e["run_dir"] = r["run_dir"]
    m = tmp_path / "man.json"; json.dump({"entries": [e]}, open(m, "w"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ""); monkeypatch.setenv("GDNA_NUM_SEMANTIC_PARTS", "5")
    monkeypatch.setattr(X, "load_wd", lambda: types.SimpleNamespace(load_args=lambda d: loaded({"args": os.path.join(d, "args.txt")})))
    calls = []
    monkeypatch.setattr(X, "run_entry", lambda en, out: calls.append(en["name"]) or {"entry": en["name"], "rows": 0})
    X._SHA_MEMO.clear()
    return str(m), sha(m), calls


def test_main_static_refuses_an_unreadable_config(tmp_path, monkeypatch):
    m, ms, _ = main_fixture(tmp_path, monkeypatch, bad_config=True)
    assert X.main(["static", "--manifest", m, "--manifest_sha", ms]) == 1


def test_main_static_passes_a_good_config(tmp_path, monkeypatch):
    m, ms, _ = main_fixture(tmp_path, monkeypatch)
    assert X.main(["static", "--manifest", m, "--manifest_sha", ms]) == 0


def test_main_real_refuses_before_the_entry_runs(tmp_path, monkeypatch):
    m, ms, calls = main_fixture(tmp_path, monkeypatch, bad_config=True)
    assert X.main(["real", "--manifest", m, "--manifest_sha", ms, "--entry", "E"]) == 1 and calls == []


def test_main_real_runs_a_good_entry(tmp_path, monkeypatch):
    m, ms, calls = main_fixture(tmp_path, monkeypatch)
    assert X.main(["real", "--manifest", m, "--manifest_sha", ms, "--entry", "E"]) == 0 and calls == ["E"]
