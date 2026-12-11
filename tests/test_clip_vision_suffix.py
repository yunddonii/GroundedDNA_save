"""(2026-11-25, stage BB; docs/research_supervision_20261031/plan_backbone_adaptation_20261125.md v2 sections 3 and 5)
--clip_vision_suffix / --train_clip_vision_blocks / --clip_suffix_lr and the clip_prefix_l10 cache.

CPU-only. Real parser, real model (fake CLIP shell whose vision encoder holds 12 REAL transformers CLIPEncoderLayer blocks of
a tiny width), real loader class on a tiny synthetic cache, real _slim_state_dict. No dataset, no GPU.

Pinned:
  (1) parser defaults / closed choices.
  (2) default off: no clip_vision_suffix module or state-dict key; forward on packed tokens is bit-identical to a model built
      from args without the new attributes.
  (3) FZ (frozen copy): the forward on a layer-10 prefix equals a suffix-free model fed the packed tokens computed by an
      independent reference implementation from the ORIGINAL backbone blocks; no suffix parameter requires grad.
  (4) VB2 (trained copy): the declared trainable names are exactly the copy's parameters; a backward reaches them and no
      backbone.* parameter; the copy has its own storage (not shared with backbone.*); the cached global is passed through.
  (5) refusals: prefix shape to a suffix model, 197-token input to a suffix-free model, constructor conflicts.
  (6) checkpoints: _slim_state_dict keeps every clip_vision_suffix.* tensor; a strict=False load restores them; a missing
      key or a suffix checkpoint loaded into a suffix-free model fails; after an update, save -> load -> eval forward
      reproduces the final DNA code.
  (7) loader: meta visual_input clip_prefix_l10 serves visual_prefix_l10* under the usual batch keys; mixed or undeclared
      prefix files and a wrong prefix shape are refused.
Run with GDNA_NUM_SEMANTIC_PARTS=5.
"""
from __future__ import annotations

import json
import os
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn
from transformers import CLIPVisionConfig
from transformers.models.clip.modeling_clip import CLIPEncoderLayer

import model_siglip2 as model_module
from config import Config
from model_siglip2 import SigLIP2SemanticOTModel
from train_siglip2 import _slim_state_dict

from tests.test_train_routing_mode import _B, _D_PROJ, _H_VIS, _assert_same_tree, _model_args  # noqa: E402

T = 197


class _FakeClipBlocks(nn.Module):
    """Fake CLIP shell with a 12-block vision encoder of real CLIPEncoderLayer modules (width _H_VIS)."""

    def __init__(self, seed: int = 3) -> None:
        super().__init__()
        torch.manual_seed(seed)
        cfg = CLIPVisionConfig(hidden_size=_H_VIS, intermediate_size=2 * _H_VIS, num_attention_heads=2, num_hidden_layers=12)
        cfg._attn_implementation = "eager"
        self.vision_hidden_dim = _H_VIS; self.text_hidden_dim = _D_PROJ; self.projection_dim = _D_PROJ
        core = nn.Module()
        core.visual_projection = nn.Linear(_H_VIS, _D_PROJ, bias=False)
        core.logit_scale = nn.Parameter(torch.tensor(0.0))
        vm = nn.Module(); vm.encoder = nn.Module(); vm.encoder.layers = nn.ModuleList([CLIPEncoderLayer(cfg) for _ in range(12)])
        vm.post_layernorm = nn.LayerNorm(_H_VIS)
        core.vision_model = vm
        core.text_model = nn.Identity()
        self.model = core

    @property
    def vision_model(self) -> nn.Module:
        return self.model.vision_model

    @property
    def text_model(self) -> nn.Module:
        return self.model.text_model


_REV = "57c216476eefef5ab752ec549e440a49ae4ae5f3"
_FAKE = {}


def _fake_identity_cache(clip_seed: int = 3, tamper: bool = False, ln_eps: float = 1e-5) -> str:
    """A finished clip_prefix_l10 cache meta + a synthetic HF snapshot whose pytorch_model.bin holds the fake CLIP's blocks 10-11
    (built once per variant). tamper=True stores DIFFERENT block weights (the identity must then disagree with the backbone)."""
    key = (clip_seed, tamper, ln_eps)
    if key in _FAKE:
        return _FAKE[key]
    import hashlib, tempfile
    root = tempfile.mkdtemp(prefix="clip_suffix_identity_")
    repo = os.path.join(root, "models--openai--clip-vit-base-patch16"); blobs = os.path.join(repo, "blobs"); snap = os.path.join(repo, "snapshots", _REV)
    os.makedirs(blobs); os.makedirs(snap)
    fake = _FakeClipBlocks(clip_seed + (1 if tamper else 0))
    sd = {f"vision_model.encoder.layers.{b}.{k}": v.clone() for b in (10, 11) for k, v in fake.model.vision_model.encoder.layers[b].state_dict().items()}

    def blob(name, write):
        tmp = os.path.join(blobs, "tmp_" + name); write(tmp)
        h = hashlib.sha256(open(tmp, "rb").read()).hexdigest(); dst = os.path.join(blobs, h[:40]); os.replace(tmp, dst)
        os.symlink(dst, os.path.join(snap, name)); return dst, h
    w, wh = blob("pytorch_model.bin", lambda p: torch.save(sd, p))
    from transformers import CLIPConfig
    cfgjson = CLIPConfig(vision_config=dict(hidden_size=_H_VIS, intermediate_size=2 * _H_VIS, num_attention_heads=2, num_hidden_layers=12,
                                            layer_norm_eps=ln_eps),
                         text_config=dict(hidden_size=8, intermediate_size=16, num_attention_heads=2, num_hidden_layers=1)).to_json_string()
    c, ch = blob("config.json", lambda p: open(p, "w").write(cfgjson))
    tok = {}
    for n in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"):
        t, th = blob(n, lambda p, n=n: open(p, "w").write(n)); tok[t] = th
    cache = os.path.join(root, "prefix_cache"); os.makedirs(cache)
    json.dump({"visual_input": "clip_prefix_l10", "positive_controls_pass": True,
               "hf_provenance": {"checkpoint": "openai/clip-vit-base-patch16", "model_revision": _REV, "model_weight_file": w,
                                 "model_weight_sha256": wh, "tokenizer_files_sha256": tok},
               "positive_controls": {"model_identity": {"snapshot_dir": snap, "revision": _REV, "weight_sha256": wh,
                                                        "config_sha256_recorded_not_in_donor": ch}}},
              open(os.path.join(cache, "meta.json"), "w"))
    _FAKE[key] = cache
    return cache


def _margs(**kw):
    base = dict(routing_key_source="packed_residual", adapter_dropout=0.0)
    if kw.get("clip_vision_suffix") and "siglip2_feature_cache_dir" not in kw:
        base["siglip2_feature_cache_dir"] = _fake_identity_cache()
    base.update(kw)
    return _model_args(**base)


def _build(args, seed: int = 0, clip_seed: int = 3) -> SigLIP2SemanticOTModel:
    torch.manual_seed(seed)
    with mock.patch.object(model_module, "build_clip_backbone", return_value=_FakeClipBlocks(clip_seed)):
        return SigLIP2SemanticOTModel(args).train()


def _ref_packed(backbone, h10: torch.Tensor) -> torch.Tensor:
    """Independent reference: the ORIGINAL backbone blocks 10-11 and the ClearCLIP dense tokens."""
    L = backbone.model.vision_model.encoder.layers
    with torch.no_grad():
        h11 = L[10](h10, None); h_last = L[11](h11, None)
        a = L[11].self_attn; x = L[11].layer_norm1(h11); B, Tn, C = x.shape; nh = a.num_heads; d = C // nh
        q = a.q_proj(x).view(B, Tn, nh, d).transpose(1, 2); v = a.v_proj(x).view(B, Tn, nh, d).transpose(1, 2)
        A = torch.softmax(q @ q.transpose(-1, -2) * a.scale, dim=-1)
        dense = a.out_proj((A @ v).transpose(1, 2).reshape(B, Tn, C))
    return torch.cat([h_last[:, 1:], dense[:, 1:]], dim=-1)


def _prefix_inputs(seed: int = 11) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"cached_visual_tokens_raw": torch.randn(_B, T, _H_VIS, generator=g),
            "cached_visual_global": torch.randn(_B, _D_PROJ, generator=g),
            "cached_text_part_raw": torch.randn(_B, model_module.NUM_SEMANTIC_PARTS, _D_PROJ, generator=g)}


def _fwd(model, inputs, *, with_text=True, seed=7, train=True):
    model.train(train)
    torch.manual_seed(seed)
    out = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                cached_visual_tokens_raw=inputs["cached_visual_tokens_raw"], cached_visual_global=inputs["cached_visual_global"],
                cached_text_part_raw=inputs["cached_text_part_raw"] if with_text else None,
                cached_has_text=torch.full((_B,), bool(with_text), dtype=torch.bool))
    model.train(True)
    return out


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


# ---------------------------------------------------------------- (1) parser

def test_parser_defaults_and_choices():
    a = _args()
    assert a.clip_vision_suffix is False and a.train_clip_vision_blocks == "" and a.clip_suffix_lr == 1e-5
    assert _args("--clip_vision_suffix", "--train_clip_vision_blocks", "10,11").train_clip_vision_blocks == "10,11"
    with pytest.raises(SystemExit):
        _args("--train_clip_vision_blocks", "11")


# ---------------------------------------------------------- (2) default off

def test_default_off_identity():
    m_new = _build(_margs(clip_vision_suffix=False, train_clip_vision_blocks=""))
    m_old = _build(_margs())                         # args without the new attributes at all
    assert m_new.clip_vision_suffix is None and m_new.clip_vision_suffix_trainable_names == []
    assert not any(k.startswith("clip_vision_suffix.") for k in m_new.state_dict())
    assert list(m_new.state_dict()) == list(m_old.state_dict())
    for k, v in m_old.state_dict().items():
        assert torch.equal(v, m_new.state_dict()[k]), k
    g = torch.Generator().manual_seed(5)
    inp = {"cached_visual_tokens_raw": torch.randn(_B, 3, 2 * _H_VIS, generator=g), "cached_visual_global": torch.randn(_B, _D_PROJ, generator=g),
           "cached_text_part_raw": torch.randn(_B, model_module.NUM_SEMANTIC_PARTS, _D_PROJ, generator=g)}
    for wt in (True, False):
        assert _assert_same_tree(_fwd(m_new, inp, with_text=wt), _fwd(m_old, inp, with_text=wt)) > 10


# ------------------------------------------------------------------ (3) FZ

@pytest.mark.parametrize("with_text,train", [(True, True), (False, True), (False, False)])
def test_frozen_suffix_equals_reference_packed_tokens(with_text, train):
    fz = _build(_margs(clip_vision_suffix=True, train_clip_vision_blocks=""))
    base = _build(_margs())
    assert fz.clip_vision_suffix_trainable_names == []
    assert not any(p.requires_grad for p in fz.clip_vision_suffix.parameters())
    for k, v in base.state_dict().items():                       # same RNG path: the copy uses no RNG
        assert torch.equal(v, fz.state_dict()[k]), k
    inp = _prefix_inputs()
    packed = dict(inp, cached_visual_tokens_raw=_ref_packed(base.backbone, inp["cached_visual_tokens_raw"]))
    a = _fwd(fz, inp, with_text=with_text, train=train); b = _fwd(base, packed, with_text=with_text, train=train)
    assert _assert_same_tree(a, b) > 10


def test_suffix_packed_tokens_equal_reference_both_halves():
    # The packed_residual recipe never reads the dense half, so forward-level equality cannot see it; compare the
    # suffix output itself (residual AND dense halves) with the independent reference.
    fz = _build(_margs(clip_vision_suffix=True))
    base = _build(_margs())
    h10 = _prefix_inputs()["cached_visual_tokens_raw"]
    with torch.no_grad():
        got = fz._clip_suffix_packed(h10)
    ref = _ref_packed(base.backbone, h10)
    assert got.shape == (_B, T - 1, 2 * _H_VIS)
    assert torch.equal(got[..., :_H_VIS], ref[..., :_H_VIS]) and torch.equal(got[..., _H_VIS:], ref[..., _H_VIS:])
    assert float(ref[..., _H_VIS:].abs().sum()) > 0


# ----------------------------------------------------------------- (4) VB2

def test_trained_suffix_names_gradient_and_storage():
    m = _build(_margs(clip_vision_suffix=True, train_clip_vision_blocks="10,11"))
    names = [f"clip_vision_suffix.{n}" for n, _ in m.clip_vision_suffix.named_parameters()]
    assert sorted(m.clip_vision_suffix_trainable_names) == sorted(names) and len(names) == 2 * 16
    assert all(p.requires_grad for p in m.clip_vision_suffix.parameters())
    assert not any(p.requires_grad for p in m.backbone.parameters())
    bb_ptr = {p.untyped_storage().data_ptr() for p in m.backbone.parameters()}
    assert not any(p.untyped_storage().data_ptr() in bb_ptr for p in m.clip_vision_suffix.parameters())
    inp = _prefix_inputs()
    out = _fwd(m, inp, with_text=True)
    loss = sum(v.float().pow(2).mean() for k, v in out.items() if torch.is_tensor(v) and v.requires_grad and v.is_floating_point())
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.clip_vision_suffix.parameters())
    assert any(float(p.grad.abs().sum()) > 0 for p in m.clip_vision_suffix.parameters())
    assert all(p.grad is None for p in m.backbone.parameters())
    assert torch.equal(out["visual_global_feat"], inp["cached_visual_global"])      # the frozen cached global passes through


# ------------------------------------------------------------ (5) refusals

def test_shape_and_constructor_refusals():
    m = _build(_margs(clip_vision_suffix=True))
    g = torch.Generator().manual_seed(1)
    bad = {"cached_visual_tokens_raw": torch.randn(_B, 196, 2 * _H_VIS, generator=g), "cached_visual_global": torch.randn(_B, _D_PROJ, generator=g),
           "cached_text_part_raw": torch.randn(_B, model_module.NUM_SEMANTIC_PARTS, _D_PROJ, generator=g)}
    with pytest.raises(ValueError, match="clip_vision_suffix expects layer-10 prefix"):
        _fwd(m, bad)
    plain = _build(_model_args(adapter_dropout=0.0))              # residual keys, no suffix
    with pytest.raises(ValueError, match="197-token cached input"):
        _fwd(plain, _prefix_inputs())
    with pytest.raises(ValueError, match="needs --routing_key_source packed_residual"):
        _build(_model_args(clip_vision_suffix=True))
    with pytest.raises(ValueError, match="needs --freeze_backbone"):
        _build(_margs(clip_vision_suffix=True, freeze_backbone=False))
    with pytest.raises(ValueError, match="needs --clip_vision_suffix"):
        _build(_margs(train_clip_vision_blocks="10,11"))


# ---------------------------------------------------------- (6) checkpoints

def test_slim_keeps_suffix_and_load_hook():
    m = _build(_margs(clip_vision_suffix=True, train_clip_vision_blocks="10,11"))
    sd = _slim_state_dict(m)
    keys = [k for k in m.state_dict() if k.startswith("clip_vision_suffix.")]
    assert keys and all(k in sd for k in keys)
    assert not any(k.startswith("backbone.") for k in sd)
    fresh = _build(_margs(clip_vision_suffix=True, train_clip_vision_blocks="10,11"), seed=9)
    res = fresh.load_state_dict(sd, strict=False)
    assert all(k.startswith(("backbone.", "visual_encoder.", "text_encoder.")) for k in res.missing_keys)
    for k in keys:
        assert torch.equal(fresh.state_dict()[k], sd[k]), k
    broken = dict(sd); broken.pop(keys[0])
    with pytest.raises(RuntimeError, match="lacks 1 clip_vision_suffix tensors"):
        _build(_margs(clip_vision_suffix=True), seed=9).load_state_dict(broken, strict=False)
    with pytest.raises(RuntimeError, match="built without --clip_vision_suffix"):
        _build(_margs(), seed=9).load_state_dict(sd, strict=False)
    plain_sd = _slim_state_dict(_build(_margs()))
    _build(_margs(), seed=9).load_state_dict(plain_sd, strict=False)           # default path untouched


def test_update_save_restore_reproduces_final_code():
    m = _build(_margs(clip_vision_suffix=True, train_clip_vision_blocks="10,11"))
    before = {n: p.detach().clone() for n, p in m.clip_vision_suffix.named_parameters()}
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    out = _fwd(m, _prefix_inputs(), with_text=True)
    loss = sum(v.float().pow(2).mean() for k, v in out.items() if torch.is_tensor(v) and v.requires_grad and v.is_floating_point())
    opt.zero_grad(); loss.backward(); opt.step()
    assert any(not torch.equal(before[n], p) for n, p in m.clip_vision_suffix.named_parameters())
    sd = _slim_state_dict(m)
    fresh = _build(_margs(clip_vision_suffix=True, train_clip_vision_blocks="10,11"), seed=9)
    fresh.load_state_dict(sd, strict=False)
    inp = _prefix_inputs(21)
    a = _fwd(m, inp, with_text=False, train=False); b = _fwd(fresh, inp, with_text=False, train=False)
    code_keys = ["base_indices_per_codebook", "dna_hash_code_hard", "codebook_indices"]
    assert all(k in a for k in code_keys), sorted(a)[:20]
    for k in code_keys:
        _assert_same_tree(a[k], b[k], k)
    assert _assert_same_tree(a, b) > 10


# --------------------------------------------------------------- (7) loader

def _write_cache(d, *, prefix=True, declare=True, extra_tokens_aug=False, shape=(T, 768), n=3, passed=True):
    os.makedirs(d, exist_ok=True)
    meta = {"N": n, "save_aug_views": 2, "D_proj": 512}
    if declare:
        meta.update({"visual_input": "clip_prefix_l10", "num_tokens": shape[0], "H_v": shape[1]})
        if passed is not None:
            meta["positive_controls_pass"] = passed
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    json.dump([f"img{i}.jpg" for i in range(n)], open(os.path.join(d, "image_ids.json"), "w"))
    stem = "visual_prefix_l10" if prefix else "visual_tokens"
    for v in ("", "_aug0", "_aug1"):
        np.save(os.path.join(d, f"{stem}{v}.f16.npy"), (np.arange(n * shape[0] * shape[1]) % 7).reshape(n, *shape).astype(np.float16) + (1 if v else 0))
        np.save(os.path.join(d, f"visual_global{v}.f16.npy"), np.ones((n, 512), np.float16))
    if extra_tokens_aug:
        np.save(os.path.join(d, "visual_tokens_aug0.f16.npy"), np.zeros((n, *shape), np.float16))
    np.save(os.path.join(d, "text_part.f16.npy"), np.zeros((n, 6, 512), np.float16))
    np.save(os.path.join(d, "has_text.bool.npy"), np.ones(n, bool))


def test_loader_serves_prefix_under_the_usual_keys(tmp_path, monkeypatch):
    monkeypatch.setenv("GDNA_ALLOW_UNPROVENANCED_CACHE", "1")
    from dataloaders import _SigLIP2FeatureCache
    d = str(tmp_path / "pfx"); _write_cache(d)
    c = _SigLIP2FeatureCache(d)
    assert c.visual_input == "clip_prefix_l10" and len(c.visual_tokens_aug) == 2
    row = c.get(1)
    assert tuple(row["cached_visual_tokens_raw"].shape) == (T, 768)
    assert torch.equal(row["cached_visual_tokens_raw"], torch.from_numpy(np.load(os.path.join(d, "visual_prefix_l10.f16.npy"))[1].astype(np.float32)))
    assert torch.equal(row["cached_visual_tokens_aug0"], torch.from_numpy(np.load(os.path.join(d, "visual_prefix_l10_aug0.f16.npy"))[1].astype(np.float32)))


def test_loader_refusals(tmp_path, monkeypatch):
    monkeypatch.setenv("GDNA_ALLOW_UNPROVENANCED_CACHE", "1")
    from dataloaders import _SigLIP2FeatureCache
    d1 = str(tmp_path / "mixed"); _write_cache(d1, extra_tokens_aug=True)
    with pytest.raises(ValueError, match="must not also hold visual_tokens_aug"):
        _SigLIP2FeatureCache(d1)
    d2 = str(tmp_path / "undeclared"); _write_cache(d2, declare=False)
    with pytest.raises(FileNotFoundError):                         # tokens file expected when the meta does not declare a prefix
        _SigLIP2FeatureCache(d2)
    d3 = str(tmp_path / "undeclared_with_tokens"); _write_cache(d3, declare=False)
    for v in ("", "_aug0", "_aug1"):
        np.save(os.path.join(d3, f"visual_tokens{v}.f16.npy"), np.zeros((3, 196, 1536), np.float16))
    with pytest.raises(ValueError, match="does not declare visual_input clip_prefix_l10"):
        _SigLIP2FeatureCache(d3)
    d4 = str(tmp_path / "badshape"); _write_cache(d4, shape=(196, 768))
    with pytest.raises(ValueError, match="must hold \\[N,197,768\\]"):
        _SigLIP2FeatureCache(d4)
    for i, passed in enumerate((None, False, "true")):                # missing, failed, or not the boolean true
        d5 = str(tmp_path / f"unfinished{i}"); _write_cache(d5, passed=passed)
        with pytest.raises(ValueError, match="without positive_controls_pass true"):
            _SigLIP2FeatureCache(d5)


# ------------------------------------------------- (8) identity binding (B1)

def test_suffix_init_comes_from_the_verified_snapshot():
    m = _build(_margs(clip_vision_suffix=True))
    blocks = torch.load(os.path.join(m.clip_suffix_identity["snapshot_dir"], "pytorch_model.bin"), weights_only=True)
    for i, b in enumerate((10, 11)):
        for k, v in m.clip_vision_suffix[i].state_dict().items():
            assert torch.equal(v, blocks[f"vision_model.encoder.layers.{b}.{k}"]), (b, k)
    assert m.clip_suffix_identity["revision"] == _REV and len(m.clip_suffix_identity["identity_sha256"]) == 64


def test_identity_disagreeing_with_backbone_fails():
    with pytest.raises(ValueError, match="differs from the prefix identity snapshot"):
        _build(_margs(clip_vision_suffix=True, siglip2_feature_cache_dir=_fake_identity_cache(tamper=True)))


def test_unfinished_or_incomplete_identity_fails(tmp_path):
    import shutil
    src = _fake_identity_cache()
    for mutate, pat in ((lambda m: m.update(positive_controls_pass=False), "not a finished clip_prefix_l10 cache"),
                        (lambda m: m["positive_controls"]["model_identity"].pop("config_sha256_recorded_not_in_donor"), "identity fields missing"),
                        (lambda m: m["hf_provenance"].update(model_weight_sha256="0" * 64), "differs from the donor provenance")):
        d = str(tmp_path / f"c{abs(hash(pat)) % 997}"); shutil.copytree(src, d)
        meta = json.load(open(os.path.join(d, "meta.json"))); mutate(meta); json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
        with pytest.raises(RuntimeError, match=pat):
            _build(_margs(clip_vision_suffix=True, siglip2_feature_cache_dir=d))
    with pytest.raises(RuntimeError, match="prefix cache directory is missing"):
        _build(_margs(clip_vision_suffix=True, siglip2_feature_cache_dir=str(tmp_path / "nope")))


def _copied_identity(tmp_path, name):
    """A real-file copy of the synthetic snapshot + cache whose meta points at the copy (tokenizer map rebuilt from the copied files)."""
    import hashlib, shutil
    src = os.path.dirname(_fake_identity_cache())
    d = str(tmp_path / name); shutil.copytree(src, d, symlinks=False)
    snap = os.path.join(d, "models--openai--clip-vit-base-patch16", "snapshots", _REV)
    meta_p = os.path.join(d, "prefix_cache", "meta.json"); meta = json.load(open(meta_p))
    meta["positive_controls"]["model_identity"]["snapshot_dir"] = snap
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    meta["hf_provenance"]["tokenizer_files_sha256"] = {os.path.realpath(os.path.join(snap, n)): sha(os.path.join(snap, n))
                                                       for n in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json")}
    json.dump(meta, open(meta_p, "w"))
    return os.path.join(d, "prefix_cache"), snap


def test_tampered_snapshot_file_fails(tmp_path):
    ok_cache, _ = _copied_identity(tmp_path, "intact")
    _build(_margs(clip_vision_suffix=True, siglip2_feature_cache_dir=ok_cache))           # the intact copy is accepted (control)
    bad_cache, snap = _copied_identity(tmp_path, "tampered")
    open(os.path.join(snap, "config.json"), "a").write(" ")
    with pytest.raises(RuntimeError, match="config.json SHA-256 differs"):
        _build(_margs(clip_vision_suffix=True, siglip2_feature_cache_dir=bad_cache))


def test_same_weights_but_different_config_fails():
    # (supervision B3) identical block weights, verified config with another LayerNorm eps -> the build must fail
    with pytest.raises(ValueError, match="config differs from the backbone"):
        _build(_margs(clip_vision_suffix=True, siglip2_feature_cache_dir=_fake_identity_cache(ln_eps=1e-3)))


def test_suffix_construction_consumes_no_global_rng():
    # the global torch RNG state right after building FZ equals that after building the suffix-free model from the same seed
    # (so later random draws, e.g. data order, are the same as without the suffix)
    _build(_margs(clip_vision_suffix=True), seed=5); after_fz = torch.random.get_rng_state()
    _build(_margs(), seed=5); after_base = torch.random.get_rng_state()
    assert torch.equal(after_fz, after_base)
