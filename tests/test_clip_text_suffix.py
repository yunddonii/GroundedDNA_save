"""(2026-11-25, stage BB D-b; stageBB/DB_TEXT_CONSUMERS.md v3.1 sections 3-5 and 8, supervision audit 12:36 section 3)
--clip_text_suffix / --train_clip_text_blocks / --clip_text_suffix_lr and the clip_text_prefix_l10 cache.

CPU only. Real parser, real model (fake CLIP shell whose vision AND text encoders hold 12 REAL transformers CLIPEncoderLayer blocks of a
tiny width), the real loss, the real loader class on a synthetic cache, the real _slim_state_dict. No dataset, no pretrained weight,
no GPU.

Pinned:
  (1) parser defaults and closed choices;
  (2) default off: no clip_text_suffix module / key / output; state dict and forward tree equal a model built from args without the
      new attributes; text prefix inputs to a suffix-free model are refused;
  (3) the live slot 1-4 features equal an INDEPENDENT reference (each sequence cut to its own length, explicit additive causal mask,
      no padding logic, the original backbone blocks / final LN / projection), under sdpa and eager; slot 0 is exactly 0;
  (4) live features reach ONLY the input site: text_global_feat (T1), text_part_transformed (T3) stay the cache and are detached,
      while text_part_tokens follow the live features;
  (5) trainable names (32 tensors), own storage, frozen backbone head; frozen arm has no trainable text parameter;
  (6) gradients: Wasserstein, text_hash_ntxent and the xmodal text half reach the text blocks; with those three at zero, the rest of
      the active loss (cibhash with the dynamic temperature, text_code_kl, plan / anchor distillation, vq, quant, dna, bu) gives the
      text blocks exactly zero gradient while the vision suffix still gets gradient;
  (7) refusals: unsupported flag combinations, missing / malformed prefix inputs, non-contiguous mask, out-of-range eos, an override
      that carries gradient; the eval image-only and caption-free training paths need no prefix;
  (8) checkpoints: slim keeps clip_text_suffix.*, the load hook refuses a missing / unexpected text-suffix key, update -> save ->
      restore reproduces the final code and the live features;
  (9) identity: tampered text reference, tampered text block, foreign text identity, unfinished text cache, bad storage length;
      the construction consumes no global RNG;
  (10) loader: text_prefix files served under cached_text_prefix_{l10,mask,eos}; malformed / unfinished caches refused;
  (11) view-2 reuse: the detached override reproduces view 1's live features and carries no gradient;
  (12) the builder (stageBB/text_prefix/build_text_prefix.py) and the model compute the same features and the same reference hash.
Run with GDNA_NUM_SEMANTIC_PARTS=5.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
from unittest import mock

import numpy as np
import pytest
import torch
from torch import nn
from transformers import CLIPConfig, CLIPTextConfig
from transformers.models.clip.modeling_clip import CLIPEncoderLayer

import model_siglip2 as model_module
from config import Config
from dna_utils.clip_suffix_identity import text_reference_sha
from loss_siglip2 import DNACodonHashLoss
from model_siglip2 import SigLIP2SemanticOTModel
from train_siglip2 import _slim_state_dict

from tests.test_clip_vision_suffix import T as TV, _REV, _FakeClipBlocks, _write_cache  # noqa: E402
from tests.test_train_routing_mode import _B, _D_PROJ, _H_VIS, _assert_same_tree, _model_args  # noqa: E402

H_T = 8
L = 16
M = model_module.NUM_SEMANTIC_PARTS
BUILDER = os.environ.get("TEXT_PREFIX_BUILDER", "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageBB/text_prefix/build_text_prefix.py")


class _FakeClipBoth(_FakeClipBlocks):
    """The vision shell of the vision-suffix tests (same seed -> same vision blocks) plus a 12-block text encoder of real
    CLIPEncoderLayer modules (width H_T), a final_layer_norm and a text_projection."""

    def __init__(self, seed: int = 3, attn: str = "sdpa") -> None:
        super().__init__(seed)
        tcfg = CLIPTextConfig(hidden_size=H_T, intermediate_size=2 * H_T, num_attention_heads=2, num_hidden_layers=12, max_position_embeddings=77)
        tcfg._attn_implementation = attn
        tm = nn.Module(); tm.encoder = nn.Module(); tm.encoder.layers = nn.ModuleList([CLIPEncoderLayer(tcfg) for _ in range(12)])
        tm.final_layer_norm = nn.LayerNorm(H_T); tm.config = tcfg
        with torch.no_grad():
            tm.final_layer_norm.weight.uniform_(0.5, 1.5); tm.final_layer_norm.bias.uniform_(-0.1, 0.1)
        self.model.text_model = tm
        self.model.text_projection = nn.Linear(H_T, _D_PROJ, bias=False)


def _text_pieces(fake):
    tm = fake.model.text_model
    blocks = {b: {k: v.clone() for k, v in tm.encoder.layers[b].state_dict().items()} for b in (10, 11)}
    return blocks, {k: v.clone() for k, v in tm.final_layer_norm.state_dict().items()}, {k: v.clone() for k, v in fake.model.text_projection.state_dict().items()}


_FAKE = {}


def _fake_text_cache(clip_seed: int = 3, tamper_text_block: bool = False, tamper_head: bool = False) -> str:
    """A finished clip_prefix_l10 + clip_text_prefix_l10 cache meta and a synthetic HF snapshot holding the fake CLIP's vision blocks
    10-11, text blocks 10-11, text final_layer_norm and text_projection. tamper_text_block stores a DIFFERENT text block 10."""
    key = (clip_seed, tamper_text_block, tamper_head)
    if key in _FAKE:
        return _FAKE[key]
    root = tempfile.mkdtemp(prefix="clip_text_suffix_identity_")
    repo = os.path.join(root, "models--openai--clip-vit-base-patch16"); blobs = os.path.join(repo, "blobs"); snap = os.path.join(repo, "snapshots", _REV)
    os.makedirs(blobs); os.makedirs(snap)
    fake = _FakeClipBoth(clip_seed)
    sd = {f"vision_model.encoder.layers.{b}.{k}": v.clone() for b in (10, 11) for k, v in fake.model.vision_model.encoder.layers[b].state_dict().items()}
    blocks, ln, pj = _text_pieces(fake)
    if tamper_text_block:
        blocks[10]["mlp.fc1.weight"] = blocks[10]["mlp.fc1.weight"] + 1.0
    if tamper_head:
        ln = dict(ln, weight=ln["weight"] + 1.0)
    sd.update({f"text_model.encoder.layers.{b}.{k}": v for b in blocks for k, v in blocks[b].items()})
    sd.update({f"text_model.final_layer_norm.{k}": v for k, v in ln.items()}); sd.update({f"text_projection.{k}": v for k, v in pj.items()})

    def blob(name, write):
        tmp = os.path.join(blobs, "tmp_" + name); write(tmp)
        h = hashlib.sha256(open(tmp, "rb").read()).hexdigest(); dst = os.path.join(blobs, h[:40]); os.replace(tmp, dst)
        os.symlink(dst, os.path.join(snap, name)); return dst, h
    w, wh = blob("pytorch_model.bin", lambda p: torch.save(sd, p))
    cfgjson = CLIPConfig(vision_config=dict(hidden_size=_H_VIS, intermediate_size=2 * _H_VIS, num_attention_heads=2, num_hidden_layers=12),
                         text_config=dict(hidden_size=H_T, intermediate_size=2 * H_T, num_attention_heads=2, num_hidden_layers=12,
                                          max_position_embeddings=77)).to_json_string()
    c, ch = blob("config.json", lambda p: open(p, "w").write(cfgjson))
    tok = {}
    for n in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"):
        t, th = blob(n, lambda p, n=n: open(p, "w").write(n)); tok[t] = th
    cache = os.path.join(root, "prefix_cache"); os.makedirs(cache)
    json.dump({"visual_input": "clip_prefix_l10", "positive_controls_pass": True,
               "hf_provenance": {"checkpoint": "openai/clip-vit-base-patch16", "model_revision": _REV, "model_weight_file": w,
                                 "model_weight_sha256": wh, "tokenizer_files_sha256": tok},
               "positive_controls": {"model_identity": {"snapshot_dir": snap, "revision": _REV, "weight_sha256": wh,
                                                        "config_sha256_recorded_not_in_donor": ch}},
               "text_input": "clip_text_prefix_l10", "text_positive_controls_pass": True,
               "text_positive_controls": {"model_identity": {"revision": _REV, "weight_sha256": wh},
                                          "text_suffix_reference": {"sha256_fp32": text_reference_sha(blocks, ln, pj)},
                                          "text_eos_token_id_config": 2},
               "text_prefix": {"storage_length": L}},
              open(os.path.join(cache, "meta.json"), "w"))
    _FAKE[key] = cache
    return cache


def _edited_cache(tmp_path, name, mutate) -> str:
    d = str(tmp_path / name); os.makedirs(d)
    meta = json.load(open(os.path.join(_fake_text_cache(), "meta.json"))); mutate(meta)
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    return d


def _margs(**kw):
    base = dict(routing_key_source="packed_residual", adapter_dropout=0.0, axis_center="none", free_router="anchors",
                routing_plan_detach_pool=True, routing_adaptive_topp=True, routing_adaptive_topp_min=0.6, routing_adaptive_topp_max=0.95,
                clip_vision_suffix=True, clip_text_suffix=True, text_embed_transform="none")
    if "siglip2_feature_cache_dir" not in kw:
        base["siglip2_feature_cache_dir"] = _fake_text_cache()
    base.update(kw)
    return _model_args(**base)


def _build(args, seed: int = 0, clip_seed: int = 3, attn: str = "sdpa") -> SigLIP2SemanticOTModel:
    torch.manual_seed(seed)
    with mock.patch.object(model_module, "build_clip_backbone", return_value=_FakeClipBoth(clip_seed, attn)):
        return SigLIP2SemanticOTModel(args).train()


def _tinputs(seed: int = 11):
    g = torch.Generator().manual_seed(seed)
    tp = torch.randn(_B, M, _D_PROJ, generator=g); tp[:, 0] = 0
    e = torch.randint(1, L, (_B, M - 1), generator=g); e[0, 0] = L - 1; e[1, 1] = 1
    return {"vt": torch.randn(_B, TV, _H_VIS, generator=g), "vg": torch.randn(_B, _D_PROJ, generator=g), "tp": tp,
            "pre": torch.randn(_B, M - 1, L, H_T, generator=g), "eos": e, "mask": torch.arange(L)[None, None, :] <= e[..., None]}


def _fwd(model, inp, *, with_text=True, train=True, seed=7, prefix=True, **extra):
    model.train(train)
    torch.manual_seed(seed)
    kw = dict(cached_text_prefix_l10=inp["pre"], cached_text_prefix_mask=inp["mask"], cached_text_prefix_eos=inp["eos"]) if prefix else {}
    kw.update(extra)
    out = model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                cached_visual_tokens_raw=inp["vt"], cached_visual_global=inp["vg"], cached_text_part_raw=inp["tp"] if with_text else None,
                cached_has_text=torch.full((_B,), bool(with_text), dtype=torch.bool), **kw)
    model.train(True)
    return out


def _ref_text(backbone, pre, eos):
    """Independent reference: every sequence cut to its own length eos+1, an explicit additive causal mask (no padding logic, no
    create_causal_mask), the ORIGINAL backbone text blocks 10-11, final_layer_norm, the last row, text_projection."""
    tm = backbone.model.text_model; out = torch.zeros(pre.shape[0], pre.shape[1], _D_PROJ)
    with torch.no_grad():
        for b in range(pre.shape[0]):
            for s in range(pre.shape[1]):
                n = int(eos[b, s]) + 1; h = pre[b, s, :n][None]
                cm = torch.full((n, n), float("-inf")).triu(1)[None, None]
                for li in (10, 11):
                    h = tm.encoder.layers[li](h, cm)
                out[b, s] = backbone.model.text_projection(tm.final_layer_norm(h)[0, -1])
    return out


def _args(*argv):
    return Config.build_parser().parse_args(list(argv))


def _crit(*argv):
    return DNACodonHashLoss(_args("--hash_target_mode", "siglip_cos", *argv))


def _tparams(m):
    return [p for p in m.clip_text_suffix.parameters()]


def _grads(loss, params):
    g = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
    return [torch.zeros_like(p) if x is None else x for x, p in zip(g, params)]


# ---------------------------------------------------------------- (1) parser

def test_parser_defaults_and_choices():
    a = _args()
    assert a.clip_text_suffix is False and a.train_clip_text_blocks == "" and a.clip_text_suffix_lr == 1e-5
    assert _args("--clip_text_suffix", "--train_clip_text_blocks", "10,11").train_clip_text_blocks == "10,11"
    with pytest.raises(SystemExit):
        _args("--train_clip_text_blocks", "11")


# ---------------------------------------------------------- (2) default off

def test_default_off_identity_and_refusal():
    a_new = _margs(clip_text_suffix=False, train_clip_text_blocks="", clip_text_suffix_lr=1e-5)
    a_old = _margs(clip_text_suffix=False); del a_old.clip_text_suffix      # args without the new attributes at all
    m_new, m_old = _build(a_new), _build(a_old)
    assert m_new.clip_text_suffix is None and m_new.clip_text_suffix_trainable_names == []
    assert not any(k.startswith("clip_text_suffix.") for k in m_new.state_dict())
    assert list(m_new.state_dict()) == list(m_old.state_dict())
    for k, v in m_old.state_dict().items():
        assert torch.equal(v, m_new.state_dict()[k]), k
    inp = _tinputs()
    for wt in (True, False):
        a, b = _fwd(m_new, inp, with_text=wt, prefix=False), _fwd(m_old, inp, with_text=wt, prefix=False)
        assert "text_part_live" not in a and _assert_same_tree(a, b) > 10
    with pytest.raises(ValueError, match="built without --clip_text_suffix"):
        _fwd(m_new, inp)


# -------------------------------------------------- (3) live = reference

@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_live_features_equal_the_independent_reference(attn):
    m = _build(_margs(), attn=attn); inp = _tinputs()
    assert m._clip_text_cfg._attn_implementation == attn
    out = _fwd(m, inp)
    live = out["text_part_live"]
    assert live.shape == (_B, M, _D_PROJ) and torch.equal(live[:, 0], torch.zeros_like(live[:, 0]))
    ref = _ref_text(m.backbone, inp["pre"], inp["eos"])
    assert torch.allclose(live[:, 1:], ref, atol=1e-5), (live[:, 1:] - ref).abs().max()
    assert float((live[:, 1:] - inp["tp"][:, 1:]).abs().max()) > 1e-3                 # the cache is NOT what was used


def test_positions_after_eos_do_not_matter_but_before_do():
    m = _build(_margs()); inp = _tinputs()
    base = _fwd(m, inp)["text_part_live"]
    after = dict(inp, pre=torch.where(inp["mask"][..., None], inp["pre"], inp["pre"] + 5.0))        # change only padded positions
    assert torch.equal(_fwd(m, after)["text_part_live"], base)
    # change position 0 (always real) with NOISE: a constant shift would be removed by the pre-block LayerNorm (mean subtraction)
    before = dict(inp, pre=inp["pre"].clone()); before["pre"][:, :, 0] += 5.0 * torch.randn(_B, M - 1, H_T, generator=torch.Generator().manual_seed(3))
    assert float((_fwd(m, before)["text_part_live"][:, 1:] - base[:, 1:]).abs().max()) > 1e-3


# -------------------------------------------- (4) live only at the input site

def test_live_reaches_only_the_input_site():
    m = _build(_margs(train_clip_text_blocks="10,11")); inp = _tinputs()
    out = _fwd(m, inp)
    assert torch.equal(out["text_global_feat"], inp["tp"]) and not out["text_global_feat"].requires_grad          # T1
    assert torch.equal(out["text_part_transformed"], inp["tp"]) and not out["text_part_transformed"].requires_grad  # T3 (transform none)
    vision_only = _build(_margs(clip_text_suffix=False))
    o2 = _fwd(vision_only, inp, prefix=False)
    assert torch.equal(o2["text_global_feat"], out["text_global_feat"])
    assert float((out["text_part_tokens"] - o2["text_part_tokens"]).abs().max()) > 1e-4                           # input site is live
    assert out["text_part_live"].requires_grad and out["text_part_tokens"].requires_grad


# ------------------------------------------------ (5) names, storage, frozen head

def test_trainable_names_storage_and_frozen_head():
    m = _build(_margs(train_clip_text_blocks="10,11"))
    names = [f"clip_text_suffix.{n}" for n, _ in m.clip_text_suffix.named_parameters()]
    assert sorted(m.clip_text_suffix_trainable_names) == sorted(names) and len(names) == 32
    assert all(p.requires_grad for p in m.clip_text_suffix.parameters())
    assert not any(p.requires_grad for p in m.backbone.parameters())
    bb = {p.untyped_storage().data_ptr() for p in m.backbone.parameters()}
    assert not any(p.untyped_storage().data_ptr() in bb for p in m.clip_text_suffix.parameters())
    fz = _build(_margs())
    assert fz.clip_text_suffix_trainable_names == [] and not any(p.requires_grad for p in fz.clip_text_suffix.parameters())


# ------------------------------------------------------------- (6) gradients

def _two_views(m, seed=11):
    inp = _tinputs(seed)
    o1 = _fwd(m, inp)
    i2 = dict(inp, vt=inp["vt"] + 0.1 * torch.randn_like(inp["vt"]))
    o2 = _fwd(m, i2, prefix=False, text_part_live_override=o1["text_part_live"].detach())
    return o1, o2


@pytest.mark.parametrize("term,argv", [
    ("loss_wasserstein", ("--lambda_wasserstein", "0.15")),
    ("loss_text_hash_ntxent_add", ("--lambda_text_hash_ntxent", "0.05")),
    ("loss_xmodal_commit", ("--lambda_xmodal_commit", "0.05")),
])
def test_allowed_paths_train_the_text_blocks(term, argv):
    m = _build(_margs(train_clip_text_blocks="10,11", train_clip_vision_blocks="10,11"))
    o1, o2 = _two_views(m)
    r = _crit(*argv)(outputs=o1, outputs_view2=o2, epoch=0)
    assert torch.is_tensor(r[term]) and r[term].requires_grad, term
    g = _grads(r[term], _tparams(m))
    assert all(torch.isfinite(x).all() for x in g) and any(float(x.abs().sum()) > 0 for x in g), term


_BLOCKED = ("--lambda_wasserstein", "0", "--lambda_text_hash_ntxent", "0", "--lambda_xmodal_commit", "0",
            "--lambda_cibhash_ntxent", "1.0", "--cibhash_ntxent_source", "visual_token", "--cibhash_dynamic_tau",
            "--cibhash_dynamic_tau_alpha", "0.3", "--use_paired_aug_ntxent", "--lambda_text_code_kl", "0.05",
            "--free_router", "anchors", "--lambda_plan_distill", "1.0", "--lambda_anchor_distill", "1.0")


def test_the_rest_of_the_loss_gives_the_text_blocks_zero_gradient():
    m = _build(_margs(train_clip_text_blocks="10,11", train_clip_vision_blocks="10,11"))
    o1, o2 = _two_views(m)
    r = _crit(*_BLOCKED)(outputs=o1, outputs_view2=o2, epoch=0)
    for k in ("loss_cibhash_ntxent", "loss_text_code_kl", "loss_plan_distill", "loss_anchor_distill"):
        assert torch.is_tensor(r[k]) and float(r[k].detach()) != 0.0, k                  # the blocked terms are really active
    g = _grads(r["loss"], _tparams(m))
    assert all(float(x.abs().sum()) == 0.0 for x in g), [float(x.abs().sum()) for x in g]
    gv = _grads(r["loss"], list(m.clip_vision_suffix.parameters()))
    assert any(float(x.abs().sum()) > 0 for x in gv)                                    # the loss does backpropagate


# ---------------------------------------------------------------- (7) refusals

@pytest.mark.parametrize("kw,match", [
    (dict(clip_vision_suffix=False), "needs --clip_vision_suffix"),
    (dict(routing_plan_detach_pool=False), "needs --routing_plan_detach_pool"),
    (dict(bidirectional_token_prune=True), "bidirectional_token_prune"),
    (dict(use_text_token_attention=True, text_attn_num_heads=2), "use_text_token_attention"),
    (dict(route_global_text=True), "route_global_text"),
    (dict(text_transform_routing_only=True), "text_transform_routing_only"),
    (dict(routing_cls_verified_consensus_mask=True), "routing_cls_verified_consensus_mask"),
    (dict(use_codebook_text_prompts=True), "use_codebook_text_prompts"),
    (dict(disable_text_supervision=True), "disable_text_supervision"),
    (dict(routing_space="clip_dense"), "clip_dense"),
    (dict(anchor_source="memory"), "anchor_source"),
    (dict(text_slot_permutation="1,0,2,3"), "text_slot_permutation"),
    (dict(text_dropout_p=0.5), "text_dropout_p"),
    (dict(lambda_caption_relation=0.1), "lambda_caption_relation"),
    (dict(text_embed_transform="per_image_mean"), "per-slot partial_whiten"),
    (dict(train_clip_text_blocks="11"), "must be '' or '10,11'"),
])
def test_unsupported_configurations_are_refused(kw, match):
    with pytest.raises(ValueError, match=match):
        _build(_margs(**kw))


def test_train_blocks_without_the_suffix_is_refused():
    with pytest.raises(ValueError, match="needs --clip_text_suffix"):
        _build(_margs(clip_text_suffix=False, train_clip_text_blocks="10,11"))


def test_bad_prefix_inputs_are_refused():
    m = _build(_margs()); inp = _tinputs()
    with pytest.raises(ValueError, match="needs cached_text_prefix_l10"):
        _fwd(m, inp, prefix=False)
    hole = inp["mask"].clone(); hole[0, 0, 0] = False
    with pytest.raises(ValueError, match="not arange"):
        _fwd(m, dict(inp, mask=hole))
    for bad in (torch.zeros_like(inp["eos"]), torch.full_like(inp["eos"], L)):
        with pytest.raises(ValueError, match="eos outside"):
            _fwd(m, dict(inp, eos=bad, mask=torch.arange(L)[None, None, :] <= bad[..., None]))
    with pytest.raises(ValueError, match="must be \\[B,4,16,H\\]"):
        _fwd(m, dict(inp, pre=inp["pre"][:, :, :8]))
    with pytest.raises(ValueError, match="mask must be bool"):
        _fwd(m, dict(inp, mask=inp["mask"].long()))
    with pytest.raises(ValueError, match="eos an integer"):
        _fwd(m, dict(inp, eos=inp["eos"].float()))
    with pytest.raises(ValueError, match="must be detached"):
        _fwd(m, inp, prefix=False, text_part_live_override=torch.zeros(_B, M, _D_PROJ, requires_grad=True))
    with pytest.raises(ValueError, match="must be detached"):
        _fwd(m, inp, prefix=False, text_part_live_override=torch.zeros(_B, M - 1, _D_PROJ))


def test_image_only_paths_need_no_prefix():
    m = _build(_margs(train_clip_text_blocks="10,11")); inp = _tinputs()
    ev = _fwd(m, inp, with_text=False, train=False, prefix=False)
    assert "text_part_live" not in ev and "dna_hash_code_hard" in ev
    tr = _fwd(m, inp, with_text=False, train=True, prefix=False)
    assert "text_part_live" not in tr


# ------------------------------------------------------------- (8) checkpoints

def test_slim_keeps_the_text_suffix_and_the_hook_refuses():
    m = _build(_margs(train_clip_text_blocks="10,11"))
    sd = _slim_state_dict(m)
    keys = [k for k in m.state_dict() if k.startswith("clip_text_suffix.")]
    assert len(keys) == 32 and all(k in sd for k in keys) and not any(k.startswith("backbone.") for k in sd)
    fresh = _build(_margs(train_clip_text_blocks="10,11"), seed=9)
    res = fresh.load_state_dict(sd, strict=False)
    assert all(k.startswith(("backbone.", "visual_encoder.", "text_encoder.")) for k in res.missing_keys)
    for k in keys:
        assert torch.equal(fresh.state_dict()[k], sd[k]), k
    broken = dict(sd); broken.pop(keys[0])
    with pytest.raises(RuntimeError, match="lacks 1 clip_text_suffix tensors"):
        _build(_margs(), seed=9).load_state_dict(broken, strict=False)
    with pytest.raises(RuntimeError, match="built without --clip_text_suffix"):
        _build(_margs(clip_text_suffix=False), seed=9).load_state_dict(sd, strict=False)


def test_update_save_restore_reproduces_code_and_live_features():
    m = _build(_margs(train_clip_text_blocks="10,11", train_clip_vision_blocks="10,11"))
    before = {n: p.detach().clone() for n, p in m.clip_text_suffix.named_parameters()}
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    o1, o2 = _two_views(m)
    r = _crit("--lambda_wasserstein", "0.15", "--lambda_text_hash_ntxent", "0.05", "--lambda_xmodal_commit", "0.05")(outputs=o1, outputs_view2=o2, epoch=0)
    opt.zero_grad(); r["loss"].backward(); opt.step()
    assert any(not torch.equal(before[n], p) for n, p in m.clip_text_suffix.named_parameters())
    fresh = _build(_margs(train_clip_text_blocks="10,11", train_clip_vision_blocks="10,11"), seed=9)
    fresh.load_state_dict(_slim_state_dict(m), strict=False)
    inp = _tinputs(21)
    a, b = _fwd(m, inp, with_text=False, train=False, prefix=False), _fwd(fresh, inp, with_text=False, train=False, prefix=False)
    for k in ("base_indices_per_codebook", "dna_hash_code_hard", "codebook_indices"):
        _assert_same_tree(a[k], b[k], k)
    with torch.no_grad():
        assert torch.equal(_fwd(m, inp)["text_part_live"], _fwd(fresh, inp)["text_part_live"])


# -------------------------------------------------------------- (9) identity

def test_identity_refusals(tmp_path):
    with pytest.raises(ValueError, match="text_suffix_reference"):
        _build(_margs(siglip2_feature_cache_dir=_edited_cache(tmp_path, "ref", lambda m: m["text_positive_controls"]["text_suffix_reference"].update(sha256_fp32="0" * 64))))
    with pytest.raises(ValueError, match="backbone text block 10 differs"):
        _build(_margs(siglip2_feature_cache_dir=_fake_text_cache(tamper_text_block=True)))
    with pytest.raises(ValueError, match="backbone text final_layer_norm differs"):
        _build(_margs(siglip2_feature_cache_dir=_fake_text_cache(tamper_head=True)))
    with pytest.raises(RuntimeError, match="model identity differs"):
        _build(_margs(siglip2_feature_cache_dir=_edited_cache(tmp_path, "rev", lambda m: m["text_positive_controls"]["model_identity"].update(revision="f" * 40))))
    with pytest.raises(RuntimeError, match="not a finished clip_text_prefix_l10"):
        _build(_margs(siglip2_feature_cache_dir=_edited_cache(tmp_path, "unfinished", lambda m: m.update(text_positive_controls_pass=False))))
    with pytest.raises(RuntimeError, match="not a finished clip_text_prefix_l10"):
        _build(_margs(siglip2_feature_cache_dir=_edited_cache(tmp_path, "notext", lambda m: m.pop("text_input"))))
    with pytest.raises(RuntimeError, match="storage_length"):
        _build(_margs(siglip2_feature_cache_dir=_edited_cache(tmp_path, "len", lambda m: m["text_prefix"].update(storage_length="16"))))


def test_text_suffix_construction_consumes_no_global_rng():
    _build(_margs(), seed=5); after_t = torch.random.get_rng_state()
    _build(_margs(clip_text_suffix=False), seed=5); after_v = torch.random.get_rng_state()
    assert torch.equal(after_t, after_v)


# ----------------------------------------------------------------- (10) loader

def _write_text_cache(d, *, passed=True, L_=L, eos=None, mask_hole=False, n=3, text_input="clip_text_prefix_l10"):
    _write_cache(d, n=n)
    meta = json.load(open(os.path.join(d, "meta.json")))
    meta.update({"text_input": text_input, "text_prefix": {"storage_length": L_}})
    if passed is not None:
        meta["text_positive_controls_pass"] = passed
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    e = np.array([[1, 2, 3, 15], [4, 5, 6, 7], [8, 9, 10, 1]], np.int16)[:n] if eos is None else eos
    mk = np.arange(L_)[None, None, :] <= e.astype(np.int64)[..., None]
    if mask_hole:
        mk[0, 0, 0] = False
    np.save(os.path.join(d, "text_prefix_l10.f16.npy"), (np.arange(n * 4 * L_ * 512) % 5).reshape(n, 4, L_, 512).astype(np.float16))
    np.save(os.path.join(d, "text_prefix_mask.bool.npy"), mk)
    np.save(os.path.join(d, "text_prefix_eos.i16.npy"), e)
    np.save(os.path.join(d, "text_prefix_ids.i32.npy"), np.zeros((n, 4, L_), np.int32))


def test_loader_serves_the_text_prefix(tmp_path, monkeypatch):
    monkeypatch.setenv("GDNA_ALLOW_UNPROVENANCED_CACHE", "1")
    from dataloaders import _SigLIP2FeatureCache
    d = str(tmp_path / "t"); _write_text_cache(d)
    c = _SigLIP2FeatureCache(d)
    row = c.get(1)
    assert row["cached_text_prefix_l10"].dtype == torch.float32 and tuple(row["cached_text_prefix_l10"].shape) == (4, L, 512)
    assert row["cached_text_prefix_mask"].dtype == torch.bool and row["cached_text_prefix_eos"].tolist() == [4, 5, 6, 7]
    assert torch.equal(row["cached_text_prefix_mask"], torch.arange(L)[None, :] <= row["cached_text_prefix_eos"][:, None])
    plain = str(tmp_path / "p"); _write_cache(plain)
    assert "cached_text_prefix_l10" not in _SigLIP2FeatureCache(plain).get(0)       # a cache without a text prefix is unchanged


@pytest.mark.parametrize("kw,match", [
    (dict(passed=None), "text_positive_controls_pass"), (dict(passed=False), "text_positive_controls_pass"),
    (dict(mask_hole=True), "not arange"), (dict(eos=np.array([[0, 2, 3, 4], [4, 5, 6, 7], [8, 9, 10, 1]], np.int16)), "not arange"),
    (dict(eos=np.array([[16, 2, 3, 4], [4, 5, 6, 7], [8, 9, 10, 1]], np.int16)), "not arange"),
    (dict(text_input="clip_text_prefix_l11"), "unknown meta text_input"), (dict(L_="16"), "storage_length"),
])
def test_loader_refusals(tmp_path, monkeypatch, kw, match):
    monkeypatch.setenv("GDNA_ALLOW_UNPROVENANCED_CACHE", "1")
    from dataloaders import _SigLIP2FeatureCache
    d = str(tmp_path / "bad")
    if kw.get("L_") == "16":
        _write_text_cache(d); meta = json.load(open(os.path.join(d, "meta.json"))); meta["text_prefix"]["storage_length"] = "16"
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"))
    else:
        _write_text_cache(d, **kw)
    with pytest.raises(ValueError, match=match):
        _SigLIP2FeatureCache(d)


# -------------------------------------------------------------- (11) view 2

def test_view2_override_reproduces_view1_without_gradient():
    m = _build(_margs(train_clip_text_blocks="10,11")); inp = _tinputs()
    o1 = _fwd(m, inp)
    o2 = _fwd(m, inp, prefix=False, text_part_live_override=o1["text_part_live"].detach())
    assert torch.equal(o2["text_part_live"], o1["text_part_live"].detach()) and not o2["text_part_live"].requires_grad
    assert torch.equal(o2["text_part_tokens"], o1["text_part_tokens"].detach())
    g = _grads(o2["text_part_tokens"].sum(), _tparams(m))
    assert all(float(x.abs().sum()) == 0.0 for x in g)


# ------------------------------------------------- (12) builder <-> model consistency

def _builder():
    spec = importlib.util.spec_from_file_location("text_prefix_builder", BUILDER); b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b); return b


@pytest.mark.parametrize("attn", ["sdpa", "eager"])
def test_builder_and_model_compute_the_same_features_and_reference(attn):
    if not os.path.isfile(BUILDER):
        pytest.skip("builder not present")
    Bm = _builder(); m = _build(_margs(), attn=attn); inp = _tinputs()
    fake = m.backbone
    with torch.no_grad():
        got = m._clip_text_suffix_features(inp["pre"], inp["mask"], inp["eos"])
        ref = Bm.text_suffix(fake.model.text_model, fake.model.text_projection, inp["pre"].reshape(-1, L, H_T),
                             inp["mask"].reshape(-1, L).long(), inp["eos"].reshape(-1)).view(_B, M - 1, -1)
    assert torch.equal(got, ref)
    assert Bm.text_suffix_reference(fake.model)["sha256_fp32"] == text_reference_sha(*_text_pieces(fake))


def test_per_slot_whitening_keeps_t2_t3_on_the_cache(tmp_path):
    """The recipe's transform (per-slot partial whitening): T3 = whiten(cache) and T2 = cache - mu, both detached; the live features
    are whitened by the same fixed statistics at the input site only."""
    from tests.test_text_whiten_per_slot import _write_npz
    npz, mu, U, S = _write_npz(tmp_path, "w", True)
    kw = dict(text_embed_transform="partial_whiten", text_whiten_per_slot=True, text_whiten_npz=npz, per_slot_text_adapter=True)
    m = _build(_margs(train_clip_text_blocks="10,11", **kw)); inp = _tinputs()
    out = _fwd(m, inp)
    with torch.no_grad():
        t3 = m._whiten_slots(inp["tp"], 0).to(inp["tp"].dtype)
    assert torch.equal(out["text_part_transformed"], t3) and not out["text_part_transformed"].requires_grad
    t2 = (inp["tp"].float() - m.text_whiten_mu[: inp["tp"].shape[1]].unsqueeze(0))
    assert torch.equal(out["text_part_centered"], t2) and not out["text_part_centered"].requires_grad
    assert torch.equal(out["text_global_feat"], inp["tp"]) and not out["text_global_feat"].requires_grad
    v = _build(_margs(clip_text_suffix=False, **kw)); ov = _fwd(v, inp, prefix=False)
    assert torch.equal(ov["text_part_transformed"], out["text_part_transformed"])      # same cache-side values as without the suffix
    assert float((out["text_part_tokens"] - ov["text_part_tokens"]).abs().max()) > 1e-4


# ------------------------------------------------------- (13) trainer wiring (source)

def test_trainer_wires_the_text_prefix_group_and_view2_reuse():
    """The trainer's one_epoch / main are not unit-runnable here; pin the D-b wiring in their source (removal fails)."""
    import inspect
    import train_siglip2
    src = inspect.getsource(train_siglip2)
    assert '"cached_text_prefix_l10", "cached_text_prefix_mask", "cached_text_prefix_eos"' in src and "**_tpfx_kw," in src
    assert 'text_part_live_override": out["text_part_live"].detach()' in src
    gv = src.index("'name': 'clip_vision_suffix'"); gt = src.index("'name': 'clip_text_suffix'")
    assert gv < gt and "float(args.clip_text_suffix_lr)" in src[gt - 200:gt]
    assert '[clip-text-suffix] epoch {e}: effective lr' in src and '[clip-text-suffix] optimizer group:' in src


# ---------------------------------------------------- (14) EMA writes are kept (E4)

def test_both_views_still_write_the_codebook_ema_and_eval_does_not():
    """E4: reusing view 1's live features in view 2 must not skip view 2's forward or its codebook EMA write; eval writes nothing."""
    m = _build(_margs(codebook_update="ema", train_clip_text_blocks="10,11")); inp = _tinputs()
    snap = lambda: {n: b.detach().clone() for n, b in m.quantizer.named_buffers()}
    changed = lambda a, b: [n for n in a if not torch.equal(a[n], b[n])]
    s0 = snap(); o1 = _fwd(m, inp); s1 = snap()
    _fwd(m, dict(inp, vt=inp["vt"] + 0.1), prefix=False, text_part_live_override=o1["text_part_live"].detach()); s2 = snap()
    assert changed(s0, s1), "view 1 wrote no codebook EMA"
    assert changed(s1, s2), "view 2 (live-feature reuse) wrote no codebook EMA"
    _fwd(m, inp, with_text=False, train=False, prefix=False)
    assert not changed(s2, snap()), "an eval forward wrote the codebook EMA"


# ------------------------------------------------ (15) T1 without / with the suffix (audit 13:38)

_CIB = ("--lambda_cibhash_ntxent", "1.0", "--cibhash_ntxent_source", "visual_token", "--cibhash_dynamic_tau",
        "--cibhash_dynamic_tau_alpha", "0.3", "--use_paired_aug_ntxent")


@pytest.mark.parametrize("on", [False, True])
def test_t1_keeps_the_off_graph_and_blocks_it_on(on):
    """OFF: text_global_feat is the caller's raw text tensor itself (value AND graph; None stays None), so a learnable raw text input
    (the --no_freeze_backbone live-caption case) keeps receiving the dynamic-temperature gradient. ON: detached, that gradient is 0."""
    m = _build(_margs(clip_text_suffix=on, train_clip_text_blocks="10,11" if on else ""))
    inp = _tinputs()
    tp = inp["tp"].clone().requires_grad_(True)
    i1 = dict(inp, tp=tp)
    o1 = _fwd(m, i1, prefix=on)
    o2 = _fwd(m, dict(i1, vt=inp["vt"] + 0.1), prefix=False,
              **({"text_part_live_override": o1["text_part_live"].detach()} if on else {}))
    if on:
        assert not o1["text_global_feat"].requires_grad and torch.equal(o1["text_global_feat"], tp.detach())
    else:
        assert o1["text_global_feat"] is tp
        assert _fwd(m, inp, with_text=False, prefix=False)["text_global_feat"] is None
    r = _crit(*_CIB)(outputs=o1, outputs_view2=o2, epoch=0)
    assert torch.is_tensor(r["loss_cibhash_ntxent"]) and float(r["loss_cibhash_ntxent"].detach()) != 0.0
    g = torch.autograd.grad(r["loss_cibhash_ntxent"], tp, allow_unused=True, retain_graph=True)[0]
    gsum = 0.0 if g is None else float(g.abs().sum())
    if on:
        assert gsum == 0.0, gsum
    else:
        assert gsum > 0.0 and torch.isfinite(g).all()
