"""(2026-10-14) --epoch_checkpoint_every (slim per-epoch checkpoints) and the model's _free_router_grad switch.

CPU only. Real parser, real model (fake CLIP shell, cached path), real trainer helpers, real runtime-sidecar resolver.

Pinned:
  (1) parser default 0;
  (2) the slim state dict drops every tensor sharing storage with backbone.* and keeps every other one;
  (3) a strict=False load of the slim dict into a freshly built model restores the full state and the same outputs;
  (4) _save_epoch_checkpoint writes model_state_dict.pth + a sidecar the resolver reads as epoch e + a copy of args.txt
      into <run dir>/epoch_ckpt/e<eee>/;
  (5) the validator truth table; (6) main() calls it after the free-router validator and before the model, and the epoch
      loop saves under (e + 1) % K == 0;
  (7) _free_router_grad: off (default) = no student gradient from a caption-free forward; on = the gradient reaches the
      student; the caption-routed forward is identical either way.
"""
from __future__ import annotations

import ast
import inspect
import os
from types import SimpleNamespace

import pytest
import torch

import train_siglip2
from config import Config
from dna_utils.runtime_state import resolve_inference_epoch
from train_siglip2 import _save_epoch_checkpoint, _slim_state_dict, _validate_epoch_checkpoint_args

from tests.test_free_router import _margs  # noqa: E402
from tests.test_train_routing_mode import _assert_same_tree, _build, _forward, _inputs  # noqa: E402


def _args(*argv: str):
    return Config.build_parser().parse_args(list(argv))


def _ptr(t):
    return t.untyped_storage().data_ptr()


def test_parser_default_is_off():
    assert _args().epoch_checkpoint_every == 0
    assert _args("--epoch_checkpoint_every", "5").epoch_checkpoint_every == 5


def test_slim_drops_exactly_the_backbone_storage():
    m = _build(_margs(free_router="anchors"), seed=0)
    sd = m.state_dict(); slim = _slim_state_dict(m)
    bb = {_ptr(v) for k, v in sd.items() if k.startswith("backbone.") and torch.is_tensor(v)}
    assert bb and not any(k.startswith("backbone.") for k in slim)
    for k, v in sd.items():
        if torch.is_tensor(v):
            assert (k in slim) == (_ptr(v) not in bb), k
    assert any(k.startswith("free_router.") for k in slim) and any(k.startswith("quantizer.") for k in slim)


def test_slim_load_restores_the_full_state_and_the_outputs():
    a = _build(_margs(free_router="anchors"), seed=0)
    with torch.no_grad():
        for n, p in a.named_parameters():
            if not n.startswith("backbone."):
                p.add_(0.05 * torch.randn_like(p))
    slim = {k: v.clone() for k, v in _slim_state_dict(a).items()}
    b = _build(_margs(free_router="anchors"), seed=0)
    b.load_state_dict(slim, strict=False)
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sa) == set(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    a.eval(); b.eval()
    n = _assert_same_tree(_forward(a, _inputs(), with_text=False), _forward(b, _inputs(), with_text=False))
    assert n > 10


def test_save_epoch_checkpoint_writes_a_scorable_directory(tmp_path):
    m = _build(_margs(free_router="anchors"), seed=0)
    (tmp_path / "args.txt").write_text("free_router------anchors\n")
    args = SimpleNamespace(save_model_state_path=str(tmp_path), epoch=60, stop_after_epoch=44, lr_schedule_horizon=60,
                           sinkhorn_schedule_horizon=45, sinkhorn_epsilon_init=1.0, sinkhorn_epsilon_final=0.1,
                           lr_scheduler="cosine")
    d = _save_epoch_checkpoint(m, args, 9)
    assert d == os.path.join(str(tmp_path), "epoch_ckpt", "e009")
    p = os.path.join(d, "model_state_dict.pth")
    assert os.path.exists(p) and os.path.exists(p + ".runtime.json")
    assert open(os.path.join(d, "args.txt")).read() == "free_router------anchors\n"
    r = resolve_inference_epoch(p, SimpleNamespace(sinkhorn_epsilon_init=1.0, sinkhorn_epsilon_final=0.1,
                                                   sinkhorn_schedule_horizon=45, inference_epoch=None))
    assert int(r.epoch) == 9
    loaded = torch.load(p, map_location="cpu", weights_only=False)
    assert not any(k.startswith("backbone.") for k in loaded) and "free_router.queries" in loaded


def test_validator():
    _validate_epoch_checkpoint_args(_args())
    _validate_epoch_checkpoint_args(_args("--epoch_checkpoint_every", "5", "--freeze_backbone"))
    with pytest.raises(ValueError, match=">= 0"):
        _validate_epoch_checkpoint_args(_args("--epoch_checkpoint_every", "-1", "--freeze_backbone"))
    a = _args("--epoch_checkpoint_every", "5"); a.freeze_backbone = False
    with pytest.raises(ValueError, match="requires --freeze_backbone"):
        _validate_epoch_checkpoint_args(a)


def test_main_calls_the_validator_and_the_loop_saves_on_the_mid_eval_epochs():
    src = inspect.getsource(train_siglip2.main)
    tree = ast.parse(src); named: dict = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            named.setdefault(node.func.id, []).append(node.lineno)
    me = named["_validate_epoch_checkpoint_args"][0]
    assert len(named["_validate_epoch_checkpoint_args"]) == 1
    assert min(named["_validate_free_router_args"]) < me < min(named["set_random_seed"]) and me < min(named["SigLIP2SemanticOTModel"])
    assert "if _eck > 0 and (e + 1) % _eck == 0:" in src and "_save_epoch_checkpoint(model, args, e)" in src


def test_free_router_grad_switch():
    m = _build(_margs(free_router="anchors"), seed=0)
    out = _forward(m, _inputs(), with_text=False)                 # training mode, caption-free -> student routing
    out["semantic_visual_tokens"].sum().backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in m.free_router.parameters())
    m.zero_grad(set_to_none=True); m._free_router_grad = True
    out = _forward(m, _inputs(), with_text=False)
    out["semantic_visual_tokens"].sum().backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.free_router.parameters())
    a = _build(_margs(free_router="anchors"), seed=0); b = _build(_margs(free_router="anchors"), seed=0); b._free_router_grad = True
    oa, ob = _forward(a, _inputs(), with_text=True), _forward(b, _inputs(), with_text=True)
    assert sum(_assert_same_tree(oa[k], ob[k], k) for k in oa) > 20
