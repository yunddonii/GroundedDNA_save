"""(2026-10-13, T1/T2) --cibhash_dynamic_tau_space {raw, transformed} and --cibhash_path {text, notext, both}.

CPU only. Real parser, the real DNACodonHashLoss forward on real (fake-CLIP) model outputs, the real trainer validator.

Pinned:
  (1) parser defaults ('raw', 'text', weight .5) and closed choices;
  (2) defaults: the per-slot contrastive is computed exactly once, on (outputs, outputs_view2), with the raw caption features
      as the dynamic-tau input -- the recipe's path;
  (3) space 'transformed' hands the dynamic tau the model's text_part_transformed; 'raw' hands it text_global_feat;
  (4) path 'notext' computes the term on (outputs_notext, outputs_notext_view2) and refuses a missing pair; 'both' equals
      (1 - w) * text + w * notext of the two single-path criteria, other loss terms unchanged;
  (5) the validator truth table and the loss constructor's refusals; (6) main() calls the validator right after the
      text_code_kl validator and before the model.
"""
from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace

import pytest
import torch

import train_siglip2
from config import Config
from loss_siglip2 import DNACodonHashLoss
from train_siglip2 import _validate_cibhash_path_args

from tests.test_train_routing_mode import _build, _forward, _inputs, _model_args  # noqa: E402

BASE = ("--hash_target_mode", "siglip_cos", "--lambda_cibhash_ntxent", "1.0", "--cibhash_ntxent_source", "visual_token",
        "--cibhash_dynamic_tau", "--cibhash_dynamic_tau_alpha", "0.3", "--use_paired_aug_ntxent")


def _args(*argv: str):
    return Config.build_parser().parse_args(list(argv))


def _crit(*argv: str) -> DNACodonHashLoss:
    return DNACodonHashLoss(_args(*BASE, *argv))


def _outputs():
    m = _build(_model_args(adapter_dropout=0.0))
    i1 = _inputs(1234); i2 = dict(i1, cached_visual_tokens_raw=i1["cached_visual_tokens_raw"] + 0.1 * torch.randn_like(i1["cached_visual_tokens_raw"]))
    return (_forward(m, i1, with_text=True), _forward(m, i2, with_text=True), _forward(m, i1, with_text=False), _forward(m, i2, with_text=False))


def _record(crit, store):
    orig = crit._loss_cibhash_visual_per_codebook

    def rec(sv1, sv2, **kw):
        store.append((sv1, sv2, kw.get("text_part_raw"))); return orig(sv1, sv2, **kw)
    crit._loss_cibhash_visual_per_codebook = rec


# ------------------------------------------------------------------ (1)
def test_parser_defaults_and_choices():
    a = _args()
    assert a.cibhash_dynamic_tau_space == "raw" and a.cibhash_path == "text" and a.cibhash_notext_weight == 0.5
    with pytest.raises(SystemExit):
        _args("--cibhash_path", "deploy")
    with pytest.raises(SystemExit):
        _args("--cibhash_dynamic_tau_space", "whitened")


# ------------------------------------------------------------------ (2)(3)
def test_default_path_is_the_recipe_path_once_with_raw_caption_features():
    out, out2, out_nt, out_nt2 = _outputs()
    store: list = []; crit = _crit(); _record(crit, store)
    crit(outputs=out, outputs_view2=out2, outputs_notext=out_nt, outputs_notext_view2=out_nt2, epoch=0)
    assert len(store) == 1
    sv1, sv2, tp = store[0]
    assert sv1 is out["semantic_visual_tokens"] and sv2 is out2["semantic_visual_tokens"]
    assert tp is out["text_global_feat"]


def test_transformed_space_hands_the_dynamic_tau_the_transformed_caption_features():
    out, out2, _, _ = _outputs()
    store: list = []; crit = _crit("--cibhash_dynamic_tau_space", "transformed"); _record(crit, store)
    crit(outputs=out, outputs_view2=out2, epoch=0)
    assert store[0][2] is out["text_part_transformed"]
    assert out["text_part_transformed"] is not out["text_global_feat"]


# ------------------------------------------------------------------ (4)
def test_notext_path_uses_the_caption_free_forwards_and_refuses_a_missing_pair():
    out, out2, out_nt, out_nt2 = _outputs()
    store: list = []; crit = _crit("--cibhash_path", "notext"); _record(crit, store)
    crit(outputs=out, outputs_view2=out2, outputs_notext=out_nt, outputs_notext_view2=out_nt2, epoch=0)
    assert len(store) == 1 and store[0][0] is out_nt["semantic_visual_tokens"] and store[0][1] is out_nt2["semantic_visual_tokens"]
    assert store[0][2] is out["text_global_feat"]          # the dynamic tau still reads the caption path
    with pytest.raises(ValueError, match="outputs_notext_view2"):
        crit(outputs=out, outputs_view2=out2, outputs_notext=out_nt, outputs_notext_view2=None, epoch=0)


def test_both_is_the_weighted_sum_of_the_two_single_paths_and_leaves_other_terms_unchanged():
    out, out2, out_nt, out_nt2 = _outputs()
    kw = dict(outputs=out, outputs_view2=out2, outputs_notext=out_nt, outputs_notext_view2=out_nt2, epoch=0)
    lt = _crit()(**kw); ln = _crit("--cibhash_path", "notext")(**kw)
    lb = _crit("--cibhash_path", "both", "--cibhash_notext_weight", "0.3")(**kw)
    assert torch.allclose(lb["loss_cibhash_ntxent"], 0.7 * lt["loss_cibhash_ntxent"] + 0.3 * ln["loss_cibhash_ntxent"], atol=1e-6)
    assert not torch.allclose(lt["loss_cibhash_ntxent"], ln["loss_cibhash_ntxent"])
    for k in lt:
        if k.startswith("loss_") and k not in ("loss", "loss_cibhash_ntxent", "loss_cibhash_kl") and torch.is_tensor(lt[k]):
            assert torch.allclose(lt[k], lb[k]), k


# ------------------------------------------------------------------ (5)
def test_validator_passes_defaults_and_the_intended_arms():
    _validate_cibhash_path_args(_args())
    _validate_cibhash_path_args(_args(*BASE, "--cibhash_dynamic_tau_space", "transformed"))
    _validate_cibhash_path_args(_args(*BASE, "--cibhash_path", "both", "--cibhash_notext_weight", "0.5"))
    _validate_cibhash_path_args(_args(*BASE, "--cibhash_path", "notext"))


@pytest.mark.parametrize("argv, needle", [
    (("--cibhash_dynamic_tau_space", "transformed"), "inert"),
    (("--cibhash_path", "both", "--use_paired_aug_ntxent"), "inert"),
    (("--lambda_cibhash_ntxent", "1.0", "--cibhash_path", "both"), "paired_aug"),
    ((*BASE, "--cibhash_path", "both", "--disable_text_supervision"), "disable_text_supervision"),
    ((*BASE, "--cibhash_path", "notext", "--train_routing_mode", "codebook_mean"), "codebook_mean"),
    ((*BASE, "--cibhash_path", "notext", "--lambda_path_consistency", "0.1", "--text_dropout_p", "1.0"), "path_consistency"),
    ((*BASE, "--cibhash_path", "both", "--eval_routing_mode", "text_prototype"), "text_prototype"),
    ((*BASE, "--cibhash_path", "both", "--cibhash_notext_weight", "1.0"), "0 < --cibhash_notext_weight"),
])
def test_validator_refuses(argv, needle):
    with pytest.raises(ValueError, match=needle):
        _validate_cibhash_path_args(_args(*argv))


def test_loss_constructor_refuses_bad_values():
    with pytest.raises(ValueError):
        DNACodonHashLoss(SimpleNamespace(cibhash_path="both", cibhash_notext_weight=1.0))
    with pytest.raises(ValueError):
        DNACodonHashLoss(SimpleNamespace(cibhash_dynamic_tau_space="whitened"))


# ------------------------------------------------------------------ (6)
def test_main_calls_the_validator_after_the_text_code_kl_validator_and_before_the_model():
    tree = ast.parse(inspect.getsource(train_siglip2.main)); named: dict = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            named.setdefault(node.func.id, []).append(node.lineno)
    assert len(named.get("_validate_cibhash_path_args", [])) == 1
    me = named["_validate_cibhash_path_args"][0]
    assert min(named["_validate_text_code_kl_share_args"]) < me < min(named["set_random_seed"]) and me < min(named["SigLIP2SemanticOTModel"])
