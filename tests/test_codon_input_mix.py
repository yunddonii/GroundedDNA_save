"""(2026-11-29, stage T2CT) --codon_input_mix {top1, top2_weighted}.

CPU-only tests that drive the real parser, the real SigLIP2SemanticOTModel (fake CLIP shell, cached-feature path)
and the real trainer validator. Run with GDNA_NUM_SEMANTIC_PARTS=5 (the recipe's part count).

Pinned:
  (1) parser default top1, closed choices;
  (2) top1 is bit-identical to a model built without the attribute (state_dict and every forward output), and the
      flag adds no parameter or buffer;
  (3) quantiser: hand-computed rule W (stable order, k1 = assigned index, w1 = d2 / (d1 + d2), w1 = 1 only when
      d1 = d2 = 0; a row with fewer than two finite active codewords is REFUSED, never mixed or sent to top-1), slot 0
      untouched, mix built from the codebooks BEFORE this call's EMA write, assignment / STE token / EMA state identical
      to top1, dx/dz = I for the same upstream vector, no gradient to the codewords, weights or distances;
  (4) model: every codon-head call (image and text-DNA path, training and deployment) reads the mixed token of its
      slot, slot 0 reads the top-1 STE token, the mix is not vacuous;
  (5) validator: every refused combination raises with its flag; the real CURRENT / CPD commands + the flag pass;
      the trainer calls it before seeding;
  (6) D4 diagnostics: flag-on keys only, values equal to the forward / text codons, trainer columns with observed-row
      denominators, the log-column selection helper and its use in the epoch loop;
  (7) T4 args.txt round trip through the extraction tools' real parser (old args without the key -> top1).
"""
from __future__ import annotations

import ast
import glob
import inspect
import os
import shlex
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

import model_siglip2 as model_module
import train_siglip2
from config import Config
from model_siglip2 import NUM_SEMANTIC_PARTS, SigLIP2SemanticOTModel, validate_codon_input_mix_args

_D_PROJ = 4
_H_VIS = 6
_B = 8
_N = 3
TCX_CMDS = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10/stageTCX/cmds"


class _FakeClip(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_hidden_dim = _H_VIS
        self.text_hidden_dim = _D_PROJ
        self.projection_dim = _D_PROJ
        core = nn.Module()
        core.visual_projection = nn.Linear(_H_VIS, _D_PROJ, bias=False)
        core.logit_scale = nn.Parameter(torch.tensor(0.0))
        core.vision_model = nn.Identity()
        core.text_model = nn.Identity()
        self.model = core

    @property
    def vision_model(self) -> nn.Module:
        return self.model.vision_model

    @property
    def text_model(self) -> nn.Module:
        return self.model.text_model


def _model_args(**overrides) -> SimpleNamespace:
    values = {
        "device": torch.device("cpu"), "batch_size": _B, "backbone_type": "clip", "clip_backbone": "fake",
        "d_model": 6, "num_semantic_parts": NUM_SEMANTIC_PARTS, "num_codebooks": NUM_SEMANTIC_PARTS,
        "codebook_size": 4, "num_codons_per_codebook": 3, "codebook_update": "ema", "freeze_backbone": True,
        "router_type": "sinkhorn", "c_global_source": "siglip2_global", "disable_text_supervision": False,
        "lambda_text_hash_ntxent": 0.05, "lambda_xmodal_commit": 0.05, "use_gumbel_softmax": False,
        "disable_global_gate": True, "hash_target_mode": "siglip_cos", "lambda_hash": 0.0, "lambda_hash_hard": 0.0,
        "lambda_vq": 0.0, "lambda_quant": 0.0, "lambda_anchor": 0.0, "lambda_dna": 0.0, "lambda_bu": 0.0,
        "lambda_wasserstein": 0.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _build(args, seed: int = 0, train: bool = True) -> SigLIP2SemanticOTModel:
    torch.manual_seed(seed)
    with mock.patch.object(model_module, "build_clip_backbone", return_value=_FakeClip()):
        m = SigLIP2SemanticOTModel(args)
    return m.train() if train else m.eval()


def _inputs(seed: int = 1234) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"cached_visual_tokens_raw": torch.randn(_B, _N, _H_VIS, generator=g),
            "cached_visual_global": torch.randn(_B, _D_PROJ, generator=g),
            "cached_text_part_raw": torch.randn(_B, NUM_SEMANTIC_PARTS, _D_PROJ, generator=g)}


def _forward(model, inputs, *, with_text: bool, seed: int = 7) -> dict:
    torch.manual_seed(seed)
    return model(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                 cached_visual_tokens_raw=inputs["cached_visual_tokens_raw"],
                 cached_visual_global=inputs["cached_visual_global"],
                 cached_text_part_raw=inputs["cached_text_part_raw"] if with_text else None,
                 cached_has_text=torch.full((_B,), bool(with_text), dtype=torch.bool))


def _assert_same_tree(a, b, path="out") -> int:
    n = 0
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype, path
        assert torch.equal(a, b), path
        return 1
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), (path, set(a) ^ set(b))
        for k in a:
            n += _assert_same_tree(a[k], b[k], f"{path}[{k!r}]")
        return n
    if isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            n += _assert_same_tree(x, y, f"{path}[{i}]")
        return n
    assert a == b, path
    return 0


def _hand_rule(z, codebooks, active):
    """Reference implementation of T2C rule W, written independently of the quantiser."""
    d = ((z.unsqueeze(2) - codebooks.unsqueeze(0)) ** 2).sum(-1)
    d = d.masked_fill(~active.unsqueeze(0), float("inf"))
    B, M, K = d.shape
    out = z.clone()
    w1s, k1s, k2s = torch.ones(B, M - 1), torch.zeros(B, M - 1, dtype=torch.long), torch.zeros(B, M - 1, dtype=torch.long)
    for b in range(B):
        for m in range(1, M):
            row = d[b, m].tolist()
            order = sorted(range(K), key=lambda k: (row[k], k))
            k1, k2 = order[0], order[1]
            d1, d2 = max(row[k1], 0.0) ** 0.5, max(row[k2], 0.0) ** 0.5
            assert d2 != float("inf"), "reference: production refuses rows with < 2 finite active codewords"
            w1 = 1.0 if d1 + d2 == 0 else d2 / (d1 + d2)
            mix = w1 * codebooks[m, k1] + (1 - w1) * codebooks[m, k2]
            out[b, m] = mix
            w1s[b, m - 1], k1s[b, m - 1], k2s[b, m - 1] = w1, k1, k2
    return out, w1s, k1s, k2s


# ------------------------------------------------------------------ (1) parser

def test_parser_default_and_choices():
    p = Config.build_parser()
    assert p.parse_args([]).codon_input_mix == "top1"
    assert p.parse_args(["--codon_input_mix", "top2_weighted"]).codon_input_mix == "top2_weighted"
    with pytest.raises(SystemExit):
        p.parse_args(["--codon_input_mix", "concat"])


# ------------------------------------------------------- (2) default identity

@pytest.mark.parametrize("train", [True, False])
@pytest.mark.parametrize("with_text", [True, False])
def test_top1_is_bit_identical_to_a_model_without_the_attribute(train, with_text):
    inputs = _inputs()
    legacy = _build(_model_args(), train=train)
    flagged = _build(_model_args(codon_input_mix="top1"), train=train)
    assert legacy.codon_input_mix == "top1" and legacy.quantizer.codon_top2_mix is False
    sa, sb = legacy.state_dict(), flagged.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    a, b = _forward(legacy, inputs, with_text=with_text), _forward(flagged, inputs, with_text=with_text)
    assert "codon_mix_w1" not in a
    assert _assert_same_tree(a, b) > 20


def test_flag_adds_no_parameter_or_buffer():
    a = _build(_model_args())
    b = _build(_model_args(codon_input_mix="top2_weighted"))
    assert list(a.state_dict()) == list(b.state_dict())
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


# ------------------------------------------------------------ (3) quantiser

def _quantizer(train: bool):
    m = _build(_model_args(codon_input_mix="top2_weighted"), train=train)
    return m.quantizer


def test_quantizer_mix_equals_the_hand_rule_in_eval():
    q = _quantizer(train=False)
    z = torch.randn(_B, NUM_SEMANTIC_PARTS, 6, generator=torch.Generator().manual_seed(3))
    cb = q.get_effective_codebooks().detach().clone()
    act = q.get_effective_active_mask().clone()
    out = q(z)
    ref, w1, k1, k2 = _hand_rule(z, cb, act)
    assert torch.equal(out["codebook_indices"][:, 1:], k1)
    assert torch.equal(out["codon_mix_k2"], k2)
    assert torch.allclose(out["codon_mix_w1"].double(), w1.double(), atol=1e-6, rtol=0)
    assert torch.allclose(out["quantized_tokens_codon"][:, 1:], ref[:, 1:], atol=1e-5, rtol=0)
    assert torch.equal(out["quantized_tokens_codon"][:, :1], out["quantized_tokens"][:, :1])
    assert (out["codon_mix_w1"] < 1).any() and (out["codon_mix_w1"] >= 0.5 - 1e-6).all()
    assert not torch.allclose(out["quantized_tokens_codon"][:, 1:], out["quantized_tokens"][:, 1:])


def test_quantizer_mix_uses_the_codebooks_before_this_calls_ema_write():
    q = _quantizer(train=True)
    z = torch.randn(_B, NUM_SEMANTIC_PARTS, 6, generator=torch.Generator().manual_seed(4))
    cb_before = q.get_effective_codebooks().detach().clone()
    act = q.get_effective_active_mask().clone()
    out = q(z)
    cb_after = q.get_effective_codebooks().detach().clone()
    assert not torch.equal(cb_before, cb_after), "fixture: the EMA write must change the codebooks"
    ref_before, _, _, _ = _hand_rule(z, cb_before, act)
    ref_after, _, _, _ = _hand_rule(z, cb_after, act)
    assert torch.allclose(out["quantized_tokens_codon"][:, 1:], ref_before[:, 1:], atol=1e-5, rtol=0)
    assert not torch.allclose(out["quantized_tokens_codon"][:, 1:], ref_after[:, 1:], atol=1e-5, rtol=0)


def test_assignment_ste_token_and_ema_state_are_unchanged_by_the_flag():
    z = torch.randn(_B, NUM_SEMANTIC_PARTS, 6, generator=torch.Generator().manual_seed(5))
    q_off = _build(_model_args(), train=True).quantizer
    q_on = _quantizer(train=True)
    o_off, o_on = q_off(z.clone()), q_on(z.clone())
    for k in ("quantized_tokens", "quantized_tokens_raw", "codebook_indices", "codebook_distances"):
        assert torch.equal(o_off[k], o_on[k]), k
    for (ka, va), (kb, vb) in zip(q_off.state_dict().items(), q_on.state_dict().items()):
        assert ka == kb and torch.equal(va, vb), ka


def test_gradient_to_z_is_the_top1_straight_through_identity():
    """(supervision T2) same upstream vector a -> the same VJP a for the mixed and the top-1 token (dx/dz = I);
    this does not claim that two different total losses have the same gradient."""
    g = torch.Generator().manual_seed(6)
    z0 = torch.randn(_B, NUM_SEMANTIC_PARTS, 6, generator=g)
    a = torch.randn(_B, NUM_SEMANTIC_PARTS, 6, generator=g)
    q_on = _quantizer(train=False)
    q_off = _build(_model_args(), train=False).quantizer
    z_on, z_off = z0.clone().requires_grad_(True), z0.clone().requires_grad_(True)
    (q_on(z_on)["quantized_tokens_codon"] * a).sum().backward()
    (q_off(z_off)["quantized_tokens"] * a).sum().backward()
    assert torch.equal(z_on.grad, a) and torch.equal(z_off.grad, a)


def test_fewer_than_two_active_codewords_is_refused():
    """(supervision T1) rule W needs two finite active candidates; no silent top-1 fallback."""
    q = _quantizer(train=False)
    with torch.no_grad():
        mask = torch.zeros_like(q.get_effective_active_mask())
        mask[:, 0] = True
    z = torch.randn(_B, NUM_SEMANTIC_PARTS, 6, generator=torch.Generator().manual_seed(8))
    with mock.patch.object(type(q), "get_effective_active_mask", return_value=mask):
        with pytest.raises(RuntimeError, match="fewer than two finite active codewords"):
            q(z)


def test_inactive_codewords_are_never_the_second_candidate():
    q = _quantizer(train=False)
    cb = q.get_effective_codebooks().detach()
    with torch.no_grad():
        mask = torch.ones_like(q.get_effective_active_mask())
        mask[:, 1] = False                                                 # codeword 1 inactive in every slot
    z = cb[:, 1, :].unsqueeze(0).repeat(_B, 1, 1).clone() + 1e-3           # nearest to the INACTIVE codeword 1
    with mock.patch.object(type(q), "get_effective_active_mask", return_value=mask):
        out = q(z)
    assert not (out["codebook_indices"][:, 1:] == 1).any() and not (out["codon_mix_k2"] == 1).any()
    ref, w1, k1, k2 = _hand_rule(z, cb, mask)
    assert torch.equal(out["codon_mix_k2"], k2)


def test_no_gradient_reaches_the_codebook_through_the_mixed_path():
    """(supervision T2) the mixed head input passes dx/dz = I and nothing to the codewords, weights or distances."""
    q = _quantizer(train=False)
    leaf = q.get_effective_codebooks().detach().clone().requires_grad_(True)
    z = torch.randn(_B, NUM_SEMANTIC_PARTS, 6, generator=torch.Generator().manual_seed(9)).requires_grad_(True)
    a = torch.randn(_B, NUM_SEMANTIC_PARTS, 6, generator=torch.Generator().manual_seed(10))
    with mock.patch.object(type(q), "get_effective_codebooks", return_value=leaf):
        out = q(z)
    (out["quantized_tokens_codon"] * a).sum().backward()
    assert leaf.grad is None or torch.count_nonzero(leaf.grad) == 0
    assert torch.equal(z.grad, a)


def test_ties_keep_k1_equal_to_the_assigned_index():
    q = _quantizer(train=False)
    cb = q.get_effective_codebooks().detach()
    z = cb[:, 1, :].unsqueeze(0).repeat(_B, 1, 1).clone()            # distance 0 to codeword 1 in every slot
    with torch.no_grad():
        q.codebooks.data[:, 2, :] = q.codebooks.data[:, 1, :]          # exact tie between codewords 1 and 2
    out = q(z)
    assert torch.equal(out["codebook_indices"][:, 1:], torch.ones(_B, NUM_SEMANTIC_PARTS - 1, dtype=torch.long))
    assert torch.equal(out["codon_mix_k2"], torch.full((_B, NUM_SEMANTIC_PARTS - 1), 2, dtype=torch.long))
    assert torch.equal(out["codon_mix_w1"], torch.ones_like(out["codon_mix_w1"]))   # d1 = d2 = 0


# ----------------------------------------------------------------- (4) model

def _record_heads(model):
    calls = []
    hooks = [h.register_forward_pre_hook(lambda mod, args, kw, m=m: calls.append((m, args[0].detach().clone())),
                                         with_kwargs=True)
             for m, h in enumerate(model.codon_heads)]
    q_calls = []
    orig = model.quantizer.forward

    def rec(x):
        o = orig(x)
        q_calls.append({k: (v.detach().clone() if isinstance(v, torch.Tensor) else v) for k, v in o.items()})
        return o
    return calls, q_calls, hooks, rec


@pytest.mark.parametrize("train,with_text", [(True, True), (False, False), (False, True)])
def test_every_codon_head_call_reads_the_mixed_token_of_its_quantiser_call(train, with_text):
    model = _build(_model_args(codon_input_mix="top2_weighted"), train=train)
    calls, q_calls, hooks, rec = _record_heads(model)
    with mock.patch.object(model.quantizer, "forward", side_effect=rec):
        out = _forward(model, _inputs(), with_text=with_text)
    for h in hooks:
        h.remove()
    assert len(q_calls) >= 1 and len(calls) == NUM_SEMANTIC_PARTS * len(q_calls), (len(calls), len(q_calls))
    differs = 0
    for i, qc in enumerate(q_calls):
        for m in range(NUM_SEMANTIC_PARTS):
            mm, x = calls[i * NUM_SEMANTIC_PARTS + m]
            assert mm == m
            assert torch.equal(x, qc["quantized_tokens_codon"][:, m]), (i, m)
            if m == 0:
                assert torch.equal(x, qc["quantized_tokens"][:, 0])
            else:
                differs += int(not torch.equal(x, qc["quantized_tokens"][:, m]))
    assert differs > 0, "vacuous: the mix never changed a local codon-head input"
    assert out["codon_mix_w1"].shape == (_B, NUM_SEMANTIC_PARTS - 1)


def test_top1_model_heads_read_the_top1_ste_token():
    """Negative control for the test above: with top1 every head call reads quantized_tokens."""
    model = _build(_model_args(), train=True)
    calls, q_calls, hooks, rec = _record_heads(model)
    with mock.patch.object(model.quantizer, "forward", side_effect=rec):
        _forward(model, _inputs(), with_text=True)
    for h in hooks:
        h.remove()
    assert len(calls) == NUM_SEMANTIC_PARTS * len(q_calls)
    for i, qc in enumerate(q_calls):
        assert "quantized_tokens_codon" not in qc
        for m in range(NUM_SEMANTIC_PARTS):
            assert torch.equal(calls[i * NUM_SEMANTIC_PARTS + m][1], qc["quantized_tokens"][:, m])


# ------------------------------------------------------------- (5) validator

@pytest.mark.parametrize("override,needle", [
    ({"disable_global_gate": False}, "disable_global_gate"),
    ({"codon_input_source": "routed"}, "codon_input_source"),
    ({"codon_residual_gamma": 0.1}, "codon_residual_gamma"),
    ({"codon_text_anchor": True}, "codon_text_anchor"),
    ({"codon_head_hidden_dim": 8}, "codon_head_hidden_dim"),
    ({"codon_chunk_layernorm": True}, "codon_chunk_layernorm"),
    ({"use_gumbel_softmax": True}, "Gumbel"),
    ({"codon_bihalf": "codeword"}, "codon_bihalf"),
    ({"vq_distance_mode": "cosine"}, "vq_distance_mode"),
    ({"codebook_update": "gradient"}, "codebook_update"),
    ({"vq_bypass_epochs": 2}, "vq_bypass_epochs"),
    ({"quant_center_local": True}, "quant_center_local"),
    ({"pq_slot_subspace": True}, "pq_slot_subspace"),
    ({"u2_sphere_local": True}, "u2_sphere_local"),
    ({"local_residual_quant": True}, "local_residual_quant"),
    ({"concept_label_ema": True}, "concept_label_ema"),
    ({"concept_codebook_npz": "/x.npz"}, "concept_codebook_npz"),
    ({"u2_local_codebook_npz": "/x.npz"}, "u2_local_codebook_npz"),
    ({"codon_head_structure": "tree"}, "codon_head_structure"),
    ({"codon_head_structure": "per_position"}, "codon_head_structure"),
    ({"codon_position_specific_head": True}, "codon_position_specific_head"),
    ({"codon_position_specific_head_slots": "1,2"}, "codon_position_specific_head_slots"),
    ({"codon_full_linear": True}, "codon_full_linear"),
    ({"codon_position_residual_adapter": True}, "codon_position_residual_adapter"),
    ({"codon_residual_split": True}, "codon_residual_split"),
    ({"codon_residual_gate": True}, "codon_residual_gate"),
    ({"codon_chunk_interleave": True}, "codon_chunk_interleave"),
    ({"mm_ema": True}, "mm_ema"),
    ({"lambda_codeword_codon_sinkhorn": 0.1}, "codeword-level"),
    ({"lambda_text_codon_rel": 0.1}, "codeword-level"),
])
def test_validator_refuses(override, needle):
    with pytest.raises(ValueError, match=needle):
        validate_codon_input_mix_args(_model_args(codon_input_mix="top2_weighted", **override))
    validate_codon_input_mix_args(_model_args(codon_input_mix="top1", **override))     # top1 never refuses


def test_validator_refuses_an_unknown_mode():
    with pytest.raises(ValueError, match="top1 or top2_weighted"):
        validate_codon_input_mix_args(_model_args(codon_input_mix="concat"))


def _real_argv(path):
    toks = shlex.split(open(path).read())
    return toks[toks.index("train_siglip2.py") + 1:]


def test_real_current_and_cpd_commands_pass_with_the_flag():
    cmds = sorted(glob.glob(os.path.join(TCX_CMDS, "td1_*CPDXB_N59_s4[234].cmd")))
    assert len(cmds) == 9, cmds
    p = Config.build_parser()
    for c in cmds:
        argv = _real_argv(c)
        assert "--routing_plan_detach_pool" in argv
        cur = [t for t in argv if t != "--routing_plan_detach_pool"]            # CURRENT = CPD minus this token
        for base in (argv, cur):
            args = p.parse_args(base + ["--codon_input_mix", "top2_weighted"])
            validate_codon_input_mix_args(args)
            assert args.codon_input_mix == "top2_weighted"
            assert p.parse_args(base).codon_input_mix == "top1"


def test_trainer_validates_before_seeding():
    src = inspect.getsource(train_siglip2.main)
    tree = ast.parse(src)
    names = [n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    assert "validate_codon_input_mix_args" in names and "set_random_seed" in names
    assert src.index("validate_codon_input_mix_args(args)") < src.index("set_random_seed(")


# ------------------------------------------------------- (6) D4 diagnostics

def test_diagnostic_keys_exist_only_with_the_flag_and_match_the_forward_codons():
    inputs = _inputs()
    on = _build(_model_args(codon_input_mix="top2_weighted"), train=False)
    off = _build(_model_args(), train=False)
    o_on, o_off = _forward(on, inputs, with_text=False), _forward(off, inputs, with_text=False)
    assert not any(k.startswith("codon_mix_") for k in o_off)
    b_on, b_off = o_on["base_indices_per_codebook"], o_off["base_indices_per_codebook"]
    for m in range(1, NUM_SEMANTIC_PARTS):
        assert torch.allclose(o_on[f"codon_mix_img_w1_s{m}"], o_on["codon_mix_w1"][:, m - 1].mean())
        ref = (b_on[:, m] != b_off[:, m]).any(-1).float().mean()
        assert torch.equal(o_on[f"codon_mix_img_changed_s{m}"], ref), m
    assert not any(k.startswith("codon_mix_txt_") for k in o_on)      # eval: the text path does not run
    assert torch.equal(b_on[:, 0], b_off[:, 0])                         # global slot unchanged


def test_text_diagnostics_match_the_text_codons_in_training():
    seen = 0
    for seed in (1234, 1, 2, 3):          # the tiny fixture head changes a text codon rarely; pool four fixed inputs
        inputs = _inputs(seed)
        on = _build(_model_args(codon_input_mix="top2_weighted"), train=True)
        off = _build(_model_args(), train=True)
        o_on, o_off = _forward(on, inputs, with_text=True), _forward(off, inputs, with_text=True)
        t_on = o_on["text_continuous_code"].reshape(_B, NUM_SEMANTIC_PARTS, 3, 4).argmax(-1)
        t_off = o_off["text_continuous_code"].reshape(_B, NUM_SEMANTIC_PARTS, 3, 4).argmax(-1)
        for m in range(1, NUM_SEMANTIC_PARTS):
            ref = (t_on[:, m] != t_off[:, m]).any(-1).float().mean()
            assert torch.equal(o_on[f"codon_mix_txt_changed_s{m}"], ref), (seed, m)
            seen += int(ref > 0)
            assert 0.5 - 1e-6 <= float(o_on[f"codon_mix_txt_w1_s{m}"]) < 1.0
    assert seen > 0, "vacuous: the text mix never changed a codon"


def test_trainer_columns_and_denominators():
    base = _model_args()
    keys_off = train_siglip2._build_active_loss_types(base)
    keys_on = train_siglip2._build_active_loss_types(_model_args(codon_input_mix="top2_weighted"))
    new = [k for k in keys_on if k not in keys_off]
    assert keys_off == [k for k in keys_on if not k.startswith("codon_mix_")]
    assert len(new) == 16 and all(k.startswith("codon_mix_") for k in new)
    assert all(train_siglip2._is_r7_diag(k) for k in new)
    sums, counts = {k: 0.0 for k in new}, {}
    train_siglip2._epoch_accumulate(sums, counts, new[0], torch.tensor(0.6), 64)
    train_siglip2._epoch_accumulate(sums, counts, new[0], torch.tensor(0.8), 32)
    train_siglip2._epoch_accumulate(sums, counts, new[1], None, 64)        # not observed in this batch
    m = train_siglip2._epoch_means(sums, counts, 10_000, new)
    assert abs(m[new[0]] - (0.6 * 64 + 0.8 * 32) / 96) < 1e-6          # observed rows (not the dataset length); float32 inputs
    assert m[new[1]] != m[new[1]]                                       # NaN when never observed


def test_log_column_value_selects_the_model_output_for_diagnostic_prefixes():
    out = {k: f"out:{k}" for k in ("routing_x", "bidirectional_x", "soft_grounded_x", "cosine_grounded_x", "codon_mix_img_w1_s1",
                                   "loss_vq")}
    loss = {k: f"loss:{k}" for k in out}
    for k in ("routing_x", "bidirectional_x", "soft_grounded_x", "cosine_grounded_x", "codon_mix_img_w1_s1"):
        assert train_siglip2._log_column_value(k, out, loss) == f"out:{k}"
    assert train_siglip2._log_column_value("loss_vq", out, loss) == "loss:loss_vq"     # every other key: the loss dict
    assert train_siglip2._log_column_value("codon_mix_txt_w1_s1", out, loss) is None   # not observed -> None


def test_the_epoch_loop_uses_the_helper():
    src = inspect.getsource(train_siglip2.main)
    i = src.index("v = _log_column_value(k, out, loss_dict)")
    j = src.index("_epoch_accumulate(result, _r7_counts, k, v, B)")
    assert 0 < j - i < 200


# ---------------------------------------------- (7) args.txt round trip (T4)

_LOADER = r'''
import sys
sys.path.insert(0, "/home/yschoi/gdna_textdiag/scripts")
from slot_role_probe import parse_args_txt
ns = parse_args_txt(sys.argv[1])
print(repr(getattr(ns, "codon_input_mix", "ABSENT")))
'''
_REAL_OLD_ARGS = ("/home/yschoi/GroundedDNA/result/261031+mscoco_setting1_td1_coco_V6c1fK64apG0PSLT10W15_N44_s42"
                  "+bs+64+e+60+proj_lr+0.001/args.txt")


def _load_with_the_extraction_parser(path):
    import subprocess, sys as _sys
    r = subprocess.run([_sys.executable, "-c", _LOADER, path], capture_output=True, text=True, timeout=300,
                       env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout.strip().splitlines()[-1]


def test_old_args_without_the_key_read_as_top1():
    assert _load_with_the_extraction_parser(_REAL_OLD_ARGS) == "'ABSENT'"
    ns = SimpleNamespace(**{k: v for k, v in vars(_model_args()).items()})
    assert not hasattr(ns, "codon_input_mix")
    m = _build(ns, train=False)
    assert m.codon_input_mix == "top1" and m.quantizer.codon_top2_mix is False


def test_new_args_written_by_the_trainer_round_trip(tmp_path):
    obj = SimpleNamespace(save_log_path=str(tmp_path) + "/", codon_input_mix="top2_weighted", random_seed=42)
    Config.print_info(obj)                                        # the trainer's own args.txt writer
    assert _load_with_the_extraction_parser(str(tmp_path / "args.txt")) == "'top2_weighted'"
    obj2 = SimpleNamespace(save_log_path=str(tmp_path / "b") + "/", codon_input_mix="top1")
    os.makedirs(obj2.save_log_path)
    Config.print_info(obj2)
    assert _load_with_the_extraction_parser(os.path.join(obj2.save_log_path, "args.txt")) == "'top1'"
