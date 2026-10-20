"""(2026-10-13, Stage PD) --free_router / --lambda_plan_distill / --free_router_freeze_epoch.

CPU only. Real parser, real model (fake CLIP shell, cached path), real DNACodonHashLoss, real trainer helpers.

Pinned:
  (1) parser defaults and closed choices;
  (2) building the student consumes no global RNG and leaves every shared parameter identical;
  (3) default model: no student, the new output keys are None;
  (4) the caption-routed training forward is unchanged by the student (every pre-existing output leaf equal);
  (5) deployment (no captions) routes with the student's anchors (the router receives exactly them);
  (6) stage 1: a second router call with DETACHED keys, the student's anchors and no part mask;
  (7) the plan-distillation loss reaches only the student; (8) no other loss reaches it;
  (9) the loss equals a hand computation (masked rows and patches excluded; 0 for equal plans; total += lambda * loss);
  (10) stage 2: training routes with the frozen student, captions still produce the text path, no distillation,
       and an Adam step that had student state from stage 1 leaves the student bit-identical;
  (11) the setter refuses a model without a student; (12) the per-epoch switch helper;
  (13) the validator truth table; (14) main() calls it right after the cibhash validator and before the model;
  (15) a checkpoint round trip restores the student.
"""
from __future__ import annotations

import ast
import inspect

import pytest
import torch

import model_siglip2 as MS
import train_siglip2
from config import Config
from loss_siglip2 import DNACodonHashLoss
from train_siglip2 import _free_router_enter_stage2, _validate_free_router_args

from tests.test_train_routing_mode import _B, _N, _assert_same_tree, _build, _forward, _inputs, _model_args  # noqa: E402

_L = MS.NUM_LOCAL_PARTS
_NEW = ("free_plan_premask", "free_plan_agree", "free_anchor_tokens", "free_teacher_anchors")


def _args(*argv: str):
    return Config.build_parser().parse_args(list(argv))


def _margs(**kw):
    base = dict(axis_center="anchors", routing_adaptive_topp=True,
                routing_adaptive_topp_min=0.6, routing_adaptive_topp_max=0.95)
    base.update(kw)
    return _model_args(**base)


def _crit(*argv: str) -> DNACodonHashLoss:
    return DNACodonHashLoss(_args("--hash_target_mode", "siglip_cos", *argv))


def _record_router(model):
    calls = []
    orig = model.router.forward

    def rec(**kw):
        calls.append(kw)
        return orig(**kw)
    model.router.forward = rec
    return calls


# ------------------------------------------------------------------ (1) parser
def test_parser_defaults_and_choices():
    a = _args()
    assert a.free_router == "none" and a.free_router_freeze_epoch == 0 and a.lambda_plan_distill == 0.0
    assert _args("--free_router", "anchors").free_router == "anchors"
    with pytest.raises(SystemExit):
        _args("--free_router", "mlp")


# ------------------------------------------------------------------ (2) RNG neutrality
def test_student_consumes_no_global_rng_and_shared_parameters_are_identical():
    m0 = _build(_margs(), seed=0); r0 = torch.rand(5)
    m1 = _build(_margs(free_router="anchors"), seed=0); r1 = torch.rand(5)
    assert torch.equal(r0, r1)
    sd0, sd1 = m0.state_dict(), m1.state_dict()
    extra = set(sd1) - set(sd0)
    assert set(sd0) <= set(sd1) and extra and all(k.startswith("free_router.") for k in extra)
    for k in sd0:
        assert torch.equal(sd0[k], sd1[k]), k


# ------------------------------------------------------------------ (3) default model
def test_default_model_has_no_student_and_the_new_keys_are_none():
    m0 = _build(_margs(), seed=0)
    assert m0.free_router is None and m0._free_router_stage2 is False
    out = _forward(m0, _inputs(), with_text=True)
    assert all(out[k] is None for k in _NEW)
    m0.eval(); out = _forward(m0, _inputs(), with_text=False)
    assert out["routing_mode"] == "codebook_mean" and all(out[k] is None for k in _NEW)


# ------------------------------------------------------------------ (4) caption path unchanged
def test_caption_routed_forward_is_unchanged_by_the_student():
    m0 = _build(_margs(), seed=0); m1 = _build(_margs(free_router="anchors"), seed=0)
    inp = _inputs()
    o0, o1 = _forward(m0, inp, with_text=True), _forward(m1, inp, with_text=True)
    assert o1["routing_mode"] == "text"
    n = 0
    for k in o0:
        if k not in _NEW:
            n += _assert_same_tree(o0[k], o1[k], k)
    assert n > 20
    assert tuple(o1["free_plan_premask"].shape) == (_B, _N, _L) and torch.isfinite(o1["free_plan_premask"]).all()
    assert tuple(o1["free_plan_agree"].shape) == (_B,)


# ------------------------------------------------------------------ (5) deployment uses the student
def test_deployment_routes_with_the_student_anchors():
    m1 = _build(_margs(free_router="anchors"), seed=0).eval()
    calls = _record_router(m1)
    out = _forward(m1, _inputs(), with_text=False)
    assert out["routing_mode"] == "free_router" and len(calls) == 1
    fa = out["free_anchor_tokens"]
    assert torch.equal(calls[0]["text_part_tokens"], fa.detach()) and calls[0]["part_mask"] is None
    assert out["free_plan_premask"] is None            # no teacher without captions
    m0 = _build(_margs(), seed=0).eval()
    o0 = _forward(m0, _inputs(), with_text=False)
    assert not torch.equal(o0["local_routing_matrix"], out["local_routing_matrix"])


# ------------------------------------------------------------------ (6) stage 1: second router call
def test_stage1_training_makes_a_second_router_call_with_detached_keys():
    m1 = _build(_margs(free_router="anchors"), seed=0)
    calls = _record_router(m1)
    out = _forward(m1, _inputs(), with_text=True)
    assert len(calls) == 2
    teacher, student = calls
    assert not torch.equal(teacher["text_part_tokens"], student["text_part_tokens"])
    assert student["visual_tokens"].requires_grad is False and teacher["visual_tokens"].requires_grad is True
    assert student["text_part_tokens"].requires_grad is True and student["part_mask"] is None
    assert torch.equal(student["visual_tokens"], teacher["visual_tokens"].detach())
    assert torch.equal(student["text_part_tokens"], out["free_anchor_tokens"])


# ------------------------------------------------------------------ (7)/(8) gradient isolation
def test_plan_distillation_reaches_only_the_student():
    m1 = _build(_margs(free_router="anchors"), seed=0)
    out = _forward(m1, _inputs(), with_text=True)
    res = _crit("--lambda_plan_distill", "1.0")(outputs=out, outputs_notext=None, epoch=0)
    loss = res["loss_plan_distill"]
    assert float(loss) > 0.0
    loss.backward()
    hit = [n for n, p in m1.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0]
    assert hit and all(n.startswith("free_router.") for n in hit)


def test_no_other_loss_reaches_the_student_in_stage1_or_on_caption_free_forwards():
    m1 = _build(_margs(free_router="anchors"), seed=0)
    out = _forward(m1, _inputs(), with_text=True)
    res = _crit()(outputs=out, outputs_notext=None, epoch=0)
    assert float(res["loss_plan_distill"]) == 0.0
    res["loss"].backward()
    assert any(p.grad is not None for n, p in m1.named_parameters() if not n.startswith("free_router."))
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in m1.free_router.parameters())
    out_nt = _forward(m1, _inputs(), with_text=False)          # training mode, no captions
    assert out_nt["routing_mode"] == "free_router"
    (out_nt["semantic_visual_tokens"].sum() + out_nt["local_routing_matrix"].sum()).backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in m1.free_router.parameters())


# ------------------------------------------------------------------ (9) hand computation
def test_loss_matches_a_hand_computation_with_masks():
    m1 = _build(_margs(free_router="anchors"), seed=0)
    out = dict(_forward(m1, _inputs(), with_text=True))
    g = torch.Generator().manual_seed(3)
    t = torch.rand(_B, _N, _L, generator=g); s = torch.rand(_B, _N, _L, generator=g)
    t[0, 1] = 0.0                                              # a patch without teacher mass
    has = torch.tensor([True, True, False, True])              # a row without a caption
    out.update(routing_matrix_premask=t, free_plan_premask=s, has_text_mask=has)
    crit = _crit("--lambda_plan_distill", "2.0")
    got = crit(outputs=out, outputs_notext=None, epoch=0)
    vals = []
    for b in range(_B):
        for n in range(_N):
            if not has[b] or t[b, n].sum() <= 0:
                continue
            pt, ps = t[b, n] / t[b, n].sum(), s[b, n] / s[b, n].sum()
            vals.append(float((pt * (pt.log() - ps.log())).sum()))
    assert len(vals) == (_B - 1) * _N - 1
    assert abs(float(got["loss_plan_distill"]) - sum(vals) / len(vals)) < 1e-5
    out.update(free_plan_premask=t.clone() * 3.0)              # same rows up to scale -> 0
    assert abs(float(crit(outputs=out, outputs_notext=None, epoch=0)["loss_plan_distill"])) < 1e-6
    out.update(free_plan_premask=s)
    off = _crit()(outputs=out, outputs_notext=None, epoch=0)
    assert abs(float(got["loss"]) - float(off["loss"]) - 2.0 * float(got["loss_plan_distill"])) < 1e-4


# ------------------------------------------------------------------ (10) stage 2
def test_stage2_routes_training_with_the_frozen_student_and_adam_leaves_it_unchanged():
    m1 = _build(_margs(free_router="anchors"), seed=0)
    opt = torch.optim.Adam([p for p in m1.parameters() if p.requires_grad], lr=1e-2)
    crit = _crit("--lambda_plan_distill", "1.0")
    out = _forward(m1, _inputs(), with_text=True)                 # stage-1 step: student gets Adam state
    opt.zero_grad(); crit(outputs=out, outputs_notext=None, epoch=0)["loss"].backward(); opt.step()
    assert any(len(opt.state[p]) > 0 for p in m1.free_router.parameters())
    m1.set_free_router_stage2(True)
    assert all(not p.requires_grad and p.grad is None for p in m1.free_router.parameters())
    before = {n: p.detach().clone() for n, p in m1.named_parameters()}
    calls = _record_router(m1)
    out2 = _forward(m1, _inputs(seed=99), with_text=True)
    assert out2["routing_mode"] == "free_router" and len(calls) == 1
    assert out2["text_part_tokens"] is not None and out2["free_plan_premask"] is None
    opt.zero_grad(); crit(outputs=out2, outputs_notext=None, epoch=1)["loss"].backward(); opt.step()
    for n, p in m1.free_router.named_parameters():
        assert torch.equal(p.detach(), before["free_router." + n]), n
    assert any(not torch.equal(p.detach(), before[n]) for n, p in m1.named_parameters() if not n.startswith("free_router."))


# ------------------------------------------------------------------ (11)/(12) setter and switch helper
def test_setter_refuses_a_model_without_a_student():
    m0 = _build(_margs(), seed=0)
    with pytest.raises(RuntimeError, match="without --free_router"):
        m0.set_free_router_stage2(True)
    m0.set_free_router_stage2(False)


def test_switch_helper_enters_stage2_once_at_the_freeze_epoch():
    a = _args("--free_router", "anchors", "--lambda_plan_distill", "1.0", "--free_router_freeze_epoch", "2")
    m1 = _build(_margs(free_router="anchors"), seed=0)
    assert [_free_router_enter_stage2(m1, e, a) for e in range(5)] == [False, False, True, False, False]
    assert m1._free_router_stage2 is True
    m2 = _build(_margs(free_router="anchors"), seed=0)
    a0 = _args("--free_router", "anchors", "--lambda_plan_distill", "1.0")
    assert not any(_free_router_enter_stage2(m2, e, a0) for e in range(5)) and m2._free_router_stage2 is False
    m0 = _build(_margs(), seed=0)
    assert not any(_free_router_enter_stage2(m0, e, a) for e in range(5))


# ------------------------------------------------------------------ (13) validator
_OK = ("--free_router", "anchors", "--lambda_plan_distill", "1.0")


@pytest.mark.parametrize("argv", [
    (),
    _OK,
    _OK + ("--free_router_freeze_epoch", "20", "--stop_after_epoch", "39"),
    _OK + ("--text_code_kl_path", "notext", "--lambda_text_code_kl", "0.1"),
])
def test_validator_accepts(argv):
    _validate_free_router_args(_args(*argv))


@pytest.mark.parametrize("argv,match", [
    (("--lambda_plan_distill", "1.0"), "requires --free_router anchors"),
    (("--free_router_freeze_epoch", "3"), "requires --free_router anchors"),
    (("--free_router", "anchors"), "untrained student"),
    (_OK + ("--free_router_freeze_epoch", "39", "--stop_after_epoch", "39"), "no stage 2"),
    (_OK + ("--free_router_freeze_epoch", "-1"), ">= 0"),
    (_OK + ("--train_routing_mode", "codebook_mean"), "train_routing_mode"),
    (_OK + ("--disable_text_supervision",), "disable_text_supervision"),
    (_OK + ("--anchor_mix",), "anchor_mix"),
    (_OK + ("--use_null_centroid",), "use_null_centroid"),
    (_OK + ("--route_global_text",), "route_global_text"),
    (_OK + ("--routing_mass_alpha", "0.5"), "routing_mass_alpha"),
    (_OK + ("--lambda_path_consistency", "0.1"), "lambda_path_consistency"),
    (_OK + ("--free_router_freeze_epoch", "5", "--stop_after_epoch", "39", "--text_code_kl_path", "notext",
            "--lambda_text_code_kl", "0.1"), "text_code_kl_path notext"),
])
def test_validator_refuses(argv, match):
    with pytest.raises(ValueError, match=match):
        _validate_free_router_args(_args(*argv))


# ------------------------------------------------------------------ (14) call order
def test_main_calls_the_validator_after_the_cibhash_validator_and_before_the_model():
    tree = ast.parse(inspect.getsource(train_siglip2.main)); named: dict = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            named.setdefault(node.func.id, []).append(node.lineno)
    assert len(named.get("_validate_free_router_args", [])) == 1
    me = named["_validate_free_router_args"][0]
    assert min(named["_validate_cibhash_path_args"]) < me < min(named["set_random_seed"]) and me < min(named["SigLIP2SemanticOTModel"])


# ------------------------------------------------------------------ (15) checkpoint round trip
def test_checkpoint_round_trip_restores_the_student():
    m1 = _build(_margs(free_router="anchors"), seed=0)
    with torch.no_grad():
        for p in m1.free_router.parameters():
            p.add_(0.1 * torch.randn_like(p))
    sd = m1.state_dict()
    m2 = _build(_margs(free_router="anchors"), seed=0)
    assert not torch.equal(m2.free_router.queries, m1.free_router.queries)
    missing, unexpected = m2.load_state_dict(sd, strict=True), None
    m1.eval(); m2.eval()
    o1, o2 = _forward(m1, _inputs(), with_text=False), _forward(m2, _inputs(), with_text=False)
    assert torch.equal(o1["local_routing_matrix"], o2["local_routing_matrix"])


# ------------------------------------------------------------------ (16) extraction accepts the student routing
class _Rows(torch.utils.data.Dataset):
    def __init__(self, inp):
        self.inp = inp

    def __len__(self):
        return self.inp["cached_visual_tokens_raw"].shape[0]

    def __getitem__(self, i):
        return {"cached_visual_tokens_raw": self.inp["cached_visual_tokens_raw"][i],
                "cached_visual_global": self.inp["cached_visual_global"][i],
                "label": torch.tensor([1, 0, 1])}


def test_extraction_encodes_with_the_student_routing_and_matches_the_deployment_forward():
    from extraction_siglip2 import encode_split
    m1 = _build(_margs(free_router="anchors"), seed=0).eval()
    inp = _inputs()
    loader = torch.utils.data.DataLoader(_Rows(inp), batch_size=_B, shuffle=False)
    ext = encode_split(m1, loader, "cpu", split_name="t")
    out = _forward(m1, inp, with_text=False)
    assert out["routing_mode"] == "free_router"
    assert (ext["base_indices"] == out["base_indices"].numpy()).all()


# ------------------------------------------------------------------ (17) the trainer's no-text check accepts the student routing
def test_trainer_no_text_check_accepts_the_student_routing_mode():
    m1 = _build(_margs(free_router="anchors"), seed=0)
    out = _forward(m1, _inputs(), with_text=False)        # training mode, caption-free (the K1d0 / path-consistency forward)
    assert out["routing_mode"] == "free_router"
    assert out["routing_mode"] in train_siglip2._DEPLOYMENT_ROUTING_MODES
    assert "text" not in train_siglip2._DEPLOYMENT_ROUTING_MODES
    src = inspect.getsource(train_siglip2.main)
    assert 'out_notext.get("routing_mode") not in _DEPLOYMENT_ROUTING_MODES' in src


# ------------------------------------------------------------------ (18)-(20) --plan_distill_target postmask (2026-10-14)
def test_parser_default_target_is_premask():
    assert _args().plan_distill_target == "premask"
    assert _args("--plan_distill_target", "postmask").plan_distill_target == "postmask"
    with pytest.raises(SystemExit):
        _args("--plan_distill_target", "both")


def test_postmask_target_is_the_pooled_plan_and_premask_is_unchanged():
    m1 = _build(_margs(free_router="anchors"), seed=0)
    out = dict(_forward(m1, _inputs(), with_text=True))
    g = torch.Generator().manual_seed(5)
    pre = torch.rand(_B, _N, _L, generator=g); post = pre.clone(); post[..., 2:] = 0.0      # a mask that drops slots 2-3
    post[1, 0] = 0.0                                                                         # a patch with no teacher mass
    s = torch.rand(_B, _N, _L, generator=g)
    has = torch.ones(_B, dtype=torch.bool)
    out.update(routing_matrix_premask=pre, local_routing_matrix=post, free_plan_premask=s, has_text_mask=has)

    def hand(t):
        vals = []
        for b in range(_B):
            for n in range(_N):
                if t[b, n].sum() <= 0:
                    continue
                pt, ps = t[b, n] / t[b, n].sum(), s[b, n] / s[b, n].sum()
                vals.append(float((pt * (pt.clamp_min(1e-12).log() - ps.log())).sum()))
        return sum(vals) / len(vals)
    got_post = float(_crit("--lambda_plan_distill", "1.0", "--plan_distill_target", "postmask")(outputs=out, outputs_notext=None, epoch=0)["loss_plan_distill"])
    got_pre = float(_crit("--lambda_plan_distill", "1.0")(outputs=out, outputs_notext=None, epoch=0)["loss_plan_distill"])
    assert abs(got_post - hand(post)) < 1e-5 and abs(got_pre - hand(pre)) < 1e-5 and abs(got_post - got_pre) > 1e-3


def test_postmask_distillation_still_reaches_only_the_student():
    m1 = _build(_margs(free_router="anchors"), seed=0)
    out = _forward(m1, _inputs(), with_text=True)
    loss = _crit("--lambda_plan_distill", "1.0", "--plan_distill_target", "postmask")(outputs=out, outputs_notext=None, epoch=0)["loss_plan_distill"]
    assert float(loss) > 0.0
    loss.backward()
    hit = [n for n, p in m1.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0]
    assert hit and all(n.startswith("free_router.") for n in hit)


@pytest.mark.parametrize("argv,match", [
    (("--plan_distill_target", "postmask", "--routing_adaptive_topp"), "requires --free_router anchors"),
    (_OK + ("--plan_distill_target", "postmask"), "needs a routing mask"),
])
def test_validator_refuses_an_inert_postmask_target(argv, match):
    with pytest.raises(ValueError, match=match):
        _validate_free_router_args(_args(*argv))


def test_validator_accepts_postmask_with_the_adaptive_mask():
    _validate_free_router_args(_args(*(_OK + ("--plan_distill_target", "postmask", "--routing_adaptive_topp"))))


# ------------------------------------------------------------------ (21)-(26) --lambda_anchor_distill (2026-10-15, addendum I)
def test_parser_default_anchor_distill_is_off():
    assert _args().lambda_anchor_distill == 0.0
    assert _args("--lambda_anchor_distill", "1.0").lambda_anchor_distill == 1.0


def test_teacher_anchors_are_the_caption_anchors_the_router_used_detached():
    m1 = _build(_margs(free_router="anchors"), seed=0)
    calls = _record_router(m1)
    out = _forward(m1, _inputs(), with_text=True)
    ta = out["free_teacher_anchors"]
    assert ta is not None and ta.requires_grad is False
    assert tuple(ta.shape) == tuple(out["free_anchor_tokens"].shape) == (_B, _L, ta.shape[-1])
    assert torch.equal(ta, calls[0]["text_part_tokens"].detach())      # the teacher call's anchors
    m1.eval(); assert _forward(m1, _inputs(), with_text=False)["free_teacher_anchors"] is None   # deployment
    m2 = _build(_margs(free_router="anchors"), seed=0); m2.set_free_router_stage2(True)
    assert _forward(m2, _inputs(), with_text=True)["free_teacher_anchors"] is None               # stage 2


def test_anchor_distillation_reaches_only_the_student():
    m1 = _build(_margs(free_router="anchors"), seed=0)
    out = _forward(m1, _inputs(), with_text=True)
    res = _crit("--lambda_plan_distill", "1.0", "--lambda_anchor_distill", "1.0")(outputs=out, outputs_notext=None, epoch=0)
    loss = res["loss_anchor_distill"]
    assert float(loss) > 0.0
    loss.backward()
    hit = [n for n, p in m1.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0]
    assert hit and all(n.startswith("free_router.") for n in hit)


def test_anchor_distillation_matches_a_hand_computation_with_masks():
    m1 = _build(_margs(free_router="anchors"), seed=0)
    out = dict(_forward(m1, _inputs(), with_text=True))
    g = torch.Generator().manual_seed(7)
    D = out["free_anchor_tokens"].shape[-1]
    sa = torch.randn(_B, _L, D, generator=g); ta = torch.randn(_B, _L, D, generator=g)
    has = torch.tensor([True, False, True, True])
    out.update(free_anchor_tokens=sa, free_teacher_anchors=ta, has_text_mask=has)
    crit = _crit("--lambda_plan_distill", "1.0", "--lambda_anchor_distill", "2.0")
    got = crit(outputs=out, outputs_notext=None, epoch=0)
    vals = [1.0 - float(torch.dot(sa[b, l], ta[b, l]) / (sa[b, l].norm() * ta[b, l].norm()))
            for b in range(_B) if has[b] for l in range(_L)]
    assert len(vals) == (_B - 1) * _L
    assert abs(float(got["loss_anchor_distill"]) - sum(vals) / len(vals)) < 1e-5
    assert abs(float(got["free_anchor_cos"]) - (1.0 - sum(vals) / len(vals))) < 1e-5
    off = _crit("--lambda_plan_distill", "1.0")(outputs=out, outputs_notext=None, epoch=0)
    assert float(off["loss_anchor_distill"]) == 0.0
    assert abs(float(got["loss"]) - float(off["loss"]) - 2.0 * float(got["loss_anchor_distill"])) < 1e-4
    out.update(free_anchor_tokens=ta * 3.0)                       # same direction -> 0
    assert abs(float(crit(outputs=out, outputs_notext=None, epoch=0)["loss_anchor_distill"])) < 1e-6
    out.update(has_text_mask=torch.zeros(_B, dtype=torch.bool), free_anchor_tokens=sa)   # no caption row -> 0
    assert float(crit(outputs=out, outputs_notext=None, epoch=0)["loss_anchor_distill"]) == 0.0


def test_anchor_distillation_columns_only_when_on():
    keys0 = train_siglip2._build_active_loss_types(_args(*_OK))
    keys1 = train_siglip2._build_active_loss_types(_args(*(_OK + ("--lambda_anchor_distill", "1.0"))))
    assert "loss_anchor_distill" not in keys0 and "free_anchor_cos" not in keys0
    assert [k for k in keys1 if k not in keys0] == ["loss_anchor_distill", "free_anchor_cos"]


@pytest.mark.parametrize("argv,match", [
    (("--lambda_anchor_distill", "1.0"), "lambda_anchor_distill > 0 requires --free_router anchors and --lambda_plan_distill"),
    (("--free_router", "anchors", "--lambda_anchor_distill", "1.0"), "lambda_anchor_distill > 0 requires"),
    (_OK + ("--lambda_anchor_distill", "-0.5"), "lambda_anchor_distill must be >= 0"),
])
def test_validator_refuses_an_inert_or_negative_anchor_distill(argv, match):
    with pytest.raises(ValueError, match=match):
        _validate_free_router_args(_args(*argv))


def test_validator_accepts_anchor_distill_with_the_student():
    _validate_free_router_args(_args(*(_OK + ("--lambda_anchor_distill", "1.0", "--plan_distill_target", "postmask",
                                               "--routing_adaptive_topp"))))
