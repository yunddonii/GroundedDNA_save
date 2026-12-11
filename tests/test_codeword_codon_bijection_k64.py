"""(2026-10-15, Stage PD addendum J) the existing codeword -> codon Sinkhorn bijection
(--lambda_codeword_codon_sinkhorn) under the current recipe at codebook size 64.

No source change: these tests pin what the re-enabled term does in the S2c/K64 configuration.
CPU only. Real parser, real model (fake CLIP shell, cached path), real DNACodonHashLoss.

Pinned:
  (1) default (lambda 0): no codeword-level codon logits, loss 0, total unchanged;
  (2) lambda > 0 at K = 64: logits [M, 64, 3, 4] over all active codewords, training mode only;
  (3) the term reaches only the codon heads (EMA codebooks are buffers; nothing else moves);
  (4) total += lambda * loss;
  (5) the loss ranks a one-to-one codeword -> codon map below a collapsed map (hand-built logits);
  (6) the decoder applies to the bare codeword: in the gated recipe the per-sample codon input is
      codeword + gate * global codeword, so the term constrains the head on a different input
      than the one it decodes for a sample (documented, measured in the post readouts).
"""
from __future__ import annotations

import pytest
import torch

import model_siglip2 as MS
from config import Config
from loss_siglip2 import DNACodonHashLoss

from tests.test_train_routing_mode import _build, _forward, _inputs, _model_args  # noqa: E402

_K = 64


def _args(*argv: str):
    return Config.build_parser().parse_args(["--hash_target_mode", "siglip_cos", *argv])


def _m(**kw):
    base = dict(codebook_size=_K, codebook_update="ema", codebook_ema_decay=0.99, codebook_ema_eps=1e-5,
                axis_center="anchors", routing_adaptive_topp=True,
                routing_adaptive_topp_min=0.6, routing_adaptive_topp_max=0.95)
    base.update(kw)
    return _model_args(**base)


def test_default_emits_no_codeword_logits_and_zero_loss():
    m0 = _build(_m(), seed=0)
    out = _forward(m0, _inputs(), with_text=True)
    assert out["codeword_codon_logits"] is None and out["codeword_K_active"] is None
    res = DNACodonHashLoss(_args())(outputs=out, outputs_notext=None, epoch=0)
    assert float(res["loss_codeword_codon_sinkhorn"]) == 0.0


def test_lambda_on_emits_logits_over_all_64_codewords_in_training_only():
    m1 = _build(_m(lambda_codeword_codon_sinkhorn=0.1), seed=0)
    out = _forward(m1, _inputs(), with_text=True)
    lg = out["codeword_codon_logits"]
    assert tuple(lg.shape) == (m1.num_codebooks, _K, 3, 4)
    assert out["codeword_K_active"].tolist() == [_K] * m1.num_codebooks
    m1.eval()
    assert _forward(m1, _inputs(), with_text=False)["codeword_codon_logits"] is None


def test_bijection_reaches_only_the_codon_heads():
    m1 = _build(_m(lambda_codeword_codon_sinkhorn=0.1), seed=0)
    out = _forward(m1, _inputs(), with_text=True)
    res = DNACodonHashLoss(_args("--lambda_codeword_codon_sinkhorn", "0.1"))(outputs=out, outputs_notext=None, epoch=0)
    loss = res["loss_codeword_codon_sinkhorn"]
    assert float(loss) > 0.0
    loss.backward()
    hit = [n for n, p in m1.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) > 0]
    assert hit and all(n.startswith("codon_heads.") for n in hit), hit
    assert not any(isinstance(p, torch.nn.Parameter) for n, p in m1.quantizer.named_parameters() if "codebook" in n)


def test_total_adds_lambda_times_the_bijection_loss():
    m1 = _build(_m(lambda_codeword_codon_sinkhorn=0.1), seed=0)
    out = _forward(m1, _inputs(), with_text=True)
    on = DNACodonHashLoss(_args("--lambda_codeword_codon_sinkhorn", "0.1"))(outputs=out, outputs_notext=None, epoch=0)
    off = DNACodonHashLoss(_args())(outputs=out, outputs_notext=None, epoch=0)
    assert float(off["loss_codeword_codon_sinkhorn"]) == 0.0
    assert abs(float(on["loss"]) - float(off["loss"]) - 0.1 * float(on["loss_codeword_codon_sinkhorn"])) < 1e-4
    assert abs(float(on["eff_lambda_codeword_codon_sinkhorn"]) - 0.1) < 1e-6


def _codon_logits(codes, scale=8.0):
    """codes [K] in 0..63 -> sharp logits [1, K, 3, 4] that decode to exactly those codons."""
    K = codes.numel()
    lg = torch.full((1, K, 3, 4), -scale)
    for k, c in enumerate(codes.tolist()):
        for pos, b in enumerate((c // 16, (c // 4) % 4, c % 4)):
            lg[0, k, pos, b] = scale
    return lg


def test_loss_ranks_a_one_to_one_map_below_a_collapsed_map():
    crit = DNACodonHashLoss(_args("--lambda_codeword_codon_sinkhorn", "0.1"))
    kact = torch.tensor([_K])
    perm = torch.randperm(_K, generator=torch.Generator().manual_seed(0))
    one_to_one = crit._loss_codeword_codon_sinkhorn(_codon_logits(perm), kact)
    half = crit._loss_codeword_codon_sinkhorn(_codon_logits(perm // 2), kact)      # 2:1 merges (32 codons)
    collapsed = crit._loss_codeword_codon_sinkhorn(_codon_logits(torch.zeros(_K, dtype=torch.long)), kact)
    assert float(one_to_one) < float(half) < float(collapsed)


def test_decoder_sees_the_bare_codeword_not_the_gated_sample_input():
    m1 = _build(_m(lambda_codeword_codon_sinkhorn=0.1), seed=0)
    assert not m1.disable_global_gate
    gate = torch.sigmoid(m1.global_gate_logits.detach())
    assert float(gate.min()) > 0.0                        # every local codon input carries the global codeword
    cb = m1.quantizer.get_effective_codebooks().detach()
    head = m1.codon_heads[1]
    bare = head.decode_codeword(cb[1])
    mixed = head.decode_codeword(cb[1] + gate[0] * cb[0, :1].expand_as(cb[1]))
    assert not torch.allclose(bare, mixed)
