"""(2026-11-19, stage V8 round 5, arms TXD / TXS) the local per_codebook text-DNA NT-Xent on the clean forward.
  --text_hash_ntxent_view clean (TXD: own caption target, every batch column a candidate, invalid own caption -> 0, sum / (8B));
  --text_hash_ntxent_target relation (TXS: candidates own | relation positives | relation negatives, target (1 - alpha) own +
  alpha uniform over positives, alpha_i = 0 without positives; the text -> image direction re-normalises its own rows).
Checks (supervision step-3 directive): default-off identity, CURRENT equivalence of the TXD reduction when every row is valid,
double-precision hand computation of TXS, row sums / masks in both directions (not a transpose of Q), invalid / own-only /
no-positive / same-image-duplicate rows, no NaN, D and S differ only in this term (the rest of the loss and the model forward
are shared), gradient reaches codon heads, the STE pre-VQ tokens, the visual and text adapters, never the EMA bank.
Real parser, real model forward (synthetic CLIP), real DNACodonHashLoss, real CaptionRelation on a synthetic table.
Run with GDNA_NUM_SEMANTIC_PARTS=5."""
from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from dna_utils.caption_relation import CaptionRelation
from loss_siglip2 import DNACodonHashLoss
from train_siglip2 import _build_active_loss_types, _validate_cibhash_path_args

from tests.test_train_routing_mode import _B, _build, _forward, _inputs, _model_args  # noqa: E402
from tests.test_caption_relation import BASE, LB, _args, _masks, _write_relation  # noqa: E402

TAU = 0.07
TH = ("--lambda_text_hash_ntxent", "0.05", "--text_hash_ntxent_mode", "per_codebook", "--text_hash_ntxent_skip_global", "--num_codebooks", "5")


def _ref(i_loc, t_loc, valid, masks, tau, alpha):
    """independent double-precision loops."""
    B, K, _ = i_loc.shape; tot = 0.0
    i_n = F.normalize(i_loc.double(), dim=-1); t_n = F.normalize(t_loc.double(), dim=-1)
    for k in range(K):
        S = (i_n[:, k] @ t_n[:, k].T) / tau
        for d, Sd in enumerate((S, S.T)):
            for r in range(B):
                if not valid[k][r]:
                    continue
                if masks is None:
                    C = list(range(B)); q = {r: 1.0}
                else:
                    pos, neg = masks[k]
                    P = [j for j in range(B) if pos[r, j]]; N = [j for j in range(B) if neg[r, j]]
                    C = [r] + P + N; a = alpha if P else 0.0
                    q = {r: 1.0 - a}; q.update({j: a / len(P) for j in P})
                lse = torch.logsumexp(torch.stack([Sd[r, j] for j in C]), 0)
                tot += float(sum(w * -(Sd[r, j] - lse) for j, w in q.items() if w > 0))
    return tot / (2 * K * B)


def _codes(B=6, K=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.softmax(torch.randn(B, K, 12, generator=g), -1), torch.softmax(torch.randn(B, K, 12, generator=g), -1)


def _sym_masks(B=6, seed=1):
    out = []
    for p, n in _masks(B=B, seed=seed):
        out.append((p | p.T, (n | n.T) & ~(p | p.T)))
    return out


def test_txd_equals_the_current_diagonal_ce_when_every_row_is_valid():
    i, t = _codes(); valid = torch.ones(4, 6, dtype=torch.bool)
    got, disc = DNACodonHashLoss._text_hash_relation_ce(i, t, valid, None, TAU, 0.5)
    i_n, t_n = F.normalize(i, dim=-1), F.normalize(t, dim=-1)
    lg = torch.einsum("bmd,cmd->mbc", i_n, t_n) / TAU; lab = torch.arange(6).repeat(4)
    cur = 0.5 * (F.cross_entropy(lg.reshape(24, 6), lab) + F.cross_entropy(lg.transpose(1, 2).reshape(24, 6), lab))
    assert torch.allclose(got, cur, atol=1e-6) and float(disc) == 1.0


def test_txs_matches_the_hand_computation_with_invalid_and_no_positive_rows():
    i, t = _codes(seed=2); masks = _sym_masks(seed=3)
    valid = torch.ones(4, 6, dtype=torch.bool); valid[0, 2] = False; valid[3, 5] = False
    for a in (0.0, 0.5, 1.0):
        got, _ = DNACodonHashLoss._text_hash_relation_ce(i, t, valid, masks, TAU, a)
        assert abs(float(got) - _ref(i, t, valid, masks, TAU, a)) < 1e-5, a
        got_d, _ = DNACodonHashLoss._text_hash_relation_ce(i, t, valid, None, TAU, a)
        assert abs(float(got_d) - _ref(i, t, valid, None, TAU, a)) < 1e-5


def test_target_rows_sum_to_one_both_directions_and_reverse_is_renormalised_not_transposed():
    B = 4; pos = torch.zeros(B, B, dtype=torch.bool); pos[0, 1] = pos[1, 0] = pos[0, 2] = pos[2, 0] = True   # row 0: 2 positives
    neg = torch.zeros(B, B, dtype=torch.bool); neg[1, 3] = neg[3, 1] = True
    masks = [(pos, neg)] * 4; i, t = _codes(B=B, seed=4)
    seen = {}
    orig = F.log_softmax

    def spy(x, dim=None, **kw):
        seen.setdefault("n", 0); seen["n"] += 1; return orig(x, dim=dim, **kw)
    F_ls = F.log_softmax
    try:
        F.log_softmax = spy
        DNACodonHashLoss._text_hash_relation_ce(i, t, torch.ones(4, B, dtype=torch.bool), masks, TAU, 0.5)
    finally:
        F.log_softmax = F_ls
    assert seen["n"] == 8                                           # 4 slots x 2 directions, each row-normalised on its own rows
    # explicit Q: row 1 has ONE positive (0) -> Q[1,0] = .5 in BOTH directions; a transpose of row-normalised Q would give .25
    npos = pos.sum(1).float(); a = (npos > 0).float() * 0.5
    Q = (1 - a)[:, None] * torch.eye(B) + a[:, None] * pos.float() / npos.clamp_min(1)[:, None]
    assert torch.allclose(Q.sum(1), torch.ones(B)) and float(Q[1, 0]) == 0.5 and float(Q.T[1, 0]) == 0.25
    assert abs(float(DNACodonHashLoss._text_hash_relation_ce(i, t, torch.ones(4, B, dtype=torch.bool), masks, TAU, 0.5)[0])
               - _ref(i, t, torch.ones(4, B, dtype=torch.bool), masks, TAU, 0.5)) < 1e-5


def test_own_only_rows_are_exactly_zero_and_nothing_is_nan():
    i, t = _codes(B=4, seed=5); i.requires_grad_(True)
    empty = [(torch.zeros(4, 4, dtype=torch.bool), torch.zeros(4, 4, dtype=torch.bool))] * 4
    loss, disc = DNACodonHashLoss._text_hash_relation_ce(i, t, torch.ones(4, 4, dtype=torch.bool), empty, TAU, 0.5)
    assert float(loss) == 0.0 and float(disc) == 0.0
    g = torch.autograd.grad(loss, i, allow_unused=True)[0]
    assert g is None or torch.isfinite(g).all()
    none_valid, _ = DNACodonHashLoss._text_hash_relation_ce(i, t, torch.zeros(4, 4, dtype=torch.bool), None, TAU, 0.5)
    assert float(none_valid) == 0.0
    with pytest.raises(ValueError, match="symmetric"):
        bad = torch.zeros(4, 4, dtype=torch.bool); bad[0, 1] = True
        DNACodonHashLoss._text_hash_relation_ce(i, t, torch.ones(4, 4, dtype=torch.bool), [(bad, empty[0][1])] * 4, TAU, 0.5)


def test_same_image_duplicates_are_neither_positive_nor_negative(tmp_path):
    p, cache, cap, ts = _write_relation(tmp_path)
    r = CaptionRelation(str(p)); r.bind(ts, np.arange(6), str(cache), str(cap))
    r.img = r.img.copy(); r.img[1] = r.img[0]                     # rows 0 and 1: the same image (duplicate)
    for pos, neg in r.masks(np.arange(6)):
        assert not pos[0, 1] and not neg[0, 1] and not pos[1, 0] and not neg[1, 0]
    masks = [(torch.as_tensor(a), torch.as_tensor(b)) for a, b in r.masks(np.arange(6))]
    i, t = _codes(seed=6); v = torch.ones(4, 6, dtype=torch.bool)
    base, _ = DNACodonHashLoss._text_hash_relation_ce(i, t, v, masks, TAU, 0.5)
    t2 = t.clone(); t2[1] = torch.softmax(torch.randn(4, 12), -1)  # change the duplicate's text: row 0 (image->text) must not move
    i_n = F.normalize(i, dim=-1)
    # row 0's image->text candidates exclude column 1, so only rows that list 1 as a candidate can change; check row 0 alone
    def row0(tt):
        lg = (i_n[:, 0] @ F.normalize(tt[:, 0], dim=-1).T) / TAU
        pos, neg = masks[0]; c = torch.eye(6, dtype=torch.bool)[0] | pos[0] | neg[0]
        return F.log_softmax(lg[0].masked_fill(~c, float("-inf")), 0)[c]
    assert torch.allclose(row0(t), row0(t2))


# ------------------------------------------------------------------ parser / validator / constructor
def test_defaults_are_off_and_validator_contract(tmp_path):
    rel, *_ = _write_relation(tmp_path)
    a = _args()
    assert a.text_hash_ntxent_view == "aug" and a.text_hash_ntxent_target == "instance" and a.text_hash_relation_alpha == 0.5
    c = DNACodonHashLoss(_args(*LB, *TH))
    assert c.text_hash_ntxent_view == "aug" and c._caption_relation is None
    assert "text_hash_clean_discriminative" not in _build_active_loss_types(_args(*LB, *TH))
    ok_d = (*BASE, *TH, "--text_hash_ntxent_view", "clean", "--caption_relation_npz", str(rel))
    ok_s = (*ok_d, "--text_hash_ntxent_target", "relation")
    _validate_cibhash_path_args(_args(*ok_d)); _validate_cibhash_path_args(_args(*ok_s))
    assert "text_hash_clean_discriminative" in _build_active_loss_types(_args(*ok_s))
    for argv, needle in (((*BASE, *TH, "--text_hash_ntxent_target", "relation"), "needs --text_hash_ntxent_view clean"),
                         ((*BASE, *TH, "--text_hash_ntxent_view", "clean"), "existing --caption_relation_npz"),
                         ((*ok_d, "--lambda_caption_relation", "1.2"), "not combined"),
                         ((*BASE, "--text_hash_ntxent_view", "clean", "--caption_relation_npz", str(rel)), "lambda_text_hash_ntxent > 0"),
                         ((*ok_d, "--text_hash_relation_alpha", "0.3"), "inert otherwise"),
                         ((*TH, "--use_paired_aug_ntxent", "--text_hash_ntxent_view", "clean", "--caption_relation_npz", str(rel)), "val_split_ratio")):
        with pytest.raises(ValueError, match=needle):
            _validate_cibhash_path_args(_args(*argv))
    with pytest.raises(ValueError, match="relation needs"):
        DNACodonHashLoss(_args(*LB, *TH, "--text_hash_ntxent_target", "relation"))


# ------------------------------------------------------------------ wiring through the real model + loss
class _Rel:
    """stub of the bound CaptionRelation: identity row map, per-axis validity, fixed symmetric masks."""
    def __init__(self, B, valid, masks):
        self.bound = True; self.pos2opt = np.arange(B); self._m = masks
        self.axes = [(None, None, np.asarray(valid[k])) for k in range(4)]

    def masks(self, rows):
        return [(p.numpy(), n.numpy()) for p, n in self._m]


def _crit(view, target="instance", valid=None, masks=None):
    extra = () if view == "aug" else ("--text_hash_ntxent_view", "clean", "--caption_relation_npz", "unused")
    extra += () if target == "instance" else ("--text_hash_ntxent_target", target)
    import dna_utils.caption_relation as cr
    orig = cr.CaptionRelation; cr.CaptionRelation = lambda path: None
    try:
        c = DNACodonHashLoss(_args(*LB, *TH, *extra))
    finally:
        cr.CaptionRelation = orig
    if view == "clean":
        c._caption_relation = _Rel(_B, valid if valid is not None else np.ones((4, _B), bool), masks or _sym_masks(B=_B, seed=7))
    return c


@pytest.fixture(scope="module")
def outs():
    m = _build(_model_args(adapter_dropout=0.0, codebook_update="ema", lambda_text_hash_ntxent=0.05))
    i1 = _inputs(1234); i2 = dict(i1, cached_visual_tokens_raw=i1["cached_visual_tokens_raw"] + 0.1)
    return m, (_forward(m, i1, with_text=True), _forward(m, i2, with_text=True), _forward(m, _inputs(99), with_text=True))


def test_d_and_s_replace_only_the_text_hash_term(outs):
    _, (o1, o2, oc) = outs; rows = torch.arange(_B)
    cur = _crit("aug")(outputs=o1, outputs_view2=o2, epoch=0)
    valid = np.ones((4, _B), bool); valid[2, 1] = False
    D = _crit("clean", valid=valid)(outputs=o1, outputs_view2=o2, epoch=0, outputs_clean=oc, rows=rows)
    S = _crit("clean", "relation", valid=valid)(outputs=o1, outputs_view2=o2, epoch=0, outputs_clean=oc, rows=rows)
    for k in cur:
        if torch.is_tensor(cur[k]) and k not in ("loss", "loss_text_hash_ntxent_add"):
            assert torch.equal(cur[k], D[k]) and torch.equal(cur[k], S[k]), k
    lam = 0.05
    for R, masks in ((D, None), (S, _sym_masks(B=_B, seed=7))):
        L = oc["continuous_code"].shape[1] // 5
        i_loc = oc["continuous_code"].reshape(_B, 5, L * 4)[:, 1:].detach(); t_loc = oc["text_continuous_code"].reshape(_B, 5, L * 4)[:, 1:].detach()
        ref = _ref(i_loc, t_loc, torch.as_tensor(valid), masks, TAU, 0.5)
        assert abs(float(R["loss_text_hash_ntxent_add"]) - ref) < 1e-5
        assert torch.allclose(R["loss"] - lam * R["loss_text_hash_ntxent_add"], cur["loss"] - lam * cur["loss_text_hash_ntxent_add"], atol=1e-5)
    assert not torch.allclose(D["loss_text_hash_ntxent_add"], S["loss_text_hash_ntxent_add"])
    v = _crit("clean", "relation")(outputs=o1, outputs_view2=o2, epoch=0)                  # validation call: no clean forward -> 0
    assert float(v["loss_text_hash_ntxent_add"]) == 0.0
    with pytest.raises(RuntimeError, match="BOTH"):
        _crit("clean")(outputs=o1, outputs_view2=o2, epoch=0, outputs_clean=oc)
    with pytest.raises(ValueError, match="did not provide"):
        _crit("clean")(outputs=o1, outputs_view2=o2, epoch=0, outputs_clean={k: x for k, x in oc.items() if k != "text_continuous_code"}, rows=rows)


def test_gradient_reaches_heads_ste_and_both_adapters_not_the_bank():
    m = _build(_model_args(adapter_dropout=0.0, codebook_update="ema", lambda_text_hash_ntxent=0.05), seed=3)
    oc = _forward(m, _inputs(77), with_text=True)
    c = _crit("clean", "relation", masks=_sym_masks(B=_B, seed=8))
    loss, _ = c._loss_text_hash_clean(oc, torch.arange(_B))
    assert loss.requires_grad and float(loss) > 0
    groups = {"heads": list(m.codon_heads.parameters()), "visual_adapter": list(m.visual_adapter.parameters()),
              "text_adapter": list(m.text_adapter.parameters())}
    z = oc["quantizer_input"]
    flat = [z] + [p for g in groups.values() for p in g if p.requires_grad]
    gr = torch.autograd.grad(loss, flat, allow_unused=True)
    assert gr[0] is not None and float(gr[0][:, 1:].abs().sum()) > 0                    # STE -> pre-VQ local tokens
    off = 1
    for name, g in groups.items():
        n = len([p for p in g if p.requires_grad]); s = sum(float(x.abs().sum()) for x in gr[off:off + n] if x is not None); off += n
        assert s > 0, name
    assert not m.quantizer.codebooks.requires_grad                                        # EMA bank: buffer
