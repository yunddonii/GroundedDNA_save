"""PCT core (2026-11-05; decision_pcs_completed_textonly_20261105): CURRENT with ONLY the local text-DNA diagonal CE replaced by the PCM0 mean-only pair BCE and the reviewed caption relation. A path-level change, not a pure false-negative ablation (relation, CE vs BCE and normalization change together). Not a reproduction of PCME++.
Unchanged and not touched here: aug0 / aug1 inputs, both forwards and EMA writes, every global and local CIB term, lambdas, text-code KL, router, quantizer, codon head, BIOG, sampler, seed, horizons. No variance head, no VIB, no optimizer change, no local-loss override: this class overrides forward and adds the text method only.
Reuses stagePCM/pcm_core.py by import (Rows, bind, relation_masks, pair_loss, stats), so the reviewed relation and pair loss stay one copy.
Scale: on the first training call, at the same i_n: gamma = |d old_CE / d i_n| / |d new_BCE / d i_n| on that same forward, one dataset-level constant, detached, fixed for the run, saved before the first update. autograd.grad with retain_graph: no extra forward, optimizer step, EMA write, RNG draw or parameter .grad. Non-finite or zero norms, or an unscaled new / old ratio outside [.1, 10], stop the run. A gamma file that already exists stops the run; nothing is recalibrated silently."""
import hashlib, json, os

import numpy as np
import torch

from loss_siglip2 import DNACodonHashLoss
import pcm_core as C

Rows, bind, STATE = C.Rows, C.bind, C.STATE
CAL = {"gamma": None, "path": None, "record": None}


def _fp(t):
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()[:16]


def _rng():
    s = [_fp(torch.get_rng_state())]
    if torch.cuda.is_available():
        s.append(_fp(torch.cuda.get_rng_state()))
    return s


def calibrate(i_n, t_n, old_ce, bce):
    """Sets CAL['gamma'] once, from the first training batch, before any update."""
    assert CAL["gamma"] is None, "gamma is fixed for the run"
    r0 = _rng()
    go = torch.autograd.grad(old_ce, i_n, retain_graph=True)[0].norm(); gn = torch.autograd.grad(bce, i_n, retain_graph=True)[0].norm()
    go_, gn_ = float(go), float(gn)
    if not (np.isfinite(go_) and np.isfinite(gn_) and go_ > 0 and gn_ > 0):
        raise RuntimeError(f"[pct] calibration stopped: non-finite or zero norm, old {go_}, new {gn_}")
    ratio = gn_ / go_
    if not .1 <= ratio <= 10:
        raise RuntimeError(f"[pct] calibration stopped: unscaled new / old {ratio} is outside [.1, 10]")
    gamma = go_ / gn_; post = float(torch.autograd.grad(gamma * bce, i_n, retain_graph=True)[0].norm()) / go_
    if not .95 <= post <= 1.05:
        raise RuntimeError(f"[pct] calibration stopped: post-scale ratio {post} is outside [.95, 1.05]")
    CAL["gamma"] = gamma
    CAL["record"] = {"gamma": gamma, "old_norm": go_, "new_norm_unscaled": gn_, "unscaled_ratio": ratio, "post_scale_ratio": post, "i_n_shape": list(i_n.shape), "t_n_shape": list(t_n.shape), "i_n_fp": _fp(i_n), "t_n_fp": _fp(t_n), "old_ce": float(old_ce), "new_bce_unscaled": float(bce), "rng_unchanged": _rng() == r0, "epoch": STATE["epoch"]}
    if CAL["path"]:
        assert not os.path.exists(CAL["path"]), f"gamma file already exists, refusing to recalibrate: {CAL['path']}"
        json.dump(CAL["record"], open(CAL["path"], "w"), indent=1)
    print(f"[pct] calibrated gamma_text {gamma} (old {go_}, new unscaled {gn_}, ratio {ratio}, post {post}); shape {list(i_n.shape)}", flush=True)
    return gamma


class PCTLoss(DNACodonHashLoss):
    """Replaces only the text-DNA CE in TRAINING calls with rows. Evaluation-mode calls use the pinned method."""
    def __init__(self, args):
        super().__init__(args)
        assert str(getattr(self, "text_hash_ntxent_mode", "")) == "per_codebook" and self.text_hash_ntxent_skip_global, "PCT expects per_codebook text-DNA with the global slot skipped"
        assert float(getattr(self, "lambda_text_hash_ntxent", 0.0)) > 0 and float(getattr(self, "text_hash_counterfactual_weight", 0.0)) <= 0.0, "PCT expects the plain text-DNA CE branch"
        STATE["a"] = {"text": 1.0 / (2.0 * max(float(self.text_hash_ntxent_temperature), 1e-6))}

    def forward(self, *a, **kw):
        STATE["epoch"] = kw.get("epoch"); rows = STATE["rows"]; STATE["rows"] = None
        self._pct_masks = C.relation_masks(rows.tolist() if torch.is_tensor(rows) else rows) if rows is not None else None
        self._pcm_text = self._text_pairs if rows is not None else None
        try:
            return super().forward(*a, **kw)
        finally:
            self._pct_masks = None; self._pcm_text = None

    def _text_pairs(self, i_n, t_n, old_ce):
        """i_n, t_n [B, 4, 12] unit norm (local slots). Mean over the 4 local slots, one pass over each B x B matrix, then the fixed gamma."""
        masks = self._pct_masks; B, M, n = i_n.shape
        assert M == 4 and n == 12 and masks is not None, (M, n)
        a = STATE["a"]["text"]; eye = torch.eye(B, dtype=torch.bool, device=i_n.device); terms = []
        for k in range(4):
            val = torch.from_numpy(masks[k][2]).to(i_n.device)
            pos = torch.from_numpy(masks[k][0]).to(i_n.device) | (eye & val[:, None] & val[None, :]); neg = torch.from_numpy(masks[k][1]).to(i_n.device)
            terms.append(C.pair_loss(i_n[:, k], t_n[:, k], pos, neg, a, None, None, C._stat("text", k + 1)))
        bce = torch.stack(terms).mean()
        gamma = CAL["gamma"] if CAL["gamma"] is not None else calibrate(i_n, t_n, old_ce, bce)
        return gamma * bce


def dump(run_dir):
    STATE["mode"] = "p0"; STATE["grad_ratio"] = {"calibration": CAL["record"]}; STATE["gamma"] = CAL["gamma"]
    C.dump(run_dir)
