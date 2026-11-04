"""PEV — patch evidence before codeword selection (2026-11-03; directive_sib_pev_20261103.txt section 2). Installed only by pev_entry.py.

Image quantizer call (explicit context from the overlay; the text-only call keeps the original forward), local slots m = 1..4:
  alpha[b,m,i] = P[b,i,m] / clamp_min(sum_j P[b,j,m], 1e-6)   (the old pooling denominator; zero mass -> explicit fallback below)
  s[b,m,i,k]   = (2 v_i . C_mk - ||C_mk||^2) / D              (centered L2: -||v_i - C_mk||^2 / D + ||v_i||^2 / D; intentional)
  MEAN: e = sum_i alpha s                                       LSE: e = tau_p logsumexp_i(log alpha + s / tau_p)
  k* = argmax_k e (first max on ties, like the old argmin); pi = softmax_k(e / tau_c); inactive codewords masked
  qsoft = sum_k pi C_k; qST = qsoft + sg(C_k* - qsoft)          (hard forward / deployment = one actual codeword)
  support w: MEAN w = alpha; LSE w = softmax_i(log alpha + s[..., k*] / tau_p); mu = sum_i w v_i (EMA + commitment observation)
  low-mass column (sum_j P < 1e-6, zero included; both arms): the legacy path -- e = centered-L2 score of the legacy shrunken pooled
  token (k = legacy nearest-mean), support alpha (mu = that pooled token); zero mass gives -||C||^2 / D and mu = 0 as before; counted.
Global slot 0: the old nearest-mean / STE / EMA observation, unchanged. One codebook snapshot C.detach().clone() per image call for every
score / hard / soft path; EMA exactly once per image call (global z + local mu, the original gating: training, ema mode, not frozen, not
_ema_skip_once; assignment override / caption-free EMA input refused). Outputs: codebook_distances local = -D * e (= the old squared
distance minus a per-(b, m) constant under MEAN, so any argmin / softmax(-d / T) consumer stays consistent), global = the old distances.
The model forward wrapper attaches vq_commitment_input (= [z_global, mu]), pev_e, pev_logits (= e / tau_c), pev_pi to the outputs;
semantic_visual_tokens / cibhash tokens stay the old slot means. Loss wiring (class-level patches on DNACodonHashLoss, active only when the
outputs carry pev_logits): _loss_vq reads vq_commitment_input; _loss_bu and the visual side of _loss_text_code_kl_per_codebook read pi /
e / tau_c for the local slots (text side, targets, masks, weights unchanged). tau_p / tau_c: the archived per-dataset calibration
(pev_calib.py), fixed for both arms."""
import json, math, os

import torch
import torch.nn.functional as F

import pev_ctx

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = {"mode": "off", "tau_p": None, "tau_c": None, "calib": None, "dataset": None, "tau_source": None}
STATS = {"image_calls": 0, "ema_writes": 0, "text_or_other_calls": 0, "zero_mass_columns": 0, "mean_old_index_mismatch": 0,
         "local_assignments": 0, "pooled_identity_maxabs": 0.0, "support_entropy_sum": 0.0, "assign_entropy_sum": 0.0, "n_bm": 0,
         "score_spread_over_tau_p_sum": 0.0, "e_spread_over_tau_c_sum": 0.0, "loss_vq_pev": 0, "loss_bu_pev": 0, "loss_tck_pev": 0}
FWD = __import__("contextvars").ContextVar("pev_forward_holder", default=None)
LOSS_OUT = __import__("contextvars").ContextVar("pev_loss_outputs", default=None)
ORIG = {}


def load_calib(dataset):
    p = os.path.join(HERE, "calib", f"pev_calib_{dataset}.json")
    if not os.path.exists(p):
        raise RuntimeError(f"[PEV] no archived calibration for dataset {dataset!r}: {p} (run pev_calib.py first)")
    c = json.load(open(p))
    src = os.environ.get("PEV_TAU_SOURCE", "fresh_init")       # the directive's rule; the alternative needs a supervision decision
    if src == "fresh_init":
        tp, tc = float(c["tau_p"]), float(c["tau_c"])
    elif src == "trained_parent_reference":
        tp, tc = float(c["trained_parent_reference_only"]["sigma_p"]), float(c["trained_parent_reference_only"]["sigma_c"])
    else:
        raise RuntimeError(f"[PEV] PEV_TAU_SOURCE must be fresh_init|trained_parent_reference, got {src!r}")
    CFG["tau_source"] = src
    if not (math.isfinite(tp) and math.isfinite(tc) and tp > 0 and tc > 0):
        raise RuntimeError(f"[PEV] calibration {p} has a non-finite / non-positive scale (tau_p {tp}, tau_c {tc})")
    CFG.update(tau_p=tp, tau_c=tc, calib=p, dataset=dataset)
    return c


def pev_core(V, P, C, mode, tau_p, tau_c, active=None):
    """V [B,N,D] patch values, P [B,N,L] plan, C [L,K,D] local codebooks (snapshot), active [L,K] bool -> dict (pure function)."""
    B, N, D = V.shape; L, K, _ = C.shape
    mass = P.sum(1)                                                                       # [B, L]
    alpha = (P / mass.clamp_min(1e-6).unsqueeze(1)).transpose(1, 2)                       # [B, L, N]
    zero = mass <= 0
    S = (2.0 * torch.einsum("bnd,lkd->blnk", V, C) - (C * C).sum(-1)[None, :, None, :]) / D   # [B, L, N, K]
    if mode == "mean":
        e = torch.einsum("bln,blnk->blk", alpha, S)
        la = None
    elif mode == "lse":
        # zero alpha -> -inf (no support). log() is taken on a clamped copy so that d log / d alpha at alpha = 0 (inf) never meets a zero
        # upstream weight (0 * inf = NaN); the -inf branch is a constant. Zero-mass columns use 0 (handled by the fallback below).
        la = torch.where(alpha > 0, torch.log(alpha.clamp_min(1e-30)), torch.full_like(alpha, -float("inf")))
        la = torch.where(zero.unsqueeze(-1), torch.zeros_like(alpha), la)
        X = la.unsqueeze(-1) + S / tau_p                                                  # [B, L, N, K]
        e = tau_p * torch.logsumexp(X, dim=2)
    else:
        raise ValueError(mode)
    # (2026-11-03, decision_pev_temperature_20261103) low-mass guard, both arms: a column with sum_j P < 1e-6 (zero included) takes the
    # legacy path -- e = the centered-L2 score of the legacy (clamped-denominator, shrunken) pooled token, so k = the legacy nearest-mean
    # index, and the support is alpha, so mu = that pooled token (the legacy EMA / commitment observation). For mass >= 1e-6 sum alpha = 1
    # and MEAN's e equals this formula exactly; for zero mass it is the previous fallback (-||C||^2 / D, mu = 0).
    low = mass < 1e-6
    e_leg = (2.0 * torch.einsum("bln,bnd,lkd->blk", alpha, V, C) - (C * C).sum(-1)[None]) / D
    e = torch.where(low.unsqueeze(-1), e_leg, e)
    if active is not None and (~active).any():
        e = e.masked_fill(~active.unsqueeze(0), -float("inf"))
    k = e.argmax(-1)                                                                      # [B, L]
    logits = e / tau_c
    pi = logits.softmax(-1)
    if mode == "mean":
        w = alpha
    else:
        Xs = X.gather(3, k[:, :, None, None].expand(B, L, N, 1)).squeeze(-1)              # [B, L, N]
        w = Xs.softmax(-1)
    w = torch.where(low.unsqueeze(-1), alpha, w)                                         # low-mass: legacy observation (zero mass -> 0)
    mu = torch.einsum("bln,bnd->bld", w, V)
    Cg = C.unsqueeze(0).expand(B, L, K, D)
    q_hard = Cg.gather(2, k[:, :, None, None].expand(B, L, 1, D)).squeeze(2)              # [B, L, D]
    q_soft = torch.einsum("blk,lkd->bld", pi, C)
    return {"e": e, "k": k, "logits": logits, "pi": pi, "w": w, "mu": mu, "alpha": alpha, "zero": zero, "low": low, "S": S,
            "q_hard": q_hard, "q_st": q_soft + (q_hard - q_soft).detach()}


def quantizer_forward(self, semantic_visual_tokens):
    ctx = pev_ctx.IMAGE_CALL.get()
    if ctx is None or CFG["mode"] == "off":
        STATS["text_or_other_calls"] += 1
        return ORIG["q_forward"](self, semantic_visual_tokens)
    z = semantic_visual_tokens; B, M, D = z.shape
    if (M != self.num_codebooks or self.share_codebook or self.distance_mode != "euclidean" or self.bypass
            or self.update_mode != "ema"):
        raise RuntimeError("[PEV] supports the selected recipe only: 5 separate euclidean EMA codebooks, no bypass")
    V, P = ctx["patches"], ctx["plan"]
    if P.shape != (B, V.shape[1], M - 1) or V.shape[0] != B or V.shape[-1] != D:
        raise RuntimeError(f"[PEV] image-call context shapes V {tuple(V.shape)} P {tuple(P.shape)} vs tokens {tuple(z.shape)}")
    STATS["image_calls"] += 1
    C = self.get_effective_codebooks().detach().clone()                                  # one codebook version for this call
    active = self.get_effective_active_mask()
    dist = ((z.unsqueeze(2) - C.unsqueeze(0)) ** 2).sum(-1)                               # the original formula
    if self.K_max != self.codebook_size or (~active).any():
        dist = dist.masked_fill((~active).unsqueeze(0), float("inf"))
    idx_old = dist.argmin(-1)
    r = pev_core(V, P, C[1:], CFG["mode"], CFG["tau_p"], CFG["tau_c"], active[1:])
    with torch.no_grad():                                                                 # the slot means the old path quantizes
        pooled = torch.einsum("bln,bnd->bld", r["alpha"], V)
        STATS["pooled_identity_maxabs"] = max(STATS["pooled_identity_maxabs"], float((pooled - z[:, 1:]).abs().max()))
        STATS["zero_mass_columns"] += int(r["zero"].sum()); STATS["low_mass_columns"] = STATS.get("low_mass_columns", 0) + int(r["low"].sum()); STATS["local_assignments"] += int(r["k"].numel())
        STATS["mean_old_index_mismatch"] += int((r["k"] != idx_old[:, 1:]).sum())
        ent = lambda p: -(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum(-1)
        STATS["support_entropy_sum"] += float(ent(r["w"]).sum()); STATS["assign_entropy_sum"] += float(ent(r["pi"]).sum())
        STATS["n_bm"] += int(r["k"].numel())
        sm = (r["alpha"].unsqueeze(-1) * r["S"]).sum(2, keepdim=True)
        sp = ((r["alpha"].unsqueeze(-1) * (r["S"] - sm) ** 2).sum(2)).clamp_min(0).sqrt()  # [B, L, K]
        STATS["score_spread_over_tau_p_sum"] += float((sp / CFG["tau_p"]).mean()) * int(r["k"].numel())
        ef = torch.where(torch.isfinite(r["e"]), r["e"], torch.zeros_like(r["e"]))
        STATS["e_spread_over_tau_c_sum"] += float((ef.std(-1, unbiased=False) / CFG["tau_c"]).sum())
    kg = idx_old[:, :1]; qg = C[0][kg[:, 0]].unsqueeze(1)                                  # global: old path
    quantized_raw = torch.cat([qg, r["q_hard"]], 1)
    quantized_st = torch.cat([z[:, :1] + (qg - z[:, :1]).detach(), r["q_st"]], 1)
    indices = torch.cat([kg, r["k"]], 1)
    distances = torch.cat([dist[:, :1], -float(D) * r["e"]], 1)
    _frozen = self.freeze_after_epoch >= 0 and int(self._frozen_epoch_now) >= self.freeze_after_epoch
    _ov = getattr(self, "_ema_assign_override", None); self._ema_assign_override = None
    _skip_once = bool(getattr(self, "_ema_skip_once", False)); self._ema_skip_once = False
    _loc = getattr(self, "_ema_local_input", None); self._ema_local_input = None
    if _ov is not None or _loc is not None:
        raise RuntimeError("[PEV] an EMA assignment override / caption-free EMA input is not supported")
    if self.training and not _frozen and not _skip_once:
        _ema_z = torch.cat([z[:, :1].detach(), r["mu"].detach()], 1)
        self._ema_update(_ema_z, indices); STATS["ema_writes"] += 1
        if self.revive_dead:
            self._revive_step.add_(1)
            if int(self._revive_step.item()) > 1 and (int(self._revive_step.item()) % self.revive_every == 0):
                self._revive_dead_codes(_ema_z)
    h = FWD.get()
    if h is not None:
        h.update({"vq_commitment_input": torch.cat([z[:, :1], r["mu"]], 1), "pev_e": r["e"], "pev_logits": r["logits"], "pev_pi": r["pi"]})
    return {"quantized_tokens": quantized_st, "quantized_tokens_raw": quantized_raw, "codebook_indices": indices, "codebook_distances": distances}


def model_forward(self, *a, **kw):
    h = {}; tok = FWD.set(h)
    try:
        out = ORIG["m_forward"](self, *a, **kw)
    finally:
        FWD.reset(tok)
    if h:
        out = dict(out) if not isinstance(out, dict) else out
        out.update(h)
    return out


# ---------------------------------------------------------------- loss wiring (active only when outputs carry pev_logits)
def loss_forward(self, outputs, *a, **kw):
    tok = LOSS_OUT.set(outputs if (isinstance(outputs, dict) and outputs.get("pev_logits") is not None) else None)
    try:
        return ORIG["l_forward"](self, outputs, *a, **kw)
    finally:
        LOSS_OUT.reset(tok)


def loss_vq(self, z, q):
    o = LOSS_OUT.get()
    if o is not None:
        if z is not o.get("semantic_visual_tokens"):
            raise RuntimeError("[PEV] _loss_vq got a tensor other than this forward's semantic_visual_tokens")
        z = o["vq_commitment_input"]; STATS["loss_vq_pev"] += 1
    return ORIG["l_vq"](self, z, q)


def loss_bu(self, distances):
    o = LOSS_OUT.get()
    if o is None:
        return ORIG["l_bu"](self, distances)
    if distances is not o.get("codebook_distances"):
        raise RuntimeError("[PEV] _loss_bu got distances other than this forward's codebook_distances")
    STATS["loss_bu_pev"] += 1
    B, M, K = distances.shape
    tau = max(self.tau_codebook_assignment, 1e-6)
    P = torch.cat([F.softmax(-distances[:, :1] / tau, dim=-1), o["pev_pi"]], 1)                # global: original; local: pi
    usage = P.mean(dim=0)
    loss_cb_balance = F.mse_loss(usage, torch.full_like(usage, 1.0 / K))
    G = (K / float(B)) * torch.einsum("bmk,bml->mkl", P, P)
    eye = torch.eye(K, device=distances.device, dtype=distances.dtype).unsqueeze(0)
    loss_cb_uncorr = ((G * (1.0 - eye)) ** 2).mean()
    return {"loss_bu": loss_cb_balance + self.rho_cb_uncorr * loss_cb_uncorr, "loss_cb_balance": loss_cb_balance, "loss_cb_uncorr": loss_cb_uncorr}


def loss_text_code_kl(self, z_visual, z_text, codebooks, codebook_active_mask=None, share_feats=None, share_mask=None):
    """The original _loss_text_code_kl_per_codebook with ONE change: for the local slots the visual log-distribution is
    log_softmax(e / tau_c) (= log pi of the PEV assignment) instead of cos(z_visual, C) / tau_v. Text side unchanged."""
    o = LOSS_OUT.get()
    if o is None:
        return ORIG["l_tck"](self, z_visual, z_text, codebooks, codebook_active_mask=codebook_active_mask, share_feats=share_feats, share_mask=share_mask)
    if z_visual is not o.get("semantic_visual_tokens"):
        raise RuntimeError("[PEV] text_code_kl got visual tokens other than this forward's semantic_visual_tokens")
    STATS["loss_tck_pev"] += 1
    B, M, D = z_visual.shape; M_cb, K_cb, D_cb = codebooks.shape
    tau_v = max(float(self.text_code_kl_tau_v), 1e-6); tau_t = max(float(self.text_code_kl_tau_t), 1e-6)
    conf_thresh = float(self.text_code_kl_conf_threshold); skip_global = bool(self.text_code_kl_skip_global)
    z_v_n = F.normalize(z_visual, dim=-1); z_t_n = F.normalize(z_text, dim=-1); cb_n = F.normalize(codebooks, dim=-1)
    log_K = math.log(float(K_cb)); start_m = 1 if skip_global else 0; losses = []
    for m in range(start_m, M):
        C_m = cb_n[m]
        logits_v = (z_v_n[:, m, :] @ C_m.T / tau_v) if m == 0 else o["pev_logits"][:, m - 1, :]
        logits_t = z_t_n[:, m, :] @ C_m.T / tau_t
        if codebook_active_mask is not None:
            active = codebook_active_mask[m].to(dtype=torch.bool)
            logits_v = torch.where(active.unsqueeze(0), logits_v, torch.full_like(logits_v, -1e9))
            logits_t = torch.where(active.unsqueeze(0), logits_t, torch.full_like(logits_t, -1e9))
        p_v_log = F.log_softmax(logits_v, dim=-1); p_t = F.softmax(logits_t, dim=-1)
        if self.text_code_kl_share > 0.0:
            raise RuntimeError("[PEV] --text_code_kl_share is not part of the selected recipe")
        with torch.no_grad():
            entropy_t = -(p_t * (p_t.clamp_min(1e-8)).log()).sum(dim=-1)
            conf = (1.0 - entropy_t / log_K).clamp(0.0, 1.0)
            if conf_thresh > 0.0:
                conf = torch.where(conf > conf_thresh, conf, torch.zeros_like(conf))
        weighted = F.kl_div(p_v_log, p_t.detach(), reduction="none").sum(dim=-1) * conf.detach()
        if conf_thresh > 0.0:
            losses.append(weighted.sum() / (conf > 0.0).to(weighted.dtype).sum().clamp_min(1.0))
        else:
            losses.append(weighted.mean())
    return z_visual.new_zeros(()) if not losses else torch.stack(losses).mean()


def install(MS, LS, mode):
    CFG["mode"] = mode
    if mode == "off":
        return
    Q, Mo, L = MS.SemanticCodebookQuantizer, MS.SigLIP2SemanticOTModel, LS.DNACodonHashLoss
    ORIG.update(q_forward=Q.forward, m_forward=Mo.forward, m_init=Mo.__init__, l_forward=L.forward, l_vq=L._loss_vq, l_bu=L._loss_bu,
                l_tck=L._loss_text_code_kl_per_codebook)

    def m_init(self, args, *a, **kw):
        ORIG["m_init"](self, args, *a, **kw)
        ds = str(getattr(args, "dataset"))
        if CFG["dataset"] not in (None, ds):
            raise RuntimeError(f"[PEV] one dataset per process ({CFG['dataset']} vs {ds})")
        load_calib(ds)

    Q.forward = quantizer_forward; Mo.forward = model_forward; Mo.__init__ = m_init
    L.forward = loss_forward; L._loss_vq = loss_vq; L._loss_bu = loss_bu; L._loss_text_code_kl_per_codebook = loss_text_code_kl


def summary():
    n = max(STATS["n_bm"], 1)
    return {**{k: v for k, v in STATS.items() if not k.endswith("_sum")}, "mode": CFG["mode"], "tau_p": CFG["tau_p"], "tau_c": CFG["tau_c"], "tau_source": CFG.get("tau_source"),
            "mean_support_entropy": STATS["support_entropy_sum"] / n, "mean_assign_entropy": STATS["assign_entropy_sum"] / n,
            "mean_score_spread_over_tau_p": STATS["score_spread_over_tau_p_sum"] / n, "mean_e_std_over_tau_c": STATS["e_spread_over_tau_c_sum"] / n}
