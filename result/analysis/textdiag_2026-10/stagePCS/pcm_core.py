"""PCS core (2026-11-05; decision_pcm_completed_scale_followup_20261105): stagePCM/pcm_core.py with two constant multipliers on the new BCE terms: local gamma_local * BCE_local_m + VIB_local_m; text gamma_text * BCE_text_m + VIB_text_m. Global term, VIB, heads, masks, a, b unchanged. Our application hypothesis, not a reproduction of PCME++.
Training only, through pcm_entry.py and the stagePCM overlays. Evaluation-mode criterion calls (no rows) use the pinned methods. The model's state_dict is unchanged, so scorers use the default path.

Pair loss (official form): d = |mu_i - mu_j|^2 + s_i + s_j, logit = b - a d, BCE = softplus(logit) - y logit, on known pairs only.
  s = sum_k exp(logvar_k): zero in mode p0; from a training-only head in mode p1, head input detached, deployment never reads it.
  a is fixed = 1 / (2 tau) of the existing path (unit-norm means: d = 2 - 2 cos, so the same pair sharpness as today's cos / tau).
  b is solved per batch and slot so that sum p = sum y on known pairs: the stationary point of a learned shift, which an Adam lr of .001 cannot reach in 700-1,470 steps. No trainable scalar.
  Reduction: sum over known pairs per anchor row, mean over rows (official full-mask mean x (B - 1) for the row count). Keeps per-row force on the order of today's CE with the same lambda.
Relation for local axis m (train captions only, stop-gradient): positive = filtered element words overlap AND c >= t_pos; negative = no overlap AND c <= t_neg; all else unknown (excluded, zero gradient).
  Cross-image pairs need both rows eligible: caption valid AND a non-empty filtered word set. A row whose words were all filtered is unknown to every other image. Exception: the own image <-> own caption positive on the text path needs only a valid caption.
  c = cosine of per-axis caption features minus the opt-row mean. t_pos = lower quartile of c on overlapping opt pairs; t_neg = .70 quantile of c on all opt pairs. Fixed before any run.
Local path: slot 0 keeps the pinned clean <-> aug1 NT-Xent at its 1 / 5 share; slots 1-4 use the pair loss between DIFFERENT images' first-forward tokens, 1 / 5 share each. No second-view local term.
Text path: image soft codon vs text soft codon per local slot, own caption always positive (if valid), other pairs by the same relation. One pass over the B x B matrix, no transpose double count. Old CE is not added."""
import json, math, os

import numpy as np
import torch
import torch.nn.functional as F

from loss_siglip2 import DNACodonHashLoss

STATE = {"mode": None, "rel": None, "rel_path": None, "T": None, "pos2opt": None, "rows": None, "epoch": None, "stats": {}, "heads": None, "bound": False, "a": {}, "capture": None, "grad_ratio": {}, "gamma": {"local": None, "text": None}}
S0 = 0.1            # total s_i + s_j at initialization (numerical scale only: about the d of cos .95; fixed, train-only)
BETA = 1e-4         # official vib_beta, official mean(B, D) reduction
LOGVAR_MIN, LOGVAR_MAX = -30.0, 2.0


class Rows(torch.utils.data.Dataset):
    """trainset items with the trainset position attached as '_row' (no RNG, same indexing as the wrapped dataset)."""
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        s = dict(self.ds[int(i)]); s["_row"] = int(i)
        return s


def load_relation(path):
    z = np.load(path, allow_pickle=False)
    rel = {"opt": z["opt"].astype(np.int64), "img": z["img"].astype(np.int64), "n_train": int(z["n_train"]), "t_pos": z["t_pos"].astype(np.float64), "t_neg": z["t_neg"].astype(np.float64),
           "axes": [(z[f"indptr_{m}"].astype(np.int64), z[f"indices_{m}"].astype(np.int64), z[f"valid_{m}"].astype(bool)) for m in range(1, 5)]}
    rel["meta"] = json.load(open(path.replace(".npz", ".json")))
    return rel


def bind(trainset, opt_idx, args):
    """Pin the relation to the trainer's own rows and load the per-axis caption features (opt order, centred, unit norm)."""
    rel = STATE["rel"]; opt = np.asarray(opt_idx, dtype=np.int64)
    assert np.array_equal(opt, rel["opt"]), "relation opt rows differ from the trainer's _opt_idx"
    assert len(trainset) == rel["n_train"], (len(trainset), rel["n_train"])
    meta = rel["meta"]
    assert os.path.realpath(str(args.siglip2_feature_cache_dir)) == meta["cache_dir"], (args.siglip2_feature_cache_dir, meta["cache_dir"])
    assert os.path.realpath(str(args.qwen_text_cache_path)) == meta["caption_file"], (args.qwen_text_cache_path, meta["caption_file"])
    ids = json.load(open(os.path.join(args.siglip2_feature_cache_dir, "image_ids.json"))); fr = np.asarray(trainset._feat_cache_rows)
    _, code = np.unique(np.asarray([str(ids[int(fr[int(p)])]) for p in opt]), return_inverse=True)
    assert np.array_equal(code.astype(np.int64), rel["img"]), "relation image ids differ from the trainer's rows"
    tp = np.load(os.path.join(args.siglip2_feature_cache_dir, "text_part.f16.npy"), mmap_mode="r"); T = np.asarray(tp[fr[opt]][:, 1:5], dtype=np.float32)
    T = T - T.mean(0, keepdims=True); T /= np.linalg.norm(T, axis=2, keepdims=True).clip(1e-8)
    STATE["T"] = T
    p2o = np.full(rel["n_train"], -1, dtype=np.int64); p2o[opt] = np.arange(len(opt)); STATE["pos2opt"] = p2o; STATE["bound"] = True
    print(f"[pcm] bound relation {STATE['rel_path']} to {len(opt)} opt rows; image ids / caption file / cache dir verified", flush=True)


def relation_masks(rows):
    """rows: trainset positions [B] -> list of 4 (pos, neg, valid) bool arrays [B, B] with False diagonal in pos and neg."""
    rel = STATE["rel"]; o = STATE["pos2opt"][np.asarray(rows, dtype=np.int64)]
    assert (o >= 0).all(), "a training row outside the bound opt rows"
    B = len(o); img = rel["img"][o]; diff = img[:, None] != img[None, :]; out = []
    for k, (indptr, indices, valid) in enumerate(rel["axes"]):
        rid = np.concatenate([np.full(indptr[x + 1] - indptr[x], q, dtype=np.int64) for q, x in enumerate(o)]); wid = np.concatenate([indices[indptr[x]:indptr[x + 1]] for x in o])
        S = np.zeros((B, B), dtype=bool)
        if len(wid):
            u, inv = np.unique(wid, return_inverse=True); I = np.zeros((B, len(u)), dtype=np.float32); I[rid, inv] = 1.0; S = (I @ I.T) > 0
        T = STATE["T"][o, k]; c = T @ T.T; v = valid[o]; e = v & (indptr[o + 1] > indptr[o]); ok = e[:, None] & e[None, :] & diff; np.fill_diagonal(ok, False)
        out.append((S & (c >= rel["t_pos"][k]) & ok, (~S) & (c <= rel["t_neg"][k]) & ok, v))
    return out


@torch.no_grad()
def solve_b(d, y, a, iters=60):
    """b with sum sigmoid(b - a d) = sum y on the given known pairs (bisection; the sum is increasing in b). Deterministic, no RNG. Caller guarantees 0 < sum y < len(y)."""
    d = d.double(); t = float(y.double().sum()); lo = float((a * d).min()) - 60.0; hi = float((a * d).max()) + 60.0
    for _ in range(iters):
        b = 0.5 * (lo + hi)
        if float(torch.sigmoid(b - a * d).sum()) > t:
            hi = b
        else:
            lo = b
    return 0.5 * (lo + hi)


def pair_loss(mu1, mu2, pos, neg, a, s1=None, s2=None, stat=None):
    """mu1 [N1, D], mu2 [N2, D] unit norm; pos, neg bool [N1, N2]. Per-row sum of the BCE on known pairs, mean over rows. Unknown pairs contribute exactly zero."""
    d = ((mu1.unsqueeze(1) - mu2.unsqueeze(0)) ** 2).sum(-1)
    if s1 is not None:
        d = d + s1.unsqueeze(1) + s2.unsqueeze(0)
    W = pos | neg; npos = int(pos.sum()); nneg = int(neg.sum())
    if npos == 0 or nneg == 0:          # no shift is defined: a zero term that keeps the graph; counted, never hidden
        if stat is not None:
            stat["skipped"] += 1
        return d.sum() * 0.0
    y = pos.to(d.dtype)
    b = solve_b(d.detach()[W], y[W], a)
    logit = b - a * d
    bce = F.softplus(logit) - y * logit
    loss = (bce * W.to(d.dtype)).sum() / float(mu1.shape[0])
    if stat is not None:
        with torch.no_grad():
            p = torch.sigmoid(logit)
            stat["calls"] += 1; stat["pos"] += npos; stat["neg"] += nneg; stat["unknown"] += int(W.numel() - W.sum()); stat["p_pos"] += float(p[pos].mean()); stat["p_neg"] += float(p[neg].mean()); stat["b"] += float(b); stat["loss"] += float(loss)
            stat["rows_no_pos"] += int((pos.sum(1) == 0).sum()); stat["rows"] += int(pos.shape[0])
            if s1 is not None:
                stat["s"] += float(0.5 * (s1.mean() + s2.mean())); sa = torch.cat([s1.reshape(-1), s2.reshape(-1)]); stat["s_std"] += float(sa.std())
                stat["s_min"] = float(sa.min()) if stat["s_min"] is None else min(stat["s_min"], float(sa.min())); stat["s_max"] = float(sa.max()) if stat["s_max"] is None else max(stat["s_max"], float(sa.max()))
    return loss


def _stat(path, m):
    e = str(STATE["epoch"])
    return STATE["stats"].setdefault(e, {}).setdefault(path, {}).setdefault(str(m), {"calls": 0, "skipped": 0, "pos": 0, "neg": 0, "unknown": 0, "p_pos": 0.0, "p_neg": 0.0, "b": 0.0, "loss": 0.0, "s": 0.0, "rows_no_pos": 0, "rows": 0, "s_std": 0.0, "s_min": None, "s_max": None, "clamp": 0.0})


class Heads(torch.nn.Module):
    """Training-only log-variance heads (mode p1). Linear with zero weights and a bias giving total s_i + s_j = S0 at start. Not part of the model's state_dict."""
    def __init__(self, D, codon=12, local=4):
        super().__init__()
        def head(n):
            h = torch.nn.Linear(n, n); torch.nn.init.zeros_(h.weight); torch.nn.init.constant_(h.bias, math.log(S0 / (2.0 * n))); return h
        self.local = torch.nn.ModuleList([head(D) for _ in range(local)])
        self.img = torch.nn.ModuleList([head(codon) for _ in range(local)])
        self.txt = torch.nn.ModuleList([head(codon) for _ in range(local)])


def param_groups(model, args):
    """Called just before the trainer builds Adam, so the cosine scheduler sees the group. Empty in mode p0: p0 adds no trainable parameter."""
    if STATE["mode"] != "p1":
        return []
    D = int(getattr(model, "d_model", None) or model.quantizer.d_model)
    with torch.random.fork_rng(devices=[]):        # nn.Linear draws a random init before our constant init; the CPU RNG (hence the first shuffle) must stay as in p0
        heads = Heads(D)
    STATE["heads"] = heads.to(args.device)
    n = sum(p.numel() for p in STATE["heads"].parameters()); print(f"[pcm] p1 heads: D {D}, {n:,} params @ lr={args.proj_lr}; not in the model state_dict", flush=True)
    return [{"params": list(STATE["heads"].parameters()), "lr": args.proj_lr}]


def _logvar(h, mu, stat=None, share=1.0):
    raw = h(mu.detach())
    if stat is not None:
        stat["clamp"] += share * float(((raw < LOGVAR_MIN) | (raw > LOGVAR_MAX)).float().mean())
    return raw.clamp(LOGVAR_MIN, LOGVAR_MAX)


def _vib(mu, lv):
    return -0.5 * (1.0 + lv - mu.pow(2) - lv.exp()).mean()      # official kl_divergence, mean over batch and dimensions


class PCMLoss(DNACodonHashLoss):
    """Replaces the local slots' instance NT-Xent and the text-DNA CE in TRAINING calls with rows. Slot 0's NT-Xent, its 1 / 5 share and every other term stay on the pinned path."""
    def __init__(self, args):
        super().__init__(args)
        self.cibhash_ntxent_slot_norm = "all"     # sum / M: slot 0 alone must keep its 1 / 5 share, not become weight 1
        STATE["a"] = {"local": 1.0 / (2.0 * max(float(self.cibhash_temperature), 1e-6)), "text": 1.0 / (2.0 * max(float(getattr(self, "text_hash_ntxent_temperature", 0.07)), 1e-6))}
        assert getattr(self, "cibhash_ntxent_source", None) == "visual_token" and self.cibhash_local_target == "instance", "PCM expects the CURRENT visual-token instance recipe"
        assert str(getattr(self, "text_hash_ntxent_mode", "")) == "per_codebook" and self.text_hash_ntxent_skip_global, "PCM expects per_codebook text-DNA with the global slot skipped"

    def forward(self, *a, **kw):
        STATE["epoch"] = kw.get("epoch"); rows = STATE["rows"]; STATE["rows"] = None
        self._pcm_masks = relation_masks(rows.tolist() if torch.is_tensor(rows) else rows) if rows is not None else None
        self._pcm_text = self._text_pairs if rows is not None else None
        try:
            return super().forward(*a, **kw)
        finally:
            self._pcm_masks = None; self._pcm_text = None

    def _loss_cibhash_visual_per_codebook(self, visual_tokens_view1, visual_tokens_view2, temperature, text_part_raw=None, dynamic_tau_alpha=0.0, dynamic_tau_skip_global=False,
                                          local_target="instance", local_target_tau=0.2, axis_text=None, queue=None, slot_negatives="none"):
        masks = getattr(self, "_pcm_masks", None)
        lt = "none" if masks is not None else local_target
        glob, kl = super()._loss_cibhash_visual_per_codebook(visual_tokens_view1, visual_tokens_view2, temperature, text_part_raw=text_part_raw, dynamic_tau_alpha=dynamic_tau_alpha,
                                                             dynamic_tau_skip_global=dynamic_tau_skip_global, local_target=lt, local_target_tau=local_target_tau,
                                                             axis_text=axis_text, queue=queue, slot_negatives=slot_negatives)
        if masks is None:
            return glob, kl
        B, M, D = visual_tokens_view1.shape
        assert M == 5 and len(masks) == 4 and masks[0][0].shape == (B, B), (M, len(masks), B)
        total = glob; a = STATE["a"]["local"]; heads = STATE["heads"] if STATE["mode"] == "p1" else None
        for k in range(4):
            pos = torch.from_numpy(masks[k][0]).to(visual_tokens_view1.device); neg = torch.from_numpy(masks[k][1]).to(visual_tokens_view1.device)
            mu = F.normalize(visual_tokens_view1[:, k + 1, :], dim=-1, eps=1e-8); s = extra = None
            if heads is not None:
                lv = _logvar(heads.local[k], mu, _stat("local", k + 1)); s = lv.exp().sum(-1); extra = BETA * _vib(mu, lv)
            term = STATE["gamma"]["local"] * pair_loss(mu, mu, pos, neg, a, s, s, _stat("local", k + 1))
            if extra is not None:
                term = term + extra
            total = total + term / float(M)         # 1 / 5 share per local slot, as today's mean over 5
            if STATE["capture"] is not None:
                STATE["capture"].append({"path": "local", "m": k + 1, "term": term})
        if "local" not in STATE["grad_ratio"] and visual_tokens_view1.requires_grad:      # first batch only; new local terms vs today's local NT-Xent on the same tokens
            ce, _ = super()._loss_cibhash_visual_per_codebook(visual_tokens_view1, visual_tokens_view2, temperature, text_part_raw=text_part_raw, dynamic_tau_alpha=dynamic_tau_alpha,
                                                              dynamic_tau_skip_global=dynamic_tau_skip_global, local_target="instance", local_target_tau=local_target_tau,
                                                              axis_text=axis_text, queue=queue, slot_negatives=slot_negatives)
            gn = torch.autograd.grad(total - glob, visual_tokens_view1, retain_graph=True)[0][:, 1:].norm(); go = torch.autograd.grad(ce - glob, visual_tokens_view1, retain_graph=True)[0][:, 1:].norm()
            STATE["grad_ratio"]["local"] = {"new": float(gn), "old": float(go), "ratio": float(gn / go.clamp_min(1e-12))}
        return total, kl

    def _text_pairs(self, i_n, t_n):
        """i_n, t_n [B, 4, 12] unit norm (local slots). Mean over the 4 local slots, as today."""
        masks = self._pcm_masks; B, M, n = i_n.shape
        assert M == 4 and n == 12 and masks is not None, (M, n)
        a = STATE["a"]["text"]; heads = STATE["heads"] if STATE["mode"] == "p1" else None; terms = []; eye = torch.eye(B, dtype=torch.bool, device=i_n.device)
        for k in range(4):
            val = torch.from_numpy(masks[k][2]).to(i_n.device)
            pos = torch.from_numpy(masks[k][0]).to(i_n.device) | (eye & val[:, None] & val[None, :]); neg = torch.from_numpy(masks[k][1]).to(i_n.device)
            s1 = s2 = extra = None
            if heads is not None:
                l1, l2 = _logvar(heads.img[k], i_n[:, k], _stat("text", k + 1), .5), _logvar(heads.txt[k], t_n[:, k], _stat("text", k + 1), .5); s1, s2 = l1.exp().sum(-1), l2.exp().sum(-1); extra = BETA * (_vib(i_n[:, k], l1) + _vib(t_n[:, k], l2))
            term = STATE["gamma"]["text"] * pair_loss(i_n[:, k], t_n[:, k], pos, neg, a, s1, s2, _stat("text", k + 1))
            terms.append(term + extra if extra is not None else term)
            if STATE["capture"] is not None:
                STATE["capture"].append({"path": "text", "m": k + 1, "term": term})
        out = torch.stack(terms).mean()
        if "text" not in STATE["grad_ratio"] and i_n.requires_grad:      # first batch only; new text term vs today's symmetric CE on the same vectors
            lo = torch.einsum("bmd,cmd->mbc", i_n, t_n) / float(getattr(self, "text_hash_ntxent_temperature", 0.07)); y = torch.arange(B, device=lo.device).unsqueeze(0).expand(M, B).reshape(-1)
            ce = 0.5 * (F.cross_entropy(lo.reshape(M * B, B), y) + F.cross_entropy(lo.transpose(1, 2).reshape(M * B, B), y))
            gn = torch.autograd.grad(out, i_n, retain_graph=True)[0].norm(); go = torch.autograd.grad(ce, i_n, retain_graph=True)[0].norm()
            STATE["grad_ratio"]["text"] = {"new": float(gn), "old": float(go), "ratio": float(gn / go.clamp_min(1e-12))}
        return out


def dump(run_dir):
    if not run_dir or not os.path.isdir(run_dir):
        return
    out = {}
    for e, paths in STATE["stats"].items():
        out[e] = {}
        for pth, axes in paths.items():
            out[e][pth] = {}
            for m, v in axes.items():
                c = max(v["calls"], 1); out[e][pth][m] = dict(v, p_pos=v["p_pos"] / c, p_neg=v["p_neg"] / c, b=v["b"] / c, loss=v["loss"] / c, s=v["s"] / c, s_std=v["s_std"] / c, clamp=v["clamp"] / c, known_share=(v["pos"] + v["neg"]) / max(v["pos"] + v["neg"] + v["unknown"], 1), no_pos_row_share=v["rows_no_pos"] / max(v["rows"], 1))
    json.dump({"mode": STATE["mode"], "relation": STATE["rel_path"], "a": STATE["a"], "gamma": STATE["gamma"], "S0": S0, "beta": BETA, "grad_ratio": STATE["grad_ratio"], "per_epoch": out}, open(os.path.join(run_dir, "pcm_stats.json"), "w"), indent=1)
    if STATE["heads"] is not None:
        torch.save(STATE["heads"].state_dict(), os.path.join(run_dir, "pcm_heads.pth"))
