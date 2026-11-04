"""SIB core (2026-11-03; directive_sib_pev_20261103.txt section 1): process state, balanced batch sampler and the SIB criterion. Imported by
the SIB trainer overlay (stageSIB/overlay/train_siglip2.py) through sib_entry.py; STATE["on"] False (--sib off) leaves the overlay on the
pinned trainer's exact path.

Criterion = DNACodonHashLoss built on a cfg copy with lambda_cibhash_ntxent = 0 and lambda_text_hash_ntxent = 0 (the original per-slot
instance NT-Xent and the diagonal text-DNA NT-Xent are NOT accumulated; every other term, weight and tensor unchanged), plus:
  global : the original visual-token NT-Xent on slot 0 only, between the two caption-free AUXILIARY forwards (aug0, aug1; quantizer EMA /
           revival skipped), static T = cibhash_temperature (the recipe skips the dynamic tau on the global slot), weight
           lambda_cibhash_ntxent / 5 (its share of the original 5-slot mean). A retrieval surrogate, NOT a full-DNA sufficiency objective.
  local  : sparse graph multi-positive contrastive on the CLEAN pre-VQ local tokens (the main forward), per axis: logits z_i.z_j / T (static
           T), candidates = trusted positives + negatives (s <= .5) only, target = positive affinities normalised to 1; anchors with no
           in-batch positive contribute nothing; mean over anchors, then over axes with >= 1 anchor; weight lambda_cibhash_ntxent * 4 / 5
           (the replaced local share of the original 5-slot mean).
  image-text : symmetric multi-positive contrastive on the actual RAW codon distributions q(c) = prod_r p_r(c_r) over the 64 triplets of
           each local slot (continuous_code = the codon head's base softmax; text_continuous_code for the caption path), score =
           sum_c sqrt(q_v q_t) / .1; positives = own clean caption (affinity 1) + trusted caption neighbours (affinity s), negatives s <= .5,
           unknown masked; mean over the four local slots of .5 (i2t + t2i); weight = lambda_text_hash_ntxent (unchanged).
  R      : for trusted in-batch edges e = (i, j) on axis m, r = (q_i + q_j) / 2, R_e = .5 KL(q_i || r) + .5 KL(q_j || r) on the live clean
           visual q; mean over edges per axis, then over active axes; R / log 2 added with weight beta (0 for SIB0, .1 for SIB). Computed and
           logged in both arms (common path). A conditional-IB surrogate on RAW soft codons under the pseudo-caption edge, not an estimate of
           the true semantic I(X; C | S) and not final-BIOG mutual information.
Pair relation in a batch, per axis (REVISION r2, decision_ia_completed_sib_review_20261103): positive = the pair is a fitted edge
(r2/sib_graph.py); negative = F_right(qcos) <= .5 with F_right(c) = #knots <= c / len(knots) (explicit right CDF, ties included); qcos =
round(float64 dot of the stored float32 unit features, 1e-7) -- the SAME function the graph was fitted with, on the SAME stored vectors (no
renormalisation at runtime). Pairs touching an invalid / missing axis caption or anything else are unknown (excluded). Self excluded.
r1 (stageSIB/sib_core.py) used cos <= quantile(knots, .5) on renormalised features against a graph fitted without renormalisation; invalid."""
import json, math, os

import numpy as np
import torch
import torch.nn.functional as F

STATE = {"on": False, "beta": 0.0, "graph": None, "graph_path": None, "stats": {}, "sampler": None}
T_IT = 0.1
CODON_TRIPLES = None
COS_Q = 1e7


def qcos(A, B, pairwise=False):
    """Quantised cosine of stored float32 unit vectors: round(float64 dot, 1e-7). pairwise=False: [a, b] matrix; True: row-wise [n]."""
    A, B = A.double(), B.double()
    c = (A * B).sum(-1) if pairwise else A @ B.T
    return torch.round(c * COS_Q) / COS_Q


def f_right(knots, c):
    """Empirical right CDF: #knots <= c / len(knots) (knots sorted float64)."""
    return torch.searchsorted(knots, c.contiguous(), right=True).double() / len(knots)


def load_graph(path):
    z = np.load(path)
    assert z["feat"].dtype == np.float32, "r2 graph expected (float32 unit features)"
    g = {"feat": torch.from_numpy(z["feat"]), "valid": torch.from_numpy(z["valid"]), "opt": z["opt"],
         "knots": [torch.from_numpy(z[f"knots_{m}"]).double() for m in range(4)], "edges": z["edges"], "aff": z["edge_aff"], "axis": z["edge_axis"]}
    assert all(bool((k[1:] >= k[:-1]).all()) for k in g["knots"]), "knots must be sorted"
    g["edge_map"] = [dict() for _ in range(4)]
    for (u, v), s, m in zip(g["edges"], g["aff"], g["axis"]):
        g["edge_map"][int(m)][(int(u), int(v))] = float(s); g["edge_map"][int(m)][(int(v), int(u))] = float(s)
    return g


class Rows(torch.utils.data.Dataset):
    """trainset items with the trainset position attached as '_row' (the graph's index space)."""
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        s = dict(self.ds[int(i)]); s["_row"] = int(i)
        return s


class BalancedSampler(torch.utils.data.Sampler):
    """Deterministic (seed 42 + epoch) batches of trainset positions from opt rows. Per batch, half the slots (bs // 2 images) go to
    positive-edge endpoints with equal per-axis edge quotas over the axes that still have unused edges this epoch (each edge used at most
    once per epoch; an exhausted axis's quota goes to the fill); duplicate image ids are removed; the rest is filled from one running
    permutation of all opt rows (continued across epochs, re-permuted when exhausted), skipping ids already in the batch. Batches per epoch =
    len(opt) // bs (the parent's drop_last count). Shared exactly by SIB0 and SIB."""
    def __init__(self, opt, bs, graph, seed=42):
        self.opt = np.asarray(opt, dtype=np.int64); self.bs = int(bs); self.n = len(self.opt) // self.bs; self.seed = int(seed)
        self.edges = [graph["edges"][graph["axis"] == m] for m in range(4)]
        self.epoch = 0; self.fill_rng = np.random.default_rng(self.seed); self.fill = self.fill_rng.permutation(self.opt); self.fp = 0
        self.log = []

    def __len__(self):
        return self.n

    def _next_fill(self):
        if self.fp >= len(self.fill):
            self.fill = self.fill_rng.permutation(self.opt); self.fp = 0
        x = int(self.fill[self.fp]); self.fp += 1
        return x

    def __iter__(self):
        rng = np.random.default_rng(self.seed + 1000 + self.epoch)
        order = [rng.permutation(len(e)) for e in self.edges]; ptr = [0, 0, 0, 0]
        used_edges = [0, 0, 0, 0]; seen = set()
        for _ in range(self.n):
            batch, inb = [], set()
            half = self.bs // 2
            active = [m for m in range(4) if ptr[m] < len(order[m])]
            if active:
                quota = max(1, half // (2 * len(active)))
                for m in active:
                    k = 0
                    while k < quota and ptr[m] < len(order[m]) and len(batch) < half:
                        u, v = (int(x) for x in self.edges[m][order[m][ptr[m]]]); ptr[m] += 1; k += 1; used_edges[m] += 1
                        for x in (u, v):
                            if x not in inb and len(batch) < half:
                                batch.append(x); inb.add(x)
            while len(batch) < self.bs:
                x = self._next_fill()
                if x not in inb:
                    batch.append(x); inb.add(x)
            seen.update(batch)
            yield batch
        self.log.append({"epoch": self.epoch, "batches": self.n, "edges_used_per_axis": used_edges, "edges_per_axis": [len(e) for e in self.edges],
                         "distinct_images_seen": len(seen), "opt_rows": int(len(self.opt))})
        self.epoch += 1


def q64(cc, m):
    """continuous code [B, 15, 4] -> RAW codon distribution of slot m (0..4) over the 64 triplets [B, 64] (id = b0 * 16 + b1 * 4 + b2)."""
    p = cc[:, 3 * m:3 * m + 3].float()
    return torch.einsum("bi,bj,bk->bijk", p[:, 0], p[:, 1], p[:, 2]).reshape(cc.shape[0], 64)


def kl(p, q):
    return (torch.xlogy(p, p) - torch.xlogy(p, q.clamp_min(1e-30))).sum(-1)


def relation(g, rows, m):
    """In-batch relation on axis m: pos [B, B] bool, aff [B, B] (positive affinity s), neg [B, B] bool; self / invalid -> neither."""
    B = len(rows); r = torch.as_tensor(rows)
    f = g["feat"][r, m]; val = g["valid"][r, m]                                   # stored float32 unit vectors, not renormalised
    neg = (f_right(g["knots"][m], qcos(f, f)) <= 0.5) & val[:, None] & val[None, :]
    pos = torch.zeros(B, B, dtype=torch.bool); aff = torch.zeros(B, B)
    em = g["edge_map"][m]
    for a in range(B):
        for b in range(B):
            if a != b:
                s = em.get((int(rows[a]), int(rows[b])))
                if s is not None:
                    pos[a, b] = True; aff[a, b] = s
    eye = torch.eye(B, dtype=torch.bool)
    neg = neg & ~eye & ~pos
    return pos, aff, neg, val


def multi_pos_ce(logits, pos_w, cand):
    """Rows with any positive weight: - sum_j w_j log softmax_{cand}(logits)_j, w normalised to 1. Returns (mean loss, n_rows)."""
    has = (pos_w > 0).any(1)
    if not bool(has.any()):
        return logits.new_zeros(()), 0
    lg = logits.masked_fill(~cand, -1e9)
    lsm = lg - torch.logsumexp(lg, dim=1, keepdim=True)
    w = pos_w / pos_w.sum(1, keepdim=True).clamp_min(1e-12)
    loss = -(w * lsm.masked_fill(~cand, 0.0)).sum(1)
    return loss[has].mean(), int(has.sum())


def make_criterion(args):
    import copy
    from loss_siglip2 import DNACodonHashLoss

    class SIBLoss(DNACodonHashLoss):
        def __init__(self, cfg):
            c2 = copy.copy(cfg); c2.lambda_cibhash_ntxent = 0.0; c2.lambda_text_hash_ntxent = 0.0
            super().__init__(c2)
            self.sib_lambda_cib = float(getattr(cfg, "lambda_cibhash_ntxent", 0.0)); self.sib_lambda_th = float(getattr(cfg, "lambda_text_hash_ntxent", 0.0))
            self.sib_T = float(getattr(cfg, "cibhash_temperature", 0.3)); self.sib_beta = float(STATE["beta"])

        def forward(self, outputs, *a, sib_aux=None, sib_rows=None, **kw):
            res = super().forward(outputs, *a, **kw)
            if sib_aux is None or sib_rows is None:
                return res
            g = STATE["graph"]; rows = [int(x) for x in (sib_rows.tolist() if torch.is_tensor(sib_rows) else sib_rows)]
            dev = outputs["continuous_code"].device; B = len(rows)
            st = {}
            # global: slot 0 visual-token NT-Xent between the two auxiliary forwards, static T
            z1 = sib_aux[0].get("cibhash_visual_tokens"); z1 = sib_aux[0]["semantic_visual_tokens"] if z1 is None else z1
            z2 = sib_aux[1].get("cibhash_visual_tokens"); z2 = sib_aux[1]["semantic_visual_tokens"] if z2 is None else z2
            z = F.normalize(torch.cat([z1[:, 0], z2[:, 0]]).float(), dim=-1); sim = (z @ z.T) / self.sib_T
            N = 2 * B; sim = sim.masked_fill(torch.eye(N, dtype=torch.bool, device=dev), -1e9)
            pos_idx = torch.cat([torch.arange(B, N, device=dev), torch.arange(0, B, device=dev)])
            l_glob = F.cross_entropy(sim, pos_idx)
            # local graph multi-positive (clean pre-VQ local tokens) + image-text on q64 + R
            zc = outputs.get("cibhash_visual_tokens"); zc = outputs["semantic_visual_tokens"] if zc is None else zc
            cc, tc = outputs["continuous_code"], outputs.get("text_continuous_code")
            ht = outputs.get("has_text_mask")
            loc, it, Rs, n_anchor, n_edge, ent_q, use_q, share = [], [], [], [], [], [], [], []
            for m in range(4):
                pos, aff, neg, val = relation(g, rows, m)
                pos, aff, neg, val = pos.to(dev), aff.to(dev), neg.to(dev), val.to(dev)
                zl = F.normalize(zc[:, m + 1].float(), dim=-1)
                lm, na = multi_pos_ce((zl @ zl.T) / self.sib_T, aff * pos, pos | neg)
                if na > 0:
                    loc.append(lm)
                n_anchor.append(na)
                qv = q64(cc, m + 1)
                ent_q.append(float(-(torch.xlogy(qv, qv)).sum(-1).mean().detach()))
                qbar = qv.mean(0).detach(); use_q.append(float(-(torch.xlogy(qbar, qbar)).sum()))
                if tc is not None:
                    qt = q64(tc, m + 1)
                    tval = val & (ht.to(dev).bool() if ht is not None else torch.ones_like(val))
                    S = torch.sqrt(qv.clamp_min(0) + 1e-12) @ torch.sqrt(qt.clamp_min(0) + 1e-12).T / T_IT          # [B_img, B_txt]
                    eye = torch.eye(B, dtype=torch.bool, device=dev)
                    w = aff * pos + eye.float() * tval.float()[None, :]                                              # own caption 1
                    cand = (pos | neg | eye) & tval[None, :] & val[:, None]
                    li, ni = multi_pos_ce(S, w * cand, cand)
                    lt, nt = multi_pos_ce(S.T, (w * cand).T, cand.T)
                    if ni > 0 and nt > 0:
                        it.append(0.5 * (li + lt))
                iu = torch.triu(pos, diagonal=1).nonzero()
                n_edge.append(int(len(iu)))
                if len(iu):
                    qi, qj = qv[iu[:, 0]], qv[iu[:, 1]]; r = 0.5 * (qi + qj)
                    Rs.append((0.5 * kl(qi, r) + 0.5 * kl(qj, r)).mean())
                    share.append(float((qi.argmax(1) == qj.argmax(1)).float().mean()))
            l_loc = torch.stack(loc).mean() if loc else zc.new_zeros(())
            l_it = torch.stack(it).mean() if it else zc.new_zeros(())
            R = (torch.stack(Rs).mean() / math.log(2.0)) if Rs else zc.new_zeros(())
            add = (self.sib_lambda_cib / 5.0) * l_glob + (self.sib_lambda_cib * 4.0 / 5.0) * l_loc + self.sib_lambda_th * l_it + self.sib_beta * R
            res = dict(res); res["loss"] = res["loss"] + add
            res["loss_cibhash_ntxent"] = (l_glob + 4.0 * l_loc) / 5.0                      # logged under the replaced column (same weighting)
            res["loss_text_hash_ntxent_add"] = l_it
            e = int(kw.get("epoch") or 0); s = STATE["stats"].setdefault(e, {"steps": 0, "glob": 0.0, "loc": 0.0, "it": 0.0, "R": 0.0, "R_steps": 0,
                                                                              "anchors": [0] * 4, "edges": [0] * 4, "q_entropy": [0.0] * 4,
                                                                              "usage_entropy": [0.0] * 4, "hard_share_sum": 0.0, "hard_share_n": 0})
            s["steps"] += 1; s["glob"] += float(l_glob.detach()); s["loc"] += float(l_loc.detach()); s["it"] += float(l_it.detach())
            if Rs:
                s["R"] += float(R.detach()); s["R_steps"] += 1
            for m in range(4):
                s["anchors"][m] += n_anchor[m]; s["edges"][m] += n_edge[m]; s["q_entropy"][m] += ent_q[m]; s["usage_entropy"][m] += use_q[m]
            if share:
                s["hard_share_sum"] += float(np.mean(share)); s["hard_share_n"] += 1
            return res

    return SIBLoss(args)


def dump_stats(run_dir):
    if run_dir and os.path.isdir(run_dir):
        smp = STATE.get("sampler")
        json.dump({"beta": STATE["beta"], "graph": STATE["graph_path"], "per_epoch": STATE["stats"], "sampler": smp.log if smp is not None else None},
                  open(os.path.join(run_dir, "sib_stats.json"), "w"), indent=1)
