"""FNE-LEO core (2026-11-03; decision_fne_leo_screen_20261103, owner protocol 21:36 B1-B4): local lexical-element-overlap negative
exclusion in the per-slot pre-VQ instance NT-Xent. Imported by the FNE trainer overlay (stageFNE/overlay/train_siglip2.py) through
fne_entry.py; STATE["on"] False (--fne off) leaves the overlay on the pinned trainer's exact path.

Relation (frozen; built offline by build_relation.py on ALL own opt-train rows, max_df .20, the imported A3 v6 element rules): per local
axis m a row -> filtered element-word incidence (CSR over opt positions). In a training batch of trainset positions r_1..r_B:
  S^m[a, b] = 1  iff  a != b, image ids differ, both rows valid (has_text and non-empty axis-m caption), filtered word sets intersect.
Built exactly per batch from the stored word ids (no N x N relation, no RNG). Loss change (the ONLY change), local slots m >= 1, instance
target: after the existing self mask, logits at S^m.repeat(2, 2) are set to -1e9 (both candidate views, both anchor views; the positive
(i, i +- B) and self are never masked because S^m has a False diagonal). Retained logits keep the CURRENT dynamic tau. Slot 0 is untouched.
Normalization unchanged (cross-entropy mean over all 2B anchors per slot, then the CURRENT slot mean); an anchor with every negative
removed contributes exactly 0 loss / gradient and is counted. No attraction term. Evaluation-mode criterion calls (no rows) use the
pinned method."""
import json, os

import numpy as np
import torch
import torch.nn.functional as F

from loss_siglip2 import DNACodonHashLoss

STATE = {"on": False, "rel": None, "rel_path": None, "pos2opt": None, "rows": None, "epoch": None, "stats": {}, "capture": None, "bound": False}
NEG = -1e9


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
    rel = {"opt": z["opt"].astype(np.int64), "img": z["img"].astype(np.int64), "n_train": int(z["n_train"]),
           "axes": [(z[f"indptr_{m}"].astype(np.int64), z[f"indices_{m}"].astype(np.int64), z[f"valid_{m}"].astype(bool)) for m in range(1, 5)]}
    rel["meta"] = json.load(open(path.replace(".npz", ".json")))
    return rel


def bind(trainset, opt_idx, args):
    """In-process pin: the stored opt rows / image ids / caption file must be the trainer's own."""
    rel = STATE["rel"]; opt = np.asarray(opt_idx, dtype=np.int64)
    assert np.array_equal(opt, rel["opt"]), "FNE relation opt rows differ from the trainer's _opt_idx"
    assert len(trainset) == rel["n_train"], (len(trainset), rel["n_train"])
    meta = rel["meta"]
    assert os.path.realpath(str(args.qwen_text_cache_path)) == meta["caption_file"], (args.qwen_text_cache_path, meta["caption_file"])
    assert os.path.realpath(str(args.siglip2_feature_cache_dir)) == meta["cache_dir"], (args.siglip2_feature_cache_dir, meta["cache_dir"])
    ids = json.load(open(os.path.join(args.siglip2_feature_cache_dir, "image_ids.json"))); fr = np.asarray(trainset._feat_cache_rows)
    _, code = np.unique(np.asarray([str(ids[int(fr[int(p)])]) for p in opt]), return_inverse=True)
    assert np.array_equal(code.astype(np.int64), rel["img"]), "FNE relation image ids differ from the trainer's rows"
    p2o = np.full(rel["n_train"], -1, dtype=np.int64); p2o[opt] = np.arange(len(opt)); STATE["pos2opt"] = p2o; STATE["bound"] = True
    print(f"[fne] bound relation {STATE['rel_path']} to {len(opt)} opt rows; image ids / caption file / cache dir verified", flush=True)


def batch_masks(rows):
    """rows: trainset positions [B] -> list of 4 bool [B, B] masks (local axes 1..4), exact lexical-overlap predicate."""
    rel = STATE["rel"]; o = STATE["pos2opt"][np.asarray(rows, dtype=np.int64)]
    assert (o >= 0).all(), "a training row outside the bound opt rows"
    B = len(o); img = rel["img"][o]; diff = img[:, None] != img[None, :]
    out = []
    for indptr, indices, valid in rel["axes"]:
        rid = np.concatenate([np.full(indptr[x + 1] - indptr[x], k, dtype=np.int64) for k, x in enumerate(o)]) if B else np.zeros(0, np.int64)
        wid = np.concatenate([indices[indptr[x]:indptr[x + 1]] for x in o]) if B else np.zeros(0, np.int64)
        S = np.zeros((B, B), dtype=bool)
        if len(wid):
            u, inv = np.unique(wid, return_inverse=True)
            I = np.zeros((B, len(u)), dtype=np.float32); I[rid, inv] = 1.0
            S = (I @ I.T) > 0
        v = valid[o]
        S &= v[:, None] & v[None, :] & diff
        np.fill_diagonal(S, False)
        out.append(S)
    return out


def _acc(m, S2, sim_m, pos_idx, loss_m):
    """per-epoch statistics for local axis m (no gradient)."""
    e = str(STATE["epoch"]); st = STATE["stats"].setdefault(e, {}).setdefault(str(m), {
        "calls": 0, "anchors": 0, "neg_total": 0, "neg_masked": 0, "min_retained": None, "all_masked_anchors": 0, "loss_masked_sum": 0.0, "loss_unmasked_sum": 0.0})
    N = S2.shape[0]; B = N // 2
    with torch.no_grad():
        nm = S2.sum(1); ret = (N - 2) - nm
        st["calls"] += 1; st["anchors"] += N; st["neg_total"] += N * (N - 2); st["neg_masked"] += int(nm.sum())
        mr = int(ret.min()); st["min_retained"] = mr if st["min_retained"] is None else min(st["min_retained"], mr)
        st["all_masked_anchors"] += int((ret == 0).sum())
        st["loss_masked_sum"] += float(loss_m); st["loss_unmasked_sum"] += float(F.cross_entropy(sim_m, pos_idx))


def dump_stats(run_dir):
    if not run_dir or not os.path.isdir(run_dir):
        return
    per = {}
    for e, ax in STATE["stats"].items():
        per[e] = {m: dict(v, masked_share=v["neg_masked"] / max(v["neg_total"], 1), loss_masked_mean=v["loss_masked_sum"] / max(v["calls"], 1),
                          loss_unmasked_mean=v["loss_unmasked_sum"] / max(v["calls"], 1)) for m, v in ax.items()}
    json.dump({"relation": STATE["rel_path"], "relation_meta": STATE["rel"]["meta"] if STATE["rel"] else None, "per_epoch": per},
              open(os.path.join(run_dir, "fne_stats.json"), "w"), indent=1)


class FNELoss(DNACodonHashLoss):
    """DNACodonHashLoss with the FNE-LEO mask on the local slots of the visual-token instance NT-Xent (training calls with rows only)."""

    def forward(self, *a, **kw):
        STATE["epoch"] = kw.get("epoch"); self._fne_rows = STATE["rows"]; STATE["rows"] = None
        try:
            return super().forward(*a, **kw)
        finally:
            self._fne_rows = None

    def _loss_cibhash_visual_per_codebook(self, visual_tokens_view1, visual_tokens_view2, temperature, text_part_raw=None,
                                          dynamic_tau_alpha=0.0, dynamic_tau_skip_global=False, local_target="instance",
                                          local_target_tau=0.2, axis_text=None, queue=None, slot_negatives="none"):
        rows = getattr(self, "_fne_rows", None)
        if rows is None:
            return super()._loss_cibhash_visual_per_codebook(
                visual_tokens_view1, visual_tokens_view2, temperature, text_part_raw=text_part_raw, dynamic_tau_alpha=dynamic_tau_alpha,
                dynamic_tau_skip_global=dynamic_tau_skip_global, local_target=local_target, local_target_tau=local_target_tau,
                axis_text=axis_text, queue=queue, slot_negatives=slot_negatives)
        assert local_target == "instance" and slot_negatives == "none" and queue is None, (local_target, slot_negatives, queue is None)
        B, M, D = visual_tokens_view1.shape
        assert M == 5 and len(rows) == B, (M, len(rows), B)
        masks = batch_masks(rows.tolist() if torch.is_tensor(rows) else rows)
        T = max(float(temperature), 1e-6)
        use_dyn = (text_part_raw is not None and float(dynamic_tau_alpha) > 0.0 and text_part_raw.shape[0] == B and text_part_raw.shape[1] == M)
        alpha = min(float(dynamic_tau_alpha), 0.999)
        ntxent_per_cb = []
        for m in range(M):
            vm1 = visual_tokens_view1[:, m, :]
            vm2 = visual_tokens_view2[:, m, :]
            v = torch.cat([vm1, vm2], dim=0)
            v_n = F.normalize(v, dim=-1, eps=1e-8)
            sim_raw = v_n @ v_n.T
            if use_dyn and not (dynamic_tau_skip_global and m == 0):
                t_m = text_part_raw[:, m, :]
                t_m_n = F.normalize(t_m.float(), dim=-1)
                cos_tt = (t_m_n @ t_m_n.T).clamp(-1.0, 1.0)
                cos_tt_2 = cos_tt.repeat(2, 2)
                tau_ij = T * (1.0 + alpha * cos_tt_2).clamp_min(1e-4)
                sim = sim_raw / tau_ij
            else:
                sim = sim_raw / T
            N = 2 * B
            eye = torch.eye(N, device=sim.device, dtype=torch.bool)
            sim = sim.masked_fill(eye, -1e9)
            pos_idx = torch.cat([torch.arange(B, 2 * B, device=sim.device), torch.arange(0, B, device=sim.device)])
            if m > 0:
                S2 = torch.from_numpy(masks[m - 1]).to(sim.device).repeat(2, 2)          # FNE: both candidate views, both anchor views
                sim_pre = sim
                sim = sim.masked_fill(S2, NEG)
                ntxent_m = F.cross_entropy(sim, pos_idx)
                _acc(m, S2, sim_pre.detach(), pos_idx, ntxent_m.detach())
                if STATE["capture"] is not None:
                    STATE["capture"].append({"m": m, "pre": sim_pre.detach().clone(), "post": sim.detach().clone(), "S2": S2.clone(), "pos": pos_idx.clone()})
            else:
                ntxent_m = F.cross_entropy(sim, pos_idx)
                if STATE["capture"] is not None:
                    STATE["capture"].append({"m": 0, "pre": sim.detach().clone(), "post": sim.detach().clone(), "S2": None, "pos": pos_idx.clone()})
            ntxent_per_cb.append(ntxent_m)
        if getattr(self, "cibhash_ntxent_slot_norm", "computed") == "all":
            ntxent = torch.stack(ntxent_per_cb).sum() / float(M)
        else:
            ntxent = torch.stack(ntxent_per_cb).mean()
        kl = visual_tokens_view1.new_zeros(())
        return ntxent, kl
