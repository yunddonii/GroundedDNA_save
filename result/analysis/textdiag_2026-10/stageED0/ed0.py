"""stageED0/ed0.py -- text_code_kl cosine-vs-Euclidean codeword mismatch on CURRENT-BU0 (user order 2026-12-07 item 5; definition =
supervision ED0 of 2026-12-06). CPU, no training, no source change, opt-train batches only. See PREREGISTRATION_ED0.md.

Route B (primary): fresh deepcopy, trainer per-epoch setters, quantizer.freeze_after_epoch = 0 (EMA write + revival suppressed),
  view-1 forward, no_grad; gate: every quantizer buffer bit-identical afterwards.
Route A (secondary): the trainer step as stageWD.run_batch (view 1, normal EMA, view 2, criterion), no_grad; the loss's bank is
  outputs["codebooks"] (aliases the live bank, i.e. after both views' writes).
Gates: G1 batch-0 route-A total = stageWD.run_batch total (<= 1e-6 abs); G2 recomputed loss_text_code_kl = criterion value (<= 1e-6
  rel) every batch; G3 route B leaves quantizer buffers bit-identical; G4 finite readings (NA only for zero denominators).

  CUDA_VISIBLE_DEVICES='' GDNA_NUM_SEMANTIC_PARTS=5 python -B ed0.py --ckpt_dir D --epoch E --batches F --out OUT.json [--batch_ids 0]
"""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TD = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TD, "stageWD"))
import wdiag as W        # noqa: E402  (env / tree checks; imports MS, LS, TR from the worktree)

import numpy as np       # noqa: E402
import torch             # noqa: E402
import torch.nn.functional as F  # noqa: E402

LS = W.LS
NA = W.NA


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def check_args(args):
    req = {"vq_distance_mode": "euclidean", "text_code_kl_target": "own_text", "text_code_kl_path": "text",
           "codebook_update": "ema"}
    for k, v in req.items():
        assert str(getattr(args, k)) == v, f"{k}={getattr(args, k)} (need {v})"
    assert float(args.lambda_bu) == 0.0, "CURRENT-BU0 checkpoints only"
    assert float(args.lambda_text_code_kl) > 0.0
    assert bool(args.text_code_kl_skip_global)
    assert float(args.text_code_kl_share) == 0.0
    assert not bool(getattr(args, "u2_sphere_local", False))
    assert not bool(getattr(args, "mm_ema", False))
    assert not bool(getattr(args, "local_residual_quant", False))
    assert int(getattr(args, "codebook_freeze_after_epoch", -1)) == -1, args.codebook_freeze_after_epoch
    assert int(getattr(args, "vq_bypass_epochs", 0)) == 0


def kl_recompute(crit, z_v, z_t, bank, active):
    """the criterion's _loss_text_code_kl_per_codebook for the BU0 configuration, written out (for gate G2)."""
    tau_v, tau_t, thr = float(crit.text_code_kl_tau_v), float(crit.text_code_kl_tau_t), float(crit.text_code_kl_conf_threshold)
    K = bank.shape[1]
    zv, zt, cb = F.normalize(z_v, dim=-1), F.normalize(z_t, dim=-1), F.normalize(bank, dim=-1)
    losses = []
    for m in range(1, z_v.shape[1]):
        lv = zv[:, m] @ cb[m].T / tau_v
        lt = zt[:, m] @ cb[m].T / tau_t
        a = active[m].bool().unsqueeze(0)
        lv = torch.where(a, lv, torch.full_like(lv, -1e9)); lt = torch.where(a, lt, torch.full_like(lt, -1e9))
        pvl, pt = F.log_softmax(lv, -1), F.softmax(lt, -1)
        H = -(pt * pt.clamp_min(1e-8).log()).sum(-1)
        conf = (1.0 - H / math.log(float(K))).clamp(0.0, 1.0)
        if thr > 0.0:
            conf = torch.where(conf > thr, conf, torch.zeros_like(conf))
        kl = F.kl_div(pvl, pt, reduction="none").sum(-1) * conf
        losses.append(kl.sum() / (conf > 0).to(kl.dtype).sum().clamp_min(1.0) if thr > 0.0 else kl.mean())
    return torch.stack(losses).mean()


def readings(out, bank, active, has_text, crit):
    """per local slot counts (unit: image-slot observation)."""
    z_v = out["semantic_visual_tokens"].double()
    z_t = out["text_part_tokens"].double()
    iv = out["codebook_indices"]
    it = out["text_codebook_indices"]
    bank = bank.double()
    tau_t, thr = float(crit.text_code_kl_tau_t), float(crit.text_code_kl_conf_threshold)
    K = bank.shape[1]
    zv_n, zt_n, cb_n = F.normalize(z_v, dim=-1), F.normalize(z_t, dim=-1), F.normalize(bank, dim=-1)
    res = {}
    for m in range(1, z_v.shape[1]):
        a = active[m].bool()
        inf = torch.tensor(float("inf"), dtype=torch.float64)
        cv = zv_n[:, m] @ cb_n[m].T
        ct = zt_n[:, m] @ cb_n[m].T
        cos_v = torch.where(a.unsqueeze(0), cv, -inf).argmax(-1)
        cos_t = torch.where(a.unsqueeze(0), ct, -inf).argmax(-1)
        dv = ((z_v[:, m].unsqueeze(1) - bank[m].unsqueeze(0)) ** 2).sum(-1)
        dt = ((z_t[:, m].unsqueeze(1) - bank[m].unsqueeze(0)) ** 2).sum(-1)
        euc_v = torch.where(a.unsqueeze(0), dv, inf).argmin(-1)
        euc_t = torch.where(a.unsqueeze(0), dt, inf).argmin(-1)
        lt = torch.where(a.unsqueeze(0), ct / tau_t, torch.full_like(ct, -1e9))
        pt = F.softmax(lt, -1)
        H = -(pt * pt.clamp_min(1e-8).log()).sum(-1)
        conf = (1.0 - H / math.log(float(K))).clamp(0.0, 1.0)
        conf = torch.where(conf > thr, conf, torch.zeros_like(conf)) if thr > 0 else conf
        cp = conf > 0
        mm_v = cos_v != iv[:, m]
        mm_t = cos_t != it[:, m]
        ht = has_text
        res[str(m)] = {
            "n_rows": int(mm_v.numel()), "n_valid_caption": int(ht.sum()), "active_support": int(a.sum()),
            "n_conf_pass": int(cp.sum()), "n_conf_pass_without_caption": int((cp & ~ht).sum()),
            "k_img_all": int(mm_v.sum()), "k_img_conf": int((mm_v & cp).sum()),
            "k_txt_valid": int((mm_t & ht).sum()), "k_txt_conf": int((mm_t & cp).sum()),
            "sum_conf": float(conf.sum()), "sum_conf_mm_txt": float((conf * mm_t.double()).sum()),
            "sum_conf_mm_img": float((conf * mm_v.double()).sum()), "sum_conf_valid": float(conf[ht].sum()),
            "k_euc_recompute_img_differs": int((euc_v != iv[:, m]).sum()),
            "k_euc_recompute_txt_differs_valid": int(((euc_t != it[:, m]) & ht).sum()),
        }
    return res


def route_b(pristine, args, e, f1, seed):
    model = copy.deepcopy(pristine)
    crit = LS.DNACodonHashLoss(args).to("cpu")
    W.prepare_epoch(model, crit, args, e)
    q = model.quantizer
    q.freeze_after_epoch = 0
    assert int(q._frozen_epoch_now) == int(e) >= 0
    before = {n: b.detach().clone() for n, b in q.named_buffers()}
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    with torch.no_grad():
        out = model(**f1)
    changed = [n for n, b in q.named_buffers() if n in before and not torch.equal(before[n], b)]
    changed = [n for n in changed if n != "_revive_step"]
    bank = q.get_effective_codebooks().detach().clone()
    active = q.get_effective_active_mask().detach().clone()
    pb = pristine.quantizer.get_effective_codebooks()
    return out, bank, active, crit, {"quantizer_buffers_changed": changed, "bank_equals_pristine": bool(torch.equal(bank, pb))}


def route_a(pristine, args, e, f1, f2, ck, seed):
    model = copy.deepcopy(pristine)
    crit = LS.DNACodonHashLoss(args).to("cpu")
    W.prepare_epoch(model, crit, args, e)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    with torch.no_grad():
        out1 = model(**f1)
        o1 = {k: v.detach().clone() for k, v in out1.items() if torch.is_tensor(v)}
        out2 = model(**f2)
        ld = crit(outputs=out1, epoch=e, outputs_view2=out2, **ck)
    bank = out1["codebooks"].detach().clone()          # the alias the loss read (after both writes)
    active = out1["codebook_active_mask"].detach().clone()
    return o1, out1, bank, active, crit, ld


def add(acc, r):
    for m, d in r.items():
        a = acc.setdefault(m, {k: 0 for k in d})
        for k, v in d.items():
            a[k] = max(a[k], v) if k == "active_support" else a[k] + v
    return acc


def finish(acc):
    out = {}
    for m, d in acc.items():
        d = dict(d)                                     # counts summed over batches; active_support = max over batches
        d["W_txt"] = d["sum_conf_mm_txt"] / d["sum_conf"] if d["sum_conf"] > 0 else NA
        d["W_img"] = d["sum_conf_mm_img"] / d["sum_conf"] if d["sum_conf"] > 0 else NA
        d["share_txt_valid"] = d["k_txt_valid"] / d["n_valid_caption"] if d["n_valid_caption"] > 0 else NA
        d["share_img_all"] = d["k_img_all"] / d["n_rows"] if d["n_rows"] > 0 else NA
        d["share_txt_conf"] = d["k_txt_conf"] / d["n_conf_pass"] if d["n_conf_pass"] > 0 else NA
        d["share_img_conf"] = d["k_img_conf"] / d["n_conf_pass"] if d["n_conf_pass"] > 0 else NA
        out[m] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True); ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--batches", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--batch_ids", default=None)
    a = ap.parse_args()
    if os.path.lexists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    ckpt_dir = os.path.abspath(a.ckpt_dir)
    args = W.load_args(ckpt_dir)
    check_args(args)
    bat = json.load(open(a.batches))
    assert bat["dataset"] == W.ds_key(args)
    ids = [int(x) for x in a.batch_ids.split(",")] if a.batch_ids else list(range(W.N_BATCH))
    tr, _, _, _ = W.build_trainset(args)
    mp = os.path.join(ckpt_dir, "model_state_dict.pth")
    pristine = W.pristine_model(args, mp)
    res = {"ckpt_dir": ckpt_dir, "epoch": a.epoch, "model_sha256": sha256(mp), "tool_sha256": sha256(__file__),
           "wdiag_sha256": sha256(W.__file__), "batches_file": os.path.abspath(a.batches),
           "batches_sha256": sha256(a.batches), "batch_ids": ids,
           "taus": {"tau_v": float(args.text_code_kl_tau_v), "tau_t": float(args.text_code_kl_tau_t),
                    "conf_threshold": float(args.text_code_kl_conf_threshold)}, "batches": {}}
    accB, accA = {}, {}
    ab = {"img_idx_differs": 0, "txt_idx_differs_valid": 0, "n": 0, "n_valid": 0}
    g2_worst = 0.0
    for j, b in enumerate(ids):
        rows = bat["trainset_index_batches"][b]
        W.assert_rows_opt(tr, rows, args)
        t0 = time.time()
        f1, f2, ck = W.trainer_inputs(W.collate(tr, rows), pristine)
        ht = f1.get("cached_has_text")
        has_text = torch.ones(len(rows), dtype=torch.bool) if ht is None else ht.bool().reshape(-1)
        seed = 1000 + b
        o1, out1, bankA, actA, critA, ld = route_a(pristine, args, a.epoch, f1, f2, ck, seed)
        mine = kl_recompute(critA, out1["semantic_visual_tokens"], out1["text_part_tokens"], bankA, actA)
        ref = ld["loss_text_code_kl"]
        rel = float((mine - ref).abs() / ref.abs().clamp_min(1e-12))
        g2_worst = max(g2_worst, rel)
        if not rel <= 1e-6:
            W.dump_json({**res, "G2_fail": {"batch": b, "mine": float(mine), "criterion": float(ref), "rel": rel}},
                        a.out + ".GATEFAIL.json")
            raise SystemExit(4)
        if j == 0:
            r = W.run_batch(pristine, args, a.epoch, f1, f2, ck, seed=seed, keep_detail=False)
            d = abs(float(r["total"]) - float(ld["loss"]))
            res["G1_run_batch_total_abs_diff"] = d
            print(f"G1 |run_batch total - route A total| = {d:.3g}", flush=True)
            if not d <= 1e-6:
                W.dump_json(res, a.out + ".GATEFAIL.json")
                raise SystemExit(3)
        outB, bankB, actB, critB, g3 = route_b(pristine, args, a.epoch, f1, seed)
        if g3["quantizer_buffers_changed"] or not g3["bank_equals_pristine"]:
            W.dump_json({**res, "G3_fail": g3}, a.out + ".GATEFAIL.json")
            raise SystemExit(5)
        rB = readings(outB, bankB, actB, has_text, critB)
        rA = readings(out1, bankA, actA, has_text, critA)
        add(accB, rB); add(accA, rA)
        for m in range(1, outB["codebook_indices"].shape[1]):
            ab["img_idx_differs"] += int((outB["codebook_indices"][:, m] != o1["codebook_indices"][:, m]).sum())
            ab["txt_idx_differs_valid"] += int(((outB["text_codebook_indices"][:, m] != o1["text_codebook_indices"][:, m]) & has_text).sum())
            ab["n"] += len(rows); ab["n_valid"] += int(has_text.sum())
        res["batches"][str(b)] = {"route_B": rB, "route_A": rA, "G2_rel": rel, "routing_mode": out1.get("routing_mode"),
                                  "seconds": round(time.time() - t0, 1)}
        tot = sum(v["k_txt_conf"] for v in rB.values()); npass = sum(v["n_conf_pass"] for v in rB.values())
        print(f"batch {b}: G2 rel {rel:.2g}; route B text mismatch (conf-pass) {tot}/{npass} "
              f"({res['batches'][str(b)]['seconds']} s)", flush=True)
    res["G2_worst_rel"] = g2_worst
    res["route_B"] = finish(accB)
    res["route_A"] = finish(accA)
    res["route_A_vs_B_view1_indices"] = ab
    W.require_finite_stats({"B": res["route_B"], "A": res["route_A"]}, "readings")
    W.dump_json(res, a.out + ".partial")
    os.replace(a.out + ".partial", a.out)


if __name__ == "__main__":
    main()
