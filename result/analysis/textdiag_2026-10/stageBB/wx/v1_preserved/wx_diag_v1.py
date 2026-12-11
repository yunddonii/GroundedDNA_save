"""WX (2026-11-27, user order "1과 2 진행." item 2): fixed diagnostic of the per-slot text whitening on the EXISTING VTB2 checkpoints.
No training, no optimizer step, no statistics refit, no new checkpoint. CPU only.

Entries (wx_manifest.json; identity = file bytes): for each dataset (COCO e044, NUS e009, Flickr e009, the fixed endpoints)
  VTB2_<ds>  the VTB2 final checkpoint (vision + text blocks 10-11 trained);
  CTRL_<ds>  the VB2 final checkpoint + the text suffix FROZEN at its pretrained init, built exactly as E-T2's side B (live = cache to
             fp16 level by E-T1 / E-T2 gate 1): the positive control of every measurement below.
Fixed spaces and statistics: mu_m, W_m = the run's own per-slot whitening (args text_whiten_npz, loaded by the model: W_m = U diag((S+eps)
^-gamma) U^T, gamma .25, eps 1e-5, fit on the opt_train cache rows of the FROZEN CLIP caption features). Local slots m = 1..4 only.

Part A (no gradient; model.eval(); every opt_train cache row = the whitening fit population; rows / slots / captions identical for live
and cache): x_c = cached caption feature (text_part.f16.npy, frozen CLIP), x_l = the model's own text suffix on the cached layer-10 input
(_clip_text_suffix_features, the training input site).
  A1 fit check      |mean(x_c) - mu_m|_inf (should be ~0: same population and features as the fit)
  A2 mean shift     raw space:      |mean(x_l) - mu_m| / s_m, |mean(x_c) - mu_m| / s_m, |mean(x_l) - mean(x_c)| / s_m,
                    s_m = RMS spread of x_c around its mean;  whitened space (y = (x - mu_m) W_m): the same with y and s_m^w;
                    share of |mean(x_l) - mean(x_c)|^2 in the low-variance half of the fit's eigenbasis (S below its median)
  A3 per row        cos(x_l, x_c) median / 1st percentile; |x_l| / |x_c| median
  A4 anchors        the model's caption anchor path for local slots (_local_raw_to_anchor_tokens: whitening -> prompts -> per-slot
                    text adapter) on x_l and on x_c, same checkpoint: per-slot median cos(anchor_l, anchor_c); mean over rows of the
                    mean pairwise cosine between the 4 slot anchors (live vs cache), also reported in raw and whitened space, each
                    space labelled (cosines are never compared across spaces)
  A5 counts         rows, zero-norm cache / live slot vectors (excluded with a count; any non-finite value fails the entry)
Part B (gradient only, no update): 8 batches x 64 opt_train rows (permutation seed 20261127), the trainer's view-1 / view-2 training
forwards and criterion as in E-T2 (quantizer update_mode frozen_for_diag); the model's _whiten_slots is wrapped to keep (x, y) of the call
whose input requires grad (the live caption input); g_x, g_y = d total / d x, d total / d y by torch.autograd.grad (no .backward, no
optimizer). Checks: the call happened once per batch with 5 columns at offset 0; g_x = g_y W^T per slot (VJP of y = (x - mu) W) within
1e-4 relative. Reported per local slot: gain = |g_x| / |g_y| (Frobenius over the batch rows; NA with reason if |g_y| = 0) and the share
of |g|^2 in the low-variance half for g_y and g_x. This separates the fixed W from the adapter / loss that produce g_y; W's singular values
alone are not a task-gradient statement.
Reading: descriptive evidence of shift / conditioning / directional gain only; NOT a basis for removing or refitting the whitening, NOT a
causal text-unfreeze effect, NOT a retrieval claim. E-T2's NUS failure stands.
Usage:  wx_diag.py selftest
        wx_diag.py static --manifest M --manifest_sha SHA      (every entry's byte identity, no forward)
        wx_diag.py real --manifest M --manifest_sha SHA --entry NAME   (writes the entry's out once)
        wx_diag.py ctrl_gate WX_CTRL_coco.json WX_CTRL_nus.json WX_CTRL_flickr.json   (fixed gate before any VTB2 entry)"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch

TD = "/home/yschoi/gdna_textdiag/result/analysis/textdiag_2026-10"
ROW_SEED, N_BATCH, BATCH, CHUNK = 20261127, 8, 64, 256
VJP_TOL = 1e-4


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ pure measurements (tested by selftest / pytest)

def lowvar_basis(S, U):
    """columns of U whose variance S is below the median: the low-variance half of the fit's eigenbasis."""
    S = np.asarray(S, dtype=np.float64)
    return np.asarray(U, dtype=np.float64)[:, S < np.median(S)]


def share_in(v, B):
    v = np.asarray(v, dtype=np.float64)
    tot = float(np.sum(v * v))
    if tot == 0.0:
        return None
    p = v @ B
    return float(np.sum(p * p) / tot)


def spread(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum((x - x.mean(0)) ** 2, axis=1))))


def whiten(x, mu, W):
    return (np.asarray(x, dtype=np.float64) - np.asarray(mu, dtype=np.float64)) @ np.asarray(W, dtype=np.float64)


def shift_stats(xl, xc, mu, W, S, U):
    """one slot: xl, xc [N, D] (same rows), mu [D], W [D, D]; returns the A2 numbers."""
    s = spread(xc)
    yc, yl = whiten(xc, mu, W), whiten(xl, mu, W)
    sw = spread(yc)
    ml, mc = xl.mean(0), xc.mean(0)
    B = lowvar_basis(S, U)
    na = lambda a, b: None if b == 0 else float(a / b)
    return {"fit_check_max_abs_mean_minus_mu": float(np.max(np.abs(mc - mu))),
            "raw": {"live_mean_minus_mu": na(np.linalg.norm(ml - mu), s), "cache_mean_minus_mu": na(np.linalg.norm(mc - mu), s),
                    "live_minus_cache_mean": na(np.linalg.norm(ml - mc), s), "spread": s},
            "whitened": {"live_mean": na(np.linalg.norm(yl.mean(0)), sw), "cache_mean": na(np.linalg.norm(yc.mean(0)), sw),
                         "live_minus_cache_mean": na(np.linalg.norm(yl.mean(0) - yc.mean(0)), sw), "spread": sw},
            "lowvar_share_of_mean_shift": share_in(ml - mc, B)}


def row_stats(xl, xc):
    nl, nc = np.linalg.norm(xl, axis=1), np.linalg.norm(xc, axis=1)
    ok = (nl > 0) & (nc > 0)
    cos = np.sum(xl[ok] * xc[ok], axis=1) / (nl[ok] * nc[ok])
    return {"rows": int(len(xl)), "zero_norm_live": int(np.sum(nl == 0)), "zero_norm_cache": int(np.sum(nc == 0)),
            "cos_live_cache_median": float(np.median(cos)) if ok.any() else None,
            "cos_live_cache_p01": float(np.percentile(cos, 1)) if ok.any() else None,
            "norm_ratio_median": float(np.median(nl[ok] / nc[ok])) if ok.any() else None}


def pairwise_slot_cos(A):
    """A [N, 4, D]: mean over rows of the mean cosine over the 6 slot pairs (rows with a zero vector are skipped)."""
    A = np.asarray(A, dtype=np.float64)
    n = np.linalg.norm(A, axis=2)
    ok = (n > 0).all(axis=1)
    An = A[ok] / n[ok][..., None]
    c = np.einsum("nmd,nkd->nmk", An, An)
    iu = np.triu_indices(A.shape[1], 1)
    return float(c[:, iu[0], iu[1]].mean()) if ok.any() else None


def per_slot_cos(Al, Ac):
    out = []
    for m in range(Al.shape[1]):
        a, b = Al[:, m], Ac[:, m]
        na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        ok = (na > 0) & (nb > 0)
        out.append(float(np.median(np.sum(a[ok] * b[ok], axis=1) / (na[ok] * nb[ok]))) if ok.any() else None)
    return out


def vjp_check_and_gain(gx, gy, W, S, U):
    """one slot: gx, gy [N, D]; W [D, D]. Returns (max relative VJP error, gain or None + reason, low-var shares)."""
    gx, gy = np.asarray(gx, dtype=np.float64), np.asarray(gy, dtype=np.float64)
    pred = gy @ np.asarray(W, dtype=np.float64).T
    den = max(float(np.linalg.norm(gx)), 1e-30)
    err = float(np.linalg.norm(gx - pred) / den) if np.linalg.norm(gx) > 0 or np.linalg.norm(pred) > 0 else 0.0
    ny = float(np.linalg.norm(gy))
    B = lowvar_basis(S, U)
    if ny == 0.0:
        return err, {"gain": None, "reason": "upstream gradient is exactly zero", "lowvar_share_gy": None, "lowvar_share_gx": None}
    return err, {"gain": float(np.linalg.norm(gx) / ny), "reason": None, "lowvar_share_gy": _row_share(gy, B),
                 "lowvar_share_gx": _row_share(gx, B)}


def _row_share(g, B):
    tot = float(np.sum(g * g))
    if tot == 0.0:
        return None
    p = g @ B
    return float(np.sum(p * p) / tot)


def selftest():
    rng = np.random.default_rng(0)
    D, N = 8, 400
    S = np.linspace(4.0, 0.01, D)
    U, _ = np.linalg.qr(rng.normal(size=(D, D)))
    xc = rng.normal(size=(N, D)) @ (U * np.sqrt(S)).T + 1.0
    mu = xc.mean(0)
    W = U @ np.diag((S + 1e-5) ** -0.25) @ U.T
    ok = {}
    st = shift_stats(xc.copy(), xc, mu, W, S, U)
    ok["live = cache -> live-minus-cache shift 0 in both spaces"] = st["raw"]["live_minus_cache_mean"] == 0.0 and st["whitened"]["live_minus_cache_mean"] < 1e-12
    ok["fit check ~0 when mu is the cache mean"] = st["fit_check_max_abs_mean_minus_mu"] < 1e-12
    d = np.zeros(D); d[0] = 0.5
    st2 = shift_stats(xc + d, xc, mu, np.eye(D), S, np.eye(D))
    ok["W = I: whitened shift = raw shift"] = abs(st2["whitened"]["live_minus_cache_mean"] - st2["raw"]["live_minus_cache_mean"]) < 1e-12
    ok["known shift recovered"] = abs(st2["raw"]["live_minus_cache_mean"] - 0.5 / spread(xc)) < 1e-12
    ok["shift along a top-variance axis -> low-var share 0"] = shift_stats(xc + d, xc, mu, W, S, np.eye(D))["lowvar_share_of_mean_shift"] == 0.0
    A = rng.normal(size=(N, 4, D))
    ok["identical anchors -> per-slot cos 1"] = all(abs(c - 1) < 1e-12 for c in per_slot_cos(A, A))
    sw = A[:, [1, 0, 2, 3]]
    ok["slot swap detected (slots 0,1 cos << 1)"] = per_slot_cos(sw, A)[0] < 0.5 and per_slot_cos(sw, A)[2] > 0.999
    same = np.repeat(A[:, :1], 4, axis=1)
    ok["4 identical slots -> pairwise cos 1"] = abs(pairwise_slot_cos(same) - 1) < 1e-12
    gy = rng.normal(size=(64, D))
    err, g = vjp_check_and_gain(gy @ np.eye(D).T, gy, np.eye(D), S, U)
    ok["W = I -> VJP error 0 and gain 1"] = err < 1e-12 and abs(g["gain"] - 1) < 1e-12
    err, g = vjp_check_and_gain(gy @ W.T, gy, W, S, U)
    ok["true VJP passes the 1e-4 check"] = err < VJP_TOL
    err_bad, _ = vjp_check_and_gain(gy @ W.T * 1.01, gy, W, S, U)
    ok["a 1% wrong VJP fails the check"] = err_bad > VJP_TOL
    _, gz = vjp_check_and_gain(np.zeros((4, D)), np.zeros((4, D)), W, S, U)
    ok["zero upstream gradient -> gain NA with reason"] = gz["gain"] is None and gz["reason"]
    Wd = np.diag([1.0] * (D // 2) + [3.0] * (D // 2)); Ue = np.eye(D); Se = np.array([4.0] * (D // 2) + [0.1] * (D // 2))
    gy2 = np.zeros((1, D)); gy2[0, -1] = 1.0
    _, g2 = vjp_check_and_gain(gy2 @ Wd.T, gy2, Wd, Se, Ue)
    ok["known diagonal W: gain 3 on a low-variance direction, share 1"] = abs(g2["gain"] - 3) < 1e-12 and g2["lowvar_share_gx"] == 1.0
    for k, v in ok.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")
    return 0 if all(ok.values()) else 1


# ------------------------------------------------------------------ real run

def build(entry):
    spec_path = f"{TD}/stageWD/wdiag.py"
    import importlib.util
    spec = importlib.util.spec_from_file_location("wdiag_for_wx", spec_path)
    WD = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(WD)
    args = WD.load_args(entry["run_dir"])
    ck = entry["checkpoint"]
    if entry["kind"] == "VTB2":
        assert bool(getattr(args, "clip_text_suffix", False)) and str(args.train_clip_text_blocks) == "10,11", "not a VTB2 run"
        model = WD.pristine_model(args, ck)
    else:                                                      # CTRL = E-T2 side B: VB2 checkpoint + frozen text suffix on _pfx10t
        assert not bool(getattr(args, "clip_text_suffix", False)) and str(args.train_clip_vision_blocks) == "10,11", "not a VB2 run"
        args = copy.deepcopy(args)
        args.clip_text_suffix = True
        args.train_clip_text_blocks = ""
        args.siglip2_feature_cache_dir = str(args.siglip2_feature_cache_dir).rstrip("/") + "t"
        WD.set_random_seed(int(getattr(args, "random_seed", 42)))
        model = WD.MS.SigLIP2SemanticOTModel(args).to("cpu")
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        own = {k: v for k, v in model.state_dict().items() if k.startswith("clip_text_suffix.")}
        assert own and not any(k.startswith("clip_text_suffix.") for k in sd)
        res = model.load_state_dict({**sd, **own}, strict=False)
        assert not [k for k in res.missing_keys if "backbone." not in k] and not res.unexpected_keys, res
    assert getattr(model, "_text_whiten_ready", False) and getattr(model, "_text_whiten_per_slot", False), "per-slot whitening not loaded"
    assert str(getattr(args, "siglip2_feature_cache_dir")).rstrip("/").endswith("_pfx10t"), args.siglip2_feature_cache_dir
    return WD, args, model


def part_a(model, cache, rows):
    tp = np.load(os.path.join(cache, "text_part.f16.npy"), mmap_mode="r")
    pre = np.load(os.path.join(cache, "text_prefix_l10.f16.npy"), mmap_mode="r")
    msk = np.load(os.path.join(cache, "text_prefix_mask.bool.npy"), mmap_mode="r")
    eos = np.load(os.path.join(cache, "text_prefix_eos.i16.npy"), mmap_mode="r")
    xc = np.asarray(tp[rows][:, 1:5], dtype=np.float32)
    XL, AL, AC = [], [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), CHUNK):
            r = rows[i:i + CHUNK]
            live = model._clip_text_suffix_features(torch.from_numpy(np.asarray(pre[r])), torch.from_numpy(np.asarray(msk[r])),
                                                    torch.from_numpy(np.asarray(eos[r]).astype(np.int64)))
            XL.append(live.float().numpy())
            AL.append(model._local_raw_to_anchor_tokens(live.float()).float().numpy())
            AC.append(model._local_raw_to_anchor_tokens(torch.from_numpy(xc[i:i + CHUNK])).float().numpy())
    xl, al, ac = np.concatenate(XL), np.concatenate(AL), np.concatenate(AC)
    for nm, a in (("live", xl), ("cache", xc), ("anchor_live", al), ("anchor_cache", ac)):
        if not np.isfinite(a).all():
            raise RuntimeError(f"non-finite {nm} values")
    mu = model.text_whiten_mu.double().numpy()
    W = model.text_whiten_W.double().numpy()
    return xl, xc, al, ac, mu, W


def run_entry(entry, out):
    WD, args, model = build(entry)
    cache = str(args.siglip2_feature_cache_dir).rstrip("/")
    rows = np.load(os.path.join(cache, "opt_train_rows.npy")).astype(np.int64)
    z = np.load(args.text_whiten_npz)
    S_all, U_all = z["S"], z["U"]
    xl, xc, al, ac, mu, W = part_a(model, cache, rows)
    res = {"entry": entry["name"], "kind": entry["kind"], "dataset": entry["dataset"], "epoch": entry["epoch"], "rows": int(len(rows)),
           "whitening": {"npz": args.text_whiten_npz, "gamma": float(getattr(args, "text_whiten_gamma", 0.25)),
                         "eps": float(getattr(args, "text_whiten_eps", 1e-5))}, "slots": {}}
    yc = np.stack([whiten(xc[:, m], mu[m + 1], W[m + 1]) for m in range(4)], 1)
    yl = np.stack([whiten(xl[:, m], mu[m + 1], W[m + 1]) for m in range(4)], 1)
    for m in range(4):
        res["slots"][str(m + 1)] = {"shift": shift_stats(xl[:, m].astype(np.float64), xc[:, m].astype(np.float64), mu[m + 1], W[m + 1],
                                                         S_all[m + 1], U_all[m + 1]),
                                    "rows": row_stats(xl[:, m], xc[:, m])}
    res["anchors"] = {"space": "adapter output (_local_raw_to_anchor_tokens), cosine = scale-free",
                      "per_slot_cos_live_vs_cache_median": per_slot_cos(al, ac),
                      "pairwise_slot_cos": {"adapter_live": pairwise_slot_cos(al), "adapter_cache": pairwise_slot_cos(ac),
                                            "whitened_live": pairwise_slot_cos(yl), "whitened_cache": pairwise_slot_cos(yc),
                                            "raw_live": pairwise_slot_cos(xl), "raw_cache": pairwise_slot_cos(xc)}}
    res["part_b"] = part_b(WD, args, model, entry, W, S_all, U_all)
    json.dump(res, open(out, "x"), indent=1, allow_nan=False)
    return res


def part_b(WD, args, model, entry, W, S_all, U_all):
    tr, opt, _, _ = WD.build_trainset(args)
    g = np.random.default_rng(ROW_SEED)
    rows = g.permutation(np.asarray(opt))[:N_BATCH * BATCH]
    epoch = int(entry["epoch"])
    LS = WD.LS
    slots = {str(m): {"gx2": 0.0, "gy2": 0.0, "vjp_err_max": 0.0, "gx": [], "gy": []} for m in range(1, 5)}
    calls_per_batch = []
    for b in range(N_BATCH):
        bt = WD.collate(tr, rows[b * BATCH:(b + 1) * BATCH])
        m_ = copy.deepcopy(model)
        crit = LS.DNACodonHashLoss(args).to("cpu")
        WD.prepare_epoch(m_, crit, args, epoch)
        m_.quantizer.update_mode = "frozen_for_diag"
        m_.train()
        cap = []
        orig = m_._whiten_slots

        def wrapped(x, slot_offset=0, _orig=orig, _cap=cap):
            y = _orig(x, slot_offset)
            if x.requires_grad:
                _cap.append((x, y, slot_offset))
            return y
        m_._whiten_slots = wrapped
        f1, f2, crit_kw = WD.trainer_inputs(bt, m_)
        pk = {k: bt[k] for k in ("cached_text_prefix_l10", "cached_text_prefix_mask", "cached_text_prefix_eos")}
        out1 = m_(**f1, **pk)
        f2b = dict(f2)
        f2b["text_part_live_override"] = out1["text_part_live"].detach()
        out2 = m_(**f2b)
        ld = crit(outputs=out1, epoch=epoch, outputs_view2=out2, **crit_kw)
        total = ld["loss"]
        if not (torch.is_tensor(total) and bool(torch.isfinite(total.detach()).all())):
            raise RuntimeError("non-finite or missing total loss")
        calls_per_batch.append(len(cap))
        if len(cap) != 1 or cap[0][2] != 0 or cap[0][0].shape[1] != 5:
            raise RuntimeError(f"batch {b}: expected one live whitening call with 5 columns at offset 0, got {[(c[0].shape, c[2]) for c in cap]}")
        x, y, _ = cap[0]
        gx, gy = torch.autograd.grad(total, [x, y], allow_unused=True)
        if gx is None or gy is None:
            raise RuntimeError(f"batch {b}: no gradient reached the whitening input / output")
        gx, gy = gx.double().numpy(), gy.double().numpy()
        if not (np.isfinite(gx).all() and np.isfinite(gy).all()):
            raise RuntimeError(f"batch {b}: non-finite gradient")
        for m in range(1, 5):
            err, _ = vjp_check_and_gain(gx[:, m], gy[:, m], W[m], S_all[m], U_all[m])
            s = slots[str(m)]
            s["vjp_err_max"] = max(s["vjp_err_max"], err)
            s["gx"].append(gx[:, m]); s["gy"].append(gy[:, m])
    out = {"rows": int(len(rows)), "row_seed": ROW_SEED, "batches": N_BATCH, "batch": BATCH, "live_whitening_calls_per_batch": calls_per_batch,
           "vjp_tol": VJP_TOL, "slots": {}}
    for m in range(1, 5):
        s = slots[str(m)]
        GX, GY = np.concatenate(s["gx"]), np.concatenate(s["gy"])
        _, gain = vjp_check_and_gain(GX, GY, W[m], S_all[m], U_all[m])
        if s["vjp_err_max"] > VJP_TOL:
            raise RuntimeError(f"slot {m}: g_x != g_y W^T (max relative error {s['vjp_err_max']:.2e})")
        out["slots"][str(m)] = {"vjp_err_max": s["vjp_err_max"], **gain,
                                "W_gain_range_context": float(np.max((S_all[m] + 1e-5) ** -0.25) / np.min((S_all[m] + 1e-5) ** -0.25))}
    return out


CTRL_GATE = {"cos_live_cache_p01_min": 0.999, "raw_live_minus_cache_mean_max": 0.01, "anchor_cos_median_min": 0.999}


def ctrl_gate(res):
    """the positive control (frozen text suffix): live must equal the cache to fp16 level, so the measurement path is the intended one."""
    ok = {}
    for m in ("1", "2", "3", "4"):
        r = res["slots"][m]
        ok[f"slot {m}: cos(live, cache) p01 >= {CTRL_GATE['cos_live_cache_p01_min']}"] = (r["rows"]["cos_live_cache_p01"] or 0) >= CTRL_GATE["cos_live_cache_p01_min"]
        v = r["shift"]["raw"]["live_minus_cache_mean"]
        ok[f"slot {m}: raw |mean(live) - mean(cache)| / spread <= {CTRL_GATE['raw_live_minus_cache_mean_max']}"] = v is not None and v <= CTRL_GATE["raw_live_minus_cache_mean_max"]
        ok[f"slot {m}: zero-norm live / cache vectors = 0"] = r["rows"]["zero_norm_live"] == 0 and r["rows"]["zero_norm_cache"] == 0
    a = res["anchors"]["per_slot_cos_live_vs_cache_median"]
    ok[f"anchors: per-slot median cos(live, cache) >= {CTRL_GATE['anchor_cos_median_min']}"] = all(x is not None and x >= CTRL_GATE["anchor_cos_median_min"] for x in a)
    ok["part B ran: one live whitening call per batch"] = res["part_b"]["live_whitening_calls_per_batch"] == [1] * N_BATCH
    return ok


def static_check(man):
    bad = {}
    for e in man["entries"]:
        p = []
        for k in ("checkpoint", "runtime", "args", "whiten_npz", "text_part", "text_prefix_l10", "text_prefix_mask", "text_prefix_eos", "opt_rows"):
            if sha256(e[k]) != e[f"{k}_sha256"]:
                p.append(f"{k} bytes differ from the manifest")
        rt = json.load(open(e["runtime"]))
        if rt.get("checkpoint_sha256") != e["checkpoint_sha256"]:
            p.append("runtime sidecar sha differs from the checkpoint bytes record")
        if int(rt.get("checkpoint_epoch_zero_based", -1)) != int(e["epoch"]):
            p.append("runtime epoch differs")
        if os.path.exists(e["out"]):
            p.append("output exists")
        bad[e["name"]] = p
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    s = sub.add_parser("static"); s.add_argument("--manifest", required=True); s.add_argument("--manifest_sha", required=True)
    gt = sub.add_parser("ctrl_gate"); gt.add_argument("results", nargs=3)
    r = sub.add_parser("real"); r.add_argument("--manifest", required=True); r.add_argument("--manifest_sha", required=True); r.add_argument("--entry", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        return selftest()
    if a.cmd == "ctrl_gate":
        good = True
        for p in a.results:
            ok = ctrl_gate(json.load(open(p)))
            for k, v in ok.items():
                print(f"[{'PASS' if v else 'FAIL'}] {os.path.basename(p)} {k}")
            good = good and all(ok.values())
        return 0 if good else 1
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "" or os.environ.get("GDNA_NUM_SEMANTIC_PARTS") != "5":
        print("run with CUDA_VISIBLE_DEVICES='' GDNA_NUM_SEMANTIC_PARTS=5", file=sys.stderr)
        return 2
    if sha256(a.manifest) != a.manifest_sha:
        print("manifest sha differs", file=sys.stderr)
        return 2
    man = json.load(open(a.manifest))
    if a.cmd == "static":
        bad = static_check(man)
        for k, v in bad.items():
            print(f"[wx-static] {k}: {'ok' if not v else 'REFUSED ' + str(v)}")
        return 1 if any(bad.values()) else 0
    e = [x for x in man["entries"] if x["name"] == a.entry]
    if len(e) != 1:
        print(f"no single entry {a.entry}", file=sys.stderr)
        return 2
    bad = static_check({"entries": e})[a.entry]
    if bad:
        print(f"[wx] {a.entry} refused: {bad}", file=sys.stderr)
        return 1
    res = run_entry(e[0], e[0]["out"])
    print(json.dumps({k: res[k] for k in ("entry", "rows")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
