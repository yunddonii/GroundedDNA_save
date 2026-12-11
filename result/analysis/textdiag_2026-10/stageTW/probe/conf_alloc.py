"""Confidence allocation probe (stage TW, 2026-12-10; user order: "confidence를 갖고 patch가 배분되는지"). No training, no buffer update.

How does the confidence-adaptive top-p mask allocate slots as a function of the plan's concentration? Per patch p of each validation image
(held-out rows = train_all - opt_train, the trainer's validation query rows; ALL of them), on one checkpoint and one route:
  q(p)   = routing_matrix_premask[p] / max(sum_m routing_matrix_premask[p, m], 1e-12)  = block 4e's P_prob (models/semantic_router.py:
           target_row_sum = premask row sum clamped at 1e-12; exact because the fixed top-k / top-p masks 4a-4c, sparse OT 4d' and the
           perplexity mask 4f are off -- asserted from args.txt -- so routing_matrix_premask is the plan block 4e normalises),
  q1(p)  = max_m q(p, m)  (the mask's signal is 1 - q1);  t(p) = row sum of the post-mask plan, used ONLY for eligibility
           (corrected 12-10 after supervision TW-PROBE-Q-DENOMINATOR: the first version divided by t(p), which differs from the
           production target when a clamp is active, e.g. pre [.9,.3,.2,.1]e-12 at .4/.8 gave q1 .667 instead of .600),
  k(p)   = number of local slots with post-mask mass > 0 (1..4).
Routes (same images, same checkpoint):
  D = deployment: model.eval(), no captions -> the caption-free student route (routing_mode "free_router"), as in validation / extraction.
  T = caption-conditioned: model.train(True) with the image's own cached captions (routing_mode "text"), quantizer update_mode
      "frozen_for_diag" (no codebook EMA update), adapter dropout 0 (asserted); any buffer the forward updates (text_prototype_ema in
      the caption-routed branch; it does not enter the plan) is restored after every forward and named in the output. It is a
      deterministic forward of the training-mode
      graph on the plain cached view (no augmentation, no optimizer step), NOT a stochastic training step (checked: two forwards of the
      first batch must be bit-identical, and every parameter / buffer must be unchanged after the route).
Eligibility (fixed before any arm result): a patch row is eligible iff its post-mask row mass > 1e-12. Rows at or below it are counted
(zero_or_tiny_rows) and excluded (the population is NOT redefined by the premask mass). Clamp / mass-preservation coverage is reported
separately: rows with premask mass <= 1e-12 (target clamp active), premask-eligible rows excluded by the post-mask threshold, rows whose
kept premask mass <= 1e-12 (rescale clamp active), eligible rows whose post-mask mass differs from the target by > 1e-4 relative, and the
largest such relative deviation. Every premask / post-mask value must be finite and >= 0: a non-finite or negative value FAILS the
probe (no clamping). M = 4 local slots (asserted).
Readings per route (descriptive; patches are not treated as independent replicates; no significance test):
  share of eligible patches with k = 1..4; mean k; one-slot share (= share k = 1); normalised entropy of the k histogram
  (0 = one value only); mean q1 and the q1 distribution over fixed bins; per fixed q1 bin: patch count, share, mean k (NA if the bin is
  empty); Spearman rho(q1, k) over the eligible patches with average ranks for ties (NA if q1 or k is constant).
Coverage (route T): share of images whose cached has_text flag is set (one flag per image here; fallback / missing captions); share of
(image, local slot) pairs whose post-mask column mass is <= 1e-12 (inactive slot), both routes.
Self-check: k recomputed from q with the run's own window (and full-range flag) must equal the observed k (reported as a share).
What-if (optional --windows a/b,...): k recomputed from the SAME premask plans with another window (descriptive only; not a selection
input in stage TW).
Source = the worktree (GDNA_SNAP=/home/yschoi/gdna_textdiag; the loader is stageRA/router_probe.py, whose import-origin assertion
requires model_siglip2 / dataloaders from GDNA_SNAP; its parse_args_txt comes from <GDNA_SNAP>/scripts/slot_role_probe.py).
Usage: conf_alloc.py --run RUN --ckpt REL_CKPT [--modes D,T] [--n 0] [--windows .4/.8,.3/.7] --out OUT.json
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TD = os.path.abspath(os.path.join(HERE, "..", ".."))
os.environ.setdefault("GDNA_SNAP", "/home/yschoi/gdna_textdiag")
sys.path.insert(0, os.path.join(TD, "stageRA"))
import router_probe as RP                                   # noqa: E402  (puts GDNA_SNAP first on sys.path, asserts the import origin)
import numpy as np, torch                                   # noqa: E402

M = 4
ELIG = 1e-12
BINS = [0.0, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90, 1.0000001]
ROUTE_MODE = {"D": "free_router", "T": "text"}


def kept_count(q, a, b, full_range):
    """Block 4e of models/semantic_router.py on normalised rows q [n, 4] (float64) -> kept count [n]."""
    q1 = q.max(-1)
    s = (1.0 - q1) / (1.0 - 1.0 / M) if full_range else (1.0 - q1)
    tau = a + np.clip(s, 0.0, 1.0) * (b - a)
    srt = -np.sort(-q, axis=-1)
    prev = np.concatenate([np.zeros_like(srt[:, :1]), np.cumsum(srt, -1)[:, :-1]], -1)
    keep = prev < tau[:, None]
    keep[:, 0] = True
    return keep.sum(-1)


def _rank(v):
    o = np.argsort(v, kind="mergesort"); r = np.empty(len(v)); s = v[o]
    i = 0
    while i < len(s):                                       # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(x, y):
    """Spearman rho with average ranks; None (NA) if either variable is constant."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return None
    rx, ry = _rank(x), _rank(y)
    rx -= rx.mean(); ry -= ry.mean()
    den = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / den) if den > 0 else None


def readings(q1, k):
    n = len(k); hist = np.array([(k == j).sum() for j in range(1, M + 1)], float) / n
    nz = hist[hist > 0]
    ent = float(-(nz * np.log(nz)).sum() / np.log(M)) if len(nz) > 1 else 0.0
    rows = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        sel = (q1 >= lo) & (q1 < hi)
        rows.append({"q1_bin": [lo, min(hi, 1.0)], "n": int(sel.sum()), "share": round(float(sel.mean()), 5),
                     "mean_k": (round(float(k[sel].mean()), 4) if sel.any() else None)})
    rho = spearman(q1, k)
    return {"n_patches": int(n), "share_k": [round(float(h), 5) for h in hist], "mean_k": round(float(k.mean()), 4),
            "one_slot_share": round(float(hist[0]), 5), "k_hist_entropy_norm": round(ent, 4), "k_constant": bool(len(nz) == 1),
            "spearman_q1_k": (None if rho is None else round(rho, 4)), "mean_q1": round(float(q1.mean()), 4), "by_q1_bin": rows}


def normalize_rows(pre, post):
    """Production block 4e normalisation on [n_img, N, M] plans: target = max(premask row sum, 1e-12), q = premask / target on the
    eligible rows (post-mask row mass > ELIG). Returns (ok [n_img, N] bool, q [n_ok, M], coverage dict)."""
    t_pre, t_post = pre.sum(-1), post.sum(-1)
    target = np.maximum(t_pre, ELIG)
    ok = t_post > ELIG
    q = pre[ok] / target[ok][:, None]
    kept = (pre * (post > 0)).sum(-1)
    rel = np.abs(t_post - target) / target
    cov = {"rows_total": int(ok.size), "zero_or_tiny_rows": int((~ok).sum()),
           "pre_mass_at_or_below_floor_rows": int((t_pre <= ELIG).sum()),
           "pre_eligible_excluded_by_post_rows": int(((t_pre > ELIG) & ~ok).sum()),
           "kept_mass_at_or_below_floor_rows": int((kept <= ELIG).sum()),
           "eligible_mass_not_preserved_rows": int(((rel > 1e-4) & ok).sum()),
           "eligible_max_rel_mass_deviation": (float(rel[ok].max()) if ok.any() else None)}
    return ok, q, cov


def assert_plans_valid(pre, post, mode):
    """Every premask / post-mask entry finite and >= 0, else fail (no clamping)."""
    bad = int((~np.isfinite(pre)).sum() + (~np.isfinite(post)).sum() + (np.nan_to_num(pre, nan=0.0) < 0).sum()
              + (np.nan_to_num(post, nan=0.0) < 0).sum())
    if bad:
        raise SystemExit(f"[conf_alloc] {mode}: {bad} non-finite or negative plan entries; failing (no clamping)")


def state_digest(model):
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode()); h.update(t.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def forward(model, smp, mode, dev, bufs, touched):
    kw = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
              cached_visual_tokens_raw=torch.stack([s["cached_visual_tokens_raw"] for s in smp]).to(dev),
              cached_visual_global=torch.stack([s["cached_visual_global"] for s in smp]).to(dev))
    ht = None
    if mode == "T":
        ht = torch.stack([torch.as_tensor(s["has_text"]) for s in smp]).bool()
        kw.update(cached_text_part_raw=torch.stack([s["cached_text_part_raw"] for s in smp]).to(dev), cached_has_text=ht.to(dev))
    else:
        kw.update(cached_text_part_raw=None, cached_has_text=None)
    o = model(**kw)
    for name, b in model.named_buffers():                   # undo any in-forward buffer update (e.g. text_prototype_ema in T)
        if not torch.equal(b, bufs[name]):
            touched.add(name); b.copy_(bufs[name])
    assert o["routing_mode"] == ROUTE_MODE[mode], (mode, o["routing_mode"])
    pre, post = o["routing_matrix_premask"], o["local_routing_matrix"]
    assert pre is not None and pre.shape == post.shape and post.shape[-1] == M, (None if pre is None else pre.shape, post.shape)
    return pre.double().cpu().numpy(), post.double().cpu().numpy(), (None if ht is None else ht.numpy())


def collect(model, tr, idx, mode, dev, bs=50):
    model.train(mode == "T"); model.quantizer.update_mode = "frozen_for_diag"
    d0 = state_digest(model)
    bufs = {name: b.detach().clone() for name, b in model.named_buffers()}
    touched = set()
    pre_all, post_all, ht_all = [], [], []
    with torch.no_grad():
        first = [tr[i] for i in idx[:bs]]
        a1, b1, _ = forward(model, first, mode, dev, bufs, touched); a2, b2, _ = forward(model, first, mode, dev, bufs, touched)
        repeat_equal = bool(np.array_equal(a1, a2) and np.array_equal(b1, b2))
        for s0 in range(0, len(idx), bs):
            pre, post, ht = forward(model, [tr[i] for i in idx[s0:s0 + bs]], mode, dev, bufs, touched)
            pre_all.append(pre); post_all.append(post)
            if ht is not None:
                ht_all.append(ht)
    d1 = state_digest(model)
    model.eval()
    pre, post = np.concatenate(pre_all), np.concatenate(post_all)
    return pre, post, (np.concatenate(ht_all) if ht_all else None), {"repeat_first_batch_bitwise_equal": repeat_equal,
                                                                    "state_unchanged": d0 == d1, "state_digest": d0,
                                                                    "buffers_updated_in_forward_then_restored": sorted(touched)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--modes", default="D,T"); ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--windows", default=""); ap.add_argument("--out", required=True); a = ap.parse_args()
    assert not os.path.exists(a.out), a.out
    assert os.path.abspath(RP.SNAP) == "/home/yschoi/gdna_textdiag", RP.SNAP
    args = RP.parse_args_txt(os.path.join(a.run, "args.txt"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev; args.lambda_mec = 0.0
    assert not bool(getattr(args, "use_gumbel_softmax", False)) and getattr(args, "hash_target_mode", "") == "siglip_cos"
    assert bool(getattr(args, "routing_adaptive_topp", False)) and not bool(getattr(args, "no_routing_adaptive_topp", False))
    assert not bool(getattr(args, "routing_adaptive_topp_entropy", False))
    for k_ in ("routing_topk", "routing_topp", "routing_sparse_ot_gamma_per_eps"):      # 4a-4c / 4d' off: premask = the plan 4e normalises
        assert getattr(args, k_, None) in (None, "None"), (k_, getattr(args, k_, None))
    assert not bool(getattr(args, "routing_perplexity_topk", False)) and not bool(getattr(args, "use_null_centroid", False))
    wa, wb = float(args.routing_adaptive_topp_min), float(args.routing_adaptive_topp_max)
    fr = bool(getattr(args, "routing_adaptive_topp_full_range", False))
    ckpt = os.path.join(a.run, a.ckpt); assert os.path.isfile(ckpt), ckpt
    rt = ckpt + ".runtime.json"; assert os.path.isfile(rt), rt
    rtj = json.load(open(rt))
    cache = args.siglip2_feature_cache_dir
    tr, _, _ = RP.DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=None, test_transform=None,
                                  load_train=True, load_database=False, load_test=False, return_index=True,
                                  qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    opt = set(np.load(os.path.join(cache, "opt_train_rows.npy")).tolist()); allr = set(np.load(os.path.join(cache, "train_all_rows.npy")).tolist())
    rows = np.asarray(tr._feat_cache_rows)
    idx = [i for i in range(len(tr)) if int(rows[i]) in (allr - opt)]
    idx = idx[:a.n] if a.n else idx
    sel_rows = [int(rows[i]) for i in idx]
    csha = hashlib.sha256(open(ckpt, "rb").read()).hexdigest()
    assert rtj.get("checkpoint_sha256") == csha, ("checkpoint bytes differ from the runtime sidecar", ckpt)
    res = {"run": a.run, "ckpt": ckpt, "ckpt_sha256": csha, "runtime_epoch": rtj.get("checkpoint_epoch_zero_based"),
           "effective_sinkhorn_epsilon": rtj.get("effective_sinkhorn_epsilon"), "dataset": args.dataset, "images": len(idx),
           "validation_rows_sha256": hashlib.sha256(np.asarray(sel_rows, np.int64).tobytes()).hexdigest(),
           "source": RP.SNAP, "window": [wa, wb], "full_range": fr, "eligibility_row_mass_gt": ELIG,
           "bins": BINS[:-1] + [1.0], "modes": {}}
    windows = [tuple(float(x) for x in w.split("/")) for w in a.windows.split(",") if w]
    model = RP.build(args, ckpt, dev, student=True)
    for mode in a.modes.split(","):
        pre, post, ht, chk = collect(model, tr, idx, mode, dev)
        assert_plans_valid(pre, post, mode)
        ok, q, cov = normalize_rows(pre, post)                                  # q [n_ok, 4] = production P_prob on eligible rows
        k_obs = (post[ok] > 0).sum(-1)
        q1 = q.max(-1)
        k_rec = kept_count(q, wa, wb, fr)
        r = readings(q1, k_obs)
        colmass = post.sum(1)                                                   # [n_img, 4]
        r.update({"routing_mode": ROUTE_MODE[mode], **chk, **cov,
                  "inactive_slot_share": round(float((colmass <= ELIG).mean()), 6),
                  "has_text_share": (None if ht is None else [round(float(x), 5) for x in ht.reshape(len(ht), -1).mean(0)]),
                  "has_text_shape": (None if ht is None else list(ht.shape)),
                  "self_check_k_equal_share": round(float((k_rec == k_obs).mean()), 6),
                  "row_sum_q_mean": round(float(q.sum(-1).mean()), 6)})
        r["what_if"] = {f"{wa_:g}/{wb_:g}": readings(q1, kept_count(q, wa_, wb_, fr)) for wa_, wb_ in windows}
        res["modes"][mode] = r
        print(mode, r["routing_mode"], json.dumps({k: r[k] for k in ("share_k", "mean_k", "k_hist_entropy_norm", "spearman_q1_k", "mean_q1",
                                                                      "self_check_k_equal_share", "repeat_first_batch_bitwise_equal",
                                                                      "state_unchanged", "zero_or_tiny_rows", "has_text_share",
                                                                      "buffers_updated_in_forward_then_restored")}),
              flush=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, allow_nan=False)
    os.replace(tmp, a.out)


if __name__ == "__main__":
    main()
