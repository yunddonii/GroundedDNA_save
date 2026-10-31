"""Router grounding (2026-10-23, user question: does the OT plan take the patches the slot's caption describes, so that those patches enter
that slot with high probability?). No training, no buffer update; frozen source snapshot (GDNA_SNAP) through router_probe.py's loader.

Per image, P = local_routing_matrix [196, 4] (after the confidence-adaptive top-p mask), q_m(p) = P[p, m] / sum_m' P[p, m'] (the share of patch
p's mass that goes to slot m), w_m(p) = P[p, m] / sum_p P[p, m] (slot m's pooling weights). For a GT coverage map cov(p) in [0, 1]:
  entry_m   = sum_p cov(p) q_m(p) / sum_p cov(p)     probability that target mass enters slot m (chance = the slot's mass share, ~.25),
  prec_m    = sum_p w_m(p) cov(p)                     share of slot m's input that comes from the target (chance = area = mean cov),
  kept_m    = share of target patches (cov >= .5) that reach slot m at all after the mask,
  top_m     = share of target patches whose largest share goes to slot m (chance ~.25),
  hit_m     = slot m's heaviest patch lies on the target (cov >= .5; chance = share of such patches).
COCO targets (build_coco_targets.py): primary (named in C_primary_object, slot 1), other (C_other_object, slot 2), background = 1 - union of all
annotated instances (scene, slot 4). Eligible images: target area in [.01, .80].
Modes on the same rows: T own captions (caption routing, training mode); TS captions of another image (COCO: an image whose matched primary
categories are disjoint; others: a fixed derangement); TX own captions with the slot-1 and slot-2 captions exchanged before the per-slot
whitening / adapters; D deployment (student; OFF runs: codebook mean). Caption dependence for every dataset: histogram intersection between
each mode's w_m and T's w_m (1 = the plan did not change), and for TX whether slot 1 now reads where slot 2 read under T.
Usage: router_grounding.py --run RUN [--targets coco_targets.npz] [--n 1000] [--modes T,TS,TX,D] --out OUT.json
"""
import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import router_probe as RP                                   # noqa: E402  (puts the snapshot first on sys.path)
import numpy as np, torch                                   # noqa: E402

M = 4


def plans(model, tr, idx, mode, partner, dev, bs=50):
    training = mode in ("T", "TS", "TX"); model.train(training); model.quantizer.update_mode = "frozen_for_diag"
    out = []
    with torch.no_grad():
        for s0 in range(0, len(idx), bs):
            ii = idx[s0:s0 + bs]; smp = [tr[i] for i in ii]
            kw = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                      cached_visual_tokens_raw=torch.stack([s["cached_visual_tokens_raw"] for s in smp]).to(dev),
                      cached_visual_global=torch.stack([s["cached_visual_global"] for s in smp]).to(dev))
            if training:
                src = [tr[partner[i]] for i in ii] if mode == "TS" else smp
                tp = torch.stack([s["cached_text_part_raw"] for s in src]).clone()
                ht = torch.stack([torch.as_tensor(s["has_text"]) for s in src]).bool()
                if mode == "TX":
                    tp[:, [1, 2]] = tp[:, [2, 1]]
                kw.update(cached_text_part_raw=tp.to(dev), cached_has_text=ht.to(dev))
            else:
                kw.update(cached_text_part_raw=None, cached_has_text=None)
            o = model(**kw)
            assert (o["routing_mode"] == "text") == training, (mode, o["routing_mode"])
            out.append(o["local_routing_matrix"].float().cpu())
    model.eval()
    return torch.cat(out).numpy()                                                    # [n, 196, 4]


def grounding(P, cov):
    """P [n, 196, 4], cov [n, 196] (NaN rows skipped) -> per-image metric arrays [n_ok, 4] and chance values [n_ok]."""
    ok = np.isfinite(cov).all(1)
    area = np.where(ok, np.nan_to_num(cov).mean(1), np.nan)
    ok &= (area >= 0.01) & (area <= 0.80)
    P, cov = P[ok], cov[ok]
    q = P / np.clip(P.sum(-1, keepdims=True), 1e-12, None); w = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
    entry = (cov[:, :, None] * q).sum(1) / np.clip(cov.sum(1, keepdims=True), 1e-12, None)
    prec = (w * cov[:, :, None]).sum(1)
    tgt = cov >= 0.5; nt = tgt.sum(1)
    kept = np.where(nt[:, None] > 0, ((P > 0) & tgt[:, :, None]).sum(1) / np.clip(nt[:, None], 1, None), np.nan)
    top = np.where(nt[:, None] > 0, (np.eye(M, dtype=bool)[q.argmax(-1)] & tgt[:, :, None]).sum(1) / np.clip(nt[:, None], 1, None), np.nan)
    hit = np.take_along_axis(tgt, w.argmax(1), axis=1).astype(float)              # [n, 4]
    share = P.sum(1) / np.clip(P.sum((1, 2))[:, None], 1e-12, None)
    return {"entry": entry, "prec": prec, "kept": kept, "top": top, "hit": hit, "area": cov.mean(1), "hit_chance": tgt.mean(1), "slot_share": share}


def hi(a, b):
    """histogram intersection of slot weight maps, [n, 196, 4] x [n, 196, 4] -> [n, 4]."""
    wa = a / np.clip(a.sum(1, keepdims=True), 1e-12, None); wb = b / np.clip(b.sum(1, keepdims=True), 1e-12, None)
    return np.minimum(wa, wb).sum(1)


def summ(G):
    r = {"n": int(G["entry"].shape[0]), "area": RP.boot(G["area"]), "hit_chance": RP.boot(G["hit_chance"])}
    for k in ("entry", "prec", "kept", "top", "hit", "slot_share"):
        r[k] = [RP.boot(G[k][:, m]) for m in range(M)]
    r["prec_minus_area"] = [RP.boot(G["prec"][:, m] - G["area"]) for m in range(M)]
    r["entry_minus_share"] = [RP.boot(G["entry"][:, m] - G["slot_share"][:, m]) for m in range(M)]
    r["frac_images_prec_above_area"] = [round(float((G["prec"][:, m] > G["area"]).mean()), 4) for m in range(M)]
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--targets", default=None)
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--modes", default="T,TS,TX,D"); ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="(2026-10-23) inference-time override of an args.txt field before the model is built, e.g. sinkhorn_lambda_b=0.3 or "
                         "routing_adaptive_topp_min=0.3; repeatable. The trained weights are unchanged (a what-if on the learned anchors/keys).")
    a = ap.parse_args()
    args = RP.parse_args_txt(os.path.join(a.run, "args.txt"))
    import ast
    for kv in a.set:
        k, v = kv.split("=", 1)
        assert hasattr(args, k), f"unknown args.txt field {k}"
        try:
            v = ast.literal_eval(v)
        except Exception:
            pass
        setattr(args, k, v)
    dev = "cuda" if torch.cuda.is_available() else "cpu"; args.device = dev; args.lambda_mec = 0.0
    assert not bool(getattr(args, "use_gumbel_softmax", False)) and getattr(args, "hash_target_mode", "") == "siglip_cos"
    cache = args.siglip2_feature_cache_dir
    tr, _, _ = RP.DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=None, test_transform=None, load_train=True,
                                  load_database=False, load_test=False, return_index=True,
                                  qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    opt = set(np.load(os.path.join(cache, "opt_train_rows.npy")).tolist()); allr = set(np.load(os.path.join(cache, "train_all_rows.npy")).tolist())
    rows = np.asarray(tr._feat_cache_rows)
    idx = [i for i in range(len(tr)) if int(rows[i]) in (allr - opt)]
    T = names = None
    if a.targets:
        T = np.load(a.targets); pos = {int(r): j for j, r in enumerate(T["rows"])}
        names = {d["row"]: set(d["primary"]) for d in json.load(open(a.targets.replace(".npz", "_names.json")))}
        idx = [i for i in idx if int(rows[i]) in pos]
    idx = idx[:a.n] if a.n else idx
    rng = np.random.default_rng(1234); order = rng.permutation(len(idx)); partner = {}
    for k, i in enumerate(idx):
        r_i = int(rows[i])
        for step in range(1, len(idx)):
            j = idx[order[(np.where(order == k)[0][0] + step) % len(idx)]]
            if j == i:
                continue
            if names is None or (names.get(r_i) and names.get(int(rows[j])) and not (names[r_i] & names[int(rows[j])])) or (names is not None and not names.get(r_i)):
                partner[i] = j; break
    student = getattr(args, "free_router", "none") not in (None, "none"); off = bool(getattr(args, "disable_text_supervision", False))
    model = RP.build(args, os.path.join(a.run, "model_state_dict.pth"), dev, student=True)
    res = {"run": a.run, "dataset": args.dataset, "rows": len(idx), "snapshot": RP.SNAP, "free_router": getattr(args, "free_router", "none"),
           "off": off, "swap_pairs_disjoint_primary": names is not None, "overrides": a.set,
           "sinkhorn_lambda_b": getattr(args, "sinkhorn_lambda_b", None),
           "topp": [getattr(args, "routing_adaptive_topp_min", None), getattr(args, "routing_adaptive_topp_max", None)], "modes": {}}
    Ps = {}
    for mode in a.modes.split(","):
        if off and mode != "D":
            continue
        Ps[mode] = plans(model, tr, idx, mode, partner, dev)
    if "T" in Ps:
        for mode, P in Ps.items():
            if mode == "T":
                continue
            h = hi(P, Ps["T"]); res["modes"].setdefault(mode, {})["HI_vs_T_per_slot"] = [RP.boot(h[:, m]) for m in range(M)]
        if "TX" in Ps:
            wx = Ps["TX"]; wt = Ps["T"]
            res["modes"]["TX"]["slot1_now_vs_T_slot2"] = RP.boot(hi(wx[:, :, [0]], wt[:, :, [1]])[:, 0])
            res["modes"]["TX"]["slot1_now_vs_T_slot1"] = RP.boot(hi(wx[:, :, [0]], wt[:, :, [0]])[:, 0])
            res["modes"]["TX"]["slot2_now_vs_T_slot1"] = RP.boot(hi(wx[:, :, [1]], wt[:, :, [0]])[:, 0])
            res["modes"]["TX"]["slot2_now_vs_T_slot2"] = RP.boot(hi(wx[:, :, [1]], wt[:, :, [1]])[:, 0])
    if T is not None:
        cov = {"primary": np.stack([T["primary"][pos[int(rows[i])]] for i in idx]), "other": np.stack([T["other"][pos[int(rows[i])]] for i in idx]),
               "background": 1.0 - np.stack([T["fg"][pos[int(rows[i])]] for i in idx])}
        for mode, P in Ps.items():
            for t, cv in cov.items():
                res["modes"].setdefault(mode, {})[t] = summ(grounding(P, cv))
    json.dump(res, open(a.out, "w"), indent=1)
    for mode, d in res["modes"].items():
        line = [mode]
        for t, m in (("primary", 0), ("other", 1), ("background", 3)):
            if t in d:
                line.append(f"{t}->s{m + 1}: entry {d[t]['entry'][m]['mean']} (share {d[t]['slot_share'][m]['mean']}), prec {d[t]['prec'][m]['mean']} (area {d[t]['area']['mean']})")
        if "HI_vs_T_per_slot" in d:
            line.append("HI vs T " + str([x["mean"] for x in d["HI_vs_T_per_slot"]]))
        print(" | ".join(line), flush=True)


if __name__ == "__main__":
    main()
