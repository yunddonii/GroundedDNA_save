"""Slot CLIPScore (2026-10-28; user order 2026-10-27: reported with every experiment from addendum DV on; design = docs/
INTERPRETABILITY_METRICS_RELATED_WORK_2026-10-27.md §11.6). It measures whether the image region a slot reads (its routing plan) agrees with that
slot's axis caption more than with the same image's other axis captions, scored by an encoder independent of the model's backbone (SigLIP 2
base-patch16-224, never used for training or selection). It is input-side grounding plausibility, not code content (that is Slot Specificity /
Code-to-Word AP). No training, no buffer update.

Subcommands
  scorer   --targets coco_targets_v6c1f.npz --out SCORER.npz
           For the held-out rows with GT maps: SigLIP 2 dense patch embeddings (post-layernorm patch tokens through the model's own
           attention-pooling head applied to each token alone: value -> out_proj -> + MLP(LayerNorm); MaskCLIP-style), L2-normalised [n, 196, 768];
           the row's four v6 axis captions encoded by the SigLIP 2 text tower [n, 4, 768]; the GT maps; the scorer's within-image AUC per axis
           (validity). Images through the cache's own geometry (Resize 224 x 224, no crop) with SigLIP normalisation, so patch p is the same
           14 x 14 cell as in the routing plan and the GT maps.
  score    --run RUN [--ckpt model_state_dict.pth] --scorer SCORER.npz --out OUT.json [--modes D,T]
           Plans of the run on the scorer rows (D = deployment: no captions, eval; T = caption routing, training mode, as in training) through
           router_probe.build on the frozen source snapshot GDNA_SNAP, then the readings below.
  validate --scores OUT.json ... --out VAL.json
           Spearman rank correlation across runs between Slot CLIPScore (mode D) and the Object Entry Rate of the same plans (slot 1 vs primary,
           slot 2 vs other object), plus the per-arm means.

Per image i and slot m (axes: object, other object, action, scene), plan weights w = P[:, m] / sum_p P[:, m]:
  region r = normalise(sum_p w_p z_p); s_a = cos(r, t_a) over the four axis captions of the SAME image; gap = s_m - mean_{a != m} s_a.
  random region : the same w with its values permuted over the patches (area-matched; 8 permutations, fixed generator) -> gap_rand.
  oracle region : w = GT map (object: primary, other object: other, scene: 1 - fg); rows with 0.01 <= mean coverage <= 0.80 -> gap_oracle.
  Slot CLIPScore_m = (mean gap - mean gap_rand) / (mean gap_oracle - mean gap_rand) over the oracle-eligible rows of slot m
  (0 = a random region of the same size, 1 = the GT region). Action has no oracle: reported as mean(gap - gap_rand) only.
  95 % CI: 1,000 image bootstrap resamples (seed 1234), ratio of means per resample.
Sanity readings (§11.6 item 4): random router (w ~ Dirichlet(1) over patches, per image and slot) -> its score (expected ~ 0); shuffled captions
(all four captions from another image, a fixed derangement) -> matched minus shuffled gap; text-only baseline (r = the dataset-mean region
embedding of slot m, the same for every image) -> its score. Object Entry Rate of the same plans (sum_p cov_p q_pm / sum_p cov_p, q = the
patch's slot shares) is computed alongside for the validation.
"""
import argparse, json, os, sys

os.environ.setdefault("GDNA_SNAP", "/home/yschoi/gdna_textdiag_snap/ra_20261028")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np, torch, torch.nn.functional as F         # noqa: E402

AX = ["C_primary_object", "C_other_object", "C_action", "C_scene_type"]
ORACLE = {0: "primary", 1: "other", 3: "bg"}
SCORER_ID = "google/siglip2-base-patch16-224"
CACHE = "/home/yschoi/gdna_cache_dense/mscoco_clip_tokens_s1_v6c1f"; CAPS = CACHE + "/captions_axes_v6r3a.jsonl"
ROOT = "/home/yschoi/GroundedDNA/dataset/MSCOCO"


def gt_map(T, key, j):
    return (1.0 - T["fg"][j]) if key == "bg" else T[key][j]


def eligible(cov):
    return bool(np.isfinite(cov).all() and 0.01 <= float(cov.mean()) <= 0.80)


def within_auc(s, cov):
    pos, neg = cov >= 0.5, cov == 0
    if not (pos.any() and neg.any()):
        return np.nan
    sp, sn = s[pos], s[neg]
    return float((sp[:, None] > sn[None, :]).mean() + 0.5 * (sp[:, None] == sn[None, :]).mean())


# ---------------------------------------------------------------------------------------------------------------------------------- scorer
def cmd_scorer(a):
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoModel, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    M = AutoModel.from_pretrained(SCORER_ID, local_files_only=True).to(dev).eval()
    tok = AutoTokenizer.from_pretrained(SCORER_ID, local_files_only=True)
    vm = M.vision_model; head = vm.head; att = head.attention
    T = np.load(a.targets); rows = T["rows"]; ids = json.load(open(CACHE + "/image_ids.json"))
    caps = {}
    for line in open(CAPS):
        r = json.loads(line); caps[r["image_id"]] = r.get("codebook_texts") or {}
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize([0.5] * 3, [0.5] * 3)])
    emb = lambda o: o if torch.is_tensor(o) else o.pooler_output
    Z = np.zeros((len(rows), 196, 768), np.float16); Tt = np.zeros((len(rows), 4, 768), np.float16); G = np.zeros((len(rows), 768), np.float16)
    missing = 0
    with torch.no_grad():
        for s0 in range(0, len(rows), 50):
            rr = rows[s0:s0 + 50]
            pix = torch.stack([tf(Image.open(os.path.join(ROOT, ids[int(r)])).convert("RGB")) for r in rr]).to(dev)
            out = vm(pixel_values=pix); x = out.last_hidden_state; D = x.shape[-1]
            h = F.linear(F.linear(x, att.in_proj_weight[2 * D:], att.in_proj_bias[2 * D:]), att.out_proj.weight, att.out_proj.bias)
            h = h + head.mlp(head.layernorm(h))
            Z[s0:s0 + len(rr)] = F.normalize(h.float(), dim=-1).cpu().numpy()
            G[s0:s0 + len(rr)] = F.normalize(out.pooler_output.float(), dim=-1).cpu().numpy()
            for m, ax in enumerate(AX):
                txt = [(caps.get(ids[int(r)], {}).get(ax) or "") for r in rr]; missing += sum(t == "" for t in txt)
                t = tok(txt, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(dev)
                Tt[s0:s0 + len(rr), m] = F.normalize(emb(M.get_text_features(**t)).float(), dim=-1).cpu().numpy()
    valid = {}
    for m, key in ORACLE.items():
        s = np.einsum("npd,nd->np", Z.astype(np.float32), Tt[:, m].astype(np.float32))
        au = [within_auc(s[j], gt_map(T, key, j)) for j in range(len(rows)) if np.isfinite(gt_map(T, key, j)).all()]
        valid[AX[m]] = {"auc_within_image": round(float(np.nanmean(au)), 4), "n": int(np.isfinite(au).sum())}
    np.savez(a.out, rows=rows, Z=Z, T=Tt, G=G, primary=T["primary"], other=T["other"], fg=T["fg"])
    meta = {"scorer": SCORER_ID, "targets": os.path.abspath(a.targets), "captions": CAPS, "rows": int(len(rows)), "empty_captions": int(missing),
            "dense": "post-layernorm patch tokens -> attention-pooling head per token (value, out_proj, + MLP(LN)); L2-normalised",
            "image_transform": "Resize(224, 224), ToTensor, Normalize(0.5, 0.5) (cache geometry, no crop)", "validity": valid}
    json.dump(meta, open(a.out + ".json", "w"), indent=1); print(json.dumps(meta, indent=1))


# ---------------------------------------------------------------------------------------------------------------------------------- score
def plans(run, ckpt_name, rows_wanted, modes, dev):
    import router_probe as RP                                  # loads model / dataloaders / parse_args_txt from GDNA_SNAP and asserts it
    DL, parse_args_txt = RP.DL, RP.parse_args_txt
    assert os.path.abspath(DL.__file__).startswith(os.environ["GDNA_SNAP"] + os.sep), DL.__file__
    args = parse_args_txt(os.path.join(run, "args.txt")); args.device = dev; args.lambda_mec = 0.0
    assert not bool(getattr(args, "use_gumbel_softmax", False)) and getattr(args, "hash_target_mode", "") == "siglip_cos"
    cache = args.siglip2_feature_cache_dir
    tr, _, _ = DL.load_dataset(args.dataset_dir, args.dataset, setting="setting1", train_transform=None, test_transform=None, load_train=True,
                               load_database=False, load_test=False, return_index=True,
                               qwen_text_cache_path=getattr(args, "qwen_text_cache_path", None), siglip2_feature_cache_dir=cache)
    r2i = {int(r): i for i, r in enumerate(np.asarray(tr._feat_cache_rows))}
    idx = [r2i[int(r)] for r in rows_wanted]
    ckpt = os.path.join(run, ckpt_name); out = {}
    for mode in modes:
        if mode == "T" and bool(getattr(args, "disable_text_supervision", False)):
            continue
        model = RP.build(args, ckpt, dev, student=True)
        model.train(mode == "T"); model.quantizer.update_mode = "frozen_for_diag"
        Ps, rmode = [], None
        with torch.no_grad():
            for s0 in range(0, len(idx), 50):
                smp = [tr[i] for i in idx[s0:s0 + 50]]
                kw = dict(pixel_values=None, part_input_ids=None, part_attention_mask=None, return_routing=True,
                          cached_visual_tokens_raw=torch.stack([s["cached_visual_tokens_raw"] for s in smp]).to(dev),
                          cached_visual_global=torch.stack([s["cached_visual_global"] for s in smp]).to(dev))
                if mode == "T":
                    kw.update(cached_text_part_raw=torch.stack([s["cached_text_part_raw"] for s in smp]).to(dev),
                              cached_has_text=torch.stack([torch.as_tensor(s["has_text"]) for s in smp]).bool().to(dev))
                else:
                    kw.update(cached_text_part_raw=None, cached_has_text=None)
                o = model(**kw); rmode = o["routing_mode"]
                P = o["local_routing_matrix"].float(); assert P.shape[1:] == (196, 4), P.shape
                Ps.append(P.cpu())
        out[mode] = {"P": torch.cat(Ps).numpy(), "routing_mode": rmode}
        del model; torch.cuda.empty_cache() if dev == "cuda" else None
    return out, {"free_router": getattr(args, "free_router", None), "routing_space": getattr(args, "routing_space", "adapted"),
                 "patch_value_source": getattr(args, "patch_value_source", "residual"), "routing_key_source": getattr(args, "routing_key_source", None)}


def gaps(W, Z, Tt):
    """W [n, 196, 4] (each slot column sums to 1), Z [n, 196, D], Tt [n, 4, D] -> gap [n, 4]."""
    R = F.normalize(torch.einsum("npm,npd->nmd", W, Z), dim=-1)
    S = torch.einsum("nmd,nad->nma", R, Tt)
    own = torch.diagonal(S, dim1=1, dim2=2)
    return own - (S.sum(-1) - own) / 3.0, R


def colnorm(W):
    return W / W.sum(1, keepdim=True).clamp_min(1e-12)


def ratio_ci(g, gr, go, B=1000, seed=1234):
    n = len(g); rng = np.random.default_rng(seed); ix = rng.integers(0, n, (B, n))
    num = g[ix].mean(1) - gr[ix].mean(1); den = go[ix].mean(1) - gr[ix].mean(1)
    v = num / np.where(np.abs(den) > 1e-12, den, np.nan)
    return [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]


def mean_ci(v, B=1000, seed=1234):
    v = np.asarray(v, float); n = len(v); rng = np.random.default_rng(seed); ix = rng.integers(0, n, (B, n)); m = v[ix].mean(1)
    return {"mean": round(float(v.mean()), 5), "ci95": [round(float(np.percentile(m, 2.5)), 5), round(float(np.percentile(m, 97.5)), 5)], "n": int(n)}


def cmd_score(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    S = np.load(a.scorer); rows = S["rows"]
    Z = torch.from_numpy(S["Z"].astype(np.float32)).to(dev); Tt = torch.from_numpy(S["T"].astype(np.float32)).to(dev); n = len(rows)
    PL, info = plans(a.run, a.ckpt, rows, a.modes.split(","), dev)
    g = torch.Generator(device="cpu").manual_seed(1234)
    perms = [torch.stack([torch.randperm(196, generator=g) for _ in range(n)]) for _ in range(8)]
    der = torch.randperm(n, generator=g); der = torch.where(der == torch.arange(n), (der + 1) % n, der)          # captions of another image
    dirich = colnorm(torch.distributions.Gamma(torch.ones(n, 196, 4), torch.ones(n, 196, 4)).sample()).to(dev)  # random router
    Wor = torch.zeros(n, 196, 4); elig = np.zeros((n, 4), bool)
    for m, key in ORACLE.items():
        for j in range(n):
            cv = gt_map(S, key, j)
            if eligible(cv):
                Wor[j, :, m] = torch.from_numpy(cv.astype(np.float32)); elig[j, m] = True
    Wor[:, :, 2] = 1.0; Wor = colnorm(Wor).to(dev)
    go, _ = gaps(Wor, Z, Tt); go = go.cpu().numpy()
    res = {"run": a.run, "ckpt": os.path.join(a.run, a.ckpt), "scorer": a.scorer, "scorer_meta": json.load(open(a.scorer + ".json")),
           "snapshot": os.environ["GDNA_SNAP"], "rows": int(n), "model": info, "eligible_rows": {AX[m]: int(elig[:, m].sum()) for m in ORACLE}, "modes": {}}
    for mode, d in PL.items():
        P = torch.from_numpy(d["P"]).to(dev); W = colnorm(P)
        gm, R = gaps(W, Z, Tt)
        gr = torch.stack([gaps(torch.gather(W, 1, pm.to(dev).unsqueeze(-1).expand(-1, -1, 4)), Z, Tt)[0] for pm in perms]).mean(0)
        gsh = gaps(W, Z, Tt[der.to(dev)])[0]
        grr, _ = gaps(dirich, Z, Tt)
        Rbar = F.normalize(R.mean(0, keepdim=True), dim=-1).expand(n, -1, -1)
        Stx = torch.einsum("nmd,nad->nma", Rbar, Tt); own = torch.diagonal(Stx, dim1=1, dim2=2); gtx = own - (Stx.sum(-1) - own) / 3.0
        q = P / P.sum(-1, keepdim=True).clamp_min(1e-12)
        gm, gr, gsh, grr, gtx = (x.cpu().numpy() for x in (gm, gr, gsh, grr, gtx)); qn = q.cpu().numpy()
        out = {"routing_mode": d["routing_mode"], "slots": {}}
        for m, ax in enumerate(AX):
            e = {"gap": mean_ci(gm[:, m]), "gap_minus_random": mean_ci(gm[:, m] - gr[:, m]),
                 "matched_minus_shuffled_captions": mean_ci(gm[:, m] - gsh[:, m])}
            if m in ORACLE:
                k = elig[:, m]; den = go[k, m].mean() - gr[k, m].mean()
                sc = lambda x: float((x[k, m].mean() - gr[k, m].mean()) / den)
                e.update({"slot_clipscore": round(sc(gm), 4), "slot_clipscore_ci95": ratio_ci(gm[k, m], gr[k, m], go[k, m]),
                          "oracle_minus_random": mean_ci(go[k, m] - gr[k, m]), "sanity_random_router": round(sc(grr), 4),
                          "sanity_text_only": round(sc(gtx), 4), "n_eligible": int(k.sum())})
                cov = np.stack([gt_map(S, ORACLE[m], j) for j in range(n)])
                ok = np.array([eligible(c) for c in cov])
                e["object_entry_rate"] = round(float(np.mean((cov[ok] * qn[ok, :, m]).sum(1) / cov[ok].sum(1))), 4)
            out["slots"][ax] = e
        res["modes"][mode] = out
        print(mode, d["routing_mode"], json.dumps({ax: {k: out["slots"][ax].get(k) for k in ("slot_clipscore", "slot_clipscore_ci95", "object_entry_rate",
                                                                                             "sanity_random_router", "sanity_text_only")} for ax in AX}), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


# ---------------------------------------------------------------------------------------------------------------------------------- validate
def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    rx, ry = np.argsort(np.argsort(x)).astype(float), np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1]), int(ok.sum())


def cmd_validate(a):
    R = [json.load(open(p)) for p in a.scores]; out = {"runs": [], "spearman": {}}
    for r in R:
        D = r["modes"]["D"]["slots"]
        arm = os.path.basename(r["run"].rstrip("/")).split("_td1_coco_")[-1].split("+")[0]
        out["runs"].append({"arm": arm, **{f"scs_{ax}": D[ax].get("slot_clipscore") for ax in AX},
                            **{f"entry_{ax}": D[ax].get("object_entry_rate") for ax in AX}})
    for ax in ("C_primary_object", "C_other_object", "C_scene_type"):
        rho, n = spearman([x[f"scs_{ax}"] for x in out["runs"]], [x[f"entry_{ax}"] for x in out["runs"]]); out["spearman"][ax] = {"rho": round(rho, 4), "n": n}
    arms = sorted({x["arm"].rsplit("_s", 1)[0] for x in out["runs"]})
    out["arm_means"] = {ar: {k: round(float(np.mean([x[k] for x in out["runs"] if x["arm"].rsplit("_s", 1)[0] == ar])), 4)
                             for k in [f"scs_{ax}" for ax in ("C_primary_object", "C_other_object", "C_scene_type")] + [f"entry_{ax}" for ax in ("C_primary_object", "C_other_object", "C_scene_type")]}
                        for ar in arms}
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps({"spearman": out["spearman"], "arm_means": out["arm_means"]}, indent=1))


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("scorer"); p.add_argument("--targets", required=True); p.add_argument("--out", required=True)
    p = sp.add_parser("score"); p.add_argument("--run", required=True); p.add_argument("--ckpt", default="model_state_dict.pth")
    p.add_argument("--scorer", required=True); p.add_argument("--modes", default="D,T"); p.add_argument("--out", required=True)
    p = sp.add_parser("validate"); p.add_argument("--scores", nargs="+", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"scorer": cmd_scorer, "score": cmd_score, "validate": cmd_validate}[a.cmd](a)


if __name__ == "__main__":
    main()
